#include "sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>
#include <thread>

namespace htr {

namespace {

inline float bf16_to_f32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline float f16_to_f32(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp  = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x03FFu;
      u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Exact ERNIE-5.5 MultiMax transform matching kernels/ernie_ops_dspark.loom bit-for-bit!
inline float apply_multimax(float x, const float r[4], const float t[4]) {
  float c0 = std::max(r[0] - x, 0.0f);
  float c1 = std::max(x - r[1], 0.0f);
  float c2 = std::max(r[2] - x, 0.0f);
  float c3 = std::max(x - r[3], 0.0f);
  return x + t[0] * c0 + t[1] * c1 + t[2] * c2 * c2 + t[3] * c3 * c3;
}

}  // namespace

SamplerRng::SamplerRng(uint64_t seed) {
  if (seed == 0) {
    auto now = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    seed = now ^ 0x9E3779B97F4A7C15ULL;
  }
  state = seed ? seed : 0x2545F4914F6CDD1DULL;
}

uint64_t SamplerRng::next_u64() {
  uint64_t x = state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  state = x;
  return x * 0x2545F4914F6CDD1DULL;
}

float SamplerRng::next_f32() {
  // 24 uniform bits in [0, 1)
  return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
}

float compute_filtered_probs(const float* logits, int V, const SamplingParams& params,
                             std::vector<float>& probs_out) {
  probs_out.assign(static_cast<size_t>(V), 0.0f);
  if (V <= 0) return 1.0f;

  // Greedy fallback if temperature <= 0
  if (params.temperature <= 0.0f) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < V; ++i) {
      if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    probs_out[best] = 1.0f;
    return 1.0f;
  }

  const float inv_t = 1.0f / params.temperature;
  float max_z = -1e30f;
  for (int i = 0; i < V; ++i) {
    float z = logits[i] * inv_t;
    if (z > max_z) max_z = z;
  }

  // Fast path: full softmax when top_k <= 0 and top_p >= 1.0
  const bool need_topk = (params.top_k > 0 && params.top_k < V);
  const bool need_topp = (params.top_p > 0.0f && params.top_p < 0.9999f);

  if (!need_topk && !need_topp) {
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
      float e = std::exp(logits[i] * inv_t - max_z);
      probs_out[i] = e;
      sum += static_cast<double>(e);
    }
    float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : (1.0f / float(V));
    float max_p = 0.0f;
    for (int i = 0; i < V; ++i) {
      float p = probs_out[i] * inv_s;
      probs_out[i] = p;
      if (p > max_p) max_p = p;
    }
    return max_p;
  }

  // Thresholded candidate gather for O(V) top_k / top_p without sorting all 201K tokens!
  // Any token with (z - max_z) < -18.0 has exp < 1.5e-8 (negligible for top_p <= 0.9999).
  struct Cand { float z; int32_t id; };
  std::vector<Cand> cands;
  cands.reserve(2048);
  const float cutoff = max_z - 18.0f;
  for (int i = 0; i < V; ++i) {
    float z = logits[i] * inv_t;
    if (z >= cutoff) cands.push_back({z, i});
  }
  if (cands.empty()) {
    cands.push_back({max_z, 0});
  }
  if (need_topk && static_cast<int>(cands.size()) > params.top_k) {
    std::nth_element(cands.begin(), cands.begin() + params.top_k, cands.end(),
                     [](const Cand& a, const Cand& b) { return a.z > b.z; });
    cands.resize(static_cast<size_t>(params.top_k));
  }
  if (need_topp) {
    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.z > b.z; });
  }

  double sum = 0.0;
  std::vector<float> exps(cands.size());
  for (size_t i = 0; i < cands.size(); ++i) {
    float e = std::exp(cands[i].z - max_z);
    exps[i] = e;
    sum += static_cast<double>(e);
  }
  size_t keep = cands.size();
  if (need_topp && sum > 0.0) {
    double thresh = static_cast<double>(params.top_p) * sum;
    double cum = 0.0;
    keep = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
      cum += static_cast<double>(exps[i]);
      ++keep;
      if (cum >= thresh) break;
    }
    sum = cum;
  }
  float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
  float max_p = 0.0f;
  for (size_t i = 0; i < keep; ++i) {
    float p = exps[i] * inv_s;
    probs_out[cands[i].id] = p;
    if (p > max_p) max_p = p;
  }
  return max_p;
}

int32_t sample_from_probs(const float* probs, int V, SamplerRng& rng) {
  float u = rng.next_f32();
  double cum = 0.0;
  int32_t last_nz = 0;
  for (int i = 0; i < V; ++i) {
    float p = probs[i];
    if (p > 0.0f) {
      last_nz = i;
      cum += static_cast<double>(p);
      if (static_cast<double>(u) < cum) return i;
    }
  }
  return last_nz;
}

int32_t sample_residual_probs(const float* p_target, const float* p_draft, int V, SamplerRng& rng) {
  double sum = 0.0;
  for (int i = 0; i < V; ++i) {
    float d = p_target[i] - p_draft[i];
    if (d > 0.0f) sum += static_cast<double>(d);
  }
  if (sum <= 1e-12) {
    return sample_from_probs(p_target, V, rng);
  }
  double target_u = static_cast<double>(rng.next_f32()) * sum;
  double cum = 0.0;
  int32_t last_nz = 0;
  for (int i = 0; i < V; ++i) {
    float d = p_target[i] - p_draft[i];
    if (d > 0.0f) {
      last_nz = i;
      cum += static_cast<double>(d);
      if (target_u < cum) return i;
    }
  }
  return last_nz;
}

void compute_dspark_markov_logits_cpu(int32_t prev_tok,
                                      const uint16_t* markov_w1_t,
                                      const uint32_t* markov_w2_q4,
                                      const uint16_t* markov_w2_sc,
                                      const uint16_t* base_logits_bf16,
                                      const float* mm_ranges,
                                      const float* mm_ts,
                                      int V,
                                      std::vector<float>& out_logits_f32) {
  out_logits_f32.resize(static_cast<size_t>(V));
  constexpr int R = 256;
  float emb[R];
  const uint16_t* w1_row = markov_w1_t + static_cast<size_t>(prev_tok) * R;
  for (int k = 0; k < R; ++k) emb[k] = bf16_to_f32(w1_row[k]);
  float r[4] = {mm_ranges[0], mm_ranges[1], mm_ranges[2], mm_ranges[3]};
  float t[4] = {mm_ts[0], mm_ts[1], mm_ts[2], mm_ts[3]};

  // Parallelize across 8 Zen 5 threads (~0.4 ms for full V=201,216!)
  constexpr int NT = 8;
  std::vector<std::thread> ths;
  ths.reserve(NT);
  for (int ti = 0; ti < NT; ++ti) {
    int v0 = (V * ti) / NT;
    int v1 = (V * (ti + 1)) / NT;
    ths.emplace_back([&, v0, v1]() {
      for (int v = v0; v < v1; ++v) {
        const uint32_t* qrow = markov_w2_q4 + static_cast<size_t>(v) * 32;
        const uint16_t* srow = markov_w2_sc + static_cast<size_t>(v) * 8;
        float dot = 0.0f;
        for (int g = 0; g < 8; ++g) {
          float sc = f16_to_f32(srow[g]);
          float gsum = 0.0f;
          const float* eg = emb + g * 32;
          for (int l = 0; l < 4; ++l) {
            uint32_t pk = qrow[g * 4 + l];
            const float* el = eg + l * 8;
            gsum += static_cast<float>(static_cast<int>((pk >>  0) & 15u) - 8) * el[0];
            gsum += static_cast<float>(static_cast<int>((pk >>  4) & 15u) - 8) * el[1];
            gsum += static_cast<float>(static_cast<int>((pk >>  8) & 15u) - 8) * el[2];
            gsum += static_cast<float>(static_cast<int>((pk >> 12) & 15u) - 8) * el[3];
            gsum += static_cast<float>(static_cast<int>((pk >> 16) & 15u) - 8) * el[4];
            gsum += static_cast<float>(static_cast<int>((pk >> 20) & 15u) - 8) * el[5];
            gsum += static_cast<float>(static_cast<int>((pk >> 24) & 15u) - 8) * el[6];
            gsum += static_cast<float>(static_cast<int>((pk >> 28) & 15u) - 8) * el[7];
          }
          dot += gsum * sc;
        }
        float z = bf16_to_f32(base_logits_bf16[v]) + dot;
        out_logits_f32[v] = apply_multimax(z, r, t);
      }
    });
  }
  for (auto& th : ths) th.join();
}

}  // namespace htr
