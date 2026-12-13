#include "sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>
#include <thread>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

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

float SparseProbs::prob_of(int32_t tok) const noexcept {
  if (tok < 0 || tok >= vocab_size) return 0.0f;
  if (is_dense) {
    return (static_cast<size_t>(tok) < dense.size()) ? dense[static_cast<size_t>(tok)] : 0.0f;
  }
  auto it = std::lower_bound(entries.begin(), entries.end(), tok,
                             [](const SparseProbEntry& e, int32_t id) { return e.id < id; });
  if (it != entries.end() && it->id == tok) return it->prob;
  return 0.0f;
}

float compute_filtered_probs_sparse(const float* logits, int V, const SamplingParams& params,
                                    SparseProbs& probs_out, SamplerScratch& scratch) {
  probs_out.vocab_size = V;
  probs_out.entries.clear();
  if (V <= 0) {
    probs_out.is_dense = false;
    return 1.0f;
  }

  // Greedy fallback if temperature <= 0
  if (params.temperature <= 0.0f) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < V; ++i) {
      if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    probs_out.is_dense = false;
    probs_out.entries.push_back({best, 1.0f});
    return 1.0f;
  }

  const float inv_t = 1.0f / params.temperature;
  float max_z = -1e30f;
  int i = 0;
#if defined(__AVX512F__)
  {
    const __m512 vinv = _mm512_set1_ps(inv_t);
    __m512 vmax0 = _mm512_set1_ps(-1e30f);
    __m512 vmax1 = _mm512_set1_ps(-1e30f);
    for (; i + 32 <= V; i += 32) {
      __m512 z0 = _mm512_mul_ps(_mm512_loadu_ps(logits + i), vinv);
      __m512 z1 = _mm512_mul_ps(_mm512_loadu_ps(logits + i + 16), vinv);
      vmax0 = _mm512_max_ps(vmax0, z0);
      vmax1 = _mm512_max_ps(vmax1, z1);
    }
    vmax0 = _mm512_max_ps(vmax0, vmax1);
    max_z = _mm512_reduce_max_ps(vmax0);
  }
#endif
  for (; i < V; ++i) {
    float z = logits[i] * inv_t;
    if (z > max_z) max_z = z;
  }

  const bool need_topk = (params.top_k > 0 && params.top_k < V);
  const bool need_topp = (params.top_p > 0.0f && params.top_p < 0.9999f);

  if (!need_topk && !need_topp) {
    probs_out.is_dense = true;
    probs_out.dense.resize(static_cast<size_t>(V));
    double sum = 0.0;
    for (int j = 0; j < V; ++j) {
      float e = std::exp(logits[j] * inv_t - max_z);
      probs_out.dense[static_cast<size_t>(j)] = e;
      sum += static_cast<double>(e);
    }
    float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : (1.0f / float(V));
    float max_p = 0.0f;
    for (int j = 0; j < V; ++j) {
      float p = probs_out.dense[static_cast<size_t>(j)] * inv_s;
      probs_out.dense[static_cast<size_t>(j)] = p;
      if (p > max_p) max_p = p;
    }
    return max_p;
  }

  probs_out.is_dense = false;
  auto& cands = scratch.cands;
  cands.clear();
  if (cands.capacity() < 2048) cands.reserve(2048);

  const float cutoff = max_z - 18.0f;
  int j = 0;
#if defined(__AVX512F__)
  {
    const __m512 vinv = _mm512_set1_ps(inv_t);
    const __m512 vcut = _mm512_set1_ps(cutoff);
    for (; j + 16 <= V; j += 16) {
      __m512 vz = _mm512_mul_ps(_mm512_loadu_ps(logits + j), vinv);
      __mmask16 m = _mm512_cmp_ps_mask(vz, vcut, _CMP_GE_OQ);
      if (__builtin_expect(m != 0, 0)) {
        uint32_t mm = static_cast<uint32_t>(m);
        while (mm) {
          int b = __builtin_ctz(mm);
          mm &= mm - 1u;
          int idx = j + b;
          cands.push_back({logits[idx] * inv_t, idx});
        }
      }
    }
  }
#endif
  for (; j < V; ++j) {
    float z = logits[j] * inv_t;
    if (z >= cutoff) cands.push_back({z, j});
  }
  if (cands.empty()) {
    cands.push_back({max_z, 0});
  }
  auto cand_cmp = [](const SamplerScratch::Cand& a, const SamplerScratch::Cand& b) {
    return (a.z != b.z) ? (a.z > b.z) : (a.id < b.id);
  };
  if (need_topk && static_cast<int>(cands.size()) > params.top_k) {
    std::nth_element(cands.begin(), cands.begin() + params.top_k, cands.end(), cand_cmp);
    cands.resize(static_cast<size_t>(params.top_k));
  }
  if (need_topp) {
    std::sort(cands.begin(), cands.end(), cand_cmp);
  }

  auto& exps = scratch.exps;
  exps.resize(cands.size());
  double sum = 0.0;
  for (size_t k = 0; k < cands.size(); ++k) {
    float e = std::exp(cands[k].z - max_z);
    exps[k] = e;
    sum += static_cast<double>(e);
  }
  size_t keep = cands.size();
  if (need_topp && sum > 0.0) {
    double thresh = static_cast<double>(params.top_p) * sum;
    double cum = 0.0;
    keep = 0;
    for (size_t k = 0; k < cands.size(); ++k) {
      cum += static_cast<double>(exps[k]);
      ++keep;
      if (cum >= thresh) break;
    }
    sum = cum;
  }

  float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
  float max_p = 0.0f;
  probs_out.entries.resize(keep);
  for (size_t k = 0; k < keep; ++k) {
    float p = exps[k] * inv_s;
    probs_out.entries[k] = {cands[k].id, p};
    if (p > max_p) max_p = p;
  }
  std::sort(probs_out.entries.begin(), probs_out.entries.end(),
            [](const SparseProbEntry& a, const SparseProbEntry& b) { return a.id < b.id; });
  return max_p;
}

float compute_filtered_probs_from_cands(const SparseLogitCand* cands_in, int count, float max_logit,
                                        int V, const SamplingParams& params,
                                        SparseProbs& probs_out, SamplerScratch& scratch) {
  probs_out.vocab_size = V;
  probs_out.entries.clear();
  probs_out.is_dense = false;
  if (V <= 0 || count <= 0) {
    probs_out.entries.push_back({0, 1.0f});
    return 1.0f;
  }
  const float inv_t = 1.0f / params.temperature;
  const float max_z = max_logit * inv_t;
  const float cutoff = max_z - 18.0f;
  const bool need_topk = (params.top_k > 0 && params.top_k < V);
  const bool need_topp = (params.top_p > 0.0f && params.top_p < 0.9999f);

  auto& cands = scratch.cands;
  cands.clear();
  if (static_cast<int>(cands.capacity()) < count) cands.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    float z = cands_in[i].logit * inv_t;
    if (z >= cutoff) cands.push_back({z, cands_in[i].id});
  }
  if (cands.empty()) {
    cands.push_back({max_z, cands_in[0].id});
  }
  auto cand_cmp = [](const SamplerScratch::Cand& a, const SamplerScratch::Cand& b) {
    return (a.z != b.z) ? (a.z > b.z) : (a.id < b.id);
  };
  if (need_topk && static_cast<int>(cands.size()) > params.top_k) {
    std::nth_element(cands.begin(), cands.begin() + params.top_k, cands.end(), cand_cmp);
    cands.resize(static_cast<size_t>(params.top_k));
  }
  if (need_topp) {
    std::sort(cands.begin(), cands.end(), cand_cmp);
  } else {
    std::sort(cands.begin(), cands.end(),
              [](const SamplerScratch::Cand& a, const SamplerScratch::Cand& b) { return a.id < b.id; });
  }
  auto& exps = scratch.exps;
  exps.resize(cands.size());
  double sum = 0.0;
  for (size_t k = 0; k < cands.size(); ++k) {
    float e = std::exp(cands[k].z - max_z);
    exps[k] = e;
    sum += static_cast<double>(e);
  }
  size_t keep = cands.size();
  if (need_topp && sum > 0.0) {
    double thresh = static_cast<double>(params.top_p) * sum;
    double cum = 0.0;
    keep = 0;
    for (size_t k = 0; k < cands.size(); ++k) {
      cum += static_cast<double>(exps[k]);
      ++keep;
      if (cum >= thresh) break;
    }
    sum = cum;
  }
  float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
  float max_p = 0.0f;
  probs_out.entries.resize(keep);
  for (size_t k = 0; k < keep; ++k) {
    float p = exps[k] * inv_s;
    probs_out.entries[k] = {cands[k].id, p};
    if (p > max_p) max_p = p;
  }
  if (need_topp) {
    std::sort(probs_out.entries.begin(), probs_out.entries.end(),
              [](const SparseProbEntry& a, const SparseProbEntry& b) { return a.id < b.id; });
  }
  return max_p;
}

int32_t sample_from_sparse_probs(const SparseProbs& probs, SamplerRng& rng) {
  if (probs.is_dense) {
    return sample_from_probs(probs.dense.data(), probs.vocab_size, rng);
  }
  float u = rng.next_f32();
  double cum = 0.0;
  int32_t last_nz = 0;
  for (const auto& e : probs.entries) {
    if (e.prob > 0.0f) {
      last_nz = e.id;
      cum += static_cast<double>(e.prob);
      if (static_cast<double>(u) < cum) return e.id;
    }
  }
  return last_nz;
}

int32_t sample_excluding_sparse_probs(SparseProbs& p_target, int32_t exclude_tok, SamplerRng& rng) {
  if (p_target.is_dense) {
    const int V = p_target.vocab_size;
    if (exclude_tok >= 0 && exclude_tok < V) p_target.dense[static_cast<size_t>(exclude_tok)] = 0.0f;
    float sum = 0.0f;
    for (int v = 0; v < V; ++v) sum += p_target.dense[static_cast<size_t>(v)];
    if (sum > 0.0f) {
      float inv = 1.0f / sum;
      for (int v = 0; v < V; ++v) p_target.dense[static_cast<size_t>(v)] *= inv;
      return sample_from_probs(p_target.dense.data(), V, rng);
    }
    return exclude_tok;
  }
  float sum = 0.0f;
  for (auto& e : p_target.entries) {
    if (e.id == exclude_tok) e.prob = 0.0f;
    sum += e.prob;
  }
  if (sum > 0.0f) {
    float inv = 1.0f / sum;
    for (auto& e : p_target.entries) e.prob *= inv;
    return sample_from_sparse_probs(p_target, rng);
  }
  return exclude_tok;
}

int32_t sample_residual_sparse_probs(const SparseProbs& p_target, const SparseProbs& p_draft,
                                     SamplerRng& rng) {
  if (p_target.is_dense && p_draft.is_dense) {
    return sample_residual_probs(p_target.dense.data(), p_draft.dense.data(), p_target.vocab_size, rng);
  }

  if (!p_target.is_dense && !p_draft.is_dense) {
    const auto& te = p_target.entries;
    const auto& de = p_draft.entries;
    const size_t nt = te.size();
    const size_t nd = de.size();

    double sum = 0.0;
    size_t b = 0;
    for (size_t a = 0; a < nt; ++a) {
      const int32_t tid = te[a].id;
      while (b < nd && de[b].id < tid) ++b;
      const float pd = (b < nd && de[b].id == tid) ? de[b].prob : 0.0f;
      const float d = te[a].prob - pd;
      if (d > 0.0f) sum += static_cast<double>(d);
    }
    if (sum <= 1e-12) {
      return sample_from_sparse_probs(p_target, rng);
    }
    double target_u = static_cast<double>(rng.next_f32()) * sum;
    double cum = 0.0;
    int32_t last_nz = 0;
    b = 0;
    for (size_t a = 0; a < nt; ++a) {
      const int32_t tid = te[a].id;
      while (b < nd && de[b].id < tid) ++b;
      const float pd = (b < nd && de[b].id == tid) ? de[b].prob : 0.0f;
      const float d = te[a].prob - pd;
      if (d > 0.0f) {
        last_nz = tid;
        cum += static_cast<double>(d);
        if (target_u < cum) return tid;
      }
    }
    return last_nz;
  }

  if (!p_target.is_dense && p_draft.is_dense) {
    const auto& te = p_target.entries;
    double sum = 0.0;
    for (const auto& e : te) {
      const float pd = (e.id >= 0 && static_cast<size_t>(e.id) < p_draft.dense.size())
                           ? p_draft.dense[static_cast<size_t>(e.id)] : 0.0f;
      const float d = e.prob - pd;
      if (d > 0.0f) sum += static_cast<double>(d);
    }
    if (sum <= 1e-12) {
      return sample_from_sparse_probs(p_target, rng);
    }
    double target_u = static_cast<double>(rng.next_f32()) * sum;
    double cum = 0.0;
    int32_t last_nz = 0;
    for (const auto& e : te) {
      const float pd = (e.id >= 0 && static_cast<size_t>(e.id) < p_draft.dense.size())
                           ? p_draft.dense[static_cast<size_t>(e.id)] : 0.0f;
      const float d = e.prob - pd;
      if (d > 0.0f) {
        last_nz = e.id;
        cum += static_cast<double>(d);
        if (target_u < cum) return e.id;
      }
    }
    return last_nz;
  }

  // p_target.is_dense && !p_draft.is_dense
  const int V = p_target.vocab_size;
  const auto& de = p_draft.entries;
  const size_t nd = de.size();
  double sum = 0.0;
  size_t b = 0;
  for (int i = 0; i < V; ++i) {
    while (b < nd && de[b].id < i) ++b;
    const float pd = (b < nd && de[b].id == i) ? de[b].prob : 0.0f;
    const float d = p_target.dense[static_cast<size_t>(i)] - pd;
    if (d > 0.0f) sum += static_cast<double>(d);
  }
  if (sum <= 1e-12) {
    return sample_from_probs(p_target.dense.data(), V, rng);
  }
  double target_u = static_cast<double>(rng.next_f32()) * sum;
  double cum = 0.0;
  int32_t last_nz = 0;
  b = 0;
  for (int i = 0; i < V; ++i) {
    while (b < nd && de[b].id < i) ++b;
    const float pd = (b < nd && de[b].id == i) ? de[b].prob : 0.0f;
    const float d = p_target.dense[static_cast<size_t>(i)] - pd;
    if (d > 0.0f) {
      last_nz = i;
      cum += static_cast<double>(d);
      if (target_u < cum) return i;
    }
  }
  return last_nz;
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

bool build_excluded_sparse_probs(const SparseProbs& q, int32_t exclude_tok, SparseProbs& out) {
  out.is_dense = q.is_dense;
  out.vocab_size = q.vocab_size;
  if (q.is_dense) {
    const int V = static_cast<int>(q.dense.size());
    out.dense.resize(static_cast<size_t>(V));
    out.entries.clear();
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
      float v = (i == exclude_tok) ? 0.0f : q.dense[static_cast<size_t>(i)];
      out.dense[static_cast<size_t>(i)] = v;
      sum += static_cast<double>(v);
    }
    if (sum <= 1e-7) return false;
    const float inv = static_cast<float>(1.0 / sum);
    for (int i = 0; i < V; ++i) out.dense[static_cast<size_t>(i)] *= inv;
    return true;
  }
  out.dense.clear();
  out.entries.clear();
  out.entries.reserve(q.entries.size());
  double sum = 0.0;
  for (const auto& e : q.entries) {
    if (e.id == exclude_tok || e.prob <= 0.0f) continue;
    out.entries.push_back(e);
    sum += static_cast<double>(e.prob);
  }
  if (sum <= 1e-7 || out.entries.empty()) return false;
  const float inv = static_cast<float>(1.0 / sum);
  for (auto& e : out.entries) e.prob *= inv;
  return true;
}

bool build_residual_sparse_probs(const SparseProbs& p_target, const SparseProbs& p_draft, SparseProbs& out) {
  out.vocab_size = p_target.vocab_size;
  if (p_target.is_dense) {
    const int V = static_cast<int>(p_target.dense.size());
    out.is_dense = true;
    out.entries.clear();
    out.dense.resize(static_cast<size_t>(V));
    double sum = 0.0;
    for (int i = 0; i < V; ++i) {
      float r = p_target.dense[static_cast<size_t>(i)] - p_draft.prob_of(i);
      if (r < 0.0f) r = 0.0f;
      out.dense[static_cast<size_t>(i)] = r;
      sum += static_cast<double>(r);
    }
    if (sum <= 1e-12) return false;
    const float inv = static_cast<float>(1.0 / sum);
    for (int i = 0; i < V; ++i) out.dense[static_cast<size_t>(i)] *= inv;
    return true;
  }
  out.is_dense = false;
  out.dense.clear();
  out.entries.clear();
  out.entries.reserve(p_target.entries.size());
  double sum = 0.0;
  for (const auto& e : p_target.entries) {
    float r = e.prob - p_draft.prob_of(e.id);
    if (r > 0.0f) {
      out.entries.push_back({e.id, r});
      sum += static_cast<double>(r);
    }
  }
  if (sum <= 1e-12 || out.entries.empty()) return false;
  const float inv = static_cast<float>(1.0 / sum);
  for (auto& e : out.entries) e.prob *= inv;
  return true;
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
  constexpr int GROUPS = 8;  // 256 / 32
  if (prev_tok < 0 || prev_tok >= V) prev_tok = 0;

  float emb[R];
  const uint16_t* w1_row = markov_w1_t + static_cast<size_t>(prev_tok) * R;
  for (int r = 0; r < R; ++r) emb[r] = bf16_to_f32(w1_row[r]);

  const float r[4] = {mm_ranges[0], mm_ranges[1], mm_ranges[2], mm_ranges[3]};
  const float t[4] = {mm_ts[0], mm_ts[1], mm_ts[2], mm_ts[3]};

  const int n_threads = std::max(1, std::min(16, static_cast<int>(std::thread::hardware_concurrency())));
  const int chunk = (V + n_threads - 1) / n_threads;
  std::vector<std::thread> ths;
  ths.reserve(static_cast<size_t>(n_threads));
  for (int tid = 0; tid < n_threads; ++tid) {
    int v0 = tid * chunk;
    int v1 = std::min(V, v0 + chunk);
    if (v0 >= v1) break;
    ths.emplace_back([&, v0, v1]() {
      for (int v = v0; v < v1; ++v) {
        const uint32_t* qrow = markov_w2_q4 + static_cast<size_t>(v) * 32;
        const uint16_t* srow = markov_w2_sc + static_cast<size_t>(v) * GROUPS;
        float dot = 0.0f;
        for (int g = 0; g < GROUPS; ++g) {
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
