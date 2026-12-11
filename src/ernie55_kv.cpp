#include "ernie55_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace htr {


namespace {

inline float f16_to_f32_cpu(uint16_t h) {
  uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
  uint32_t f = 0;
  if (e == 0) {
    if (m != 0) {
      int exp = -14;
      while ((m & 1024u) == 0) { m <<= 1; --exp; }
      m &= 1023u;
      f = (s << 31) | (static_cast<uint32_t>(exp + 127) << 23) | (m << 13);
    }
  } else if (e == 31) {
    f = (s << 31) | (255u << 23) | (m << 13);
  } else {
    f = (s << 31) | (static_cast<uint32_t>(e - 15 + 127) << 23) | (m << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, 4);
  return out;
}

inline void fwht128_ortho(float* x) {
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += 2 * len) {
      for (int j = 0; j < len; ++j) {
        float a = x[i + j];
        float b = x[i + j + len];
        x[i + j] = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
  constexpr float inv = 1.0f / 11.313708498984761f;
  for (int i = 0; i < 128; ++i) x[i] *= inv;
}

const std::vector<float>& rdna24_codebook() {
  static const std::vector<float> cb = []() {
    constexpr uint64_t GEN_A = 0xDF6ADFull;
    constexpr uint64_t GEN_B = 0x34983ull;
    std::vector<double> raw(65536);
    double ss = 0.0;
    for (uint64_t s = 0; s < 65536ull; ++s) {
      uint32_t x = static_cast<uint32_t>((s * GEN_A + GEN_B) & 0xFFFFFFFFull);
      int32_t v = static_cast<int32_t>((x & 0xFFu) + ((x >> 8) & 0xFFu) +
                                       ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu)) - 510;
      raw[s] = static_cast<double>(v);
      ss += raw[s] * raw[s];
    }
    double inv_rms = 1.0 / std::sqrt(ss / 65536.0);
    std::vector<float> out(65536);
    for (size_t s = 0; s < 65536; ++s) out[s] = static_cast<float>(raw[s] * inv_rms);
    return out;
  }();
  return cb;
}

}  // namespace

void dequant_htr_w1_to_f32(const uint32_t* qweight, const uint16_t* scales_f16,
                           const uint8_t* su, const uint8_t* sv,
                           int mt, int nt, int K, float* out_f32) {
  const auto& cb = rdna24_codebook();
  const int M = mt * 16;
  const int N = nt * 16;
  const int W = 8 * K;
  const int NB = 256 * K;

  // 1) Decode rotated Q[M, N] = cb[state] * scales[row]
  for (int ti = 0; ti < mt; ++ti) {
    float row_sc[16];
    for (int r = 0; r < 16; ++r) row_sc[r] = f16_to_f32_cpu(scales_f16[ti * 16 + r]);
    for (int tj = 0; tj < nt; ++tj) {
      const uint32_t* words = qweight + (static_cast<size_t>(ti) * nt + tj) * W;
      for (int t = 0; t < 256; ++t) {
        int start = ((t + 1) * K - 16) % NB;
        if (start < 0) start += NB;
        uint32_t state = 0;
        for (int b = 0; b < 16; ++b) {
          int bitpos = start + b;
          if (bitpos >= NB) bitpos -= NB;
          uint32_t w = words[bitpos >> 5];
          uint32_t bit = (w >> (31 - (bitpos & 31))) & 1u;
          state = (state << 1) | bit;
        }
        int r = t >> 4, c = t & 15;
        out_f32[static_cast<size_t>(ti * 16 + r) * N + (tj * 16 + c)] = cb[state] * row_sc[r];
      }
    }
  }

  // 2) Orthonormal 128-pt FWHT along rows (in blocks of 128)
  float col_buf[128];
  for (int rb = 0; rb < M; rb += 128) {
    for (int c = 0; c < N; ++c) {
      for (int i = 0; i < 128; ++i) col_buf[i] = out_f32[static_cast<size_t>(rb + i) * N + c];
      fwht128_ortho(col_buf);
      for (int i = 0; i < 128; ++i) out_f32[static_cast<size_t>(rb + i) * N + c] = col_buf[i];
    }
  }

  // 3) Orthonormal 128-pt FWHT along cols + sv[r] * su[c] sign flips
  for (int r = 0; r < M; ++r) {
    float* row = out_f32 + static_cast<size_t>(r) * N;
    float sv_s = ((sv[r >> 3] >> (r & 7)) & 1u) ? -1.0f : 1.0f;
    for (int cb_i = 0; cb_i < N; cb_i += 128) {
      fwht128_ortho(row + cb_i);
    }
    for (int c = 0; c < N; ++c) {
      float su_s = ((su[c >> 3] >> (c & 7)) & 1u) ? -1.0f : 1.0f;
      row[c] *= (sv_s * su_s);
    }
  }
}

float htr_rdna24_cbscale() {
  constexpr uint64_t GEN_A = 0xDF6ADFull;
  constexpr uint64_t GEN_B = 0x34983ull;
  double sum_sq = 0.0;
  for (uint64_t s = 0; s < 65536ull; ++s) {
    uint32_t x = static_cast<uint32_t>((s * GEN_A + GEN_B) & 0xFFFFFFFFull);
    int32_t v = static_cast<int32_t>((x & 0xFFu) + ((x >> 8) & 0xFFu) +
                                     ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu)) - 510;
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  double rms = std::sqrt(sum_sq / 65536.0);
  return static_cast<float>(1.0 / rms);
}

std::vector<float> build_yarn_cos_sin_table(int max_pos, int rope_dim, double rope_theta,
                                            double factor, double beta_fast, double beta_slow,
                                            int orig_max_pos, bool use_yarn) {
  const int half = rope_dim / 2;
  std::vector<double> inv_freq(half);
  const double two_pi = 2.0 * 3.14159265358979323846;

  auto find_corr_dim = [&](double num_rot) -> double {
    return (rope_dim * std::log(static_cast<double>(orig_max_pos) / (num_rot * two_pi))) /
           (2.0 * std::log(rope_theta));
  };
  double low = std::max(0.0, std::floor(find_corr_dim(beta_fast)));
  double high = std::min(static_cast<double>(half - 1), std::ceil(find_corr_dim(beta_slow)));
  if (low == high) high += 0.001;

  double mscale = 1.0;
  if (use_yarn && factor > 1.0) {
    // Standard YaRN attention scaling factor if applied to cos/sin (or 1.0 when folded in softmax scale)
    mscale = 0.1 * std::log(factor) + 1.0;
  }

  for (int i = 0; i < half; ++i) {
    double freq_extra = 1.0 / std::pow(rope_theta, 2.0 * i / static_cast<double>(rope_dim));
    if (!use_yarn || factor <= 1.0) {
      inv_freq[i] = freq_extra;
    } else {
      double freq_inter = freq_extra / factor;
      double ramp = std::clamp((static_cast<double>(i) - low) / (high - low), 0.0, 1.0);
      double mask = 1.0 - ramp;
      inv_freq[i] = freq_inter * (1.0 - mask) + freq_extra * mask;
    }
  }
  (void)mscale;  // ERNIE-5.5 folds YaRN mscale into attention softmax_scale, keeping unit-norm cos/sin!

  std::vector<float> table(static_cast<size_t>(max_pos) * half * 2);
  for (int p = 0; p < max_pos; ++p) {
    for (int i = 0; i < half; ++i) {
      double ang = static_cast<double>(p) * inv_freq[i];
      table[(static_cast<size_t>(p) * half + i) * 2 + 0] = static_cast<float>(std::cos(ang));
      table[(static_cast<size_t>(p) * half + i) * 2 + 1] = static_cast<float>(std::sin(ang));
    }
  }
  return table;
}

// Generic Wave32-SoA-B128 repacker for HTR-W1 [E, mt, nt, 8*K] -> [E, mt, nt/16, K, 32, 4] u32.
// Groups 16 consecutive nt-tiles (256 cols = 128*K u32 = K * 32 lanes * 4 u32/lane) into K b128 planes!
static void repack_w32soa_b128_impl(const uint32_t* src, uint32_t* dst, int E, int mt, int nt, int K) {
  const int words_per_tile = 8 * K;
  const int ng = nt / 16;  // each group = 16 tiles = 128*K u32
  for (int e = 0; e < E; ++e) {
    for (int m = 0; m < mt; ++m) {
      const uint32_t* row_src = src + ((static_cast<size_t>(e) * mt + m) * nt) * words_per_tile;
      uint32_t* row_dst = dst + ((static_cast<size_t>(e) * mt + m) * ng) * (K * 128);
      for (int g = 0; g < ng; ++g) {
        const uint32_t* grp_src = row_src + static_cast<size_t>(g) * 16 * words_per_tile;
        uint32_t* grp_dst = row_dst + static_cast<size_t>(g) * K * 128;
        // Exact w32soa4 mapping: lane l = g*8 + q receives q-lane word across 4 tiles (sub*4 + g) in 1 b128 load!
        for (int p = 0; p < K; ++p) {
          for (int l = 0; l < 32; ++l) {
            int g_id = l >> 3;
            int q_id = l & 7;
            uint32_t* lane_dst = grp_dst + (p * 32 + l) * 4;
            for (int sub = 0; sub < 4; ++sub) {
              int t = sub * 4 + g_id;
              lane_dst[sub] = grp_src[t * words_per_tile + q_id * K + p];
            }
          }
        }
      }
    }
  }
}

void repack_k2_to_w32soa_b128(const uint32_t* src, uint32_t* dst, int E, int mt, int nt) {
  repack_w32soa_b128_impl(src, dst, E, mt, nt, 2);
}

void repack_k3_to_w32soa_b128(const uint32_t* src, uint32_t* dst, int E, int mt, int nt) {
  repack_w32soa_b128_impl(src, dst, E, mt, nt, 3);
}

void repack_k5_to_w32soa_b128(const uint32_t* src, uint32_t* dst, int mt, int nt) {
  repack_w32soa_b128_impl(src, dst, 1, mt, nt, 5);
}

Ernie55KvCache Ernie55KvCache::allocate(const HrxContext& ctx, int max_seqs, int max_seq_len,
                                        int num_layers, int min_swa_cap) {
  Ernie55KvCache kv;
  kv.max_seqs = max_seqs;
  kv.max_seq_len = max_seq_len;
  int sc = 256;
  while (sc < min_swa_cap) sc <<= 1;
  kv.swa_cap = sc;
  kv.max_comp = std::max(32, (max_seq_len + 127) / 128 + 2);
  kv.num_layers = num_layers;

  auto upload_f32 = [&](const std::vector<float>& v) {
    auto buf = ctx.alloc_buffer(v.size() * 4, true);
    std::memcpy(buf.host_ptr(), v.data(), v.size() * 4);
    kv.total_kv_bytes += v.size() * 4;
    return buf;
  };
  // Exact ERNIE-5.5 RoPE spec (attention.py:494-500, ernie_fast_ops.hip:1483):
  //   - HCA SWA & DSA & DSA Indexer: theta=8e6, PLAIN RoPE (use_yarn=false)
  //   - HCA C128 compressed KV: theta=160k, YaRN (factor=16, orig=65536, beta_fast=32, beta_slow=1),
  //     evaluated at comp_pos = chunk_idx * 128!
  auto hca_cs = build_yarn_cos_sin_table(max_seq_len, 64, 8000000.0, 1.0, 32.0, 1.0, 65536, false);
  auto comp_full = build_yarn_cos_sin_table((kv.max_comp + 2) * 128, 64, 160000.0, 16.0, 32.0, 1.0, 65536, true);
  std::vector<float> comp_cs(static_cast<size_t>(kv.max_comp + 2) * 32 * 2);
  for (int c = 0; c < kv.max_comp + 2; ++c) {
    std::memcpy(&comp_cs[size_t(c) * 64], &comp_full[size_t(c) * 128 * 64], 64 * sizeof(float));
  }
  kv.rope_hca_cs = upload_f32(hca_cs);
  kv.rope_comp_cs = upload_f32(comp_cs);
  kv.rope_dsa_cs = upload_f32(hca_cs);

  kv.hca_layers.resize(num_layers);
  kv.dsa_layers.resize(num_layers);
  for (int l = 0; l < num_layers; ++l) {
    if (Ernie55Config::is_dsa_layer(l)) {
      size_t nv_b = static_cast<size_t>(max_seqs) * max_seq_len * 352;
      size_t ix_b = static_cast<size_t>(max_seqs) * max_seq_len * 132;
      kv.dsa_layers[l].kv_nvfp4 = ctx.alloc_buffer(nv_b, false);
      kv.dsa_layers[l].idx_k_fp8 = ctx.alloc_buffer(ix_b, false);
      kv.total_kv_bytes += nv_b + ix_b;
    } else {
      size_t swa_b = static_cast<size_t>(max_seqs) * kv.swa_cap * 584;
      size_t cmp_b = static_cast<size_t>(max_seqs) * kv.max_comp * 584;
      size_t acc_b = static_cast<size_t>(max_seqs) * 512 * 4;
      kv.hca_layers[l].swa_kv = ctx.alloc_buffer(swa_b, false);
      kv.hca_layers[l].comp_kv = ctx.alloc_buffer(cmp_b, false);
      kv.hca_layers[l].comp_accum = ctx.alloc_buffer(acc_b, false);
      kv.hca_layers[l].comp_gate = ctx.alloc_buffer(acc_b, false);
      kv.hca_layers[l].comp_max = ctx.alloc_buffer(acc_b, false);
      kv.total_kv_bytes += swa_b + cmp_b + 3 * acc_b;
    }
  }
  // Allocate 3 lightweight SWA-only HCA KV caches for DSpark draft layers (~460 KiB total!)
  kv.draft_hca_layers.resize(3);
  for (int d = 0; d < 3; ++d) {
    size_t swa_b = static_cast<size_t>(max_seqs) * kv.swa_cap * 584;
    size_t cmp_b = static_cast<size_t>(max_seqs) * kv.max_comp * 584;
    kv.draft_hca_layers[d].swa_kv = ctx.alloc_buffer(swa_b, false);
    kv.draft_hca_layers[d].comp_kv = ctx.alloc_buffer(cmp_b, false);
    kv.total_kv_bytes += swa_b + cmp_b;
  }
  kv.draft_anchor_kvc.resize(static_cast<size_t>(max_seqs) * 3ULL);
  for (size_t i = 0; i < kv.draft_anchor_kvc.size(); ++i) {
    kv.draft_anchor_kvc[i] = ctx.alloc_buffer(32ULL * 512ULL * 2ULL, false);
    kv.total_kv_bytes += 32ULL * 512ULL * 2ULL;
  }
  return kv;
}

}  // namespace htr
