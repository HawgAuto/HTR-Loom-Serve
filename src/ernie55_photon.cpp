#include "ernie55_photon.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <thread>
#include <unordered_map>

namespace htr {

namespace {

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float fp16_to_f32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp  = (h >> 10) & 0x1Fu;
  uint32_t frac = h & 0x03FFu;
  uint32_t u;
  if (exp == 0) {
    if (frac == 0) {
      u = sign;
    } else {
      exp = 1;
      while ((frac & 0x0400u) == 0) { frac <<= 1; --exp; }
      frac &= 0x03FFu;
      u = sign | ((exp + 112u) << 23) | (frac << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (frac << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void parallel_for_rows(int total, const std::function<void(int, int)>& fn) {
  if (total <= 0) return;
  int nthr = static_cast<int>(std::thread::hardware_concurrency());
  if (nthr <= 0) nthr = 8;
  nthr = std::min(nthr, 16);
  nthr = std::min(nthr, total);
  if (nthr <= 1 || total < 32) {
    fn(0, total);
    return;
  }
  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(nthr - 1));
  int chunk = (total + nthr - 1) / nthr;
  for (int t = 1; t < nthr; ++t) {
    int lo = t * chunk;
    int hi = std::min(total, lo + chunk);
    if (lo < hi) ts.emplace_back([&, lo, hi]() { fn(lo, hi); });
  }
  fn(0, std::min(total, chunk));
  for (auto& th : ts) th.join();
}

bool read_exact(FILE* f, void* dst, size_t nbytes) {
  return std::fread(dst, 1, nbytes, f) == nbytes;
}

bool read_fp16_as_bf16_gpu(FILE* f, HrxContext& ctx, size_t count, HrxBuffer& out_buf) {
  std::vector<uint16_t> f16(count);
  if (!read_exact(f, f16.data(), count * 2ULL)) return false;
  std::vector<uint16_t> bf16(count);
  for (size_t i = 0; i < count; ++i) bf16[i] = f32_to_bf16(fp16_to_f32(f16[i]));
  out_buf = ctx.alloc_buffer(count * 2ULL, false);
  ctx.copy_h2d(bf16.data(), out_buf, 0, count * 2ULL);
  return true;
}

bool read_fp16_as_f32(FILE* f, size_t count, std::vector<float>& out) {
  std::vector<uint16_t> f16(count);
  if (!read_exact(f, f16.data(), count * 2ULL)) return false;
  out.resize(count);
  for (size_t i = 0; i < count; ++i) out[i] = fp16_to_f32(f16[i]);
  return true;
}

inline uint64_t pack_bigram(int32_t a, int32_t b) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(b));
}

}  // namespace

int ErniePhotonAdapter::dsa_ord(int layer_idx) noexcept {
  switch (layer_idx) {
    case 7:  return 0;
    case 14: return 1;
    case 21: return 2;
    case 28: return 3;
    case 35: return 4;
    case 42: return 5;
    default: return -1;
  }
}

int ErniePhotonAdapter::deep_hca_ord(int layer_idx) noexcept {
  if (layer_idx < 3 || layer_idx >= Ernie55Config::NUM_LAYERS) return -1;
  if (Ernie55Config::is_dsa_layer(layer_idx)) return -1;
  int ord = 0;
  for (int l = 3; l < layer_idx; ++l) {
    if (!Ernie55Config::is_dsa_layer(l)) ++ord;
  }
  return ord;
}

bool ErniePhotonAdapter::load(HrxContext& ctx, const std::string& path) {
  loaded_ = false;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::fprintf(stderr, "[ErniePhoton] Failed to open adapter: %s\n", path.c_str());
    return false;
  }
  if (!read_exact(f, &hdr_, sizeof(hdr_))) {
    std::fclose(f);
    return false;
  }
  if (std::memcmp(hdr_.magic, "EFP1", 4) != 0 || hdr_.version != 1 ||
      hdr_.hidden_size != ERNIE_PHOTON_H || hdr_.num_streams != ERNIE_PHOTON_S ||
      hdr_.compress_factor != ERNIE_PHOTON_C || hdr_.num_dsa_layers != ERNIE_PHOTON_N_DSA ||
      hdr_.num_hca_deep != ERNIE_PHOTON_N_HCA_DEEP ||
      hdr_.dsa_skip_hidden != ERNIE_PHOTON_DSA_HID || hdr_.dsa_skip_out != ERNIE_PHOTON_DSA_OUT ||
      hdr_.hca_skip_rank != ERNIE_PHOTON_HCA_RANK || hdr_.hca_out_dim != ERNIE_PHOTON_HCA_OUT) {
    std::fprintf(stderr, "[ErniePhoton] Invalid EFP1 header in %s\n", path.c_str());
    std::fclose(f);
    return false;
  }
  if (!read_exact(f, collapse_w_, sizeof(collapse_w_))) {
    std::fclose(f);
    return false;
  }
  for (int d = 0; d < ERNIE_PHOTON_N_DSA; ++d) {
    auto& L = dsa_[d];
    L.norm_w.resize(8ULL * ERNIE_PHOTON_H);
    L.pos_bias.resize(8ULL * ERNIE_PHOTON_H);
    L.conv_w.resize(4ULL * ERNIE_PHOTON_H);
    L.diff_w.resize(ERNIE_PHOTON_H);
    L.b1.resize(ERNIE_PHOTON_DSA_HID);
    L.b2.resize(ERNIE_PHOTON_DSA_OUT);
    if (!read_exact(f, L.norm_w.data(), L.norm_w.size() * 4ULL) ||
        !read_exact(f, L.pos_bias.data(), L.pos_bias.size() * 4ULL) ||
        !read_exact(f, L.conv_w.data(), L.conv_w.size() * 4ULL) ||
        !read_exact(f, L.diff_w.data(), L.diff_w.size() * 4ULL) ||
        !read_exact(f, L.coarse_alpha, sizeof(L.coarse_alpha)) ||
        !read_fp16_as_bf16_gpu(f, ctx, size_t(ERNIE_PHOTON_DSA_HID) * ERNIE_PHOTON_H, L.w1_bf16) ||
        !read_exact(f, L.b1.data(), L.b1.size() * 4ULL) ||
        !read_fp16_as_bf16_gpu(f, ctx, size_t(ERNIE_PHOTON_DSA_OUT) * ERNIE_PHOTON_DSA_HID, L.w2_bf16) ||
        !read_exact(f, L.b2.data(), L.b2.size() * 4ULL)) {
      std::fprintf(stderr, "[ErniePhoton] Truncated DSA layer %d in %s\n", d, path.c_str());
      std::fclose(f);
      return false;
    }
  }
  for (int h = 0; h < ERNIE_PHOTON_N_HCA_DEEP; ++h) {
    auto& L = hca_[h];
    L.alpha_c.resize(ERNIE_PHOTON_HCA_OUT);
    L.b_out.resize(ERNIE_PHOTON_HCA_OUT);
    if (!read_exact(f, L.alpha_c.data(), L.alpha_c.size() * 4ULL) ||
        !read_fp16_as_f32(f, size_t(ERNIE_PHOTON_HCA_OUT) * ERNIE_PHOTON_HCA_OUT, L.wc_res) ||
        !read_fp16_as_f32(f, size_t(ERNIE_PHOTON_HCA_RANK) * ERNIE_PHOTON_H, L.wh_down) ||
        !read_fp16_as_f32(f, size_t(ERNIE_PHOTON_HCA_OUT) * ERNIE_PHOTON_HCA_RANK, L.wh_up) ||
        !read_exact(f, L.b_out.data(), L.b_out.size() * 4ULL)) {
      std::fprintf(stderr, "[ErniePhoton] Truncated HCA layer %d in %s\n", h, path.c_str());
      std::fclose(f);
      return false;
    }
  }
  std::fclose(f);
  ctx.sync();
  loaded_ = true;
  std::printf("[ErniePhoton] Loaded EFP1 v1 adapter (%s): 6 DSA Skip-KV + 34 HCA c128, collapse_w=[%.3f,%.3f,%.3f,%.3f]\n",
              path.c_str(), collapse_w_[0], collapse_w_[1], collapse_w_[2], collapse_w_[3]);
  return true;
}

void ErniePhotonAdapter::fast_rmspool_c8(const uint16_t* h_l2_bf16, int n_mid, const float cw[4],
                                         uint16_t* h_coarse_bf16, float* h_bar_f32,
                                         float* h_mean_f32, float* h_blk_f32) {
  const int n_chunks = n_mid / ERNIE_PHOTON_C;
  constexpr int H = ERNIE_PHOTON_H;
  constexpr float inv8 = 0.125f;
  constexpr float invH = 1.0f / static_cast<float>(H);

  parallel_for_rows(n_chunks, [&](int m_lo, int m_hi) {
    alignas(64) float acc[4][H];
    for (int m = m_lo; m < m_hi; ++m) {
      std::memset(acc, 0, sizeof(acc));
      float sum_rms[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int k = 0; k < ERNIE_PHOTON_C; ++k) {
        const int t = m * ERNIE_PHOTON_C + k;
        const uint16_t* src_tok = h_l2_bf16 + static_cast<size_t>(t) * 4ULL * H;
        float* hb = h_bar_f32 ? (h_bar_f32 + static_cast<size_t>(t) * H) : nullptr;
        for (int s = 0; s < 4; ++s) {
          const uint16_t* row = src_tok + static_cast<size_t>(s) * H;
          float ss = 0.0f;
          for (int d = 0; d < H; ++d) {
            float v = bf16_to_f32(row[d]);
            ss += v * v;
            acc[s][d] += v;
          }
          sum_rms[s] += std::sqrt(ss * invH + 1e-6f);
        }
        if (hb) {
          const uint16_t* r0 = src_tok + 0ULL * H;
          const uint16_t* r1 = src_tok + 1ULL * H;
          const uint16_t* r2 = src_tok + 2ULL * H;
          const uint16_t* r3 = src_tok + 3ULL * H;
          for (int d = 0; d < H; ++d) {
            hb[d] = cw[0] * bf16_to_f32(r0[d]) + cw[1] * bf16_to_f32(r1[d]) +
                    cw[2] * bf16_to_f32(r2[d]) + cw[3] * bf16_to_f32(r3[d]);
          }
        }
      }
      uint16_t* dst_c = h_coarse_bf16 + static_cast<size_t>(m) * 4ULL * H;
      for (int s = 0; s < 4; ++s) {
        float ss = 0.0f;
        for (int d = 0; d < H; ++d) {
          acc[s][d] *= inv8;
          ss += acc[s][d] * acc[s][d];
        }
        float mean_rms = std::sqrt(ss * invH + 1e-6f);
        float gain = (sum_rms[s] * inv8) / mean_rms;
        uint16_t* dst_s = dst_c + static_cast<size_t>(s) * H;
        for (int d = 0; d < H; ++d) dst_s[d] = f32_to_bf16(acc[s][d] * gain);
      }
      if (h_mean_f32) {
        float* hm = h_mean_f32 + static_cast<size_t>(m) * H;
        for (int d = 0; d < H; ++d) {
          hm[d] = cw[0] * acc[0][d] + cw[1] * acc[1][d] + cw[2] * acc[2][d] + cw[3] * acc[3][d];
        }
      }
    }
  });

  if (h_blk_f32 && h_mean_f32) {
    const int n_blks = n_mid / 128;
    constexpr float inv16 = 1.0f / 16.0f;
    parallel_for_rows(n_blks, [&](int b_lo, int b_hi) {
      for (int b = b_lo; b < b_hi; ++b) {
        float* dst = h_blk_f32 + static_cast<size_t>(b) * H;
        std::memset(dst, 0, sizeof(float) * H);
        for (int j = 0; j < 16; ++j) {
          const float* hm = h_mean_f32 + static_cast<size_t>(b * 16 + j) * H;
          for (int d = 0; d < H; ++d) dst[d] += hm[d];
        }
        for (int d = 0; d < H; ++d) dst[d] *= inv16;
      }
    });
  }
}

void ErniePhotonAdapter::hca_c128_coarse_pool(const uint16_t* kv_c_bf16, const uint16_t* gate_c_bf16,
                                              const float* comp_ape_f32, const uint16_t* comp_norm_bf16,
                                              int num_chunks, uint16_t* out_bf16) {
  constexpr int D = ERNIE_PHOTON_HCA_OUT;
  // Precompute 16 coarse APE rows (mean of each 8-token slice of comp_ape [128, 512])
  alignas(64) float ape_c[16][D];
  for (int m = 0; m < 16; ++m) {
    for (int d = 0; d < D; ++d) {
      float s = 0.0f;
      for (int j = 0; j < 8; ++j) s += comp_ape_f32[static_cast<size_t>(m * 8 + j) * D + d];
      ape_c[m][d] = s * 0.125f;
    }
  }
  alignas(64) float norm_w[D];
  for (int d = 0; d < D; ++d) norm_w[d] = bf16_to_f32(comp_norm_bf16[d]);

  parallel_for_rows(num_chunks, [&](int c_lo, int c_hi) {
    alignas(64) float mx[D], den[D], num[D];
    for (int c = c_lo; c < c_hi; ++c) {
      for (int d = 0; d < D; ++d) { mx[d] = -1e30f; den[d] = 0.0f; num[d] = 0.0f; }
      for (int m = 0; m < 16; ++m) {
        const uint16_t* gt = gate_c_bf16 + static_cast<size_t>(c * 16 + m) * D;
        for (int d = 0; d < D; ++d) {
          float sc = bf16_to_f32(gt[d]) + ape_c[m][d];
          if (sc > mx[d]) mx[d] = sc;
        }
      }
      for (int m = 0; m < 16; ++m) {
        const uint16_t* kv = kv_c_bf16 + static_cast<size_t>(c * 16 + m) * D;
        const uint16_t* gt = gate_c_bf16 + static_cast<size_t>(c * 16 + m) * D;
        for (int d = 0; d < D; ++d) {
          float w = std::exp((bf16_to_f32(gt[d]) + ape_c[m][d]) - mx[d]);
          den[d] += w;
          num[d] += w * bf16_to_f32(kv[d]);
        }
      }
      float ss = 0.0f;
      for (int d = 0; d < D; ++d) {
        float v = (den[d] > 0.0f) ? (num[d] / den[d]) : 0.0f;
        num[d] = v;
        ss += v * v;
      }
      float rrms = 1.0f / std::sqrt(ss / static_cast<float>(D) + 1e-6f);
      uint16_t* dst = out_bf16 + static_cast<size_t>(c) * D;
      for (int d = 0; d < D; ++d) dst[d] = f32_to_bf16(num[d] * rrms * norm_w[d]);
    }
  });
}

void ErniePhotonAdapter::apply_hca_c128_adapter(int deep_hca_idx, const uint16_t* coarse_bf16,
                                                const float* h_blk_f32, int num_chunks,
                                                uint16_t* out_bf16) const {
  const auto& L = hca_[deep_hca_idx];
  constexpr int D = ERNIE_PHOTON_HCA_OUT;
  constexpr int R = ERNIE_PHOTON_HCA_RANK;
  constexpr int H = ERNIE_PHOTON_H;

  parallel_for_rows(num_chunks, [&](int c_lo, int c_hi) {
    alignas(64) float cf[D], mid[R];
    for (int c = c_lo; c < c_hi; ++c) {
      const uint16_t* cr = coarse_bf16 + static_cast<size_t>(c) * D;
      for (int d = 0; d < D; ++d) cf[d] = bf16_to_f32(cr[d]);
      const float* hb = h_blk_f32 + static_cast<size_t>(c) * H;
      // Low-rank h_blk -> R + SiLU
      for (int r = 0; r < R; ++r) {
        const float* wr = L.wh_down.data() + static_cast<size_t>(r) * H;
        float s = 0.0f;
        for (int k = 0; k < H; ++k) s += hb[k] * wr[k];
        mid[r] = s / (1.0f + std::exp(-s));
      }
      uint16_t* dst = out_bf16 + static_cast<size_t>(c) * D;
      for (int d = 0; d < D; ++d) {
        float y = L.alpha_c[d] * cf[d] + L.b_out[d];
        const float* wc = L.wc_res.data() + static_cast<size_t>(d) * D;
        float sc = 0.0f;
        for (int k = 0; k < D; ++k) sc += cf[k] * wc[k];
        const float* wu = L.wh_up.data() + static_cast<size_t>(d) * R;
        float sh = 0.0f;
        for (int r = 0; r < R; ++r) sh += mid[r] * wu[r];
        dst[d] = f32_to_bf16(y + sc + sh);
      }
    }
  });
}

void ErniePhotonAdapter::prep_dsa_skip_in(int dsa_idx, const float* h_bar_f32, const float* h_mean_f32,
                                          int n_mid, int t_off, int n_rows,
                                          uint16_t* out_in_bf16) const {
  const auto& L = dsa_[dsa_idx];
  constexpr int H = ERNIE_PHOTON_H;
  constexpr float invH = 1.0f / static_cast<float>(H);
  const float* cw0 = L.conv_w.data() + 0ULL * H;
  const float* cw1 = L.conv_w.data() + 1ULL * H;
  const float* cw2 = L.conv_w.data() + 2ULL * H;
  const float* cw3 = L.conv_w.data() + 3ULL * H;
  const float* dw  = L.diff_w.data();

  parallel_for_rows(n_rows, [&](int r_lo, int r_hi) {
    alignas(64) float tmp[H];
    for (int r = r_lo; r < r_hi; ++r) {
      const int t = t_off + r;
      if (t >= n_mid) break;
      const int p8 = t & 7;
      const int m  = t >> 3;
      const float* h0 = h_bar_f32 + static_cast<size_t>(t) * H;
      const float* h1 = (t >= 1) ? (h_bar_f32 + static_cast<size_t>(t - 1) * H) : h0;
      const float* h2 = (t >= 2) ? (h_bar_f32 + static_cast<size_t>(t - 2) * H) : h1;
      const float* h3 = (t >= 3) ? (h_bar_f32 + static_cast<size_t>(t - 3) * H) : h2;
      const float* hm = h_mean_f32 + static_cast<size_t>(m) * H;
      const float* pb = L.pos_bias.data() + static_cast<size_t>(p8) * H;
      const float* nw = L.norm_w.data() + static_cast<size_t>(p8) * H;
      float ss = 0.0f;
      for (int d = 0; d < H; ++d) {
        float x = h0[d] + cw0[d] * h3[d] + cw1[d] * h2[d] + cw2[d] * h1[d] + cw3[d] * h0[d]
                  + dw[d] * (h0[d] - hm[d]) + pb[d];
        tmp[d] = x;
        ss += x * x;
      }
      float rrms = 1.0f / std::sqrt(ss * invH + 1e-6f);
      uint16_t* dst = out_in_bf16 + static_cast<size_t>(r) * H;
      for (int d = 0; d < H; ++d) dst[d] = f32_to_bf16(tmp[d] * rrms * nw[d]);
    }
  });
}

void ErniePhotonAdapter::apply_dsa_b1_silu(int dsa_idx, uint16_t* mid_bf16, int n_rows) const {
  const auto& L = dsa_[dsa_idx];
  constexpr int M = ERNIE_PHOTON_DSA_HID;
  parallel_for_rows(n_rows, [&](int r_lo, int r_hi) {
    for (int r = r_lo; r < r_hi; ++r) {
      uint16_t* row = mid_bf16 + static_cast<size_t>(r) * M;
      for (int j = 0; j < M; ++j) {
        float v = bf16_to_f32(row[j]) + L.b1[j];
        row[j] = f32_to_bf16(v / (1.0f + std::exp(-v)));
      }
    }
  });
}

void ErniePhotonAdapter::finish_dsa_skip_out(int dsa_idx, const uint16_t* raw704_bf16,
                                             const uint16_t* coarse704_bf16, int t_off, int n_rows,
                                             uint16_t* out_ckv_bf16, uint16_t* out_kpe_bf16,
                                             uint16_t* out_idxk_bf16) const {
  const auto& L = dsa_[dsa_idx];
  constexpr int O = ERNIE_PHOTON_DSA_OUT;
  parallel_for_rows(n_rows, [&](int r_lo, int r_hi) {
    for (int r = r_lo; r < r_hi; ++r) {
      const int t = t_off + r;
      const int p8 = t & 7;
      const int m  = t >> 3;
      const float ak = L.coarse_alpha[p8 * 3 + 0];
      const float ap = L.coarse_alpha[p8 * 3 + 1];
      const float ai = L.coarse_alpha[p8 * 3 + 2];
      const uint16_t* rr = raw704_bf16 + static_cast<size_t>(r) * O;
      const uint16_t* cr = coarse704_bf16 + static_cast<size_t>(m) * O;
      uint16_t* dk = out_ckv_bf16  + static_cast<size_t>(r) * 512ULL;
      uint16_t* dp = out_kpe_bf16  + static_cast<size_t>(r) * 64ULL;
      uint16_t* di = out_idxk_bf16 + static_cast<size_t>(r) * 128ULL;
      for (int d = 0; d < 512; ++d) dk[d] = f32_to_bf16(bf16_to_f32(rr[d]) + L.b2[d] + ak * bf16_to_f32(cr[d]));
      for (int d = 0; d < 64;  ++d) dp[d] = f32_to_bf16(bf16_to_f32(rr[512 + d]) + L.b2[512 + d] + ap * bf16_to_f32(cr[512 + d]));
      for (int d = 0; d < 128; ++d) di[d] = f32_to_bf16(bf16_to_f32(rr[576 + d]) + L.b2[576 + d] + ai * bf16_to_f32(cr[576 + d]));
    }
  });
}

std::vector<ErniePhotonIsland> ErniePhotonAdapter::select_dsa_islands(
    const int32_t* full_tokens, int total_len, int comp_start, int n_mid,
    int budget_toks, int halo_toks, int* out_total_sel_toks) {
  std::vector<ErniePhotonIsland> islands;
  if (out_total_sel_toks) *out_total_sel_toks = 0;
  constexpr int TILE = 32;  // 128 / 32 = 4 tiles per c128 block
  const int n_tiles = n_mid / TILE;
  const int budget_tiles = budget_toks / TILE;
  if (n_tiles <= 0 || budget_tiles <= 0) return islands;
  const int tail_start = comp_start + n_mid;
  const int tail_len = total_len - tail_start;
  if (tail_len <= 0) return islands;

  // 1. Delimiter detection (ERNIE-5.5 special tokens: id < 1216, e.g., <|ernie:im_start|>=7)
  auto is_special = [](int32_t tok) { return tok >= 0 && tok < 1216; };
  struct SpecStat { int32_t tok; int cnt; int distinct_next; int32_t first_next; };
  std::vector<SpecStat> specs;
  for (int i = 0; i + 1 < n_mid; ++i) {
    int32_t tok = full_tokens[comp_start + i];
    if (is_special(tok)) {
      int32_t nxt = full_tokens[comp_start + i + 1];
      int found = -1;
      for (size_t k = 0; k < specs.size(); ++k) if (specs[k].tok == tok) { found = static_cast<int>(k); break; }
      if (found < 0 && specs.size() < 32) {
        specs.push_back({tok, 1, 1, nxt});
      } else if (found >= 0) {
        specs[found].cnt++;
        if (nxt != specs[found].first_next) specs[found].distinct_next = 2;
      }
    }
  }
  int32_t best_delim = -1;
  int best_delim_cnt = 0;
  for (const auto& s : specs) {
    if (s.cnt >= 6 && s.cnt <= n_mid / 32 && s.distinct_next >= 2 && s.cnt > best_delim_cnt) {
      best_delim = s.tok;
      best_delim_cnt = s.cnt;
    }
  }

  std::vector<int> raw_cuts;
  if (best_delim >= 0) {
    struct RoleStat { int32_t role; int cnt; int first; };
    std::vector<RoleStat> roles;
    std::vector<std::pair<int, int32_t>> marks;
    for (int i = 0; i + 1 < n_mid; ++i) {
      if (full_tokens[comp_start + i] == best_delim) {
        bool is_sub = ((i + 2 < n_mid && is_special(full_tokens[comp_start + i + 2])) ||
                       (i + 3 < n_mid && is_special(full_tokens[comp_start + i + 3])));
        if (is_sub) continue;
        int32_t r = full_tokens[comp_start + i + 1];
        marks.push_back({i, r});
        int fk = -1;
        for (size_t k = 0; k < roles.size(); ++k) if (roles[k].role == r) { fk = static_cast<int>(k); break; }
        if (fk < 0 && roles.size() < 32) roles.push_back({r, 1, i});
        else if (fk >= 0) roles[fk].cnt++;
      }
    }
    int32_t init_role = -1;
    int best_rc = 1 << 30, best_first = 1 << 30;
    for (const auto& rs : roles) {
      if (rs.cnt >= 4 && (rs.cnt < best_rc || (rs.cnt == best_rc && rs.first < best_first))) {
        best_rc = rs.cnt; best_first = rs.first; init_role = rs.role;
      }
    }
    for (const auto& mk : marks) {
      if (init_role < 0 || mk.second == init_role) raw_cuts.push_back(mk.first);
    }
  }

  std::vector<int> tile_cuts = {0};
  if (raw_cuts.size() >= 3) {
    for (int pos : raw_cuts) {
      int tc = std::min(n_tiles, pos / TILE);
      if (tc > tile_cuts.back()) tile_cuts.push_back(tc);
    }
  } else {
    // 4-tile (128-token) windows for unstructured long documents (packs cleanly into <=256-tok SWA batches!)
    for (int tc = 4; tc < n_tiles; tc += 4) tile_cuts.push_back(tc);
  }
  if (tile_cuts.back() < n_tiles) tile_cuts.push_back(n_tiles);

  struct Seg { int t_lo, t_hi; };
  std::vector<Seg> segs;
  const int max_seg_tiles = 24;
  for (size_t i = 0; i + 1 < tile_cuts.size(); ++i) {
    int a = tile_cuts[i], b = tile_cuts[i + 1];
    while (a < b) {
      int nxt = std::min(b, a + max_seg_tiles);
      segs.push_back({a, nxt});
      a = nxt;
    }
  }
  const int S = static_cast<int>(segs.size());
  if (S <= 0) return islands;

  // 2. Build query unigram & bigram table from tail (last 512 tokens; last 192 tokens = 6x high-salience intent)
  const int q_win = std::min(tail_len, 512);
  const int32_t* q_ptr = full_tokens + (total_len - q_win);
  const int sal_start = std::max(0, q_win - 192);
  std::unordered_map<int32_t, int> u_id;
  std::unordered_map<uint64_t, int> b_id;
  std::vector<uint8_t> u_sal, b_sal;
  for (int i = 0; i < q_win; ++i) {
    bool sal = (i >= sal_start);
    auto it = u_id.find(q_ptr[i]);
    if (it == u_id.end()) {
      int id = static_cast<int>(u_sal.size());
      u_id.emplace(q_ptr[i], id);
      u_sal.push_back(sal ? 1u : 0u);
    } else if (sal) {
      u_sal[static_cast<size_t>(it->second)] = 1u;
    }
    if (i + 1 < q_win) {
      uint64_t bg = pack_bigram(q_ptr[i], q_ptr[i + 1]);
      auto bit = b_id.find(bg);
      if (bit == b_id.end()) {
        int id = static_cast<int>(b_sal.size());
        b_id.emplace(bg, id);
        b_sal.push_back(sal ? 1u : 0u);
      } else if (sal) {
        b_sal[static_cast<size_t>(bit->second)] = 1u;
      }
    }
  }
  const int QU = static_cast<int>(u_sal.size());
  const int QB = static_cast<int>(b_sal.size());
  if (QU == 0) return islands;

  // 3. Segment postings & DF
  std::vector<int> df_u(static_cast<size_t>(QU), 0), df_b(static_cast<size_t>(std::max(1, QB)), 0);
  std::vector<int> seen_u(static_cast<size_t>(QU), -1), seen_b(static_cast<size_t>(std::max(1, QB)), -1);
  std::vector<std::vector<int>> post_u(static_cast<size_t>(S)), post_b(static_cast<size_t>(S));
  for (int s = 0; s < S; ++s) {
    int p0 = comp_start + segs[s].t_lo * TILE;
    int p1 = comp_start + segs[s].t_hi * TILE;
    for (int p = p0; p < p1; ++p) {
      auto it = u_id.find(full_tokens[p]);
      if (it != u_id.end() && seen_u[it->second] != s) {
        seen_u[it->second] = s;
        df_u[it->second]++;
        post_u[s].push_back(it->second);
      }
      if (p + 1 < p1 && QB > 0) {
        auto bit = b_id.find(pack_bigram(full_tokens[p], full_tokens[p + 1]));
        if (bit != b_id.end() && seen_b[bit->second] != s) {
          seen_b[bit->second] = s;
          df_b[bit->second]++;
          post_b[s].push_back(bit->second);
        }
      }
    }
  }

  // 4. IDF^2 weights (boilerplate df > 0.90*S -> 0; rare intent df <= 2 -> 4x needle boost)
  std::vector<float> rem_u(static_cast<size_t>(QU), 0.0f), rem_b(static_cast<size_t>(std::max(1, QB)), 0.0f);
  const float s1 = static_cast<float>(S) + 1.0f;
  const int max_df = std::max(1, static_cast<int>(0.90f * static_cast<float>(S)));
  double total_qw = 0.0;
  for (int i = 0; i < QU; ++i) {
    if (df_u[i] > 0 && df_u[i] <= max_df) {
      float v = std::log(s1 / (static_cast<float>(df_u[i]) + 0.5f));
      float m = (u_sal[i] ? 6.0f : 1.0f) * ((u_sal[i] && df_u[i] <= 2) ? 4.0f : 1.0f);
      rem_u[i] = v * v * m;
      total_qw += rem_u[i];
    }
  }
  for (int i = 0; i < QB; ++i) {
    if (df_b[i] > 0 && df_b[i] <= max_df) {
      float v = std::log(s1 / (static_cast<float>(df_b[i]) + 0.5f));
      float m = (b_sal[i] ? 6.0f : 1.0f) * ((b_sal[i] && df_b[i] <= 2) ? 4.0f : 1.0f);
      rem_b[i] = 2.5f * v * v * m;
      total_qw += rem_b[i];
    }
  }

  // 5. Submodular greedy weighted set cover (gamma = 0.25)
  std::vector<uint8_t> seg_done(static_cast<size_t>(S), 0);
  std::vector<uint8_t> tile_sel(static_cast<size_t>(n_tiles), 0);
  int used_tiles = 0;
  const float gamma = 0.25f;
  while (used_tiles < budget_tiles && total_qw > 1e-6) {
    int best_s = -1;
    double best_sc = 0.0, best_raw = 0.0;
    for (int s = 0; s < S; ++s) {
      if (seg_done[s]) continue;
      int slen = segs[s].t_hi - segs[s].t_lo;
      if (used_tiles + slen > budget_tiles) continue;
      double gain = 0.0;
      for (int qi : post_u[s]) gain += rem_u[qi];
      for (int bi : post_b[s]) gain += rem_b[bi];
      double sc = gain / std::pow(static_cast<double>(slen), 0.35);
      if (sc > best_sc) { best_sc = sc; best_raw = gain; best_s = s; }
    }
    if (best_s < 0 || (best_raw / total_qw) < 0.008) break;
    seg_done[best_s] = 1;
    for (int t = segs[best_s].t_lo; t < segs[best_s].t_hi; ++t) {
      if (!tile_sel[t]) { tile_sel[t] = 1; ++used_tiles; }
    }
    for (int qi : post_u[best_s]) rem_u[qi] *= gamma;
    for (int bi : post_b[best_s]) rem_b[bi] *= gamma;
  }

  // 6. Merge adjacent selected tiles into contiguous islands with left halo & +16 right margin
  int t = 0;
  int tot_sel = 0;
  while (t < n_tiles) {
    if (!tile_sel[t]) { ++t; continue; }
    int t0 = t;
    while (t < n_tiles && tile_sel[t]) ++t;
    int body_start = comp_start + t0 * TILE;
    int body_end   = std::min(comp_start + n_mid, comp_start + t * TILE + 16);
    int h_len      = (body_start >= comp_start + halo_toks) ? halo_toks : (body_start - comp_start);
    int istart     = body_start - h_len;
    int ilen       = body_end - istart;
    islands.push_back({istart, body_start, ilen, body_end - body_start});
    tot_sel += ilen;
  }
  if (out_total_sel_toks) *out_total_sel_toks = tot_sel;
  return islands;
}

}  // namespace htr
