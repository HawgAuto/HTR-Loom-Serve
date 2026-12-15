#include "ernie55_photon.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_map>

namespace htr {

namespace {

inline float bf16_to_f32(uint16_t b) noexcept {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float fp16_to_f32(uint16_t h) noexcept {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp  = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x3FFu;
      u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

template <typename Fn>
void parallel_for_rows(int n_rows, Fn&& fn) {
  int nthr = static_cast<int>(std::thread::hardware_concurrency());
  if (nthr <= 1 || n_rows < 32) {
    fn(0, n_rows);
    return;
  }
  nthr = std::min(nthr, 16);
  nthr = std::min(nthr, n_rows);
  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(nthr - 1));
  int base = 0;
  for (int t = 0; t < nthr; ++t) {
    int sz = n_rows / nthr + (t < (n_rows % nthr) ? 1 : 0);
    int lo = base, hi = base + sz;
    base = hi;
    if (t + 1 == nthr) {
      fn(lo, hi);
    } else {
      ts.emplace_back([&fn, lo, hi]() { fn(lo, hi); });
    }
  }
  for (auto& th : ts) th.join();
}

bool read_exact(FILE* f, void* dst, size_t bytes) {
  return std::fread(dst, 1, bytes, f) == bytes;
}

bool read_fp16_to_f32(FILE* f, std::vector<float>& dst, size_t n) {
  std::vector<uint16_t> tmp(n);
  if (!read_exact(f, tmp.data(), n * sizeof(uint16_t))) return false;
  dst.resize(n);
  for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(tmp[i]);
  return true;
}

bool read_fp16_to_gpu_bf16(FILE* f, HrxContext& ctx, HrxBuffer& dst, size_t n) {
  std::vector<uint16_t> tmp(n);
  if (!read_exact(f, tmp.data(), n * sizeof(uint16_t))) return false;
  for (size_t i = 0; i < n; ++i) tmp[i] = f32_to_bf16(fp16_to_f32(tmp[i]));
  dst = ctx.alloc_buffer(n * sizeof(uint16_t), false);
  ctx.copy_h2d(tmp.data(), dst, 0, n * sizeof(uint16_t));
  return true;
}

inline uint64_t pack_bigram(int32_t a, int32_t b) noexcept {
  return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(b));
}

}  // namespace

int ErniePhotonAdapter::dsa_ord_global(int layer_idx) noexcept {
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

int ErniePhotonAdapter::deep_hca_ord_global(int layer_idx) noexcept {
  if (layer_idx < 3 || layer_idx >= Ernie55Config::NUM_LAYERS) return -1;
  if (Ernie55Config::is_dsa_layer(layer_idx)) return -1;
  int ord = 0;
  for (int l = 3; l < layer_idx; ++l) {
    if (!Ernie55Config::is_dsa_layer(l)) ++ord;
  }
  return ord;
}

int ErniePhotonAdapter::dsa_slot_for_s1(int layer_idx, int stage1_layers) noexcept {
  if (layer_idx < stage1_layers || layer_idx >= Ernie55Config::NUM_LAYERS) return -1;
  if (!Ernie55Config::is_dsa_layer(layer_idx)) return -1;
  int ord = 0;
  for (int l = stage1_layers; l < layer_idx; ++l) {
    if (Ernie55Config::is_dsa_layer(l)) ++ord;
  }
  return ord;
}

int ErniePhotonAdapter::deep_hca_slot_for_s1(int layer_idx, int stage1_layers) noexcept {
  if (layer_idx < stage1_layers || layer_idx >= Ernie55Config::NUM_LAYERS) return -1;
  if (Ernie55Config::is_dsa_layer(layer_idx)) return -1;
  int ord = 0;
  for (int l = stage1_layers; l < layer_idx; ++l) {
    if (!Ernie55Config::is_dsa_layer(l)) ++ord;
  }
  return ord;
}

int ErniePhotonAdapter::dsa_slot(int layer_idx) const noexcept {
  return dsa_slot_for_s1(layer_idx, static_cast<int>(hdr_.stage1_layers));
}

int ErniePhotonAdapter::deep_hca_slot(int layer_idx) const noexcept {
  return deep_hca_slot_for_s1(layer_idx, static_cast<int>(hdr_.stage1_layers));
}

int ErniePhotonAdapter::resolve_dsa_budget(int configured_budget, int n_mid) noexcept {
  if (configured_budget < 0) return 0;
  if (configured_budget > 0) return configured_budget;
  int auto_b = ((n_mid / 32) / 128) * 128;
  return std::max(1024, std::min(3072, auto_b));
}

bool ErniePhotonAdapter::load(HrxContext& ctx, const std::string& path) {
  loaded_ = false;
  dsa_.clear();
  hca_.clear();
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::fprintf(stderr, "[ErniePhoton] Cannot open adapter: %s\n", path.c_str());
    return false;
  }
  if (!read_exact(f, &hdr_, sizeof(hdr_))) {
    std::fprintf(stderr, "[ErniePhoton] Truncated header in %s\n", path.c_str());
    std::fclose(f);
    return false;
  }
  const bool valid_c = (hdr_.compress_factor == 2 || hdr_.compress_factor == 4 || hdr_.compress_factor == 8);
  const bool valid_s1 = (hdr_.stage1_layers >= 3 && hdr_.stage1_layers < Ernie55Config::NUM_LAYERS);
  int exp_dsa = 0, exp_hca = 0;
  for (int l = static_cast<int>(hdr_.stage1_layers); l < Ernie55Config::NUM_LAYERS; ++l) {
    if (Ernie55Config::is_dsa_layer(l)) ++exp_dsa; else ++exp_hca;
  }
  if (std::memcmp(hdr_.magic, "EFP3", 4) != 0 || hdr_.version != 3 ||
      hdr_.hidden_size != ERNIE_PHOTON_H || hdr_.num_streams != ERNIE_PHOTON_S ||
      !valid_c || !valid_s1 ||
      static_cast<int>(hdr_.num_dsa_layers) != exp_dsa ||
      static_cast<int>(hdr_.num_hca_deep) != exp_hca ||
      hdr_.dsa_skip_in != ERNIE_PHOTON_DSA_IN ||
      hdr_.dsa_skip_hidden != ERNIE_PHOTON_DSA_HID ||
      hdr_.dsa_skip_out != ERNIE_PHOTON_DSA_OUT ||
      hdr_.hca_skip_rank != ERNIE_PHOTON_HCA_RANK ||
      hdr_.hca_out_dim != ERNIE_PHOTON_HCA_OUT) {
    std::fprintf(stderr, "[ErniePhoton] Unsupported EFP3 header (magic=%.4s v=%u C=%u S1=%u dsa=%u/%d hca=%u/%d)\n",
                 hdr_.magic, hdr_.version, hdr_.compress_factor, hdr_.stage1_layers,
                 hdr_.num_dsa_layers, exp_dsa, hdr_.num_hca_deep, exp_hca);
    std::fclose(f);
    return false;
  }
  if (!read_exact(f, collapse_w_, sizeof(collapse_w_))) {
    std::fclose(f);
    return false;
  }

  constexpr size_t H  = ERNIE_PHOTON_H;
  constexpr size_t S  = ERNIE_PHOTON_S;
  const size_t C      = static_cast<size_t>(hdr_.compress_factor);
  constexpr size_t DI = ERNIE_PHOTON_DSA_IN;
  constexpr size_t DH = ERNIE_PHOTON_DSA_HID;
  constexpr size_t DO = ERNIE_PHOTON_DSA_OUT;
  constexpr size_t HR = ERNIE_PHOTON_HCA_RANK;
  constexpr size_t HO = ERNIE_PHOTON_HCA_OUT;

  dsa_.resize(static_cast<size_t>(exp_dsa));
  for (int d = 0; d < exp_dsa; ++d) {
    auto& L = dsa_[static_cast<size_t>(d)];
    L.stream_w.resize(S * H);
    L.norm_w.resize(C * H);
    L.pos_bias.resize(C * H);
    L.conv_w.resize(4ULL * H);
    L.diff_w.resize(H);
    L.c_norm_w.resize(C * DO);
    L.coarse_alpha.resize(C * 3ULL);
    L.b1.resize(DH);
    L.b2.resize(DO);
    if (!read_exact(f, L.stream_w.data(), S * H * 4ULL) ||
        !read_exact(f, L.norm_w.data(), C * H * 4ULL) ||
        !read_exact(f, L.pos_bias.data(), C * H * 4ULL) ||
        !read_exact(f, L.conv_w.data(), 4ULL * H * 4ULL) ||
        !read_exact(f, L.diff_w.data(), H * 4ULL) ||
        !read_exact(f, L.c_norm_w.data(), C * DO * 4ULL) ||
        !read_exact(f, L.coarse_alpha.data(), C * 3ULL * 4ULL) ||
        !read_fp16_to_gpu_bf16(f, ctx, L.w1_bf16, DH * DI) ||
        !read_exact(f, L.b1.data(), DH * 4ULL) ||
        !read_fp16_to_gpu_bf16(f, ctx, L.w2_bf16, DO * DH) ||
        !read_exact(f, L.b2.data(), DO * 4ULL)) {
      std::fprintf(stderr, "[ErniePhoton] Truncated DSA layer %d in %s\n", d, path.c_str());
      std::fclose(f);
      return false;
    }
  }

  hca_.resize(static_cast<size_t>(exp_hca));
  for (int h = 0; h < exp_hca; ++h) {
    auto& L = hca_[static_cast<size_t>(h)];
    L.alpha_c.resize(HO);
    L.b_out.resize(HO);
    if (!read_exact(f, L.alpha_c.data(), HO * 4ULL) ||
        !read_fp16_to_f32(f, L.wc_res, HO * HO) ||
        !read_fp16_to_f32(f, L.wh_down, HR * H) ||
        !read_fp16_to_f32(f, L.wh_up, HO * HR) ||
        !read_exact(f, L.b_out.data(), HO * 4ULL)) {
      std::fprintf(stderr, "[ErniePhoton] Truncated HCA layer %d in %s\n", h, path.c_str());
      std::fclose(f);
      return false;
    }
  }

  std::fclose(f);
  loaded_ = true;
  std::printf("[ErniePhoton] Loaded EFP3 v3 (C=%u, S1=L0..L%u exact) adapter (%s): %d DSA Skip-KV + %d HCA c128, collapse_w=[%.3f,%.3f,%.3f,%.3f]\n",
              hdr_.compress_factor, hdr_.stage1_layers - 1, path.c_str(), exp_dsa, exp_hca,
              collapse_w_[0], collapse_w_[1], collapse_w_[2], collapse_w_[3]);
  std::fflush(stdout);
  return true;
}

void ErniePhotonAdapter::fast_rmspool_c(const uint16_t* h_s1_bf16, int n_toks, int C,
                                        const float collapse_w[4],
                                        uint16_t* h_coarse_bf16, float* h_blk_f32) {
  constexpr int H = ERNIE_PHOTON_H;
  constexpr int S = ERNIE_PHOTON_S;
  const float invC = 1.0f / static_cast<float>(C);
  constexpr float invH = 1.0f / static_cast<float>(H);
  const int n_coarse = n_toks / C;
  const float cw[4] = {collapse_w[0], collapse_w[1], collapse_w[2], collapse_w[3]};

  std::vector<float> h_mean;
  if (h_blk_f32) h_mean.resize(static_cast<size_t>(n_coarse) * H);

  parallel_for_rows(n_coarse, [&](int m_lo, int m_hi) {
    alignas(64) float acc[S][H];
    for (int m = m_lo; m < m_hi; ++m) {
      std::memset(acc, 0, sizeof(acc));
      float rms_sum[S] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int c = 0; c < C; ++c) {
        const int t = m * C + c;
        const uint16_t* src_tok = h_s1_bf16 + static_cast<size_t>(t) * 4ULL * H;
        for (int s = 0; s < S; ++s) {
          const uint16_t* row = src_tok + static_cast<size_t>(s) * H;
          float ss = 0.0f;
          float* ac = acc[s];
          for (int d = 0; d < H; ++d) {
            float v = bf16_to_f32(row[d]);
            ac[d] += v;
            ss += v * v;
          }
          rms_sum[s] += std::sqrt(ss * invH + 1e-12f);
        }
      }
      uint16_t* dst_c = h_coarse_bf16 + static_cast<size_t>(m) * 4ULL * H;
      for (int s = 0; s < S; ++s) {
        float ss_m = 0.0f;
        for (int d = 0; d < H; ++d) {
          acc[s][d] *= invC;
          ss_m += acc[s][d] * acc[s][d];
        }
        float rms_m = std::sqrt(ss_m * invH + 1e-12f);
        float rms_t = rms_sum[s] * invC;
        float gain = rms_t / std::max(rms_m, 1e-6f);
        uint16_t* dst_s = dst_c + static_cast<size_t>(s) * H;
        for (int d = 0; d < H; ++d) dst_s[d] = f32_to_bf16(acc[s][d] * gain);
      }
      if (h_blk_f32) {
        float* hm = h_mean.data() + static_cast<size_t>(m) * H;
        for (int d = 0; d < H; ++d) {
          hm[d] = cw[0] * acc[0][d] + cw[1] * acc[1][d] + cw[2] * acc[2][d] + cw[3] * acc[3][d];
        }
      }
    }
  });

  if (h_blk_f32) {
    const int n_blks = n_toks / 128;
    const int B_C = 128 / C;
    const float invBC = 1.0f / static_cast<float>(B_C);
    parallel_for_rows(n_blks, [&](int b_lo, int b_hi) {
      for (int b = b_lo; b < b_hi; ++b) {
        float* dst = h_blk_f32 + static_cast<size_t>(b) * H;
        std::memset(dst, 0, sizeof(float) * H);
        for (int j = 0; j < B_C; ++j) {
          const float* hm = h_mean.data() + static_cast<size_t>(b * B_C + j) * H;
          for (int d = 0; d < H; ++d) dst[d] += hm[d];
        }
        for (int d = 0; d < H; ++d) dst[d] *= invBC;
      }
    });
  }
}

void ErniePhotonAdapter::hca_c128_coarse_pool(const uint16_t* kv_c_bf16, const uint16_t* gate_c_bf16,
                                              const float* comp_ape_f32, const uint16_t* comp_norm_bf16,
                                              int num_chunks, int C, uint16_t* out_bf16) {
  constexpr int D = ERNIE_PHOTON_HCA_OUT;
  const int B_C = 128 / C;  // 64 for C=2, 32 for C=4, 16 for C=8
  std::vector<float> ape_c(static_cast<size_t>(B_C) * D);
  const float invC = 1.0f / static_cast<float>(C);
  for (int m = 0; m < B_C; ++m) {
    for (int d = 0; d < D; ++d) {
      float s = 0.0f;
      for (int j = 0; j < C; ++j) s += comp_ape_f32[static_cast<size_t>(m * C + j) * D + d];
      ape_c[static_cast<size_t>(m) * D + d] = s * invC;
    }
  }
  float norm_w[D];
  for (int d = 0; d < D; ++d) norm_w[d] = bf16_to_f32(comp_norm_bf16[d]);

  parallel_for_rows(num_chunks, [&](int c_lo, int c_hi) {
    alignas(64) float mx[D], num[D], den[D], y[D];
    for (int c = c_lo; c < c_hi; ++c) {
      for (int d = 0; d < D; ++d) { mx[d] = -1e30f; num[d] = 0.0f; den[d] = 0.0f; }
      for (int m = 0; m < B_C; ++m) {
        const uint16_t* gt = gate_c_bf16 + static_cast<size_t>(c * B_C + m) * D;
        const float* ap = ape_c.data() + static_cast<size_t>(m) * D;
        for (int d = 0; d < D; ++d) {
          float g = bf16_to_f32(gt[d]) + ap[d];
          if (g > mx[d]) mx[d] = g;
        }
      }
      for (int m = 0; m < B_C; ++m) {
        const uint16_t* kv = kv_c_bf16   + static_cast<size_t>(c * B_C + m) * D;
        const uint16_t* gt = gate_c_bf16 + static_cast<size_t>(c * B_C + m) * D;
        const float* ap = ape_c.data() + static_cast<size_t>(m) * D;
        for (int d = 0; d < D; ++d) {
          float w = std::exp(bf16_to_f32(gt[d]) + ap[d] - mx[d]);
          num[d] += w * bf16_to_f32(kv[d]);
          den[d] += w;
        }
      }
      float ss = 0.0f;
      for (int d = 0; d < D; ++d) {
        float v = num[d] / std::max(den[d], 1e-12f);
        y[d] = v;
        ss += v * v;
      }
      float rrms = 1.0f / std::sqrt(ss / static_cast<float>(D) + 1e-6f);
      uint16_t* dst = out_bf16 + static_cast<size_t>(c) * D;
      for (int d = 0; d < D; ++d) dst[d] = f32_to_bf16(y[d] * rrms * norm_w[d]);
    }
  });
}

void ErniePhotonAdapter::apply_hca_c128_adapter(int deep_hca_slot, const uint16_t* coarse_bf16,
                                                const float* h_blk_f32, int num_chunks,
                                                uint16_t* out_bf16) const {
  const auto& L = hca_[static_cast<size_t>(deep_hca_slot)];
  constexpr int H = ERNIE_PHOTON_H;
  constexpr int D = ERNIE_PHOTON_HCA_OUT;
  constexpr int R = ERNIE_PHOTON_HCA_RANK;

  parallel_for_rows(num_chunks, [&](int c_lo, int c_hi) {
    alignas(64) float cv[D], z[R];
    for (int c = c_lo; c < c_hi; ++c) {
      const uint16_t* cr = coarse_bf16 + static_cast<size_t>(c) * D;
      for (int d = 0; d < D; ++d) cv[d] = bf16_to_f32(cr[d]);
      const float* hb = h_blk_f32 + static_cast<size_t>(c) * H;
      for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        const float* wr = L.wh_down.data() + static_cast<size_t>(r) * H;
        for (int d = 0; d < H; ++d) acc += wr[d] * hb[d];
        z[r] = acc / (1.0f + std::exp(-acc));
      }
      uint16_t* dst = out_bf16 + static_cast<size_t>(c) * D;
      for (int d = 0; d < D; ++d) {
        float s = L.alpha_c[d] * cv[d] + L.b_out[d];
        const float* wc = L.wc_res.data() + static_cast<size_t>(d) * D;
        for (int k = 0; k < D; ++k) s += wc[k] * cv[k];
        const float* wu = L.wh_up.data() + static_cast<size_t>(d) * R;
        for (int r = 0; r < R; ++r) s += wu[r] * z[r];
        dst[d] = f32_to_bf16(s);
      }
    }
  });
}

void ErniePhotonAdapter::prep_dsa_skip_in_v4(int dsa_slot, const uint16_t* h_s1_with_halo,
                                             const uint16_t* coarse704_bf16, int sc_toks,
                                             int t_off, int n_rows, uint16_t* out_in_bf16) const {
  const auto& L = dsa_[static_cast<size_t>(dsa_slot)];
  constexpr int H  = ERNIE_PHOTON_H;
  const int C      = static_cast<int>(hdr_.compress_factor);
  constexpr int DO = ERNIE_PHOTON_DSA_OUT;
  constexpr int DI = ERNIE_PHOTON_DSA_IN;
  constexpr float invH  = 1.0f / static_cast<float>(H);
  constexpr float invDO = 1.0f / static_cast<float>(DO);
  const float invC      = 1.0f / static_cast<float>(C);

  const float* sw0 = L.stream_w.data() + 0ULL * H;
  const float* sw1 = L.stream_w.data() + 1ULL * H;
  const float* sw2 = L.stream_w.data() + 2ULL * H;
  const float* sw3 = L.stream_w.data() + 3ULL * H;
  const float* cw0 = L.conv_w.data() + 0ULL * H;
  const float* cw1 = L.conv_w.data() + 1ULL * H;
  const float* cw2 = L.conv_w.data() + 2ULL * H;
  const float* cw3 = L.conv_w.data() + 3ULL * H;
  const float* dw  = L.diff_w.data();

  const int m0 = t_off / C;
  const int n_groups = (n_rows + C - 1) / C;

  parallel_for_rows(n_groups, [&](int g_lo, int g_hi) {
    alignas(64) float hb[3 + ERNIE_PHOTON_MAX_C][H];
    alignas(64) float hm[H];
    alignas(64) float tmp[H];
    alignas(64) float cv_n[DO];

    for (int g = g_lo; g < g_hi; ++g) {
      const int m = m0 + g;
      const int t_base = m * C;
      if (t_base >= sc_toks) break;

      const int n_win = 3 + C;
      for (int k = 0; k < n_win; ++k) {
        const size_t row_idx = static_cast<size_t>(t_base + k);
        const uint16_t* s0 = h_s1_with_halo + (row_idx * 4ULL + 0ULL) * H;
        const uint16_t* s1 = h_s1_with_halo + (row_idx * 4ULL + 1ULL) * H;
        const uint16_t* s2 = h_s1_with_halo + (row_idx * 4ULL + 2ULL) * H;
        const uint16_t* s3 = h_s1_with_halo + (row_idx * 4ULL + 3ULL) * H;
        float* dst = hb[k];
        for (int d = 0; d < H; ++d) {
          dst[d] = sw0[d] * bf16_to_f32(s0[d]) + sw1[d] * bf16_to_f32(s1[d]) +
                   sw2[d] * bf16_to_f32(s2[d]) + sw3[d] * bf16_to_f32(s3[d]);
        }
      }
      std::memset(hm, 0, sizeof(hm));
      for (int pc = 0; pc < C; ++pc) {
        for (int d = 0; d < H; ++d) hm[d] += hb[3 + pc][d];
      }
      for (int d = 0; d < H; ++d) hm[d] *= invC;

      const uint16_t* cr = coarse704_bf16 + static_cast<size_t>(m) * DO;
      float css = 0.0f;
      for (int d = 0; d < DO; ++d) {
        float v = bf16_to_f32(cr[d]);
        cv_n[d] = v;
        css += v * v;
      }
      float crrms = 1.0f / std::sqrt(css * invDO + 1e-6f);
      for (int d = 0; d < DO; ++d) cv_n[d] *= crrms;

      for (int pc = 0; pc < C; ++pc) {
        const int r = (t_base + pc) - t_off;
        if (r < 0 || r >= n_rows || (t_base + pc) >= sc_toks) continue;
        const float* h0 = hb[pc + 3];
        const float* h1 = hb[pc + 2];
        const float* h2 = hb[pc + 1];
        const float* h3 = hb[pc + 0];
        const float* pb = L.pos_bias.data() + static_cast<size_t>(pc) * H;
        const float* nw = L.norm_w.data() + static_cast<size_t>(pc) * H;
        float ss = 0.0f;
        for (int d = 0; d < H; ++d) {
          float x = h0[d] + cw0[d] * h3[d] + cw1[d] * h2[d] + cw2[d] * h1[d] + cw3[d] * h0[d]
                    + dw[d] * (h0[d] - hm[d]) + pb[d];
          tmp[d] = x;
          ss += x * x;
        }
        float rrms = 1.0f / std::sqrt(ss * invH + 1e-6f);
        uint16_t* dst = out_in_bf16 + static_cast<size_t>(r) * DI;
        for (int d = 0; d < H; ++d) dst[d] = f32_to_bf16(tmp[d] * rrms * nw[d]);
        const float* cnw = L.c_norm_w.data() + static_cast<size_t>(pc) * DO;
        uint16_t* dst_c = dst + H;
        for (int d = 0; d < DO; ++d) dst_c[d] = f32_to_bf16(cv_n[d] * cnw[d]);
      }
    }
  });
}

void ErniePhotonAdapter::apply_dsa_b1_silu(int dsa_slot, uint16_t* mid_bf16, int n_rows) const {
  const auto& L = dsa_[static_cast<size_t>(dsa_slot)];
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

void ErniePhotonAdapter::finish_dsa_skip_out(int dsa_slot, const uint16_t* raw704_bf16,
                                             const uint16_t* coarse704_bf16, int t_off, int n_rows,
                                             uint16_t* out_ckv_bf16, uint16_t* out_kpe_bf16,
                                             uint16_t* out_idxk_bf16) const {
  const auto& L = dsa_[static_cast<size_t>(dsa_slot)];
  constexpr int O = ERNIE_PHOTON_DSA_OUT;
  const int C = static_cast<int>(hdr_.compress_factor);
  parallel_for_rows(n_rows, [&](int r_lo, int r_hi) {
    for (int r = r_lo; r < r_hi; ++r) {
      const int t  = t_off + r;
      const int pc = t & (C - 1);
      const int m  = t / C;
      const float ak = L.coarse_alpha[static_cast<size_t>(pc * 3 + 0)];
      const float ap = L.coarse_alpha[static_cast<size_t>(pc * 3 + 1)];
      const float ai = L.coarse_alpha[static_cast<size_t>(pc * 3 + 2)];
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
    int budget_toks, int halo_toks, int* out_total_sel_toks,
    const float* neural_tile_scores,
    const int32_t* custom_query_tokens, int custom_query_len,
    std::vector<uint8_t>* tile_already_sel,
    float lex_frac_override) {
  std::vector<ErniePhotonIsland> islands;
  if (out_total_sel_toks) *out_total_sel_toks = 0;
  constexpr int TILE = 32;
  const int n_tiles = n_mid / TILE;
  const int budget_tiles = budget_toks / TILE;
  if (n_tiles <= 0 || budget_tiles <= 0) return islands;
  const int tail_start = comp_start + n_mid;
  const int tail_len = total_len - tail_start;
  if (tail_len <= 0) return islands;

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

  const bool is_custom_q = (custom_query_tokens != nullptr && custom_query_len > 0);
  int q_win = 0;
  const int32_t* q_ptr = nullptr;
  if (is_custom_q) {
    q_win = std::min(custom_query_len, 512);
    q_ptr = custom_query_tokens + (custom_query_len - q_win);
  } else {
    int q_end = total_len;
    for (int k = 1; k <= std::min(24, tail_len); ++k) {
      if (full_tokens[total_len - k] == 8) {  // <|ernie:im_end|>
        q_end = total_len - k;
        break;
      }
    }
    const int avail_tail = std::max(1, q_end - tail_start);
    q_win = std::min(avail_tail, 160);
    q_ptr = full_tokens + (q_end - q_win);
  }
  std::unordered_map<int32_t, int> u_id;
  std::unordered_map<uint64_t, int> b_id;
  std::vector<float> u_sal, b_sal;
  for (int i = 0; i < q_win; ++i) {
    if (is_special(q_ptr[i])) continue;
    const int dist = (q_win - 1) - i;
    const float w_rec = is_custom_q
        ? (1.0f + 4.0f * std::exp(-static_cast<float>(dist) / 128.0f))
        : (0.25f + 40.0f * std::exp(-static_cast<float>(dist) / 24.0f));
    auto it = u_id.find(q_ptr[i]);
    if (it == u_id.end()) {
      int id = static_cast<int>(u_sal.size());
      u_id.emplace(q_ptr[i], id);
      u_sal.push_back(w_rec);
    } else if (w_rec > u_sal[static_cast<size_t>(it->second)]) {
      u_sal[static_cast<size_t>(it->second)] = w_rec;
    }
    if (i + 1 < q_win && !is_special(q_ptr[i + 1])) {
      uint64_t bg = pack_bigram(q_ptr[i], q_ptr[i + 1]);
      auto bit = b_id.find(bg);
      if (bit == b_id.end()) {
        int id = static_cast<int>(b_sal.size());
        b_id.emplace(bg, id);
        b_sal.push_back(w_rec);
      } else if (w_rec > b_sal[static_cast<size_t>(bit->second)]) {
        b_sal[static_cast<size_t>(bit->second)] = w_rec;
      }
    }
  }
  const int QU = static_cast<int>(u_sal.size());
  const int QB = static_cast<int>(b_sal.size());
  if (QU == 0) return islands;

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

  std::vector<float> rem_u(static_cast<size_t>(QU), 0.0f), rem_b(static_cast<size_t>(std::max(1, QB)), 0.0f);
  const float s1 = static_cast<float>(S) + 1.0f;
  const int max_df = std::max(1, static_cast<int>(0.90f * static_cast<float>(S)));
  double total_qw = 0.0;
  for (int i = 0; i < QU; ++i) {
    if (df_u[i] > 0 && df_u[i] <= max_df) {
      float v = std::log(s1 / (static_cast<float>(df_u[i]) + 0.5f));
      float m = u_sal[i] * ((u_sal[i] >= 5.0f && df_u[i] <= 4) ? 5.0f : 1.0f);
      rem_u[i] = v * v * m;
      total_qw += rem_u[i];
    }
  }
  for (int i = 0; i < QB; ++i) {
    if (df_b[i] > 0 && df_b[i] <= max_df) {
      float v = std::log(s1 / (static_cast<float>(df_b[i]) + 0.5f));
      float m = b_sal[i] * ((b_sal[i] >= 5.0f && df_b[i] <= 4) ? 5.0f : 1.0f);
      rem_b[i] = 2.5f * v * v * m;
      total_qw += rem_b[i];
    }
  }

  std::vector<uint8_t> seg_done(static_cast<size_t>(S), 0);
  std::vector<uint8_t> tile_sel(static_cast<size_t>(n_tiles), 0);
  int used_tiles = 0;
  float lex_frac = (lex_frac_override >= 0.0f) ? lex_frac_override : 0.50f;
  if (lex_frac_override < 0.0f) {
    if (const char* lf = std::getenv("HTR_PHOTON_LEX_FRAC")) {
      lex_frac = std::max(0.0f, std::min(1.0f, static_cast<float>(std::atof(lf))));
    }
  }
  const int lex_budget_tiles = neural_tile_scores
      ? std::min(budget_tiles, static_cast<int>(std::lround(static_cast<float>(budget_tiles) * lex_frac)))
      : budget_tiles;
  const bool has_prev = (tile_already_sel != nullptr && static_cast<int>(tile_already_sel->size()) == n_tiles);
  const float gamma = 0.25f;
  while (used_tiles < lex_budget_tiles && total_qw > 1e-6) {
    int best_s = -1;
    double best_sc = 0.0, best_raw = 0.0;
    for (int s = 0; s < S; ++s) {
      if (seg_done[s]) continue;
      int new_slen = 0;
      for (int t = segs[s].t_lo; t < segs[s].t_hi; ++t) {
        if (!tile_sel[t] && (!has_prev || !(*tile_already_sel)[static_cast<size_t>(t)])) ++new_slen;
      }
      if (new_slen <= 0 || used_tiles + new_slen > lex_budget_tiles) continue;
      double gain = 0.0;
      for (int qi : post_u[s]) gain += rem_u[qi];
      for (int bi : post_b[s]) gain += rem_b[bi];
      double sc = gain / std::pow(static_cast<double>(new_slen), 0.35);
      if (sc > best_sc) { best_sc = sc; best_raw = gain; best_s = s; }
    }
    if (best_s < 0 || (best_raw / total_qw) < 0.008) break;
    seg_done[best_s] = 1;
    for (int t = segs[best_s].t_lo; t < segs[best_s].t_hi; ++t) {
      if (!tile_sel[t] && (!has_prev || !(*tile_already_sel)[static_cast<size_t>(t)])) {
        tile_sel[t] = 1;
        ++used_tiles;
      }
    }
    for (int qi : post_u[best_s]) rem_u[qi] *= gamma;
    for (int bi : post_b[best_s]) rem_b[bi] *= gamma;
  }
  const int lex_tiles_picked = used_tiles;

  // Neural FlashIndexer-guided semantic tile selection (fills remaining budget)
  int neural_tiles_picked = 0;
  if (neural_tile_scores && used_tiles < budget_tiles) {
    std::vector<float> s_sm(static_cast<size_t>(n_tiles), 0.0f);
    for (int t = 0; t < n_tiles; ++t) {
      float v = neural_tile_scores[t];
      if (t > 0) v += 0.20f * neural_tile_scores[t - 1];
      if (t + 1 < n_tiles) v += 0.20f * neural_tile_scores[t + 1];
      s_sm[static_cast<size_t>(t)] = v;
    }
    std::vector<int> order;
    order.reserve(static_cast<size_t>(n_tiles));
    for (int t = 0; t < n_tiles; ++t) {
      if (!tile_sel[static_cast<size_t>(t)] && (!has_prev || !(*tile_already_sel)[static_cast<size_t>(t)]) &&
          s_sm[static_cast<size_t>(t)] > 0.0f) {
        order.push_back(t);
      }
    }
    const int need = std::min(budget_tiles - used_tiles, static_cast<int>(order.size()));
    if (need > 0) {
      std::partial_sort(order.begin(), order.begin() + need, order.end(),
                        [&](int a, int b) {
                          if (s_sm[static_cast<size_t>(a)] != s_sm[static_cast<size_t>(b)])
                            return s_sm[static_cast<size_t>(a)] > s_sm[static_cast<size_t>(b)];
                          return a < b;
                        });
      for (int i = 0; i < need; ++i) {
        tile_sel[static_cast<size_t>(order[static_cast<size_t>(i)])] = 1;
        ++used_tiles;
        ++neural_tiles_picked;
      }
    }
    if (std::getenv("HTR_PHOTON_PROBE_DBG") && std::atoi(std::getenv("HTR_PHOTON_PROBE_DBG")) != 0) {
      std::printf("[PHOTON-PROBE] n_tiles=%d budget_tiles=%d lex=%d neural=%d | top8_tiles:",
                  n_tiles, budget_tiles, lex_tiles_picked, neural_tiles_picked);
      for (int i = 0; i < std::min(8, static_cast<int>(order.size())); ++i) {
        int ti = order[static_cast<size_t>(i)];
        std::printf(" (%d@pos%d:%.1f)", ti, comp_start + ti * TILE, s_sm[static_cast<size_t>(ti)]);
      }
      std::printf("\n");
      std::fflush(stdout);
    }
  }

  // Merge adjacent selected tiles into islands, capping each island at <= 7 tiles (224+32 <= 256 toks)
  constexpr int MAX_ISLAND_TILES = 7;
  int t = 0;
  int tot_sel = 0;
  while (t < n_tiles) {
    if (!tile_sel[t]) { ++t; continue; }
    int t0 = t;
    while (t < n_tiles && tile_sel[t] && (t - t0) < MAX_ISLAND_TILES) ++t;
    int body_start = comp_start + t0 * TILE;
    int body_end   = std::min(comp_start + n_mid, comp_start + t * TILE + 16);
    int h_len      = (body_start >= comp_start + halo_toks) ? halo_toks : (body_start - comp_start);
    int istart     = body_start - h_len;
    int ilen       = body_end - istart;
    islands.push_back({istart, body_start, ilen, body_end - body_start});
    tot_sel += ilen;
  }
  if (tile_already_sel) {
    if (static_cast<int>(tile_already_sel->size()) != n_tiles) {
      tile_already_sel->assign(static_cast<size_t>(n_tiles), 0);
    }
    for (int ti = 0; ti < n_tiles; ++ti) {
      if (tile_sel[static_cast<size_t>(ti)]) (*tile_already_sel)[static_cast<size_t>(ti)] = 1;
    }
  }
  if (out_total_sel_toks) *out_total_sel_toks = tot_sel;
  return islands;
}

}  // namespace htr
