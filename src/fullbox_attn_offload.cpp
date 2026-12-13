#include "fullbox_attn_offload.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <thread>

namespace htr {

namespace {

inline float bf16_to_f32(uint16_t u) {
  uint32_t bits = static_cast<uint32_t>(u) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline uint32_t f32_to_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

inline int8_t clamp_i8(float v) {
  int iv = static_cast<int>(std::lrintf(v));
  if (iv > 127) iv = 127;
  if (iv < -127) iv = -127;
  return static_cast<int8_t>(iv);
}

// Quantize BF16 [K, N_sub] into per-output-channel INT8 and pack into K128_VSW [N_full, K] slab at [n_offset .. n_offset + N_sub).
void quant_pack_k128_vsw(const uint16_t* wt_bf16, int K, int N_sub, int N_full, int n_offset,
                         int8_t* dst_packed, float* out_scales) {
  const int n_passes = N_full / 1024;
  const int k_tiles_128 = K / 128;
  constexpr int NT = 16;
  std::vector<std::thread> ths;
  ths.reserve(NT);
  for (int ti = 0; ti < NT; ++ti) {
    ths.emplace_back([&, ti]() {
      int n0 = (N_sub * ti) / NT;
      int n1 = (N_sub * (ti + 1)) / NT;
      std::vector<int8_t> col_q(static_cast<size_t>(K));
      for (int n = n0; n < n1; ++n) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
          float v = std::fabs(bf16_to_f32(wt_bf16[size_t(k) * N_sub + n]));
          if (v > amax) amax = v;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        out_scales[n] = sc;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int k = 0; k < K; ++k) {
          col_q[k] = clamp_i8(bf16_to_f32(wt_bf16[size_t(k) * N_sub + n]) * inv);
        }
        int ng = n_offset + n;
        int np_i = ng >> 10;
        int h_i = (ng >> 9) & 1;
        int col = (ng >> 6) & 7;
        int nb = (ng >> 4) & 3;
        int wh = (ng >> 3) & 1;
        int n8 = ng & 7;
        size_t base_col_np = (size_t(col) * n_passes + np_i) * k_tiles_128;
        size_t sub_base = size_t(nb) * 2048ULL + size_t(wh) * 64ULL + size_t(n8);
        for (int kt128 = 0; kt128 < k_tiles_128; ++kt128) {
          size_t rec = (base_col_np + kt128) * 2ULL + h_i;
          int8_t* dst_tile = dst_packed + rec * 8192ULL + sub_base;
          const int8_t* src_k = col_q.data() + kt128 * 128;
          for (int k16 = 0; k16 < 16; ++k16) {
            int8_t* dst_k = dst_tile + size_t(k16) * 128ULL;
            const int8_t* sk = src_k + k16 * 8;
            for (int k8 = 0; k8 < 8; ++k8) {
              dst_k[k8 * 8] = sk[k8];
            }
          }
        }
      }
    });
  }
  for (auto& th : ths) th.join();
}

}  // namespace

bool FullBoxAttnOffload::init(const HrxContext& ctx, const std::string& kernel_dir, int num_layers,
                              int max_tokens, const std::vector<bool>& is_dsa_layer,
                              const EvalAttnFn& eval_fn, const EvalWoaRotFn& eval_woa_rot,
                              bool lite_mode) {
  if (!ctx.has_npu()) return false;
  lite_mode_ = lite_mode;
  const bool want_lite_qup = (lite_mode && std::getenv("HTR_FULLBOX_ATTN_LITE_QUP") &&
                              std::atoi(std::getenv("HTR_FULLBOX_ATTN_LITE_QUP")) != 0);
  has_qup_ = (!lite_mode || want_lite_qup);
  std::string p_gpu   = kernel_dir + "/ernie_ops_fullbox_attn.hsaco";
  std::string p_8192  = kernel_dir + "/i8_pf512_128_8192x1024.xdna";
  std::string p_16384 = kernel_dir + "/i8_pf512_128_16384x1024.xdna";
  std::string p_32768 = kernel_dir + "/i8_pf512_128_32768x1024.xdna";
  std::string p_1024  = kernel_dir + "/i8_pf512_128_1024x4096.xdna";
  std::string p_wob   = kernel_dir + "/i8_pf512_128_4096x8192.xdna";
  if (!std::filesystem::exists(p_gpu) || !std::filesystem::exists(p_8192) ||
      !std::filesystem::exists(p_16384) || !std::filesystem::exists(p_1024) ||
      (has_qup_ && !std::filesystem::exists(p_32768)) ||
      (!lite_mode && !std::filesystem::exists(p_wob))) {
    std::printf("[FullBox AttnOffload] Missing Phase 2A kernels in %s\n", kernel_dir.c_str());
    return false;
  }

  auto t0 = std::chrono::steady_clock::now();
  ctx_ = &ctx;
  mod_gpu_        = ctx.load_hsaco(p_gpu);
  mod_8192x1024_  = ctx.load_xdna(p_8192);
  mod_16384x1024_ = ctx.load_xdna(p_16384);
  mod_1024x4096_  = ctx.load_xdna(p_1024);
  if (has_qup_) mod_32768x1024_ = ctx.load_xdna(p_32768);
  if (!lite_mode) mod_4096x8192_ = ctx.load_xdna(p_wob);

  layers_.assign(static_cast<size_t>(num_layers), LayerMeta{});
  size_t total_w_bytes = 0;
  size_t total_sc_bytes = 0;
  int n_hca = 0, n_dsa = 0;
  for (int l = 0; l < num_layers; ++l) {
    bool dsa = (l < static_cast<int>(is_dsa_layer.size()) && is_dsa_layer[l]);
    auto& lm = layers_[l];
    if (dsa) {
      lm.is_dsa = true;
      lm.ogate_off = total_w_bytes;     total_w_bytes += 16384ULL * 1024ULL;
      lm.ogate_sc_off = total_sc_bytes; total_sc_bytes += 16384ULL * 4ULL;
      if (has_qup_) {
        lm.qup_off    = total_w_bytes;  total_w_bytes += 16384ULL * 1024ULL;
        lm.qup_sc_off = total_sc_bytes; total_sc_bytes += 16384ULL * 4ULL;
      }
      ++n_dsa;
    } else {
      lm.is_hca = true;
      lm.comp_off     = total_w_bytes;  total_w_bytes += 1024ULL * 4096ULL;
      lm.ogate_off    = total_w_bytes;  total_w_bytes += 8192ULL * 1024ULL;
      lm.comp_sc_off  = total_sc_bytes; total_sc_bytes += 1024ULL * 4ULL;
      lm.ogate_sc_off = total_sc_bytes; total_sc_bytes += 8192ULL * 4ULL;
      if (has_qup_) {
        lm.qup_off    = total_w_bytes;  total_w_bytes += 32768ULL * 1024ULL;
        lm.qup_sc_off = total_sc_bytes; total_sc_bytes += 32768ULL * 4ULL;
      }
      if (!lite_mode) {
        for (int gi = 0; gi < 3; ++gi) {
          lm.woa_off[gi] = total_w_bytes; total_w_bytes += 1024ULL * 4096ULL;
        }
        lm.wob_off = total_w_bytes;     total_w_bytes += 4096ULL * 8192ULL;
        for (int gi = 0; gi < 3; ++gi) {
          lm.woa_sc_off[gi] = total_sc_bytes; total_sc_bytes += 1024ULL * 4ULL;
        }
        lm.wob_sc_off = total_sc_bytes; total_sc_bytes += 4096ULL * 4ULL;
      }
      ++n_hca;
    }
  }

  w_slab_    = ctx.alloc_shared_buffer(total_w_bytes);
  d_sc_slab_ = ctx.alloc_buffer(total_sc_bytes, true, false);
  std::vector<float> h_sc_all(total_sc_bytes / 4ULL, 0.0f);

  // Temporary identity buffers for GPU K=5 dequant (freed automatically at end of init!)
  HrxBuffer d_I1024 = ctx.alloc_buffer(1024ULL * 1024ULL * 2ULL, true, false);
  HrxBuffer d_I4096 = ctx.alloc_buffer(4096ULL * 4096ULL * 2ULL, true, false);
  HrxBuffer d_I8192_half = lite_mode ? HrxBuffer{} : ctx.alloc_buffer(4096ULL * 8192ULL * 2ULL, true, false);
  HrxBuffer d_Iwoa_f16   = lite_mode ? HrxBuffer{} : ctx.alloc_buffer(512ULL * 8ULL * 4096ULL * 2ULL, true, false);
  HrxBuffer d_tmp_out    = ctx.alloc_buffer(has_qup_ ? (1024ULL * 32768ULL * 2ULL) : (1024ULL * 16384ULL * 2ULL), true, false);
  {
    std::vector<uint16_t> eye1(1024ULL * 1024ULL, 0);
    for (int i = 0; i < 1024; ++i) eye1[size_t(i) * 1024ULL + i] = 0x3F80U;
    ctx.copy_h2d(eye1.data(), d_I1024, 0, eye1.size() * 2ULL);

    std::vector<uint16_t> eye4(4096ULL * 4096ULL, 0);
    for (int i = 0; i < 4096; ++i) eye4[size_t(i) * 4096ULL + i] = 0x3F80U;
    ctx.copy_h2d(eye4.data(), d_I4096, 0, eye4.size() * 2ULL);
  }

  std::vector<uint16_t> h_bf16(has_qup_ ? (4096ULL * 8192ULL) : (1024ULL * 16384ULL));
  std::vector<uint16_t> h_woa_g[3];
  std::vector<uint16_t> h_iwoa_chunk;
  std::vector<uint16_t> h_eye8;
  std::vector<uint16_t> h_wob_full;
  if (!lite_mode) {
    for (int gi = 0; gi < 3; ++gi) h_woa_g[gi].resize(4096ULL * 1024ULL);
    h_iwoa_chunk.resize(512ULL * 8ULL * 4096ULL);
    h_eye8.resize(4096ULL * 8192ULL);
    h_wob_full.resize(8192ULL * 4096ULL);
  }
  std::vector<int8_t> h_pack(has_qup_ ? (32768ULL * 1024ULL) : (16384ULL * 1024ULL));

  for (int l = 0; l < num_layers; ++l) {
    const auto& lm = layers_[l];
    if (lm.is_dsa) {
      // DSA o_gate: 1024 -> 16384
      eval_fn(l, 10, d_I1024, d_tmp_out, 1024);
      ctx.sync();
      ctx.copy_d2h(d_tmp_out, 0, h_bf16.data(), 1024ULL * 16384ULL * 2ULL);
      quant_pack_k128_vsw(h_bf16.data(), 1024, 16384, 16384, 0, h_pack.data(),
                          h_sc_all.data() + lm.ogate_sc_off / 4ULL);
      ctx.copy_h2d(h_pack.data(), w_slab_, lm.ogate_off, 16384ULL * 1024ULL);

      if (has_qup_) {
        // DSA q_b: 1024 -> 16384
        eval_fn(l, 11, d_I1024, d_tmp_out, 1024);
        ctx.sync();
        ctx.copy_d2h(d_tmp_out, 0, h_bf16.data(), 1024ULL * 16384ULL * 2ULL);
        quant_pack_k128_vsw(h_bf16.data(), 1024, 16384, 16384, 0, h_pack.data(),
                            h_sc_all.data() + lm.qup_sc_off / 4ULL);
        ctx.copy_h2d(h_pack.data(), w_slab_, lm.qup_off, 16384ULL * 1024ULL);
      }
    } else {
      // 1) HCA comp_wkv (4096->512) + comp_wgate (4096->512) -> concatenated [1024, 4096]
      eval_fn(l, 0, d_I4096, d_tmp_out, 4096);
      ctx.sync();
      ctx.copy_d2h(d_tmp_out, 0, h_bf16.data(), 4096ULL * 512ULL * 2ULL);
      quant_pack_k128_vsw(h_bf16.data(), 4096, 512, 1024, 0, h_pack.data(),
                          h_sc_all.data() + lm.comp_sc_off / 4ULL);

      eval_fn(l, 1, d_I4096, d_tmp_out, 4096);
      ctx.sync();
      ctx.copy_d2h(d_tmp_out, 0, h_bf16.data(), 4096ULL * 512ULL * 2ULL);
      quant_pack_k128_vsw(h_bf16.data(), 4096, 512, 1024, 512, h_pack.data(),
                          h_sc_all.data() + lm.comp_sc_off / 4ULL + 512);
      ctx.copy_h2d(h_pack.data(), w_slab_, lm.comp_off, 1024ULL * 4096ULL);

      // 2) HCA o_gate (1024->8192)
      eval_fn(l, 2, d_I1024, d_tmp_out, 1024);
      ctx.sync();
      ctx.copy_d2h(d_tmp_out, 0, h_bf16.data(), 1024ULL * 8192ULL * 2ULL);
      quant_pack_k128_vsw(h_bf16.data(), 1024, 8192, 8192, 0, h_pack.data(),
                          h_sc_all.data() + lm.ogate_sc_off / 4ULL);
      ctx.copy_h2d(h_pack.data(), w_slab_, lm.ogate_off, 8192ULL * 1024ULL);

      if (!has_qup_) continue;
      // 3) HCA q_up (1024->32768)
      eval_fn(l, 3, d_I1024, d_tmp_out, 1024);
      ctx.sync();
      ctx.copy_d2h(d_tmp_out, 0, h_bf16.data(), 1024ULL * 32768ULL * 2ULL);
      quant_pack_k128_vsw(h_bf16.data(), 1024, 32768, 32768, 0, h_pack.data(),
                          h_sc_all.data() + lm.qup_sc_off / 4ULL);
      ctx.copy_h2d(h_pack.data(), w_slab_, lm.qup_off, 32768ULL * 1024ULL);
      if (lite_mode) continue;

      // 4) HCA wo_a groups 5, 6, 7 in rotated FP16 vha_out basis! (8 chunks of 512 rows of I_4096)
      for (int kc = 0; kc < 8; ++kc) {
        std::memset(h_iwoa_chunk.data(), 0, h_iwoa_chunk.size() * 2ULL);
        for (int t = 0; t < 512; ++t) {
          int k = kc * 512 + t;
          for (int g = WOA_GPU_GROUPS; g < 8; ++g) {
            h_iwoa_chunk[(size_t(t) * 8ULL + g) * 4096ULL + k] = 0x3C00U;  // FP16 1.0
          }
        }
        ctx.copy_h2d(h_iwoa_chunk.data(), d_Iwoa_f16, 0, h_iwoa_chunk.size() * 2ULL);
        eval_woa_rot(l, d_Iwoa_f16, d_tmp_out, 512);
        ctx.sync();
        ctx.copy_d2h(d_tmp_out, 0, h_bf16.data(), 512ULL * 8ULL * 1024ULL * 2ULL);
        for (int t = 0; t < 512; ++t) {
          int k = kc * 512 + t;
          for (int gi = 0; gi < 3; ++gi) {
            int g = WOA_GPU_GROUPS + gi;
            std::memcpy(h_woa_g[gi].data() + size_t(k) * 1024ULL,
                        h_bf16.data() + (size_t(t) * 8ULL + g) * 1024ULL, 1024ULL * 2ULL);
          }
        }
      }
      for (int gi = 0; gi < 3; ++gi) {
        quant_pack_k128_vsw(h_woa_g[gi].data(), 4096, 1024, 1024, 0, h_pack.data(),
                            h_sc_all.data() + lm.woa_sc_off[gi] / 4ULL);
        ctx.copy_h2d(h_pack.data(), w_slab_, lm.woa_off[gi], 1024ULL * 4096ULL);
      }

      // 5) HCA wo_b (8192->4096): 2 halves of 4096 rows of I_8192
      for (int half = 0; half < 2; ++half) {
        std::memset(h_eye8.data(), 0, h_eye8.size() * 2ULL);
        for (int r = 0; r < 4096; ++r) {
          h_eye8[size_t(r) * 8192ULL + size_t(half * 4096 + r)] = 0x3F80U;
        }
        ctx.copy_h2d(h_eye8.data(), d_I8192_half, 0, h_eye8.size() * 2ULL);
        eval_fn(l, 4, d_I8192_half, d_tmp_out, 4096);
        ctx.sync();
        ctx.copy_d2h(d_tmp_out, 0, h_wob_full.data() + size_t(half) * 4096ULL * 4096ULL,
                     4096ULL * 4096ULL * 2ULL);
      }
      quant_pack_k128_vsw(h_wob_full.data(), 8192, 4096, 4096, 0, h_pack.data(),
                          h_sc_all.data() + lm.wob_sc_off / 4ULL);
      ctx.copy_h2d(h_pack.data(), w_slab_, lm.wob_off, 4096ULL * 8192ULL);
    }
  }

  ctx.copy_h2d(h_sc_all.data(), d_sc_slab_, 0, total_sc_bytes);

  max_T_pad_ = ((std::max(512, max_tokens) + 511) / 512) * 512;
  const size_t max_mblks = static_cast<size_t>(max_T_pad_ / 512);
  d_lhs_1024_    = ctx.alloc_shared_buffer(max_mblks * 524288ULL);
  d_xsc_1024_    = ctx.alloc_shared_buffer(size_t(max_T_pad_) * 4ULL);
  d_lhs_4096_x1_ = ctx.alloc_shared_buffer((lite_mode ? 1ULL : 3ULL) * max_mblks * 2097152ULL);
  d_xsc_4096_    = ctx.alloc_shared_buffer((lite_mode ? 1ULL : 3ULL) * size_t(max_T_pad_) * 4ULL);
  d_y_comp_      = ctx.alloc_shared_buffer(max_mblks * 1048576ULL);
  d_y_ogate_     = ctx.alloc_shared_buffer(max_mblks * 16777216ULL);
  if (has_qup_) {
    d_y_qup_     = ctx.alloc_shared_buffer(4ULL * 33554432ULL);  // up to T_npu=2048 x 32768
  }
  if (!lite_mode) {
    d_lhs_8192_  = ctx.alloc_shared_buffer(4ULL * 33554432ULL);  // up to T_npu=2048
    d_xsc_8192_  = ctx.alloc_shared_buffer(2048ULL * 4ULL);
    d_y_woa_     = ctx.alloc_shared_buffer(std::max(3ULL * max_mblks * 1048576ULL, 4ULL * 4194304ULL));
  }

  ready_ = true;
  double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[FullBox AttnOffload] Phase 2A %s READY: %d HCA + %d DSA (%.2f GiB INT8 + %s UMA) in %.2f s\n",
              lite_mode ? (has_qup_ ? "LITE+ (comp+ogate+qup/qb)" : "LITE (comp+ogate)") : "FULL",
              n_hca, n_dsa, double(total_w_bytes) / (1024.0 * 1024.0 * 1024.0),
              lite_mode ? (has_qup_ ? "284 MiB" : "156 MiB") : "460 MiB", init_s);
  return true;
}

void FullBoxAttnOffload::launch_hca_comp(int layer_idx, const HrxBuffer& x_bf16, int T) {
  const auto& lm = layers_[layer_idx];
  const int m_blks = (T + 511) / 512;
  const int T_pad = m_blks * 512;
  const size_t slot_lhs_bytes = size_t(max_T_pad_ / 512) * 2097152ULL;
  const size_t slot_sc_bytes  = size_t(max_T_pad_) * 4ULL;
  hrx_buffer_ref_t lhs0{d_lhs_4096_x1_.handle(), 0, slot_lhs_bytes};
  hrx_buffer_ref_t sc0{d_xsc_4096_.handle(), 0, slot_sc_bytes};
  struct { int32_t T_a, t_off; } pargs{T, 0};
  hrx_buffer_ref_t prefs[3] = {x_bf16.ref(), lhs0, sc0};
  ctx_->dispatch(mod_gpu_, "fullbox_pack_x_k128_4096_x1_bf16",
                 static_cast<uint32_t>(T_pad / 16), 1, 1, prefs, 3, &pargs, sizeof(pargs), 256, 1, 1);
  ctx_->gpu_to_npu_handoff();
  for (int mb = 0; mb < m_blks; ++mb) {
    hrx_buffer_ref_t refs[3] = {
        {d_lhs_4096_x1_.handle(), size_t(mb) * 2097152ULL, 2097152ULL},
        {w_slab_.handle(), lm.comp_off, 1024ULL * 4096ULL},
        {d_y_comp_.handle(), size_t(mb) * 1048576ULL, 1048576ULL},
    };
    ctx_->dispatch_npu(mod_1024x4096_, "i8_pf512_128_1024x4096", 1, 1, 1, refs, 3, nullptr, 0);
  }
  ctx_->flush_npu();
}

void FullBoxAttnOffload::launch_hca_qup_npu(int layer_idx, const HrxBuffer& q_c_bf16, int T, int T_npu) {
  const auto& lm = layers_[layer_idx];
  const int m_blks = (T + 511) / 512;
  const int T_pad = m_blks * 512;
  // Pack ALL T tokens of q_c ONCE -> feeds BOTH q_up[0..T_npu) AND o_gate[0..T)!
  struct { int32_t T_a, t_off; } pargs{T, 0};
  hrx_buffer_ref_t prefs[3] = {q_c_bf16.ref(), d_lhs_1024_.ref(), d_xsc_1024_.ref()};
  ctx_->dispatch(mod_gpu_, "fullbox_pack_x_k128_1024_x1_bf16",
                 static_cast<uint32_t>(T_pad / 16), 1, 1, prefs, 3, &pargs, sizeof(pargs), 256, 1, 1);
  ctx_->gpu_to_npu_handoff();
  const int m_qup = T_npu / 512;
  for (int mb = 0; mb < m_qup; ++mb) {
    hrx_buffer_ref_t refs[3] = {
        {d_lhs_1024_.handle(), size_t(mb) * 524288ULL, 524288ULL},
        {w_slab_.handle(), lm.qup_off, 32768ULL * 1024ULL},
        {d_y_qup_.handle(), size_t(mb) * 33554432ULL, 33554432ULL},
    };
    ctx_->dispatch_npu(mod_32768x1024_, "i8_pf512_128_32768x1024", 1, 1, 1, refs, 3, nullptr, 0);
  }
  ctx_->flush_npu();
}

void FullBoxAttnOffload::finish_hca_qup_and_comp_launch_ogate(
    int layer_idx, const HrxBuffer& q_full_bf16, const HrxBuffer& comp_kv_in,
    const HrxBuffer& comp_gate_in, int T, int T_npu, bool do_comp) {
  const auto& lm = layers_[layer_idx];
  const int m_blks = (T + 511) / 512;

  // Join BOTH comp and q_up_npu on GPU stream via hardware timeline semaphore!
  ctx_->npu_to_gpu_handoff();

  // Immediately launch 100% NPU o_gate (reusing d_lhs_1024_, zero extra pack!) behind FlashAttn+VHA!
  for (int mb = 0; mb < m_blks; ++mb) {
    hrx_buffer_ref_t refs[3] = {
        {d_lhs_1024_.handle(), size_t(mb) * 524288ULL, 524288ULL},
        {w_slab_.handle(), lm.ogate_off, 8192ULL * 1024ULL},
        {d_y_ogate_.handle(), size_t(mb) * 8388608ULL, 8388608ULL},
    };
    ctx_->dispatch_npu(mod_8192x1024_, "i8_pf512_128_8192x1024", 1, 1, 1, refs, 3, nullptr, 0);
  }
  ctx_->flush_npu();

  // Unpack q_up[0..T_npu) -> q_full[0..T_npu)
  if (T_npu > 0) {
    struct { int32_t T_a, np_i32; uint32_t sh_f32; int32_t t_off, out_str_b, col_off_b; } uargs{
        T_npu, 32, f32_to_bits(64.0f), 0, 32768 * 2, 0};
    hrx_buffer_ref_t wsc{d_sc_slab_.handle(), lm.qup_sc_off, 32768ULL * 4ULL};
    hrx_buffer_ref_t urefs[4] = {d_y_qup_.ref(), d_xsc_1024_.ref(), wsc, q_full_bf16.ref()};
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_write_bf16",
                   static_cast<uint32_t>((T_npu + 7) / 8), 32 * 4, 1, urefs, 4, &uargs, sizeof(uargs), 256, 1, 1);
  }

  // Unpack comp[0..T) -> comp_kv_in[T, 512] & comp_gate_in[T, 512]
  if (do_comp) {
    uint32_t sh128 = f32_to_bits(128.0f);
    hrx_buffer_ref_t wsc{d_sc_slab_.handle(), lm.comp_sc_off, 1024ULL * 4ULL};
    hrx_buffer_ref_t sc0{d_xsc_4096_.handle(), 0, size_t(max_T_pad_) * 4ULL};
    hrx_buffer_ref_t crefs[5] = {d_y_comp_.ref(), sc0, wsc, comp_kv_in.ref(), comp_gate_in.ref()};
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_split2_512_bf16",
                   static_cast<uint32_t>(T), 1, 1, crefs, 5, &sh128, 4, 128, 1, 1);
  }
}

void FullBoxAttnOffload::launch_hca_woa_npu3(int layer_idx, const HrxBuffer& vha_out_f16, int T) {
  const auto& lm = layers_[layer_idx];
  const int m_blks = (T + 511) / 512;
  const int T_pad = m_blks * 512;
  const size_t max_mblks = static_cast<size_t>(max_T_pad_ / 512);
  const size_t slot_lhs_bytes = max_mblks * 2097152ULL;
  const size_t slot_sc_bytes  = size_t(max_T_pad_) * 4ULL;
  const size_t slot_y_bytes   = max_mblks * 1048576ULL;

  // Pack vha_out groups 5, 6, 7 (FP16, stride 64 KiB, group g at +g*8192 B) -> 3 slots in d_lhs_4096_x1_!
  struct { int32_t T_a, t_off; } pargs{T, 0};
  for (int gi = 0; gi < 3; ++gi) {
    int g = WOA_GPU_GROUPS + gi;
    size_t goff = size_t(g) * 8192ULL;
    hrx_buffer_ref_t x_g{vha_out_f16.handle(), goff, vha_out_f16.size() - goff};
    hrx_buffer_ref_t lhs_g{d_lhs_4096_x1_.handle(), size_t(gi) * slot_lhs_bytes, slot_lhs_bytes};
    hrx_buffer_ref_t sc_g{d_xsc_4096_.handle(), size_t(gi) * slot_sc_bytes, slot_sc_bytes};
    hrx_buffer_ref_t prefs[3] = {x_g, lhs_g, sc_g};
    ctx_->dispatch(mod_gpu_, "fullbox_pack_x_k128_4096_x1_fp16_s64k",
                   static_cast<uint32_t>(T_pad / 16), 1, 1, prefs, 3, &pargs, sizeof(pargs), 256, 1, 1);
  }
  ctx_->gpu_to_npu_handoff();
  for (int gi = 0; gi < 3; ++gi) {
    for (int mb = 0; mb < m_blks; ++mb) {
      hrx_buffer_ref_t refs[3] = {
          {d_lhs_4096_x1_.handle(), size_t(gi) * slot_lhs_bytes + size_t(mb) * 2097152ULL, 2097152ULL},
          {w_slab_.handle(), lm.woa_off[gi], 1024ULL * 4096ULL},
          {d_y_woa_.handle(), size_t(gi) * slot_y_bytes + size_t(mb) * 1048576ULL, 1048576ULL},
      };
      ctx_->dispatch_npu(mod_1024x4096_, "i8_pf512_128_1024x4096", 1, 1, 1, refs, 3, nullptr, 0);
    }
  }
  ctx_->flush_npu();
}

void FullBoxAttnOffload::finish_hca_woa_and_sigmul_ogate(int layer_idx, const HrxBuffer& wo_a_bf16, int T) {
  const auto& lm = layers_[layer_idx];
  const size_t max_mblks = static_cast<size_t>(max_T_pad_ / 512);
  const size_t slot_sc_bytes = size_t(max_T_pad_) * 4ULL;
  const size_t slot_y_bytes  = max_mblks * 1048576ULL;

  // Join BOTH o_gate AND wo_a[5..7] on GPU stream!
  ctx_->npu_to_gpu_handoff();

  // Unpack wo_a groups 5, 6, 7 into wo_a_bf16[t, g*1024 .. g*1024+1023]
  for (int gi = 0; gi < 3; ++gi) {
    int g = WOA_GPU_GROUPS + gi;
    struct { int32_t T_a, np_i32; uint32_t sh_f32; int32_t t_off, out_str_b, col_off_b; } uargs{
        T, 1, f32_to_bits(128.0f), 0, 8192 * 2, g * 1024 * 2};
    hrx_buffer_ref_t yg{d_y_woa_.handle(), size_t(gi) * slot_y_bytes, slot_y_bytes};
    hrx_buffer_ref_t scg{d_xsc_4096_.handle(), size_t(gi) * slot_sc_bytes, slot_sc_bytes};
    hrx_buffer_ref_t wsc{d_sc_slab_.handle(), lm.woa_sc_off[gi], 1024ULL * 4ULL};
    hrx_buffer_ref_t urefs[4] = {yg, scg, wsc, wo_a_bf16.ref()};
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_write_bf16",
                   static_cast<uint32_t>((T + 7) / 8), 4, 1, urefs, 4, &uargs, sizeof(uargs), 256, 1, 1);
  }

  // Fused unpack o_gate (N=8192, np=8, sh=6 -> 64.0f) * sigmoid -> in-place multiply on wo_a_bf16!
  {
    struct { int32_t T_a, np_i32; uint32_t sh_f32; int32_t t_off, out_str_b, col_off_b; } sargs{
        T, 8, f32_to_bits(64.0f), 0, 8192 * 2, 0};
    hrx_buffer_ref_t wsc{d_sc_slab_.handle(), lm.ogate_sc_off, 8192ULL * 4ULL};
    hrx_buffer_ref_t srefs[4] = {d_y_ogate_.ref(), d_xsc_1024_.ref(), wsc, wo_a_bf16.ref()};
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_sigmul_bf16",
                   static_cast<uint32_t>((T + 7) / 8), 8 * 4, 1, srefs, 4, &sargs, sizeof(sargs), 256, 1, 1);
  }
}

void FullBoxAttnOffload::launch_hca_wob_npu(int layer_idx, const HrxBuffer& wo_a_bf16, int T_npu) {
  const auto& lm = layers_[layer_idx];
  const int m_wob = T_npu / 512;
  struct { int32_t T_a, t_off; } pargs{T_npu, 0};
  hrx_buffer_ref_t prefs[3] = {wo_a_bf16.ref(), d_lhs_8192_.ref(), d_xsc_8192_.ref()};
  ctx_->dispatch(mod_gpu_, "fullbox_pack_x_k128_8192_x4_bf16",
                 static_cast<uint32_t>(T_npu / 16), 1, 1, prefs, 3, &pargs, sizeof(pargs), 256, 1, 1);
  ctx_->gpu_to_npu_handoff();
  for (int mb = 0; mb < m_wob; ++mb) {
    hrx_buffer_ref_t refs[3] = {
        {d_lhs_8192_.handle(), size_t(mb) * 33554432ULL, 33554432ULL},
        {w_slab_.handle(), lm.wob_off, 4096ULL * 8192ULL},
        {d_y_woa_.handle(), size_t(mb) * 4194304ULL, 4194304ULL},
    };
    ctx_->dispatch_npu(mod_4096x8192_, "i8_pf512_128_4096x8192", 1, 1, 1, refs, 3, nullptr, 0);
  }
  ctx_->flush_npu();
}

void FullBoxAttnOffload::finish_hca_wob_npu(int layer_idx, const HrxBuffer& out_bf16, int T_npu) {
  const auto& lm = layers_[layer_idx];
  ctx_->npu_to_gpu_handoff();
  struct { int32_t T_a, np_i32; uint32_t sh_f32; int32_t t_off, out_str_b, col_off_b; } uargs{
      T_npu, 4, f32_to_bits(128.0f), 0, 4096 * 2, 0};
  hrx_buffer_ref_t wsc{d_sc_slab_.handle(), lm.wob_sc_off, 4096ULL * 4ULL};
  hrx_buffer_ref_t urefs[4] = {d_y_woa_.ref(), d_xsc_8192_.ref(), wsc, out_bf16.ref()};
  ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_write_bf16",
                 static_cast<uint32_t>((T_npu + 7) / 8), 4 * 4, 1, urefs, 4, &uargs, sizeof(uargs), 256, 1, 1);
}

void FullBoxAttnOffload::launch_dsa_qb_npu(int layer_idx, const HrxBuffer& q_c_bf16, int T, int T_npu) {
  const auto& lm = layers_[layer_idx];
  const int m_blks = (T + 511) / 512;
  const int T_pad = m_blks * 512;
  struct { int32_t T_a, t_off; } pargs{T, 0};
  hrx_buffer_ref_t prefs[3] = {q_c_bf16.ref(), d_lhs_1024_.ref(), d_xsc_1024_.ref()};
  ctx_->dispatch(mod_gpu_, "fullbox_pack_x_k128_1024_x1_bf16",
                 static_cast<uint32_t>(T_pad / 16), 1, 1, prefs, 3, &pargs, sizeof(pargs), 256, 1, 1);
  ctx_->gpu_to_npu_handoff();
  const int m_qb = T_npu / 512;
  for (int mb = 0; mb < m_qb; ++mb) {
    hrx_buffer_ref_t refs[3] = {
        {d_lhs_1024_.handle(), size_t(mb) * 524288ULL, 524288ULL},
        {w_slab_.handle(), lm.qup_off, 16384ULL * 1024ULL},
        {d_y_qup_.handle(), size_t(mb) * 16777216ULL, 16777216ULL},
    };
    ctx_->dispatch_npu(mod_16384x1024_, "i8_pf512_128_16384x1024", 1, 1, 1, refs, 3, nullptr, 0);
  }
  ctx_->flush_npu();
}

void FullBoxAttnOffload::finish_dsa_qb_launch_ogate(int layer_idx, const HrxBuffer& q_full_bf16,
                                                    int T, int T_npu) {
  const auto& lm = layers_[layer_idx];
  const int m_blks = (T + 511) / 512;
  ctx_->npu_to_gpu_handoff();
  // Launch 100% NPU DSA o_gate (16384x1024) behind W_UK + FlashIndexer + SparseMLA + W_UV + VHA!
  for (int mb = 0; mb < m_blks; ++mb) {
    hrx_buffer_ref_t refs[3] = {
        {d_lhs_1024_.handle(), size_t(mb) * 524288ULL, 524288ULL},
        {w_slab_.handle(), lm.ogate_off, 16384ULL * 1024ULL},
        {d_y_ogate_.handle(), size_t(mb) * 16777216ULL, 16777216ULL},
    };
    ctx_->dispatch_npu(mod_16384x1024_, "i8_pf512_128_16384x1024", 1, 1, 1, refs, 3, nullptr, 0);
  }
  ctx_->flush_npu();

  if (T_npu > 0) {
    struct { int32_t T_a, np_i32; uint32_t sh_f32; int32_t t_off, out_str_b, col_off_b; } uargs{
        T_npu, 16, f32_to_bits(64.0f), 0, 16384 * 2, 0};
    hrx_buffer_ref_t wsc{d_sc_slab_.handle(), lm.qup_sc_off, 16384ULL * 4ULL};
    hrx_buffer_ref_t urefs[4] = {d_y_qup_.ref(), d_xsc_1024_.ref(), wsc, q_full_bf16.ref()};
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_write_bf16",
                   static_cast<uint32_t>((T_npu + 7) / 8), 16 * 4, 1, urefs, 4, &uargs, sizeof(uargs), 256, 1, 1);
  }
}

void FullBoxAttnOffload::finish_dsa_sigmul_ogate(int layer_idx, const HrxBuffer& vha_out_bf16, int T) {
  const auto& lm = layers_[layer_idx];
  ctx_->npu_to_gpu_handoff();
  struct { int32_t T_a, np_i32; uint32_t sh_f32; int32_t t_off, out_str_b, col_off_b; } sargs{
      T, 16, f32_to_bits(64.0f), 0, 16384 * 2, 0};
  hrx_buffer_ref_t wsc{d_sc_slab_.handle(), lm.ogate_sc_off, 16384ULL * 4ULL};
  hrx_buffer_ref_t srefs[4] = {d_y_ogate_.ref(), d_xsc_1024_.ref(), wsc, vha_out_bf16.ref()};
  ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_sigmul_bf16",
                 static_cast<uint32_t>((T + 7) / 8), 16 * 4, 1, srefs, 4, &sargs, sizeof(sargs), 256, 1, 1);
}

void FullBoxAttnOffload::finish_hca_comp_and_launch_ogate_lite(
    int layer_idx, const HrxBuffer& q_c_bf16, const HrxBuffer& comp_kv_in,
    const HrxBuffer& comp_gate_in, int T, bool do_comp) {
  const auto& lm = layers_[layer_idx];
  const int m_blks = (T + 511) / 512;
  const int T_pad = m_blks * 512;

  if (do_comp) {
    ctx_->npu_to_gpu_handoff();
    uint32_t sh128 = f32_to_bits(128.0f);
    hrx_buffer_ref_t wsc{d_sc_slab_.handle(), lm.comp_sc_off, 1024ULL * 4ULL};
    hrx_buffer_ref_t sc0{d_xsc_4096_.handle(), 0, size_t(max_T_pad_) * 4ULL};
    hrx_buffer_ref_t crefs[5] = {d_y_comp_.ref(), sc0, wsc, comp_kv_in.ref(), comp_gate_in.ref()};
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_split2_512_bf16",
                   static_cast<uint32_t>(T), 1, 1, crefs, 5, &sh128, 4, 128, 1, 1);
  }

  // Pack q_c -> d_lhs_1024_ and launch 100% NPU o_gate (8192x1024) behind hca_prefill + P18 woa_8g!
  struct { int32_t T_a, t_off; } pargs{T, 0};
  hrx_buffer_ref_t prefs[3] = {q_c_bf16.ref(), d_lhs_1024_.ref(), d_xsc_1024_.ref()};
  ctx_->dispatch(mod_gpu_, "fullbox_pack_x_k128_1024_x1_bf16",
                 static_cast<uint32_t>(T_pad / 16), 1, 1, prefs, 3, &pargs, sizeof(pargs), 256, 1, 1);
  ctx_->gpu_to_npu_handoff();
  for (int mb = 0; mb < m_blks; ++mb) {
    hrx_buffer_ref_t refs[3] = {
        {d_lhs_1024_.handle(), size_t(mb) * 524288ULL, 524288ULL},
        {w_slab_.handle(), lm.ogate_off, 8192ULL * 1024ULL},
        {d_y_ogate_.handle(), size_t(mb) * 8388608ULL, 8388608ULL},
    };
    ctx_->dispatch_npu(mod_8192x1024_, "i8_pf512_128_8192x1024", 1, 1, 1, refs, 3, nullptr, 0);
  }
  ctx_->flush_npu();
}

void FullBoxAttnOffload::finish_hca_ogate_sigmul_lite(int layer_idx, const HrxBuffer& wo_a_bf16, int T) {
  const auto& lm = layers_[layer_idx];
  ctx_->npu_to_gpu_handoff();
  struct { int32_t T_a, np_i32; uint32_t sh_f32; int32_t t_off, out_str_b, col_off_b; } sargs{
      T, 8, f32_to_bits(64.0f), 0, 8192 * 2, 0};
  hrx_buffer_ref_t wsc{d_sc_slab_.handle(), lm.ogate_sc_off, 8192ULL * 4ULL};
  hrx_buffer_ref_t srefs[4] = {d_y_ogate_.ref(), d_xsc_1024_.ref(), wsc, wo_a_bf16.ref()};
  ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_sigmul_bf16",
                 static_cast<uint32_t>((T + 7) / 8), 8 * 4, 1, srefs, 4, &sargs, sizeof(sargs), 256, 1, 1);
}

void FullBoxAttnOffload::finish_hca_ogate_sigmul_fwht_i8_lite(
    int layer_idx, const HrxBuffer& wo_a_bf16, const HrxBuffer& su,
    const HrxBuffer& xt_i8, const HrxBuffer& ascale, const HrxBuffer& abias, int T) {
  const auto& lm = layers_[layer_idx];
  ctx_->npu_to_gpu_handoff();
  hrx_buffer_ref_t wsc{d_sc_slab_.handle(), lm.ogate_sc_off, 8192ULL * 4ULL};
  hrx_buffer_ref_t refs[8] = {
      d_y_ogate_.ref(), d_xsc_1024_.ref(), wsc, wo_a_bf16.ref(),
      su.ref(), xt_i8.ref(), ascale.ref(), abias.ref()};
  static const bool use_unpack_8t =
      (!std::getenv("HTR_FB_UNPACK_8T") || std::atoi(std::getenv("HTR_FB_UNPACK_8T")) != 0);
  if (use_unpack_8t) {
    int32_t T_arg = T;
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_sigmul_fwht128_su_to_i8_8t_k8192",
                   1, static_cast<uint32_t>((T + 7) / 8), 1, refs, 8, &T_arg, sizeof(T_arg), 512, 1, 1);
  } else {
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_sigmul_fwht128_su_to_i8_k8192",
                   1, static_cast<uint32_t>(T), 1, refs, 8, nullptr, 0, 512, 1, 1);
  }
}

void FullBoxAttnOffload::finish_dsa_sigmul_ogate_fwht_i8(
    int layer_idx, const HrxBuffer& vha_out_bf16, const HrxBuffer& su,
    const HrxBuffer& xt_i8, const HrxBuffer& ascale, const HrxBuffer& abias, int T) {
  const auto& lm = layers_[layer_idx];
  ctx_->npu_to_gpu_handoff();
  hrx_buffer_ref_t wsc{d_sc_slab_.handle(), lm.ogate_sc_off, 16384ULL * 4ULL};
  hrx_buffer_ref_t refs[8] = {
      d_y_ogate_.ref(), d_xsc_1024_.ref(), wsc, vha_out_bf16.ref(),
      su.ref(), xt_i8.ref(), ascale.ref(), abias.ref()};
  static const bool use_unpack_8t =
      (!std::getenv("HTR_FB_UNPACK_8T") || std::atoi(std::getenv("HTR_FB_UNPACK_8T")) != 0);
  if (use_unpack_8t) {
    int32_t T_arg = T;
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_sigmul_fwht128_su_to_i8_8t_k16384",
                   1, static_cast<uint32_t>((T + 7) / 8), 1, refs, 8, &T_arg, sizeof(T_arg), 1024, 1, 1);
  } else {
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_sigmul_fwht128_su_to_i8_k16384",
                   1, static_cast<uint32_t>(T), 1, refs, 8, nullptr, 0, 512, 1, 1);
  }
}

void FullBoxAttnOffload::launch_dsa_ogate_lite(int layer_idx, const HrxBuffer& q_c_bf16, int T) {
  const auto& lm = layers_[layer_idx];
  const int m_blks = (T + 511) / 512;
  const int T_pad = m_blks * 512;
  struct { int32_t T_a, t_off; } pargs{T, 0};
  hrx_buffer_ref_t prefs[3] = {q_c_bf16.ref(), d_lhs_1024_.ref(), d_xsc_1024_.ref()};
  ctx_->dispatch(mod_gpu_, "fullbox_pack_x_k128_1024_x1_bf16",
                 static_cast<uint32_t>(T_pad / 16), 1, 1, prefs, 3, &pargs, sizeof(pargs), 256, 1, 1);
  ctx_->gpu_to_npu_handoff();
  for (int mb = 0; mb < m_blks; ++mb) {
    hrx_buffer_ref_t refs[3] = {
        {d_lhs_1024_.handle(), size_t(mb) * 524288ULL, 524288ULL},
        {w_slab_.handle(), lm.ogate_off, 16384ULL * 1024ULL},
        {d_y_ogate_.handle(), size_t(mb) * 16777216ULL, 16777216ULL},
    };
    ctx_->dispatch_npu(mod_16384x1024_, "i8_pf512_128_16384x1024", 1, 1, 1, refs, 3, nullptr, 0);
  }
  ctx_->flush_npu();
}

}  // namespace htr
