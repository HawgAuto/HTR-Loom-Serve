#include "fullbox_shared_expert.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace htr {

namespace {

inline float bf16_to_f32(uint16_t u) {
  uint32_t bits = static_cast<uint32_t>(u) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline int8_t clamp_i8(float v) {
  int iv = static_cast<int>(std::lrintf(v));
  if (iv > 127) iv = 127;
  if (iv < -127) iv = -127;
  return static_cast<int8_t>(iv);
}

inline __m512 fast_exp_neg_avx512(__m512 x) {
  const __m512 lo = _mm512_set1_ps(-80.0f);
  const __m512 hi = _mm512_setzero_ps();
  x = _mm512_max_ps(lo, _mm512_min_ps(hi, x));
  const __m512 t = _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f));
  const __m512 fi = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
  const __m512 f = _mm512_sub_ps(t, fi);
  __m512 p = _mm512_fmadd_ps(f, _mm512_set1_ps(0.00961813f), _mm512_set1_ps(0.05550411f));
  p = _mm512_fmadd_ps(f, p, _mm512_set1_ps(0.24022651f));
  p = _mm512_fmadd_ps(f, p, _mm512_set1_ps(0.69314718f));
  p = _mm512_fmadd_ps(f, p, _mm512_set1_ps(1.0f));
  const __m512i exp_i =
      _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvttps_epi32(fi), _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(exp_i));
}

inline __m512 fast_rcp_avx512(__m512 x) {
  __m512 r = _mm512_rcp14_ps(x);
  return _mm512_mul_ps(r, _mm512_fnmadd_ps(x, r, _mm512_set1_ps(2.0f)));
}

inline __m512 fast_situ_avx512(__m512 g, __m512 u) {
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  const __m512 sgnm = _mm512_castsi512_ps(_mm512_set1_epi32(static_cast<int>(0x80000000)));
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 ag = _mm512_and_ps(g, absm);
  const __m512 au = _mm512_and_ps(u, absm);
  const __m512 neg_ag = _mm512_xor_ps(ag, sgnm);
  const __m512 neg_au = _mm512_xor_ps(au, sgnm);

  const __m512 e_g = fast_exp_neg_avx512(neg_ag);
  const __m512 inv_eg = fast_rcp_avx512(_mm512_add_ps(one, e_g));
  const __mmask16 g_neg = _mm512_cmp_ps_mask(g, _mm512_setzero_ps(), _CMP_LT_OQ);
  const __m512 sig = _mm512_mul_ps(_mm512_mask_blend_ps(g_neg, one, e_g), inv_eg);

  const __m512 e_tg = fast_exp_neg_avx512(_mm512_mul_ps(_mm512_set1_ps(0.5f), neg_ag));
  const __m512 tg_abs = _mm512_mul_ps(_mm512_sub_ps(one, e_tg), fast_rcp_avx512(_mm512_add_ps(one, e_tg)));
  const __m512 tg = _mm512_xor_ps(tg_abs, _mm512_and_ps(g, sgnm));

  const __m512 e_tu = fast_exp_neg_avx512(_mm512_mul_ps(_mm512_set1_ps(0.08f), neg_au));
  const __m512 tu_abs = _mm512_mul_ps(_mm512_sub_ps(one, e_tu), fast_rcp_avx512(_mm512_add_ps(one, e_tu)));
  const __m512 tu = _mm512_xor_ps(tu_abs, _mm512_and_ps(u, sgnm));

  return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(100.0f), tg), _mm512_mul_ps(sig, tu));
}

void quant_pack_k128_vsw(const uint16_t* wt_bf16, int K, int N_sub, int N_full, int n_offset,
                         int8_t* dst_packed, std::vector<float>& out_scales) {
  out_scales.assign(static_cast<size_t>(N_sub), 0.0f);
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

FullBoxSharedExpert::~FullBoxSharedExpert() {
  if (worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_req_.notify_all();
    worker_.join();
  }
  if (!cpu_pool_.empty()) {
    {
      std::lock_guard<std::mutex> lk(cpu_mu_);
      cpu_stop_ = true;
    }
    cpu_cv_go_.notify_all();
    for (auto& th : cpu_pool_) {
      if (th.joinable()) th.join();
    }
  }
}

void FullBoxSharedExpert::cpu_worker_loop(int tid) {
  uint64_t seen = 0;
  for (;;) {
    int n_units = 0;
    const std::function<void(int, int)>* fn = nullptr;
    {
      std::unique_lock<std::mutex> lk(cpu_mu_);
      cpu_cv_go_.wait(lk, [&]() { return cpu_stop_ || cpu_gen_ != seen; });
      if (cpu_stop_) return;
      seen = cpu_gen_;
      n_units = cpu_nunits_;
      fn = cpu_fn_;
    }
    int u0 = (n_units * tid) / CPU_POOL_N;
    int u1 = (n_units * (tid + 1)) / CPU_POOL_N;
    if (u0 < u1) (*fn)(u0, u1);
    {
      std::lock_guard<std::mutex> lk(cpu_mu_);
      if (++cpu_done_cnt_ == CPU_POOL_N) cpu_cv_done_.notify_one();
    }
  }
}

void FullBoxSharedExpert::parallel_for_units(int n_units, const std::function<void(int, int)>& fn) {
  {
    std::lock_guard<std::mutex> lk(cpu_mu_);
    cpu_nunits_ = n_units;
    cpu_fn_ = &fn;
    cpu_done_cnt_ = 0;
    ++cpu_gen_;
  }
  cpu_cv_go_.notify_all();
  std::unique_lock<std::mutex> lk(cpu_mu_);
  cpu_cv_done_.wait(lk, [&]() { return cpu_done_cnt_ == CPU_POOL_N; });
}

bool FullBoxSharedExpert::init(const HrxContext& ctx, const std::string& kernel_dir, int num_layers,
                               int max_tokens, const std::vector<bool>& is_moe_layer,
                               const EvalK5Fn& eval_k5) {
  if (!ctx.has_npu()) return false;
  std::string p_gpu = kernel_dir + "/ernie_ops_fullbox_k128.hsaco";
  std::string p_w13 = kernel_dir + "/i8_pf512_128_4096x4096.xdna";
  std::string p_w2  = kernel_dir + "/i8_pf512_128_4096x2048.xdna";
  if (!std::filesystem::exists(p_gpu) || !std::filesystem::exists(p_w13) ||
      !std::filesystem::exists(p_w2)) {
    std::printf("[FullBox SharedExpert] Missing K128_VSW kernels in %s\n", kernel_dir.c_str());
    return false;
  }

  auto t0 = std::chrono::steady_clock::now();
  ctx_ = &ctx;
  mod_gpu_ = ctx.load_hsaco(p_gpu);
  mod_w13_ = ctx.load_xdna(p_w13);
  mod_w2_  = ctx.load_xdna(p_w2);

  layers_.assign(static_cast<size_t>(num_layers), LayerMeta{});
  int n_active = 0;
  for (int l = 0; l < num_layers; ++l) {
    if (l < static_cast<int>(is_moe_layer.size()) && is_moe_layer[l]) {
      layers_[l].active = true;
      ++n_active;
    }
  }
  if (n_active == 0) return false;

  constexpr size_t W13_BYTES = 4096ULL * 4096ULL;
  constexpr size_t W2_BYTES  = 4096ULL * 2048ULL;
  constexpr size_t LAYER_BYTES = W13_BYTES + W2_BYTES;
  w_slab_ = ctx.alloc_shared_buffer(size_t(n_active) * LAYER_BYTES);
  d_w13_sc_ = ctx.alloc_buffer(size_t(n_active) * 4096ULL * 4ULL, true, false);
  d_w2_sc_ = ctx.alloc_buffer(size_t(n_active) * 4096ULL * 4ULL, true, false);

  HrxBuffer d_I4096 = ctx.alloc_buffer(4096ULL * 4096ULL * 2ULL, true, false);
  HrxBuffer d_I2048 = ctx.alloc_buffer(2048ULL * 2048ULL * 2ULL, true, false);
  {
    std::vector<uint16_t> eye4(4096ULL * 4096ULL, 0);
    for (int i = 0; i < 4096; ++i) eye4[size_t(i) * 4096ULL + i] = 0x3F80U;
    ctx.copy_h2d(eye4.data(), d_I4096, 0, eye4.size() * 2ULL);
    std::vector<uint16_t> eye2(2048ULL * 2048ULL, 0);
    for (int i = 0; i < 2048; ++i) eye2[size_t(i) * 2048ULL + i] = 0x3F80U;
    ctx.copy_h2d(eye2.data(), d_I2048, 0, eye2.size() * 2ULL);
  }
  HrxBuffer d_tmp_bf16 = ctx.alloc_buffer(4096ULL * 2048ULL * 2ULL, true, false);
  std::vector<uint16_t> h_bf16(4096ULL * 2048ULL);
  std::vector<int8_t> h_w13(W13_BYTES);
  std::vector<int8_t> h_w2(W2_BYTES);
  std::vector<float> h_w2_sc(4096);

  size_t slab_off = 0;
  size_t sc_off = 0;
  for (int l = 0; l < num_layers; ++l) {
    if (!layers_[l].active) continue;
    auto& lm = layers_[l];
    lm.w13_off = slab_off;
    lm.w2_off = slab_off + W13_BYTES;
    lm.w13_sc_off = sc_off;
    lm.w2_sc_off = sc_off;

    eval_k5(l, 0, d_I4096, d_tmp_bf16, 4096);
    ctx.sync();
    ctx.copy_d2h(d_tmp_bf16, 0, h_bf16.data(), 4096ULL * 2048ULL * 2ULL);
    quant_pack_k128_vsw(h_bf16.data(), 4096, 2048, 4096, 0, h_w13.data(), lm.w1_sc);

    eval_k5(l, 1, d_I4096, d_tmp_bf16, 4096);
    ctx.sync();
    ctx.copy_d2h(d_tmp_bf16, 0, h_bf16.data(), 4096ULL * 2048ULL * 2ULL);
    quant_pack_k128_vsw(h_bf16.data(), 4096, 2048, 4096, 2048, h_w13.data(), lm.w3_sc);

    ctx.copy_h2d(h_w13.data(), w_slab_, lm.w13_off, W13_BYTES);
    ctx.copy_h2d(lm.w1_sc.data(), d_w13_sc_, lm.w13_sc_off, 2048ULL * 4ULL);
    ctx.copy_h2d(lm.w3_sc.data(), d_w13_sc_, lm.w13_sc_off + 2048ULL * 4ULL, 2048ULL * 4ULL);

    eval_k5(l, 2, d_I2048, d_tmp_bf16, 2048);
    ctx.sync();
    ctx.copy_d2h(d_tmp_bf16, 0, h_bf16.data(), 2048ULL * 4096ULL * 2ULL);
    quant_pack_k128_vsw(h_bf16.data(), 2048, 4096, 4096, 0, h_w2.data(), h_w2_sc);

    ctx.copy_h2d(h_w2.data(), w_slab_, lm.w2_off, W2_BYTES);
    ctx.copy_h2d(h_w2_sc.data(), d_w2_sc_, lm.w2_sc_off, 4096ULL * 4ULL);

    slab_off += LAYER_BYTES;
    sc_off += 4096ULL * 4ULL;
  }

  max_T_pad_ = ((std::max(512, max_tokens) + 511) / 512) * 512;
  const size_t max_mblks = static_cast<size_t>(max_T_pad_ / 512);
  d_lhs_4096_ = ctx.alloc_shared_buffer(max_mblks * 8388608ULL);
  d_x_sc_     = ctx.alloc_shared_buffer(size_t(max_T_pad_) * 4ULL);
  d_out_13_   = ctx.alloc_shared_buffer(max_mblks * 4194304ULL);
  d_lhs_2048_ = ctx.alloc_shared_buffer(max_mblks * 1048576ULL);
  d_act_sc_   = ctx.alloc_shared_buffer(size_t(max_T_pad_) * 4ULL);
  d_out_y_    = ctx.alloc_shared_buffer(max_mblks * 4194304ULL);

  if (!d_x_sc_.host_ptr() || !d_out_13_.host_ptr() ||
      !d_lhs_2048_.host_ptr() || !d_act_sc_.host_ptr()) {
    std::printf("[FullBox SharedExpert] ERROR: alloc_shared_buffer not host-mapped!\n");
    return false;
  }

  const bool gpu_situ_env = (!std::getenv("HTR_FB_GPU_SITU") || std::atoi(std::getenv("HTR_FB_GPU_SITU")) != 0);
  bool has_situ_exp = false;
  try { (void)mod_gpu_.get_export("fullbox_situ_pack_k128_2048_i16_to_i8"); has_situ_exp = true; } catch (...) {}
  use_gpu_situ_ = (gpu_situ_env && ctx.has_q2() && has_situ_exp);
  if (!use_gpu_situ_) {
    cpu_pool_.reserve(CPU_POOL_N);
    for (int ti = 0; ti < CPU_POOL_N; ++ti) {
      cpu_pool_.emplace_back(&FullBoxSharedExpert::cpu_worker_loop, this, ti);
    }
    worker_ = std::thread(&FullBoxSharedExpert::worker_loop, this);
  }
  ready_ = true;

  double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[FullBox SharedExpert] v3 K128_VSW READY (%s SiTU): %d layers (%.1f MiB INT8 + 136 MiB UMA) in %.2f s\n",
              use_gpu_situ_ ? "GPU-stream2 async" : "CPU-16T",
              n_active, double(slab_off) / (1024.0 * 1024.0), init_s);
  return true;
}

void FullBoxSharedExpert::launch_async(int layer_idx, const HrxBuffer& x_bf16, int T) {
  if (!ready_ || layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size()) ||
      !layers_[layer_idx].active || T <= 0 || T > max_T_pad_) {
    return;
  }
  auto ts0 = std::chrono::steady_clock::now();
  const int m_blks = (T + 511) / 512;
  const int T_pad = m_blks * 512;
  const auto& lm = layers_[layer_idx];

  hrx_buffer_ref_t prefs[3] = {x_bf16.ref(), d_lhs_4096_.ref(), d_x_sc_.ref()};
  uint32_t T_u32 = static_cast<uint32_t>(T);
  ctx_->dispatch(mod_gpu_, "fullbox_pack_x_k128_4096_bf16",
                 static_cast<uint32_t>(T_pad / 16), 1, 1,
                 prefs, 3, &T_u32, 4, 256, 1, 1);

  ctx_->gpu_to_npu_handoff();

  constexpr size_t LHS4_BLK = 8388608ULL;
  constexpr size_t W13_BYTES = 16777216ULL;
  constexpr size_t OUT_BLK = 4194304ULL;
  for (int mb = 0; mb < m_blks; ++mb) {
    hrx_buffer_ref_t refs[3] = {
        {d_lhs_4096_.handle(), size_t(mb) * LHS4_BLK, LHS4_BLK},
        {w_slab_.handle(), lm.w13_off, W13_BYTES},
        {d_out_13_.handle(), size_t(mb) * OUT_BLK, OUT_BLK},
    };
    ctx_->dispatch_npu(mod_w13_, "i8_pf512_128_4096x4096", 1, 1, 1, refs, 3, nullptr, 0);
  }
  ctx_->flush_npu();
  auto ts1 = std::chrono::steady_clock::now();
  total_xq_ms_ += std::chrono::duration<double, std::milli>(ts1 - ts0).count();

  if (use_gpu_situ_) {
    gpu_situ_layer_ = layer_idx;
    gpu_situ_T_ = T;
    gpu_situ_enqueued_ = false;
    return;
  }

  {
    std::lock_guard<std::mutex> lk(mu_);
    job_layer_ = layer_idx;
    job_T_ = T;
    job_pending_ = true;
    job_inflight_ = true;
  }
  cv_req_.notify_one();
}

void FullBoxSharedExpert::enqueue_situ_and_w2(int layer_idx, int T) {
  if (!ready_ || !use_gpu_situ_ || gpu_situ_enqueued_) return;
  if (layer_idx < 0 || layer_idx >= static_cast<int>(layers_.size()) || !layers_[layer_idx].active) return;
  const int m_blks = (T + 511) / 512;
  const auto& lm = layers_[layer_idx];

  // Zero-CPU-sync hardware semaphore chain: NPU W13 -> GPU stream2 SiTU+pack -> NPU W2!
  ctx_->npu_to_q2_handoff();
  hrx_buffer_ref_t w13sc_ref{d_w13_sc_.handle(), lm.w13_sc_off, 4096ULL * 4ULL};
  hrx_buffer_ref_t srefs[5] = {d_out_13_.ref(), d_x_sc_.ref(), w13sc_ref,
                               d_lhs_2048_.ref(), d_act_sc_.ref()};
  uint32_t T_u32 = static_cast<uint32_t>(T);
  ctx_->dispatch_q2(mod_gpu_, "fullbox_situ_pack_k128_2048_i16_to_i8",
                    static_cast<uint32_t>(m_blks * 64), 1, 1,
                    srefs, 5, &T_u32, 4, 256, 1, 1);
  ctx_->q2_to_npu_handoff();

  constexpr size_t LHS2_BLK = 1048576ULL;
  constexpr size_t W2_BYTES = 8388608ULL;
  constexpr size_t OUT_BLK = 4194304ULL;
  for (int mb = 0; mb < m_blks; ++mb) {
    hrx_buffer_ref_t refs2[3] = {
        {d_lhs_2048_.handle(), size_t(mb) * LHS2_BLK, LHS2_BLK},
        {w_slab_.handle(), lm.w2_off, W2_BYTES},
        {d_out_y_.handle(), size_t(mb) * OUT_BLK, OUT_BLK},
    };
    ctx_->dispatch_npu(mod_w2_, "i8_pf512_128_4096x2048", 1, 1, 1, refs2, 3, nullptr, 0);
  }
  ctx_->flush_npu();
  gpu_situ_enqueued_ = true;
  ++total_calls_;
}

void FullBoxSharedExpert::wait_npu_done() {
  if (!ready_) return;
  if (use_gpu_situ_) {
    if (!gpu_situ_enqueued_ && gpu_situ_layer_ >= 0) {
      enqueue_situ_and_w2(gpu_situ_layer_, gpu_situ_T_);
    }
    ctx_->sync_npu();
    return;
  }
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&]() { return !job_inflight_; });
}

void FullBoxSharedExpert::wait_and_add(int layer_idx, const HrxBuffer& out_bf16, int T) {
  auto tw0 = std::chrono::steady_clock::now();
  if (use_gpu_situ_) {
    if (!gpu_situ_enqueued_) enqueue_situ_and_w2(layer_idx, T);
    ctx_->npu_to_gpu_handoff();
  } else {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return !job_inflight_; });
  }
  auto tw1 = std::chrono::steady_clock::now();
  total_wait_ms_ += std::chrono::duration<double, std::milli>(tw1 - tw0).count();

  auto td0 = std::chrono::steady_clock::now();
  const auto& lm = layers_[layer_idx];
  hrx_buffer_ref_t w2sc_ref{d_w2_sc_.handle(), lm.w2_sc_off, 4096ULL * 4ULL};
  hrx_buffer_ref_t urefs[4] = {d_out_y_.ref(), d_act_sc_.ref(), w2sc_ref, out_bf16.ref()};
  static const bool use_unpack_8t =
      (!std::getenv("HTR_FB_UNPACK_8T") || std::atoi(std::getenv("HTR_FB_UNPACK_8T")) != 0);
  if (use_unpack_8t) {
    int32_t T_arg = T;
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_add_8t_bf16",
                   static_cast<uint32_t>((T + 7) / 8), 4, 1, urefs, 4, &T_arg, sizeof(T_arg), 256, 1, 1);
  } else {
    ctx_->dispatch(mod_gpu_, "fullbox_unpack_y_k128_add_bf16",
                   static_cast<uint32_t>(T), 1, 1, urefs, 4, nullptr, 0, 128, 1, 1);
  }
  auto td1 = std::chrono::steady_clock::now();
  total_ydq_ms_ += std::chrono::duration<double, std::milli>(td1 - td0).count();
}

void FullBoxSharedExpert::worker_loop() {
  for (;;) {
    int layer_idx = -1;
    int T = 0;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_req_.wait(lk, [&]() { return stop_ || job_pending_; });
      if (stop_) return;
      layer_idx = job_layer_;
      T = job_T_;
      job_pending_ = false;
    }
    run_bg_stages(layer_idx, T);
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_inflight_ = false;
    }
    cv_done_.notify_all();
  }
}

void FullBoxSharedExpert::run_bg_stages(int layer_idx, int T) {
  const auto& lm = layers_[layer_idx];
  const int m_blks = (T + 511) / 512;

  auto ts1 = std::chrono::steady_clock::now();
  ctx_->sync_npu();
  auto ts2 = std::chrono::steady_clock::now();

  const int16_t* y13_base = static_cast<const int16_t*>(d_out_13_.host_ptr());
  const float* x_sc = static_cast<const float*>(d_x_sc_.host_ptr());
  const float* w1_sc = lm.w1_sc.data();
  const float* w3_sc = lm.w3_sc.data();
  int8_t* lhs2048_base = static_cast<int8_t*>(d_lhs_2048_.host_ptr());
  float* act_sc_out = static_cast<float*>(d_act_sc_.host_ptr());
  const int total_units = m_blks * 4 * 16;
  // XDNA2 Shim DMA and GPU SLC/DLC writes do not invalidate Zen 5 L1/L2/L3 cache lines!
  // Invalidate d_x_sc_ (<=16 KiB) before CPU reads it.
  {
    const char* xsp = reinterpret_cast<const char*>(x_sc);
    const size_t xsb = (size_t(T) * 4ULL + 63ULL) & ~63ULL;
    for (size_t off = 0; off < xsb; off += 64) _mm_clflushopt(const_cast<char*>(xsp + off));
    _mm_mfence();
  }
  static const bool check_sat = (std::getenv("HTR_FULLBOX_CHECK_SAT") != nullptr);
  std::atomic<uint64_t> sat13_cnt{0};

  parallel_for_units(total_units, [&](int u0, int u1) {
    const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
    alignas(64) float act_f[8][2048];
    alignas(64) int8_t act_q[8][2048 + 64];
    for (int u = u0; u < u1; ++u) {
      int mb = u >> 6;
      int r_idx = (u >> 4) & 3;
      int mb8 = u & 15;
      int tm0 = mb * 512 + r_idx * 128 + mb8 * 8;
      int cnt = (tm0 < T) ? std::min(8, T - tm0) : 0;
      const int16_t* y13 = y13_base + size_t(mb) * 512ULL * 4096ULL;
      int pair = r_idx >> 1, rip = r_idx & 1;
      int mb2 = mb8 >> 1, sub = mb8 & 1;
      size_t pr_off = size_t(pair) * 131072ULL + size_t(rip) * 16384ULL +
                      size_t(mb2) * 1024ULL + size_t(sub) * 128ULL;

      __m512 vmax[8];
      for (int dm = 0; dm < 8; ++dm) vmax[dm] = _mm512_setzero_ps();

      if (cnt > 0) {
        float xs_s[8];
        for (int dm = 0; dm < cnt; ++dm) xs_s[dm] = x_sc[tm0 + dm] * 128.0f;
        // Invalidate this unit's disjoint d_out_13_ cache lines (g & u: 4 nb * 256B = 1024B per tile)
        for (int np_i = 0; np_i < 2; ++np_i) {
          for (int h_i = 0; h_i < 2; ++h_i) {
            for (int col = 0; col < 8; ++col) {
              const int16_t* g_b = y13 + size_t(col) * 262144ULL + size_t(np_i) * 32768ULL +
                                   size_t(h_i) * 8192ULL + pr_off;
              const int16_t* u_b = g_b + 65536ULL;
              for (int nb = 0; nb < 4; ++nb) {
                const char* gp = reinterpret_cast<const char*>(g_b + size_t(nb) * 256ULL);
                const char* up = reinterpret_cast<const char*>(u_b + size_t(nb) * 256ULL);
                for (size_t off = 0; off < 256; off += 64) {
                  _mm_clflushopt(const_cast<char*>(gp + off));
                  _mm_clflushopt(const_cast<char*>(up + off));
                }
              }
            }
          }
        }
        _mm_mfence();
        uint64_t loc_sat = 0;
        for (int np_i = 0; np_i < 2; ++np_i) {
          for (int h_i = 0; h_i < 2; ++h_i) {
            for (int col = 0; col < 8; ++col) {
              const int16_t* g_base = y13 + size_t(col) * 262144ULL + size_t(np_i) * 32768ULL +
                                      size_t(h_i) * 8192ULL + pr_off;
              const int16_t* u_base = g_base + 65536ULL;
              int j_col = np_i * 1024 + h_i * 512 + col * 64;
              for (int nb = 0; nb < 4; ++nb) {
                int j0 = j_col + nb * 16;
                const __m512 vw1 = _mm512_loadu_ps(w1_sc + j0);
                const __m512 vw3 = _mm512_loadu_ps(w3_sc + j0);
                const int16_t* g_nb = g_base + size_t(nb) * 256ULL;
                const int16_t* u_nb = u_base + size_t(nb) * 256ULL;
                for (int dm = 0; dm < cnt; ++dm) {
                  const __m512 vxs = _mm512_set1_ps(xs_s[dm]);
                  __m128i g0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_nb + dm * 8));
                  __m128i g1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_nb + 64 + dm * 8));
                  __m256i g16 = _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
                  __m512 gf = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(g16)),
                                            _mm512_mul_ps(vxs, vw1));

                  __m128i u0v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_nb + dm * 8));
                  __m128i u1v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_nb + 64 + dm * 8));
                  __m256i u16 = _mm256_inserti128_si256(_mm256_castsi128_si256(u0v), u1v, 1);
                  __m512 uf = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(u16)),
                                            _mm512_mul_ps(vxs, vw3));

                  if (check_sat) {
                    const __m256i lim = _mm256_set1_epi16(32700);
                    if (_mm256_movemask_epi8(_mm256_cmpgt_epi16(_mm256_abs_epi16(g16), lim)) ||
                        _mm256_movemask_epi8(_mm256_cmpgt_epi16(_mm256_abs_epi16(u16), lim))) ++loc_sat;
                  }
                  __m512 av = fast_situ_avx512(gf, uf);
                  _mm512_store_ps(act_f[dm] + j0, av);
                  vmax[dm] = _mm512_max_ps(vmax[dm], _mm512_and_ps(av, absm));
                }
              }
            }
          }
        }
        for (int dm = 0; dm < cnt; ++dm) {
          float amax = _mm512_reduce_max_ps(vmax[dm]);
          float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
          act_sc_out[tm0 + dm] = sc;
          float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
          __m512 vinv = _mm512_set1_ps(inv);
          for (int j = 0; j < 2048; j += 16) {
            __m512 qf = _mm512_max_ps(
                vlo, _mm512_min_ps(vhi, _mm512_mul_ps(_mm512_load_ps(act_f[dm] + j), vinv)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(act_q[dm] + j),
                             _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(qf)));
          }
        }
        if (check_sat && loc_sat) sat13_cnt.fetch_add(loc_sat, std::memory_order_relaxed);
      }
      // Flush act_sc_out[tm0..tm0+7] out of Zen 5 L1D/L2 for GPU {slc=1,dlc=1} reader!
      for (int dm = cnt; dm < 8; ++dm) {
        if (tm0 + dm < m_blks * 512) act_sc_out[tm0 + dm] = 0.0f;
        std::memset(act_q[dm], 0, 2048);
      }
      int8_t* row_dst = lhs2048_base + size_t(mb) * 1048576ULL + size_t(r_idx) * 262144ULL;
      for (int io = 0; io < 32; ++io) {
        size_t base_off = size_t(io >> 1) * 16384ULL + size_t(mb8 >> 1) * 2048ULL +
                          size_t((io & 1) << 3) * 128ULL + size_t(mb8 & 1) * 64ULL;
        __m512i rr[8];
        for (int dm = 0; dm < 8; ++dm) {
          rr[dm] = _mm512_load_si512(reinterpret_cast<const void*>(act_q[dm] + io * 64));
        }
        __m512i t0 = _mm512_unpacklo_epi64(rr[0], rr[1]), t1 = _mm512_unpackhi_epi64(rr[0], rr[1]);
        __m512i t2 = _mm512_unpacklo_epi64(rr[2], rr[3]), t3 = _mm512_unpackhi_epi64(rr[2], rr[3]);
        __m512i t4 = _mm512_unpacklo_epi64(rr[4], rr[5]), t5 = _mm512_unpackhi_epi64(rr[4], rr[5]);
        __m512i t6 = _mm512_unpacklo_epi64(rr[6], rr[7]), t7 = _mm512_unpackhi_epi64(rr[6], rr[7]);
        __m512i u0 = _mm512_shuffle_i64x2(t0, t2, 0x88), u1 = _mm512_shuffle_i64x2(t1, t3, 0x88);
        __m512i u2 = _mm512_shuffle_i64x2(t0, t2, 0xDD), u3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);
        __m512i u4 = _mm512_shuffle_i64x2(t4, t6, 0x88), u5 = _mm512_shuffle_i64x2(t5, t7, 0x88);
        __m512i u6 = _mm512_shuffle_i64x2(t4, t6, 0xDD), u7 = _mm512_shuffle_i64x2(t5, t7, 0xDD);
        __m512i s0 = _mm512_shuffle_i64x2(u0, u4, 0x88), s1 = _mm512_shuffle_i64x2(u1, u5, 0x88);
        __m512i s2 = _mm512_shuffle_i64x2(u2, u6, 0x88), s3 = _mm512_shuffle_i64x2(u3, u7, 0x88);
        __m512i s4 = _mm512_shuffle_i64x2(u0, u4, 0xDD), s5 = _mm512_shuffle_i64x2(u1, u5, 0xDD);
        __m512i s6 = _mm512_shuffle_i64x2(u2, u6, 0xDD), s7 = _mm512_shuffle_i64x2(u3, u7, 0xDD);
        int8_t* dst_mb = row_dst + base_off;
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_mb + 0 * 128), s0);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_mb + 1 * 128), s1);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_mb + 2 * 128), s2);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_mb + 3 * 128), s3);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_mb + 4 * 128), s4);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_mb + 5 * 128), s5);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_mb + 6 * 128), s6);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(dst_mb + 7 * 128), s7);
      }
    }
    _mm_sfence();
  });
  // Flush d_act_sc_ (<=16 KiB) out of Zen 5 cache so GPU {slc=1,dlc=1} reads fresh scales!
  {
    char* asp = reinterpret_cast<char*>(act_sc_out);
    const size_t asb = (size_t(m_blks) * 512ULL * 4ULL + 63ULL) & ~63ULL;
    for (size_t off = 0; off < asb; off += 64) _mm_clflushopt(asp + off);
    _mm_sfence();
  }
  if (check_sat && sat13_cnt.load() > 0) {
    std::printf("[FullBox SAT] L%d T=%d sat13_vecs=%llu\n", layer_idx, T, (unsigned long long)sat13_cnt.load());
  }
  auto ts3 = std::chrono::steady_clock::now();

  constexpr size_t LHS2_BLK = 1048576ULL;
  constexpr size_t W2_BYTES = 8388608ULL;
  constexpr size_t OUT_BLK = 4194304ULL;
  for (int mb = 0; mb < m_blks; ++mb) {
    hrx_buffer_ref_t refs2[3] = {
        {d_lhs_2048_.handle(), size_t(mb) * LHS2_BLK, LHS2_BLK},
        {w_slab_.handle(), lm.w2_off, W2_BYTES},
        {d_out_y_.handle(), size_t(mb) * OUT_BLK, OUT_BLK},
    };
    ctx_->dispatch_npu(mod_w2_, "i8_pf512_128_4096x2048", 1, 1, 1, refs2, 3, nullptr, 0);
  }
  ctx_->sync_npu();
  auto ts4 = std::chrono::steady_clock::now();

  auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  total_npu13_ms_ += ms(ts1, ts2);
  total_situ_ms_ += ms(ts2, ts3);
  total_npu2_ms_ += ms(ts3, ts4);
  total_npu_ms_ += ms(ts1, ts4);
  ++total_calls_;
}

}  // namespace htr
