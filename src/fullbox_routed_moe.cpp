#include "fullbox_routed_moe.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace htr {

namespace {

inline void flush_range(void* p, size_t n) {
  auto* b = static_cast<char*>(p);
  for (size_t off = 0; off < n; off += 64) _mm_clflushopt(b + off);
}

inline uint16_t f32_to_bf16_rtne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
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

// In-place unnormalized 128-element FWHT on 128 floats using 8 ZMM registers!
inline void fwht128_f32_avx512(float* ptr) {
  const __m512 s1 = _mm512_castsi512_ps(_mm512_setr_epi32(
      0, int(0x80000000u), 0, int(0x80000000u), 0, int(0x80000000u), 0, int(0x80000000u),
      0, int(0x80000000u), 0, int(0x80000000u), 0, int(0x80000000u), 0, int(0x80000000u)));
  const __m512 s2 = _mm512_castsi512_ps(_mm512_setr_epi32(
      0, 0, int(0x80000000u), int(0x80000000u), 0, 0, int(0x80000000u), int(0x80000000u),
      0, 0, int(0x80000000u), int(0x80000000u), 0, 0, int(0x80000000u), int(0x80000000u)));
  const __m512 s4 = _mm512_castsi512_ps(_mm512_setr_epi32(
      0, 0, 0, 0, int(0x80000000u), int(0x80000000u), int(0x80000000u), int(0x80000000u),
      0, 0, 0, 0, int(0x80000000u), int(0x80000000u), int(0x80000000u), int(0x80000000u)));
  const __m512 s8 = _mm512_castsi512_ps(_mm512_setr_epi32(
      0, 0, 0, 0, 0, 0, 0, 0,
      int(0x80000000u), int(0x80000000u), int(0x80000000u), int(0x80000000u),
      int(0x80000000u), int(0x80000000u), int(0x80000000u), int(0x80000000u)));

  __m512 v[8];
  for (int i = 0; i < 8; ++i) {
    __m512 x = _mm512_loadu_ps(ptr + i * 16);
    x = _mm512_add_ps(_mm512_permute_ps(x, 0xB1), _mm512_xor_ps(x, s1));
    x = _mm512_add_ps(_mm512_permute_ps(x, 0x4E), _mm512_xor_ps(x, s2));
    x = _mm512_add_ps(_mm512_shuffle_f32x4(x, x, 0xB1), _mm512_xor_ps(x, s4));
    x = _mm512_add_ps(_mm512_shuffle_f32x4(x, x, 0x4E), _mm512_xor_ps(x, s8));
    v[i] = x;
  }
  // Stage 16
  for (int i = 0; i < 8; i += 2) {
    __m512 a = _mm512_add_ps(v[i], v[i + 1]);
    __m512 b = _mm512_sub_ps(v[i], v[i + 1]);
    v[i] = a; v[i + 1] = b;
  }
  // Stage 32
  for (int i = 0; i < 8; i += 4) {
    for (int j = 0; j < 2; ++j) {
      __m512 a = _mm512_add_ps(v[i + j], v[i + j + 2]);
      __m512 b = _mm512_sub_ps(v[i + j], v[i + j + 2]);
      v[i + j] = a; v[i + j + 2] = b;
    }
  }
  // Stage 64
  for (int j = 0; j < 4; ++j) {
    __m512 a = _mm512_add_ps(v[j], v[j + 4]);
    __m512 b = _mm512_sub_ps(v[j], v[j + 4]);
    _mm512_storeu_ps(ptr + j * 16, a);
    _mm512_storeu_ps(ptr + (j + 4) * 16, b);
  }
}

// XOR sign bits of 2048 floats using packed 256-byte bitmask (1 bit/elem, LSB first)
inline void apply_sign_bits_2048(float* x, const uint8_t* bits) {
  const __m512 sgn = _mm512_castsi512_ps(_mm512_set1_epi32(static_cast<int>(0x80000000)));
  for (int b = 0; b < 128; ++b) {
    uint16_t m16;
    std::memcpy(&m16, bits + b * 2, 2);
    __m512 v = _mm512_loadu_ps(x + b * 16);
    v = _mm512_mask_xor_ps(v, static_cast<__mmask16>(m16), v, sgn);
    _mm512_storeu_ps(x + b * 16, v);
  }
}

// Extract one row m (0..255) from k3_rdna24_m256 packed int16 Y buffer -> 2048 floats,
// multiplying by row_mult * sc_f16[n].
inline void unpack_y_row_scaled(const int16_t* yp, int m, const uint16_t* sc_f16,
                                float row_mult, float* out_f32) {
  const int row = m >> 6;
  const int mp  = (m >> 4) & 3;
  const int m2  = (m >> 3) & 1;
  const int mi  = m & 7;
  const __m256 vmult = _mm256_set1_ps(row_mult);
  const size_t mp_off = size_t(mp) * 256ULL + size_t(m2 * 2) * 64ULL + size_t(mi) * 8ULL;

  for (int col = 0; col < 8; ++col) {
    const int16_t* core_y = yp + size_t(col * 4 + row) * 16384ULL + mp_off;
    for (int mt = 0; mt < 16; ++mt) {
      const int16_t* b0 = core_y + size_t(mt) * 1024ULL;
      const int16_t* b1 = b0 + 64;
      const int n0 = (col * 16 + mt) * 16;
      __m128i i0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0));
      __m128i i1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b1));
      __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(i0));
      __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(i1));
      __m256 s0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc_f16 + n0)));
      __m256 s1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc_f16 + n0 + 8)));
      _mm256_storeu_ps(out_f32 + n0,     _mm256_mul_ps(_mm256_mul_ps(f0, s0), vmult));
      _mm256_storeu_ps(out_f32 + n0 + 8, _mm256_mul_ps(_mm256_mul_ps(f1, s1), vmult));
    }
  }
}

// Quantize 2048 floats for row m (0..255) -> int8 and store directly in k3_rdna24_m256 packed X layout!
// Returns row_scale = (maxabs / 127.0f) * (1.0f / sqrt(128.0f)) (folds FWHT 1/sqrt(128)!).
inline float quant_pack_x_row_m256(const float* x_f32, int m, int8_t* x_dst) {
  const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  __m512 vmax = _mm512_setzero_ps();
  for (int k = 0; k < 2048; k += 16) {
    vmax = _mm512_max_ps(vmax, _mm512_and_ps(_mm512_loadu_ps(x_f32 + k), absm));
  }
  float gmax = std::max(_mm512_reduce_max_ps(vmax), 1e-12f);
  float inv = 127.0f / gmax;
  const __m256 vinv = _mm256_set1_ps(inv);
  const __m256 vhi  = _mm256_set1_ps(127.0f);
  const __m256 vlo  = _mm256_set1_ps(-127.0f);

  const int row = m >> 6;
  const int mp  = (m >> 4) & 3;
  const int m2  = (m >> 3) & 1;
  const int mi  = m & 7;
  const size_t m_off = size_t(mp) * 4096ULL + size_t(m2) * 64ULL + size_t(mi) * 8ULL;

  for (int nq = 0; nq < 8; ++nq) {
    int8_t* base_nq = x_dst + size_t(row * 8 + nq) * 16384ULL + m_off;
    for (int g = 0; g < 4; ++g) {
      for (int w = 0; w < 4; ++w) {
        const int tj = g + 4 * w;
        const int k0 = nq * 256 + tj * 16;
        for (int k8h = 0; k8h < 2; ++k8h) {
          __m256 vf = _mm256_mul_ps(_mm256_loadu_ps(x_f32 + k0 + k8h * 8), vinv);
          vf = _mm256_max_ps(vlo, _mm256_min_ps(vhi, vf));
          __m256i vi = _mm256_cvtps_epi32(vf);
          // Pack 8 int32 -> 8 int8
          __m128i lo4 = _mm256_castsi256_si128(vi);
          __m128i hi4 = _mm256_extracti128_si256(vi, 1);
          __m128i p16 = _mm_packs_epi32(lo4, hi4);
          __m128i p8  = _mm_packs_epi16(p16, p16);
          int8_t* dst8 = base_nq + size_t(g) * 1024ULL + size_t(k8h) * 512ULL + size_t(w) * 128ULL;
          _mm_storel_epi64(reinterpret_cast<__m128i*>(dst8), p8);
        }
      }
    }
  }
  constexpr float INV_SQRT128 = 0.08838834764831845f;
  return (gmax / 127.0f) * INV_SQRT128;
}

}  // namespace

FullBoxRoutedMoE::~FullBoxRoutedMoE() {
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
      ++cpu_gen_;
    }
    cpu_cv_go_.notify_all();
    for (auto& t : cpu_pool_) {
      if (t.joinable()) t.join();
    }
  }
}

void FullBoxRoutedMoE::cpu_worker_loop(int tid) {
  uint64_t seen = 0;
  while (true) {
    int nrows = 0;
    const std::function<void(int, int)>* fn = nullptr;
    {
      std::unique_lock<std::mutex> lk(cpu_mu_);
      cpu_cv_go_.wait(lk, [&]() { return cpu_stop_ || cpu_gen_ != seen; });
      if (cpu_stop_) return;
      seen = cpu_gen_;
      nrows = cpu_nrows_;
      fn = cpu_fn_;
    }
    int r0 = (nrows * tid) / cpu_threads_;
    int r1 = (nrows * (tid + 1)) / cpu_threads_;
    if (r0 < r1) (*fn)(r0, r1);
    {
      std::lock_guard<std::mutex> lk(cpu_mu_);
      if (++cpu_done_cnt_ == cpu_threads_) cpu_cv_done_.notify_one();
    }
  }
}

void FullBoxRoutedMoE::parallel_for_rows(int n_rows, const std::function<void(int, int)>& fn) {
  {
    std::lock_guard<std::mutex> lk(cpu_mu_);
    cpu_nrows_ = n_rows;
    cpu_fn_ = &fn;
    cpu_done_cnt_ = 0;
    ++cpu_gen_;
  }
  cpu_cv_go_.notify_all();
  std::unique_lock<std::mutex> lk(cpu_mu_);
  cpu_cv_done_.wait(lk, [&]() { return cpu_done_cnt_ == cpu_threads_; });
}

bool FullBoxRoutedMoE::init(const HrxContext& ctx, const std::string& kernel_dir) {
  if (!ctx.has_npu()) return false;
  std::string p_gpu = kernel_dir + "/ernie_ops_fullbox_routed.hsaco";
  std::string p_k3  = kernel_dir + "/k3_rdna24_m256_2048x2048.xdna";
  if (!std::filesystem::exists(p_gpu) || !std::filesystem::exists(p_k3)) {
    std::printf("[FullBox RoutedMoE] Missing kernels (%s or %s)\n", p_gpu.c_str(), p_k3.c_str());
    return false;
  }
  ctx_ = &ctx;
  mod_gpu_ = ctx.load_hsaco(p_gpu);
  mod_k3_m256_ = ctx.load_xdna(p_k3);

  d_w_slab_    = ctx.alloc_shared_buffer(size_t(MAX_UNIQ) * 3ULL * 1572864ULL);
  d_meta_      = ctx.alloc_shared_buffer(size_t(MAX_UNIQ) * 16384ULL);
  d_uniq_eids_ = ctx.alloc_shared_buffer(size_t(MAX_UNIQ) * 4ULL);
  d_slots_     = ctx.alloc_shared_buffer(size_t(MAX_CHUNKS) * 256ULL * 4ULL);
  d_x1_        = ctx.alloc_shared_buffer(size_t(MAX_CHUNKS) * 524288ULL);
  d_x1_sc_     = ctx.alloc_shared_buffer(size_t(MAX_CHUNKS) * 256ULL * 4ULL);
  d_x2_        = ctx.alloc_shared_buffer(size_t(MAX_CHUNKS) * 524288ULL);
  d_y1_[0]     = ctx.alloc_shared_buffer(1048576ULL);
  d_y1_[1]     = ctx.alloc_shared_buffer(1048576ULL);
  d_y3_[0]     = ctx.alloc_shared_buffer(1048576ULL);
  d_y3_[1]     = ctx.alloc_shared_buffer(1048576ULL);
  d_y2_[0]     = ctx.alloc_shared_buffer(1048576ULL);
  d_y2_[1]     = ctx.alloc_shared_buffer(1048576ULL);
  d_out_bf16_  = ctx.alloc_shared_buffer(size_t(MAX_CHUNKS) * 256ULL * 2048ULL * 2ULL);
  h_x2_sc_.assign(size_t(MAX_CHUNKS) * 256ULL, 0.0f);

  if (const char* ev = std::getenv("HTR_FB_ROUTED_THREADS")) {
    cpu_threads_ = std::max(1, std::min(16, std::atoi(ev)));
  } else {
    cpu_threads_ = 4;  // Low-power <2.5W Zen 5 helper budget!
  }
  cpu_pool_.reserve(cpu_threads_);
  for (int ti = 0; ti < cpu_threads_; ++ti) {
    cpu_pool_.emplace_back(&FullBoxRoutedMoE::cpu_worker_loop, this, ti);
  }
  worker_ = std::thread(&FullBoxRoutedMoE::worker_loop, this);
  ready_ = true;
  std::printf("[FullBox RoutedMoE] Phase 2B READY: k3_rdna24_m256 (0.00 GiB extra weight RAM, 150 MiB scratch, %dT CPU)\n",
              cpu_threads_);
  return true;
}

int FullBoxRoutedMoE::stage_gpu_async(const MoeWeights& moe, const HrxBuffer& q_full_f16,
                                      const std::vector<int>& chunk_eids,
                                      const std::vector<int32_t>& chunk_slots) {
  const int nc = std::min<int>(MAX_CHUNKS, static_cast<int>(chunk_eids.size()));
  cur_n_chunks_ = 0;
  cur_n_uniq_ = 0;
  if (!ready_ || nc <= 0) return 0;

  // Map chunk_eids -> unique expert index u (0..cur_n_uniq_-1)
  auto* ue_p = static_cast<int32_t*>(d_uniq_eids_.host_ptr());
  int nu = 0;
  for (int c = 0; c < nc; ++c) {
    int e = chunk_eids[c];
    int u = -1;
    for (int j = 0; j < nu; ++j) {
      if (ue_p[j] == e) { u = j; break; }
    }
    if (u < 0) {
      if (nu >= MAX_UNIQ) break;
      u = nu++;
      ue_p[u] = e;
    }
    chunk_u_[c] = u;
    cur_n_chunks_ = c + 1;
  }
  cur_n_uniq_ = nu;
  if (cur_n_chunks_ <= 0) return 0;

  std::memcpy(d_slots_.host_ptr(), chunk_slots.data(), size_t(cur_n_chunks_) * 256ULL * 4ULL);
  flush_range(d_uniq_eids_.host_ptr(), size_t(cur_n_uniq_) * 4ULL);
  flush_range(d_slots_.host_ptr(), size_t(cur_n_chunks_) * 256ULL * 4ULL);
  _mm_sfence();

  // 1) Streaming GPU copy of unique stolen experts' w1/w3/w2_qw -> d_w_slab_
  hrx_buffer_ref_t wr[5] = {moe.w1_qw.ref(), moe.w3_qw.ref(), moe.w2_qw.ref(),
                            d_w_slab_.ref(), d_uniq_eids_.ref()};
  ctx_->dispatch(mod_gpu_, "fb_routed_copy_w", static_cast<uint32_t>(cur_n_uniq_), 3, 192, wr, 5);

  // 2) GPU copy of unique stolen experts' sc/sv/su -> d_meta_
  hrx_buffer_ref_t mr[9] = {moe.w1_sc.ref(), moe.w3_sc.ref(), moe.w2_sc.ref(),
                            moe.w1_sv.ref(), moe.w3_sv.ref(), moe.w2_sv.ref(),
                            moe.w2_su.ref(), d_meta_.ref(), d_uniq_eids_.ref()};
  ctx_->dispatch(mod_gpu_, "fb_routed_copy_meta", static_cast<uint32_t>(cur_n_uniq_), 1, 1, mr, 9);

  // 3) GPU gather + quant + pack X1 directly into k3_rdna24_m256 layout!
  hrx_buffer_ref_t xr[4] = {q_full_f16.ref(), d_slots_.ref(), d_x1_.ref(), d_x1_sc_.ref()};
  ctx_->dispatch(mod_gpu_, "fb_routed_pack_x_m256", static_cast<uint32_t>(cur_n_chunks_), 256, 1, xr, 4);

  return cur_n_chunks_;
}

int FullBoxRoutedMoE::stage_gpu_async_i8(const MoeWeights& moe, const HrxBuffer& q_full_i8,
                                         const HrxBuffer& ascale, int gpu_slots,
                                         const std::vector<int>& chunk_eids,
                                         const std::vector<int32_t>& chunk_slots) {
  const int nc = std::min<int>(MAX_CHUNKS, static_cast<int>(chunk_eids.size()));
  cur_n_chunks_ = 0;
  cur_n_uniq_ = 0;
  if (!ready_ || nc <= 0) return 0;

  auto* ue_p = static_cast<int32_t*>(d_uniq_eids_.host_ptr());
  int nu = 0;
  for (int c = 0; c < nc; ++c) {
    int e = chunk_eids[c];
    int u = -1;
    for (int j = 0; j < nu; ++j) {
      if (ue_p[j] == e) { u = j; break; }
    }
    if (u < 0) {
      if (nu >= MAX_UNIQ) break;
      u = nu++;
      ue_p[u] = e;
    }
    chunk_u_[c] = u;
    cur_n_chunks_ = c + 1;
  }
  cur_n_uniq_ = nu;
  if (cur_n_chunks_ <= 0) return 0;

  std::memcpy(d_slots_.host_ptr(), chunk_slots.data(), size_t(cur_n_chunks_) * 256ULL * 4ULL);
  flush_range(d_uniq_eids_.host_ptr(), size_t(cur_n_uniq_) * 4ULL);
  flush_range(d_slots_.host_ptr(), size_t(cur_n_chunks_) * 256ULL * 4ULL);
  _mm_sfence();

  hrx_buffer_ref_t wr[5] = {moe.w1_qw.ref(), moe.w3_qw.ref(), moe.w2_qw.ref(),
                            d_w_slab_.ref(), d_uniq_eids_.ref()};
  ctx_->dispatch(mod_gpu_, "fb_routed_copy_w", static_cast<uint32_t>(cur_n_uniq_), 3, 192, wr, 5);

  hrx_buffer_ref_t mr[9] = {moe.w1_sc.ref(), moe.w3_sc.ref(), moe.w2_sc.ref(),
                            moe.w1_sv.ref(), moe.w3_sv.ref(), moe.w2_sv.ref(),
                            moe.w2_su.ref(), d_meta_.ref(), d_uniq_eids_.ref()};
  ctx_->dispatch(mod_gpu_, "fb_routed_copy_meta", static_cast<uint32_t>(cur_n_uniq_), 1, 1, mr, 9);

  int32_t gs_arg = gpu_slots;
  hrx_buffer_ref_t xr[4] = {q_full_i8.ref(), ascale.ref(), d_x1_.ref(), d_x1_sc_.ref()};
  ctx_->dispatch(mod_gpu_, "fb_routed_pack_x_m256_i8", static_cast<uint32_t>(cur_n_chunks_), 256, 1,
                 xr, 4, &gs_arg, sizeof(gs_arg));

  return cur_n_chunks_;
}

void FullBoxRoutedMoE::launch_npu_async(std::function<void()> wait_prev_npu) {
  if (!ready_ || cur_n_chunks_ <= 0) return;
  {
    std::lock_guard<std::mutex> lk(mu_);
    pre_wait_fn_ = std::move(wait_prev_npu);
    job_pending_ = true;
    job_inflight_ = true;
  }
  cv_req_.notify_one();
}

void FullBoxRoutedMoE::worker_loop() {
  while (true) {
    std::function<void()> pre_fn;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_req_.wait(lk, [&]() { return stop_ || job_pending_; });
      if (stop_) return;
      job_pending_ = false;
      pre_fn = std::move(pre_wait_fn_);
    }
    if (pre_fn) pre_fn();
    run_bg_routed();
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_inflight_ = false;
    }
    cv_done_.notify_all();
  }
}

void FullBoxRoutedMoE::run_mid_chunk(int c, int y_slot) {
  const int u = chunk_u_[c];
  const auto* meta = static_cast<const uint8_t*>(d_meta_.host_ptr()) + size_t(u) * 16384ULL;
  const auto* w1_sc = reinterpret_cast<const uint16_t*>(meta + 0);
  const auto* w3_sc = reinterpret_cast<const uint16_t*>(meta + 4096);
  const auto* w1_sv = meta + 12288;
  const auto* w3_sv = meta + 12544;
  const auto* w2_su = meta + 13056;
  const auto* x1_sc = static_cast<const float*>(d_x1_sc_.host_ptr()) + size_t(c) * 256ULL;
  const auto* y1_p  = static_cast<const int16_t*>(d_y1_[y_slot].host_ptr());
  const auto* y3_p  = static_cast<const int16_t*>(d_y3_[y_slot].host_ptr());
  auto* x2_dst      = static_cast<int8_t*>(d_x2_.host_ptr()) + size_t(c) * 524288ULL;
  float* x2_sc_dst  = h_x2_sc_.data() + size_t(c) * 256ULL;

  // RDNA24_EP_CONST = 0x3A1C9103 = 0.0005972536f; K3_NPU_DEQ_MULT = 256.0f * RDNA24_EP_CONST
  constexpr float K3_NPU_DEQ_MULT = 256.0f * 0.0005972536f;

  // Parallel invalidate of d_y1_ & d_y3_ (32 cores = 8 cols x 4 rows -> 1 MiB each)
  parallel_for_rows(256, [&](int m0, int m1) {
    size_t b0 = size_t(m0) * 4096ULL, b1 = size_t(m1) * 4096ULL;
    flush_range(static_cast<char*>(d_y1_[y_slot].host_ptr()) + b0, b1 - b0);
    flush_range(static_cast<char*>(d_y3_[y_slot].host_ptr()) + b0, b1 - b0);
  });
  _mm_mfence();

  parallel_for_rows(256, [&](int m0, int m1) {
    alignas(64) float g_buf[2048];
    alignas(64) float u_buf[2048];
    alignas(64) float h_buf[2048];
    for (int m = m0; m < m1; ++m) {
      const float rmult = x1_sc[m] * K3_NPU_DEQ_MULT;
      unpack_y_row_scaled(y1_p, m, w1_sc, rmult, g_buf);
      unpack_y_row_scaled(y3_p, m, w3_sc, rmult, u_buf);
      for (int blk = 0; blk < 2048; blk += 128) {
        fwht128_f32_avx512(g_buf + blk);
        fwht128_f32_avx512(u_buf + blk);
      }
      apply_sign_bits_2048(g_buf, w1_sv);
      apply_sign_bits_2048(u_buf, w3_sv);
      for (int k = 0; k < 2048; k += 16) {
        __m512 gv = _mm512_load_ps(g_buf + k);
        __m512 uv = _mm512_load_ps(u_buf + k);
        _mm512_store_ps(h_buf + k, fast_situ_avx512(gv, uv));
      }
      apply_sign_bits_2048(h_buf, w2_su);
      for (int blk = 0; blk < 2048; blk += 128) {
        fwht128_f32_avx512(h_buf + blk);
      }
      x2_sc_dst[m] = quant_pack_x_row_m256(h_buf, m, x2_dst);
    }
    size_t xb0 = size_t(m0) * 2048ULL, xb1 = size_t(m1) * 2048ULL;
    flush_range(x2_dst + xb0, xb1 - xb0);
  });
  _mm_sfence();
}

void FullBoxRoutedMoE::run_post_chunk(int c, int y_slot) {
  const int u = chunk_u_[c];
  const auto* meta = static_cast<const uint8_t*>(d_meta_.host_ptr()) + size_t(u) * 16384ULL;
  const auto* w2_sc = reinterpret_cast<const uint16_t*>(meta + 8192);
  const auto* w2_sv = meta + 12800;
  const float* x2_sc = h_x2_sc_.data() + size_t(c) * 256ULL;
  const auto* y2_p   = static_cast<const int16_t*>(d_y2_[y_slot].host_ptr());
  auto* out_bf16     = static_cast<uint16_t*>(d_out_bf16_.host_ptr()) + size_t(c) * 256ULL * 2048ULL;

  constexpr float K3_NPU_DEQ_MULT = 256.0f * 0.0005972536f;

  parallel_for_rows(256, [&](int m0, int m1) {
    size_t b0 = size_t(m0) * 4096ULL, b1 = size_t(m1) * 4096ULL;
    flush_range(static_cast<char*>(d_y2_[y_slot].host_ptr()) + b0, b1 - b0);
  });
  _mm_mfence();

  parallel_for_rows(256, [&](int m0, int m1) {
    alignas(64) float y_buf[2048];
    for (int m = m0; m < m1; ++m) {
      const float rmult = x2_sc[m] * K3_NPU_DEQ_MULT;
      unpack_y_row_scaled(y2_p, m, w2_sc, rmult, y_buf);
      for (int blk = 0; blk < 2048; blk += 128) {
        fwht128_f32_avx512(y_buf + blk);
      }
      apply_sign_bits_2048(y_buf, w2_sv);
      uint16_t* dst = out_bf16 + size_t(m) * 2048ULL;
      for (int k = 0; k < 2048; k += 32) {
        __m512 lo = _mm512_loadu_ps(y_buf + k);
        __m512 hi = _mm512_loadu_ps(y_buf + k + 16);
        __m512bh packed = _mm512_cvtne2ps_pbh(hi, lo);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + k), reinterpret_cast<__m512i>(packed));
      }
      flush_range(dst, 4096ULL);
    }
  });
  _mm_sfence();
}

void FullBoxRoutedMoE::run_bg_routed() {
  auto t0 = std::chrono::steady_clock::now();
  const int nc = cur_n_chunks_;
  if (nc <= 0) return;

  // Invalidate CPU cache lines for GPU-written meta & x1_sc before CPU reads them!
  flush_range(d_meta_.host_ptr(), size_t(cur_n_uniq_) * 16384ULL);
  flush_range(d_x1_sc_.host_ptr(), size_t(nc) * 256ULL * 4ULL);
  _mm_mfence();

  // Phase A: Pipelined w1+w3 on XDNA2 || mid(c-1) on Zen 5!
  for (int c = 0; c < nc; ++c) {
    const int u = chunk_u_[c];
    const int ys = c & 1;
    hrx_buffer_ref_t x_ref{d_x1_.handle(), size_t(c) * 524288ULL, 524288ULL};
    hrx_buffer_ref_t w1_ref{d_w_slab_.handle(), size_t(u * 3 + 0) * 1572864ULL, 1572864ULL};
    hrx_buffer_ref_t w3_ref{d_w_slab_.handle(), size_t(u * 3 + 1) * 1572864ULL, 1572864ULL};
    hrx_buffer_ref_t r1[3] = {x_ref, w1_ref, d_y1_[ys].ref()};
    hrx_buffer_ref_t r3[3] = {x_ref, w3_ref, d_y3_[ys].ref()};
    ctx_->dispatch_npu(mod_k3_m256_, "k3_rdna24_m256_2048x2048", 1, 1, 1, r1, 3, nullptr, 0);
    ctx_->dispatch_npu(mod_k3_m256_, "k3_rdna24_m256_2048x2048", 1, 1, 1, r3, 3, nullptr, 0);
    if (c > 0) run_mid_chunk(c - 1, (c - 1) & 1);
    ctx_->sync_npu();
  }

  // Phase B: When nc >= 2, d_x2_[0] is ALREADY ready -> overlap w2(0) on XDNA2 with run_mid_chunk(nc-1)!
  if (nc == 1) {
    run_mid_chunk(0, 0);
  }
  for (int c = 0; c < nc; ++c) {
    const int u = chunk_u_[c];
    const int ys = c & 1;
    hrx_buffer_ref_t x2_ref{d_x2_.handle(), size_t(c) * 524288ULL, 524288ULL};
    hrx_buffer_ref_t w2_ref{d_w_slab_.handle(), size_t(u * 3 + 2) * 1572864ULL, 1572864ULL};
    hrx_buffer_ref_t r2[3] = {x2_ref, w2_ref, d_y2_[ys].ref()};
    ctx_->dispatch_npu(mod_k3_m256_, "k3_rdna24_m256_2048x2048", 1, 1, 1, r2, 3, nullptr, 0);
    if (c == 0 && nc >= 2) run_mid_chunk(nc - 1, (nc - 1) & 1);
    else if (c > 0)        run_post_chunk(c - 1, (c - 1) & 1);
    ctx_->sync_npu();
  }
  run_post_chunk(nc - 1, (nc - 1) & 1);

  total_npu_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  total_chunks_ += nc;
  ++total_calls_;
}

void FullBoxRoutedMoE::wait_and_scatter(const HrxBuffer& vha_out_bf16) {
  if (!ready_ || cur_n_chunks_ <= 0) return;
  auto t0 = std::chrono::steady_clock::now();
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return !job_inflight_; });
  }
  total_wait_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  hrx_buffer_ref_t sr[3] = {d_out_bf16_.ref(), d_slots_.ref(), vha_out_bf16.ref()};
  ctx_->dispatch(mod_gpu_, "fb_routed_scatter_out_m256", static_cast<uint32_t>(cur_n_chunks_), 256, 1, sr, 3);
}

}  // namespace htr
