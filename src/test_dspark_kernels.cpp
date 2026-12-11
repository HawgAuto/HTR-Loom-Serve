#include "paths.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "hrx_ctx.hpp"

using namespace htr;

static uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + r) >> 16);
}
static float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static float ref_multimax(float x, const float r[4], const float t[4]) {
  float a = std::max(r[0] - x, 0.0f);
  float b = std::max(x - r[1], 0.0f);
  float c = std::max(r[2] - x, 0.0f);
  float d = std::max(x - r[3], 0.0f);
  return x + t[0] * a + t[1] * b + t[2] * c * c + t[3] * d * d;
}

int main() {
  HrxContext ctx = HrxContext::create();
  HrxModule mod_ds = ctx.load_hsaco(htr::kernel_dir() + "/ernie_ops_dspark.hsaco");
  HrxModule mod_misc = ctx.load_hsaco(htr::kernel_dir() + "/ernie_ops_misc.hsaco");

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // 1) mhc_mean4_into_cat3_bf16
  {
    const int T = 6;
    HrxBuffer res = ctx.alloc_buffer(size_t(T) * 4 * 4096 * 2);
    HrxBuffer cat3 = ctx.alloc_buffer(size_t(T) * 3 * 4096 * 2);
    auto* rp = static_cast<uint16_t*>(res.host_ptr());
    for (int i = 0; i < T * 4 * 4096; ++i) rp[i] = f32_to_bf16(dist(rng));
    std::memset(cat3.host_ptr(), 0, size_t(T) * 3 * 4096 * 2);
    for (int slot = 0; slot < 3; ++slot) {
      hrx_buffer_ref_t refs[2] = {res.ref(), cat3.ref()};
      int32_t s = slot;
      ctx.dispatch(mod_ds, "mhc_mean4_into_cat3_bf16", 8, static_cast<uint32_t>(T), 1, refs, 2, &s, 4);
    }
    ctx.sync();
    const auto* cp = static_cast<const uint16_t*>(cat3.host_ptr());
    float max_err = 0.0f;
    for (int t = 0; t < T; ++t) {
      for (int d = 0; d < 4096; ++d) {
        float m = 0.25f * (bf16_to_f32(rp[(t * 4 + 0) * 4096 + d]) +
                           bf16_to_f32(rp[(t * 4 + 1) * 4096 + d]) +
                           bf16_to_f32(rp[(t * 4 + 2) * 4096 + d]) +
                           bf16_to_f32(rp[(t * 4 + 3) * 4096 + d]));
        float ref = bf16_to_f32(f32_to_bf16(m));
        for (int s = 0; s < 3; ++s) {
          float got = bf16_to_f32(cp[(t * 3 + s) * 4096 + d]);
          max_err = std::max(max_err, std::fabs(got - ref));
        }
      }
    }
    std::printf("[TEST 1] mhc_mean4_into_cat3_bf16: max_err=%.6g %s\n", max_err, max_err == 0.0f ? "PASS (BIT-EXACT)" : "FAIL");
    if (max_err > 1e-4f) return 1;
  }

  // 2) bf16_gemv_nt_bf16 on feature_projection [4096, 12288] (100.66 MB!)
  {
    const int T = 1, M = 4096, K = 12288;
    HrxBuffer x = ctx.alloc_buffer(size_t(T) * K * 2);
    HrxBuffer w = ctx.alloc_buffer(size_t(M) * K * 2);
    HrxBuffer y = ctx.alloc_buffer(size_t(T) * M * 2);
    auto* xp = static_cast<uint16_t*>(x.host_ptr());
    auto* wp = static_cast<uint16_t*>(w.host_ptr());
    for (int i = 0; i < T * K; ++i) xp[i] = f32_to_bf16(dist(rng) * 0.05f);
    for (int i = 0; i < M * K; ++i) wp[i] = f32_to_bf16(dist(rng) * 0.05f);
    struct { int32_t m, kb; } args{M, K * 2};
    hrx_buffer_ref_t refs[3] = {x.ref(), w.ref(), y.ref()};
    ctx.dispatch(mod_ds, "bf16_gemv_nt_bf16", M / 8, T, 1, refs, 3, &args, sizeof(args));
    ctx.sync();
    const auto* yp = static_cast<const uint16_t*>(y.host_ptr());
    float max_err = 0.0f;
    for (int m = 0; m < 64; ++m) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) acc += bf16_to_f32(xp[k]) * bf16_to_f32(wp[size_t(m) * K + k]);
      max_err = std::max(max_err, std::fabs(bf16_to_f32(yp[m]) - acc));
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it)
      ctx.dispatch(mod_ds, "bf16_gemv_nt_bf16", M / 8, T, 1, refs, 3, &args, sizeof(args));
    ctx.sync();
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    double gbs = (double(M) * K * 2.0) / (us * 1e3);
    std::printf("[TEST 2] bf16_gemv_nt_bf16 [4096,12288] T=1: max_err=%.6g | %.1f us (%.1f GB/s) %s\n",
                max_err, us, gbs, max_err < 0.05f ? "PASS" : "FAIL");
    if (max_err >= 0.05f) return 1;
  }

  // 3) dspark_markov_bias_multimax_argmax_s1 + argmax_f32_stage2 on [201216, 256] (103.02 MB!)
  {
    const int V = 201216, R = 256, GX = 786;
    HrxBuffer ptok = ctx.alloc_buffer(32);
    HrxBuffer w1 = ctx.alloc_buffer(size_t(V) * R * 2);
    HrxBuffer w2 = ctx.alloc_buffer(size_t(V) * R * 2);
    HrxBuffer base = ctx.alloc_buffer(size_t(V) * 2);
    HrxBuffer ranges = ctx.alloc_buffer(16);
    HrxBuffer ts = ctx.alloc_buffer(16);
    HrxBuffer pv = ctx.alloc_buffer(size_t(GX) * 4);
    HrxBuffer pi = ctx.alloc_buffer(size_t(GX) * 4);
    HrxBuffer out = ctx.alloc_buffer(32);

    static_cast<int32_t*>(ptok.host_ptr())[0] = 12345;
    static_cast<int32_t*>(ptok.host_ptr())[1] = 77777;
    auto* w1p = static_cast<uint16_t*>(w1.host_ptr());
    auto* w2p = static_cast<uint16_t*>(w2.host_ptr());
    auto* bp = static_cast<uint16_t*>(base.host_ptr());
    for (int k = 0; k < R; ++k) w1p[size_t(77777) * R + k] = f32_to_bf16(dist(rng) * 0.2f);
    for (size_t i = 0; i < size_t(V) * R; ++i) w2p[i] = f32_to_bf16(((i * 2654435761u) & 255) * 0.001f - 0.128f);
    for (int v = 0; v < V; ++v) bp[v] = f32_to_bf16(dist(rng) * 3.0f);
    // Inject a clear winner at v = 135791
    bp[135791] = f32_to_bf16(18.5f);
    float r_arr[4] = {-10.0f, 10.0f, -20.0f, 20.0f};
    float t_arr[4] = {0.1f, -0.1f, 0.01f, -0.01f};
    std::memcpy(ranges.host_ptr(), r_arr, 16);
    std::memcpy(ts.host_ptr(), t_arr, 16);

    int32_t tok_slot = 1;
    hrx_buffer_ref_t refs[8] = {ptok.ref(), w1.ref(), w2.ref(), base.ref(), ranges.ref(), ts.ref(), pv.ref(), pi.ref()};
    ctx.dispatch(mod_ds, "dspark_markov_bias_multimax_argmax_s1", GX, 1, 1, refs, 8, &tok_slot, 4);
    int32_t gx = GX;
    hrx_buffer_ref_t s2[3] = {pv.ref(), pi.ref(), {out.handle(), 8, 4}};
    ctx.dispatch(mod_misc, "argmax_f32_stage2", 1, 1, 1, s2, 3, &gx, 4);
    ctx.sync();

    int got_tok = static_cast<const int32_t*>(out.host_ptr())[2];
    // CPU reference
    float best_v = -1e38f;
    int best_i = -1;
    for (int v = 0; v < V; ++v) {
      float dot = 0.0f;
      for (int k = 0; k < R; ++k) dot += bf16_to_f32(w1p[size_t(77777) * R + k]) * bf16_to_f32(w2p[size_t(v) * R + k]);
      float y = ref_multimax(bf16_to_f32(bp[v]) + dot, r_arr, t_arr);
      if (y > best_v) { best_v = y; best_i = v; }
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
      ctx.dispatch(mod_ds, "dspark_markov_bias_multimax_argmax_s1", GX, 1, 1, refs, 8, &tok_slot, 4);
      ctx.dispatch(mod_misc, "argmax_f32_stage2", 1, 1, 1, s2, 3, &gx, 4);
    }
    ctx.sync();
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    double gbs = (double(V) * R * 2.0 + double(V) * 2.0) / (us * 1e3);
    std::printf("[TEST 3] dspark_markov_bias_multimax_argmax_s1 [201216,256]: got=%d ref=%d | %.1f us (%.1f GB/s) %s\n",
                got_tok, best_i, us, gbs, got_tok == best_i ? "PASS (EXACT)" : "FAIL");
    if (got_tok != best_i) return 1;
  }

  // 4) dspark_markov_q4_multimax_argmax_s1 (28.98 MiB MALL-resident g=32 INT4!)
  {
    const int V = 201216, R = 256, GX = 786;
    HrxBuffer ptok = ctx.alloc_buffer(32);
    HrxBuffer w1 = ctx.alloc_buffer(size_t(V) * R * 2);
    HrxBuffer w2q = ctx.alloc_buffer(size_t(V) * 32 * 4);
    HrxBuffer w2s = ctx.alloc_buffer(size_t(V) * 8 * 2);
    HrxBuffer base = ctx.alloc_buffer(size_t(V) * 2);
    HrxBuffer ranges = ctx.alloc_buffer(16);
    HrxBuffer ts = ctx.alloc_buffer(16);
    HrxBuffer pv = ctx.alloc_buffer(size_t(GX) * 4);
    HrxBuffer pi = ctx.alloc_buffer(size_t(GX) * 4);
    HrxBuffer out = ctx.alloc_buffer(32);

    static_cast<int32_t*>(ptok.host_ptr())[1] = 77777;
    auto* w1p = static_cast<uint16_t*>(w1.host_ptr());
    auto* qp  = static_cast<uint32_t*>(w2q.host_ptr());
    auto* sp  = static_cast<uint16_t*>(w2s.host_ptr());
    auto* bp  = static_cast<uint16_t*>(base.host_ptr());
    for (int k = 0; k < R; ++k) w1p[size_t(77777) * R + k] = f32_to_bf16(dist(rng) * 0.2f);
    // Pack deterministic g=32 INT4 weights (biased +8 in [1..15]) + F16 scale = 0.015625 (0x2400)
    for (size_t i = 0; i < size_t(V) * 32; ++i) qp[i] = 0x97A6B5C4u ^ static_cast<uint32_t>((i * 2654435761u) & 0x77777777u);
    for (size_t i = 0; i < size_t(V) * 8; ++i) sp[i] = 0x2400u;  // exact 2^-6 = 0.015625 in IEEE F16!
    for (int v = 0; v < V; ++v) bp[v] = f32_to_bf16(dist(rng) * 3.0f);
    bp[154321] = f32_to_bf16(17.5f);
    float r_arr[4] = {-10.0f, 10.0f, -20.0f, 20.0f};
    float t_arr[4] = {0.1f, -0.1f, 0.01f, -0.01f};
    std::memcpy(ranges.host_ptr(), r_arr, 16);
    std::memcpy(ts.host_ptr(), t_arr, 16);

    int32_t tok_slot = 1;
    hrx_buffer_ref_t refs[9] = {ptok.ref(), w1.ref(), w2q.ref(), w2s.ref(), base.ref(), ranges.ref(), ts.ref(), pv.ref(), pi.ref()};
    ctx.dispatch(mod_ds, "dspark_markov_q4_multimax_argmax_s1", GX, 1, 1, refs, 9, &tok_slot, 4);
    int32_t gx = GX;
    hrx_buffer_ref_t s2[3] = {pv.ref(), pi.ref(), {out.handle(), 8, 4}};
    ctx.dispatch(mod_misc, "argmax_f32_stage2", 1, 1, 1, s2, 3, &gx, 4);
    ctx.sync();

    int got_tok = static_cast<const int32_t*>(out.host_ptr())[2];
    float best_v = -1e38f;
    int best_i = -1;
    for (int v = 0; v < V; ++v) {
      float dot = 0.0f;
      for (int l = 0; l < 32; ++l) {
        uint32_t pk = qp[size_t(v) * 32 + l];
        float sdot = 0.0f;
        for (int j = 0; j < 8; ++j) {
          int q = static_cast<int>((pk >> (4 * j)) & 15u) - 8;
          sdot += static_cast<float>(q) * bf16_to_f32(w1p[size_t(77777) * R + l * 8 + j]);
        }
        dot += sdot * 0.015625f;
      }
      float y = ref_multimax(bf16_to_f32(bp[v]) + dot, r_arr, t_arr);
      if (y > best_v) { best_v = y; best_i = v; }
    }
    // Warm MALL (5 steps back-to-back like real DSpark K=5!)
    for (int it = 0; it < 5; ++it) {
      ctx.dispatch(mod_ds, "dspark_markov_q4_multimax_argmax_s1", GX, 1, 1, refs, 9, &tok_slot, 4);
      ctx.dispatch(mod_misc, "argmax_f32_stage2", 1, 1, 1, s2, 3, &gx, 4);
    }
    ctx.sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
      ctx.dispatch(mod_ds, "dspark_markov_q4_multimax_argmax_s1", GX, 1, 1, refs, 9, &tok_slot, 4);
      ctx.dispatch(mod_misc, "argmax_f32_stage2", 1, 1, 1, s2, 3, &gx, 4);
    }
    ctx.sync();
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    double gbs = (double(V) * (128 + 16 + 2)) / (us * 1e3);
    std::printf("[TEST 4] dspark_markov_q4_multimax_argmax_s1 (28.98MiB MALL): got=%d ref=%d | %.1f us (%.1f GB/s, 5x=%.2f ms!) %s\n",
                got_tok, best_i, us, gbs, us * 5.0 / 1000.0, got_tok == best_i ? "PASS (EXACT)" : "FAIL");
    if (got_tok != best_i) return 1;
  }
  return 0;
}
