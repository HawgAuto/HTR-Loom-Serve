#include "paths.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ernie55_kv.hpp"
#include "hrx_ctx.hpp"

using namespace htr;

static uint16_t f32_to_bf16(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f; std::memcpy(&f, &u, 4); return f;
}

int main() {
  HrxContext ctx = HrxContext::create();
  HrxModule mod = ctx.load_hsaco(htr::kernel_dir() + "/htr_k5_prod.hsaco");
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  // Test 1: K=5 w32soa4 GEMV vs WMMA at T=6, M=1024, N=4096
  {
    const int T = 6, M = 1024, N = 4096;
    HrxBuffer x = ctx.alloc_buffer(size_t(T) * N * 2);
    HrxBuffer xt = ctx.alloc_buffer(size_t(T) * N * 2);
    HrxBuffer qw = ctx.alloc_buffer(size_t(M / 16) * (N / 16) * 40 * 4);
    HrxBuffer sc = ctx.alloc_buffer(size_t(M) * 2);
    HrxBuffer su = ctx.alloc_buffer(size_t(N / 8));
    HrxBuffer sv = ctx.alloc_buffer(size_t(M / 8));
    HrxBuffer y_gemv = ctx.alloc_buffer(size_t(T) * M * 2);
    HrxBuffer y_wmma = ctx.alloc_buffer(size_t(T) * M * 2);

    auto* xp = static_cast<uint16_t*>(x.host_ptr());
    for (int i = 0; i < T * N; ++i) xp[i] = f32_to_bf16(dist(rng));
    auto* qp = static_cast<uint32_t*>(qw.host_ptr());
    for (size_t i = 0; i < size_t(M / 16) * (N / 16) * 40; ++i) qp[i] = rng();
    auto* sp = static_cast<uint16_t*>(sc.host_ptr());
    for (int i = 0; i < M; ++i) sp[i] = 0x3400; // 0.25 in F16
    auto* sup = static_cast<uint8_t*>(su.host_ptr());
    for (int i = 0; i < N / 8; ++i) sup[i] = static_cast<uint8_t>(rng());
    auto* svp = static_cast<uint8_t*>(sv.host_ptr());
    for (int i = 0; i < M / 8; ++i) svp[i] = static_cast<uint8_t>(rng());

    int32_t n_arg = N;
    hrx_buffer_ref_t pr[3] = {x.ref(), su.ref(), xt.ref()};
    ctx.dispatch(mod, "htr_fwht128_su_bf16_to_f16", N / 128, T, 1, pr, 3, &n_arg, 4);

    struct { int32_t M, N, add; } ga{M, N, 0};
    hrx_buffer_ref_t gr[5] = {qw.ref(), xt.ref(), sc.ref(), sv.ref(), y_gemv.ref()};
    ctx.dispatch(mod, "htr_k5_gemv_w32soa4_bf16", M / 128, T, 1, gr, 5, &ga, sizeof(ga));

    struct { int32_t T, M, K, add; } wa{T, M, N, 0};
    hrx_buffer_ref_t wr[5] = {xt.ref(), qw.ref(), sc.ref(), sv.ref(), y_wmma.ref()};
    ctx.dispatch(mod, "htr_k5_wmma_prefill_w32soa4_bf16", M / 128, 1, 1, wr, 5, &wa, sizeof(wa));
    ctx.sync();

    const auto* a = static_cast<const uint16_t*>(y_gemv.host_ptr());
    const auto* b = static_cast<const uint16_t*>(y_wmma.host_ptr());
    for (int t = 0; t < T; ++t) {
      double dot = 0, na = 0, nb = 0; float me = 0;
      for (int m = 0; m < M; ++m) {
        float fa = bf16_to_f32(a[t * M + m]), fb = bf16_to_f32(b[t * M + m]);
        dot += fa * fb; na += fa * fa; nb += fb * fb;
        me = std::max(me, std::fabs(fa - fb));
      }
      std::printf("[K5 T=6 row %d] cos=%.6f max_err=%.5f\n", t, dot / (std::sqrt(na * nb) + 1e-12), me);
    }
  }

  // Test 2: 8-group wo_a w32soa4 GEMV vs WMMA at T=6, G=8, M=1024, N=4096
  {
    const int T = 6, G = 8, M = 1024, N = 4096;
    HrxBuffer x = ctx.alloc_buffer(size_t(T) * G * N * 2);
    HrxBuffer xt = ctx.alloc_buffer(size_t(T) * G * N * 2);
    HrxBuffer qw = ctx.alloc_buffer(size_t(G) * (M / 16) * (N / 16) * 40 * 4);
    HrxBuffer sc = ctx.alloc_buffer(size_t(G) * M * 2);
    HrxBuffer su = ctx.alloc_buffer(size_t(G) * (N / 8));
    HrxBuffer sv = ctx.alloc_buffer(size_t(G) * (M / 8));
    HrxBuffer y_gemv = ctx.alloc_buffer(size_t(T) * G * M * 2);
    HrxBuffer y_wmma = ctx.alloc_buffer(size_t(T) * G * M * 2);

    auto* xp = static_cast<uint16_t*>(x.host_ptr());
    for (size_t i = 0; i < size_t(T) * G * N; ++i) xp[i] = f32_to_bf16(dist(rng));
    auto* qp = static_cast<uint32_t*>(qw.host_ptr());
    for (size_t i = 0; i < size_t(G) * (M / 16) * (N / 16) * 40; ++i) qp[i] = rng();
    auto* sp = static_cast<uint16_t*>(sc.host_ptr());
    for (size_t i = 0; i < size_t(G) * M; ++i) sp[i] = 0x3400;
    auto* sup = static_cast<uint8_t*>(su.host_ptr());
    for (size_t i = 0; i < size_t(G) * (N / 8); ++i) sup[i] = static_cast<uint8_t>(rng());
    auto* svp = static_cast<uint8_t*>(sv.host_ptr());
    for (size_t i = 0; i < size_t(G) * (M / 8); ++i) svp[i] = static_cast<uint8_t>(rng());

    struct { int32_t G, N; } f8a{G, N};
    hrx_buffer_ref_t f8r[3] = {x.ref(), su.ref(), xt.ref()};
    ctx.dispatch(mod, "htr_fwht128_su_8g_bf16_to_f16", N / 128, G, T, f8r, 3, &f8a, sizeof(f8a));

    struct { int32_t G, M, N, add; } g8a{G, M, N, 0};
    hrx_buffer_ref_t g8r[5] = {qw.ref(), xt.ref(), sc.ref(), sv.ref(), y_gemv.ref()};
    ctx.dispatch(mod, "htr_k5_woa_8g_w32soa4_bf16", M / 128, G, T, g8r, 5, &g8a, sizeof(g8a));

    struct { int32_t T, G, M, K, add; } w8a{T, G, M, N, 0};
    hrx_buffer_ref_t w8r[5] = {xt.ref(), qw.ref(), sc.ref(), sv.ref(), y_wmma.ref()};
    ctx.dispatch(mod, "htr_k5_woa_8g_wmma_w32soa4_bf16", M / 128, 1, G, w8r, 5, &w8a, sizeof(w8a));
    ctx.sync();

    const auto* a = static_cast<const uint16_t*>(y_gemv.host_ptr());
    const auto* b = static_cast<const uint16_t*>(y_wmma.host_ptr());
    for (int t = 0; t < T; ++t) {
      double dot = 0, na = 0, nb = 0; float me = 0;
      for (int m = 0; m < G * M; ++m) {
        float fa = bf16_to_f32(a[t * G * M + m]), fb = bf16_to_f32(b[t * G * M + m]);
        dot += fa * fb; na += fa * fa; nb += fb * fb;
        me = std::max(me, std::fabs(fa - fb));
      }
      std::printf("[WOA8G T=6 row %d] cos=%.6f max_err=%.5f\n", t, dot / (std::sqrt(na * nb) + 1e-12), me);
    }
  }
  return 0;
}
