#include "paths.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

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
  HrxModule mod_mt   = ctx.load_hsaco(htr::kernel_dir() + "/ernie_ops_bf16_mt.hsaco");
  HrxModule mod_am   = ctx.load_hsaco(htr::kernel_dir() + "/ernie_ops_attn_moe.hsaco");
  HrxModule mod_misc = ctx.load_hsaco(htr::kernel_dir() + "/ernie_ops_misc.hsaco");
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

  // 1) bf16_gemm_t8_f32 vs bf16_gemv_f32 on Router [1024, 4096], T=24 & T=6
  for (int T : {6, 24}) {
    const int M = 1024, K = 4096;
    HrxBuffer x = ctx.alloc_buffer(size_t(T) * K * 2);
    HrxBuffer w = ctx.alloc_buffer(size_t(M) * K * 2);
    HrxBuffer y1 = ctx.alloc_buffer(size_t(T) * M * 4);
    HrxBuffer y8 = ctx.alloc_buffer(size_t(T) * M * 4);
    auto* xp = static_cast<uint16_t*>(x.host_ptr());
    auto* wp = static_cast<uint16_t*>(w.host_ptr());
    for (int i = 0; i < T * K; ++i) xp[i] = f32_to_bf16(dist(rng));
    for (int i = 0; i < M * K; ++i) wp[i] = f32_to_bf16(dist(rng));
    struct { int32_t m, kb; } a1{M, K * 2};
    struct { int32_t T, m, kb; } a8{T, M, K * 2};
    hrx_buffer_ref_t r1[3] = {x.ref(), w.ref(), y1.ref()};
    hrx_buffer_ref_t r8[3] = {x.ref(), w.ref(), y8.ref()};
    ctx.dispatch(mod_am, "bf16_gemv_f32", M / 8, T, 1, r1, 3, &a1, sizeof(a1));
    ctx.dispatch(mod_mt, "bf16_gemm_t8_f32", M / 8, (T + 7) / 8, 1, r8, 3, &a8, sizeof(a8));
    ctx.sync();
    const auto* p1 = static_cast<const float*>(y1.host_ptr());
    const auto* p8 = static_cast<const float*>(y8.host_ptr());
    float me = 0;
    for (int i = 0; i < T * M; ++i) me = std::max(me, std::fabs(p1[i] - p8[i]));
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 40; ++it) ctx.dispatch(mod_am, "bf16_gemv_f32", M / 8, T, 1, r1, 3, &a1, sizeof(a1));
    ctx.sync();
    double u1 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 40.0;
    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 40; ++it) ctx.dispatch(mod_mt, "bf16_gemm_t8_f32", M / 8, (T + 7) / 8, 1, r8, 3, &a8, sizeof(a8));
    ctx.sync();
    double u8 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 40.0;
    std::printf("[Router T=%2d] max_err=%.6g | old=%.1f us -> t8=%.1f us (%.2fx!) %s\n",
                T, me, u1, u8, u1 / u8, me < 1e-4f ? "PASS" : "FAIL");
    if (me >= 1e-4f) return 1;
  }

  // 2) bf16_gemm_t8_bf16 vs bf16_gemv_bf16 on feature_proj [4096, 12288], T=6 & T=24
  for (int T : {6, 24}) {
    const int M = 4096, K = 12288;
    HrxBuffer x = ctx.alloc_buffer(size_t(T) * K * 2);
    HrxBuffer w = ctx.alloc_buffer(size_t(M) * K * 2);
    HrxBuffer y1 = ctx.alloc_buffer(size_t(T) * M * 2);
    HrxBuffer y8 = ctx.alloc_buffer(size_t(T) * M * 2);
    auto* xp = static_cast<uint16_t*>(x.host_ptr());
    auto* wp = static_cast<uint16_t*>(w.host_ptr());
    for (int i = 0; i < T * K; ++i) xp[i] = f32_to_bf16(dist(rng));
    for (size_t i = 0; i < size_t(M) * K; ++i) wp[i] = f32_to_bf16(dist(rng));
    struct { int32_t m, kb; } a1{M, K * 2};
    struct { int32_t T, m, kb; } a8{T, M, K * 2};
    hrx_buffer_ref_t r1[3] = {x.ref(), w.ref(), y1.ref()};
    hrx_buffer_ref_t r8[3] = {x.ref(), w.ref(), y8.ref()};
    ctx.dispatch(mod_am, "bf16_gemv_bf16", M / 8, T, 1, r1, 3, &a1, sizeof(a1));
    ctx.dispatch(mod_mt, "bf16_gemm_t8_bf16", M / 8, (T + 7) / 8, 1, r8, 3, &a8, sizeof(a8));
    ctx.sync();
    const auto* p1 = static_cast<const uint16_t*>(y1.host_ptr());
    const auto* p8 = static_cast<const uint16_t*>(y8.host_ptr());
    float me = 0;
    for (int i = 0; i < T * M; ++i) me = std::max(me, std::fabs(bf16_to_f32(p1[i]) - bf16_to_f32(p8[i])));
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 10; ++it) ctx.dispatch(mod_mt, "bf16_gemm_t8_bf16", M / 8, (T + 7) / 8, 1, r8, 3, &a8, sizeof(a8));
    ctx.sync();
    double u8 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10.0;
    std::printf("[FeatProj T=%2d] max_err=%.6g | t8=%.1f us %s\n", T, me, u8, me < 0.05f ? "PASS" : "FAIL");
    if (me >= 0.05f) return 1;
  }

  // 3) dsa_batched_bf16_gemm_t8 vs dsa_batched_bf16_gemv on W_UV [64, 256, 512], T=24
  {
    const int T = 24, H = 64, M = 256, K = 512;
    HrxBuffer x = ctx.alloc_buffer(size_t(T) * H * K * 2);
    HrxBuffer w = ctx.alloc_buffer(size_t(H) * M * K * 2);
    HrxBuffer y1 = ctx.alloc_buffer(size_t(T) * H * M * 2);
    HrxBuffer y8 = ctx.alloc_buffer(size_t(T) * H * M * 2);
    auto* xp = static_cast<uint16_t*>(x.host_ptr());
    auto* wp = static_cast<uint16_t*>(w.host_ptr());
    for (size_t i = 0; i < size_t(T) * H * K; ++i) xp[i] = f32_to_bf16(dist(rng));
    for (size_t i = 0; i < size_t(H) * M * K; ++i) wp[i] = f32_to_bf16(dist(rng));
    struct { int32_t H, M, kb; } a1{H, M, K * 2};
    struct { int32_t T, H, M, kb; } a8{T, H, M, K * 2};
    hrx_buffer_ref_t r1[3] = {x.ref(), w.ref(), y1.ref()};
    hrx_buffer_ref_t r8[3] = {x.ref(), w.ref(), y8.ref()};
    ctx.dispatch(mod_misc, "dsa_batched_bf16_gemv", M / 8, H, T, r1, 3, &a1, sizeof(a1));
    ctx.dispatch(mod_mt, "dsa_batched_bf16_gemm_t8", M / 8, H, (T + 7) / 8, r8, 3, &a8, sizeof(a8));
    ctx.sync();
    const auto* p1 = static_cast<const uint16_t*>(y1.host_ptr());
    const auto* p8 = static_cast<const uint16_t*>(y8.host_ptr());
    int mm = 0;
    for (size_t i = 0; i < size_t(T) * H * M; ++i) if (p1[i] != p8[i]) ++mm;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) ctx.dispatch(mod_misc, "dsa_batched_bf16_gemv", M / 8, H, T, r1, 3, &a1, sizeof(a1));
    ctx.sync();
    double u1 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) ctx.dispatch(mod_mt, "dsa_batched_bf16_gemm_t8", M / 8, H, (T + 7) / 8, r8, 3, &a8, sizeof(a8));
    ctx.sync();
    double u8 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    std::printf("[DSA W_UV T=24] bit_mm=%d | old=%.1f us -> t8=%.1f us (%.2fx!) %s\n",
                mm, u1, u8, u1 / u8, mm == 0 ? "PASS (BIT-EXACT)" : "FAIL");
    if (mm != 0) return 1;
  }
  return 0;
}
