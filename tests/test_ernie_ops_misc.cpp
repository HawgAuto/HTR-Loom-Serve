#include "hrx_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint16_t f32_to_bf16(float f) {
  uint32_t u = 0; std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0; std::memcpy(&f, &u, 4);
  return f;
}
static float f16_to_f32(uint16_t h) {
  uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
  uint32_t f = 0;
  if (e == 0) {
    if (m != 0) {
      int exp = -14;
      while ((m & 1024u) == 0) { m <<= 1; --exp; }
      m &= 1023u;
      f = (s << 31) | ((exp + 127) << 23) | (m << 13);
    }
  } else if (e == 31) {
    f = (s << 31) | (255u << 23) | (m << 13);
  } else {
    f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
  }
  float out = 0; std::memcpy(&out, &f, 4); return out;
}

int main() {
  using namespace htr;
  auto ctx = HrxContext::create({.enable_npu = false});
  auto mod = ctx.load_hsaco("build/ernie_ops_misc.hsaco");
  std::printf("=== Milestone 3C: ERNIE-5.5 Misc Runtime .loom Kernels Parity Test ===\n");

  // 1) mhc_broadcast_4x_bf16 (T=4, H=4096)
  {
    constexpr uint32_t T = 4, H = 4096;
    auto bx = ctx.alloc_buffer(T * H * 2, true);
    auto bres = ctx.alloc_buffer(T * 4 * H * 2, true);
    auto bss = ctx.alloc_buffer(T * 4, true);
    auto* xp = static_cast<uint16_t*>(bx.host_ptr());
    for (uint32_t i = 0; i < T * H; ++i) xp[i] = f32_to_bf16(std::sin(0.017f * i) * 1.5f);
    hrx_buffer_ref_t refs[3] = {bx.ref(), bres.ref(), bss.ref()};
    ctx.dispatch(mod, "mhc_broadcast_4x_bf16", T, 1, 1, refs, 3);
    ctx.sync();
    const auto* rp = static_cast<const uint16_t*>(bres.host_ptr());
    const auto* sp = static_cast<const float*>(bss.host_ptr());
    int mm = 0;
    float ss_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      double ss = 0.0;
      for (uint32_t h = 0; h < H; ++h) {
        uint16_t v = xp[t * H + h];
        float fv = bf16_to_f32(v);
        ss += double(fv) * double(fv);
        for (uint32_t s = 0; s < 4; ++s)
          if (rp[(t * 4 + s) * H + h] != v) ++mm;
      }
      ss_err = std::max(ss_err, std::fabs(float(4.0 * ss) - sp[t]));
    }
    std::printf("[mhc_bcast_4x  ] bit_mm=%d ss_err=%.3e -> %s\n", mm, ss_err, (mm == 0 && ss_err < 1e-2f) ? "PASS" : "FAIL");
    if (mm != 0 || ss_err >= 1e-2f) return 1;
  }

  // 2) dsa_batched_bf16_gemv (W_UK shape: T=2, H=64, M=512, K=192)
  {
    constexpr uint32_t T = 2, H = 64, M = 512, K = 192;
    auto bx = ctx.alloc_buffer(T * H * K * 2, true);
    auto bw = ctx.alloc_buffer(H * M * K * 2, true);
    auto bo = ctx.alloc_buffer(T * H * M * 2, true);
    auto* xp = static_cast<uint16_t*>(bx.host_ptr());
    auto* wp = static_cast<uint16_t*>(bw.host_ptr());
    for (uint32_t i = 0; i < T * H * K; ++i) xp[i] = f32_to_bf16(std::sin(0.023f * i) * 0.5f);
    for (uint32_t i = 0; i < H * M * K; ++i) wp[i] = f32_to_bf16(std::cos(0.011f * i) * 0.5f);
    struct { int32_t H_dim, M_dim, K_bytes; } args{H, M, K * 2};
    hrx_buffer_ref_t refs[3] = {bx.ref(), bw.ref(), bo.ref()};
    ctx.dispatch(mod, "dsa_batched_bf16_gemv", M / 8, H, T, refs, 3, &args, sizeof(args));
    ctx.sync();
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr());
    float max_err = 0.0f, max_rel = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < H; h += 7) {
        for (uint32_t m = 0; m < M; m += 13) {
          float acc = 0.0f;
          for (uint32_t k = 0; k < K; ++k)
            acc += bf16_to_f32(xp[(t * H + h) * K + k]) * bf16_to_f32(wp[(h * M + m) * K + k]);
          float err = std::fabs(acc - bf16_to_f32(op[(t * H + h) * M + m]));
          max_err = std::max(max_err, err);
          max_rel = std::max(max_rel, err / std::max(1.0f, std::fabs(acc)));
        }
      }
    }
    std::printf("[dsa_bat_gemv  ] max_err=%.3e max_rel=%.3e -> %s\n", max_err, max_rel, max_rel < 8e-3f ? "PASS" : "FAIL");
    if (max_rel >= 8e-3f) return 1;
  }

  // 3) moe_weighted_reduce_topk10_bf16 (T=4, topk=10, D=2048)
  {
    constexpr uint32_t T = 4, K = 10, D = 2048;
    auto be = ctx.alloc_buffer(T * K * D * 2, true);
    auto bw = ctx.alloc_buffer(T * K * 4, true);
    auto bo = ctx.alloc_buffer(T * D * 2, true);
    auto* ep = static_cast<uint16_t*>(be.host_ptr());
    auto* wp = static_cast<float*>(bw.host_ptr());
    for (uint32_t i = 0; i < T * K * D; ++i) ep[i] = f32_to_bf16(std::sin(0.019f * i) * 1.2f);
    for (uint32_t i = 0; i < T * K; ++i) wp[i] = 0.25f + 0.05f * (i % K);
    hrx_buffer_ref_t refs[3] = {be.ref(), bw.ref(), bo.ref()};
    ctx.dispatch(mod, "moe_weighted_reduce_topk10_bf16", T, 1, 1, refs, 3);
    ctx.sync();
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr());
    float max_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (uint32_t r = 0; r < K; ++r) acc += wp[t * K + r] * bf16_to_f32(ep[(t * K + r) * D + d]);
        max_err = std::max(max_err, std::fabs(acc - bf16_to_f32(op[t * D + d])));
      }
    }
    std::printf("[moe_reduce_10 ] max_err=%.3e -> %s\n", max_err, max_err < 3e-2f ? "PASS" : "FAIL");
    if (max_err >= 3e-2f) return 1;
  }

  // 4) 2-stage argmax over V = 201216 (T=4)
  {
    constexpr uint32_t T = 4, V = 201216, GX = V / 256;
    auto bl = ctx.alloc_buffer(T * V * 4, true);
    auto bpv = ctx.alloc_buffer(T * GX * 4, true);
    auto bpi = ctx.alloc_buffer(T * GX * 4, true);
    auto bout = ctx.alloc_buffer(T * 4, true);
    auto* lp = static_cast<float*>(bl.host_ptr());
    int32_t expected[T] = {42, 100001, 201215, 77777};
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t v = 0; v < V; ++v) lp[t * V + v] = std::sin(0.013f * (v + t * 17)) * 5.0f;
      lp[t * V + expected[t]] = 19.75f;
    }
    struct { int32_t v_dim, gx_dim; } a1{V, GX};
    int32_t gx_arg = GX;
    hrx_buffer_ref_t r1[3] = {bl.ref(), bpv.ref(), bpi.ref()};
    hrx_buffer_ref_t r2[3] = {bpv.ref(), bpi.ref(), bout.ref()};
    ctx.dispatch(mod, "argmax_f32_stage1", GX, T, 1, r1, 3, &a1, sizeof(a1));
    ctx.dispatch(mod, "argmax_f32_stage2", T, 1, 1, r2, 3, &gx_arg, 4);
    ctx.sync();
    const auto* got = static_cast<const int32_t*>(bout.host_ptr());
    int mm = 0;
    for (uint32_t t = 0; t < T; ++t) if (got[t] != expected[t]) ++mm;
    std::printf("[argmax_201k   ] mismatches=%d (%d,%d,%d,%d) -> %s\n",
                mm, got[0], got[1], got[2], got[3], mm == 0 ? "PASS" : "FAIL");
    if (mm != 0) return 1;
  }

  // 5) bf16_to_f16_cast (N=65536)
  {
    constexpr uint32_t N = 65536;
    auto bi = ctx.alloc_buffer(N * 2, true);
    auto bo = ctx.alloc_buffer(N * 2, true);
    auto* ip = static_cast<uint16_t*>(bi.host_ptr());
    for (uint32_t i = 0; i < N; ++i) ip[i] = f32_to_bf16(std::sin(0.017f * i) * 3.0f);
    hrx_buffer_ref_t refs[2] = {bi.ref(), bo.ref()};
    ctx.dispatch(mod, "bf16_to_f16_cast", N / 2048, 1, 1, refs, 2);
    ctx.sync();
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr());
    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(ip[i]) - f16_to_f32(op[i])));
    std::printf("[bf16_to_f16   ] max_err=%.3e -> %s\n", max_err, max_err < 4e-3f ? "PASS" : "FAIL");
    if (max_err >= 4e-3f) return 1;
  }

  std::printf("=== ALL MILESTONE 3C MISC KERNELS PASSED ===\n");
  return 0;
}
