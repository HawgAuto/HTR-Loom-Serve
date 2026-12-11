#include "hrx_ctx.hpp"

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
  float f = 0; std::memcpy(&f, &u, 4); return f;
}
static float f16_to_f32(uint16_t h) {
  uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
  uint32_t f = (e == 0) ? 0 : ((s << 31) | ((e - 15 + 127) << 23) | (m << 13));
  float out = 0; std::memcpy(&out, &f, 4); return out;
}
static uint32_t f32_bits(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }

int main() {
  using namespace htr;
  auto ctx = HrxContext::create({.enable_npu = false});
  auto mod = ctx.load_hsaco("build/ernie_ops_attn_helpers.hsaco");
  std::printf("=== Milestone 3D: HCA/DSA Attention-Helper .loom Kernels Parity Test ===\n");

  // 1) rmsnorm_noweight_bf16_512 (N=128 rows)
  {
    constexpr uint32_t N = 128, D = 512;
    auto bx = ctx.alloc_buffer(N * D * 2, true);
    std::vector<uint16_t> orig(N * D);
    for (size_t i = 0; i < orig.size(); ++i) orig[i] = f32_to_bf16(std::sin(0.017f * i) * 3.0f);
    std::memcpy(bx.host_ptr(), orig.data(), orig.size() * 2);
    uint32_t eps = f32_bits(1e-6f);
    hrx_buffer_ref_t refs[1] = {bx.ref()};
    ctx.dispatch(mod, "rmsnorm_noweight_bf16_512", N, 1, 1, refs, 1, &eps, 4);
    ctx.sync();
    const auto* got = static_cast<const uint16_t*>(bx.host_ptr());
    float max_err = 0.0f;
    for (uint32_t r = 0; r < N; ++r) {
      float ss = 0.0f;
      for (uint32_t d = 0; d < D; ++d) { float v = bf16_to_f32(orig[r * D + d]); ss += v * v; }
      float inv = 1.0f / std::sqrt(ss / D + 1e-6f);
      for (uint32_t d = 0; d < D; ++d)
        max_err = std::max(max_err, std::fabs(bf16_to_f32(orig[r * D + d]) * inv - bf16_to_f32(got[r * D + d])));
    }
    std::printf("[rmsnorm_nw_512] max_err=%.3e -> %s\n", max_err, max_err < 2e-2f ? "PASS" : "FAIL");
    if (max_err >= 2e-2f) return 1;
  }

  // 2) transpose_2d_blk ([T=4, G=8, D=4096 bf16 = 8192B] -> [8, 4, 4096])
  {
    constexpr uint32_t A = 4, B = 8, DB = 8192;
    auto bi = ctx.alloc_buffer(A * B * DB, true);
    auto bo = ctx.alloc_buffer(A * B * DB, true);
    auto* ip = static_cast<uint16_t*>(bi.host_ptr());
    for (size_t i = 0; i < A * B * (DB / 2); ++i) ip[i] = static_cast<uint16_t>(i & 0xFFFF);
    struct { int32_t a, b, db; } args{A, B, DB};
    hrx_buffer_ref_t refs[2] = {bi.ref(), bo.ref()};
    ctx.dispatch(mod, "transpose_2d_blk", DB / 2048, B, A, refs, 2, &args, sizeof(args));
    ctx.sync();
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr());
    int mm = 0;
    for (uint32_t a = 0; a < A; ++a)
      for (uint32_t b = 0; b < B; ++b)
        for (uint32_t d = 0; d < DB / 2; ++d)
          if (op[(b * A + a) * (DB / 2) + d] != ip[(a * B + b) * (DB / 2) + d]) ++mm;
    std::printf("[transpose_2d  ] bit_mm=%d -> %s\n", mm, mm == 0 ? "PASS" : "FAIL");
    if (mm != 0) return 1;
  }

  // 3) dsa_split_q_bf16 & dsa_concat_q_abs_f16 (N=64 rows)
  {
    constexpr uint32_t N = 64;
    auto bq = ctx.alloc_buffer(N * 256 * 2, true);
    auto bn = ctx.alloc_buffer(N * 192 * 2, true);
    auto bp = ctx.alloc_buffer(N * 64 * 2, true);
    auto* qp = static_cast<uint16_t*>(bq.host_ptr());
    for (size_t i = 0; i < N * 256; ++i) qp[i] = f32_to_bf16(std::sin(0.013f * i) * 2.0f);
    hrx_buffer_ref_t rs[3] = {bq.ref(), bn.ref(), bp.ref()};
    ctx.dispatch(mod, "dsa_split_q_bf16", N, 1, 1, rs, 3);
    ctx.sync();
    const auto* np_ = static_cast<const uint16_t*>(bn.host_ptr());
    const auto* pp_ = static_cast<const uint16_t*>(bp.host_ptr());
    int mm = 0;
    for (uint32_t r = 0; r < N; ++r) {
      for (uint32_t i = 0; i < 192; ++i) if (np_[r * 192 + i] != qp[r * 256 + i]) ++mm;
      for (uint32_t i = 0; i < 64; ++i) if (pp_[r * 64 + i] != qp[r * 256 + 192 + i]) ++mm;
    }
    std::printf("[dsa_split_q   ] bit_mm=%d -> %s\n", mm, mm == 0 ? "PASS" : "FAIL");
    if (mm != 0) return 1;

    auto bna = ctx.alloc_buffer(N * 512 * 2, true);
    auto bo = ctx.alloc_buffer(N * 576 * 2, true);
    auto* nap = static_cast<uint16_t*>(bna.host_ptr());
    for (size_t i = 0; i < N * 512; ++i) nap[i] = f32_to_bf16(std::cos(0.011f * i) * 2.0f);
    hrx_buffer_ref_t rc[3] = {bna.ref(), bp.ref(), bo.ref()};
    ctx.dispatch(mod, "dsa_concat_q_abs_f16", N, 1, 1, rc, 3);
    ctx.sync();
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr());
    float max_err = 0.0f;
    for (uint32_t r = 0; r < N; ++r) {
      for (uint32_t i = 0; i < 512; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(nap[r * 512 + i]) - f16_to_f32(op[r * 576 + i])));
      for (uint32_t i = 0; i < 64; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(pp_[r * 64 + i]) - f16_to_f32(op[r * 576 + 512 + i])));
    }
    std::printf("[dsa_concat_f16] max_err=%.3e -> %s\n", max_err, max_err < 2e-3f ? "PASS" : "FAIL");
    if (max_err >= 2e-3f) return 1;
  }

  // 4) layernorm_128_bf16 (T=8)
  {
    constexpr uint32_t T = 8, D = 128;
    auto bx = ctx.alloc_buffer(T * D * 2, true);
    auto bw = ctx.alloc_buffer(D * 2, true);
    auto bb = ctx.alloc_buffer(D * 2, true);
    std::vector<uint16_t> orig(T * D);
    auto* wp = static_cast<uint16_t*>(bw.host_ptr());
    auto* bp = static_cast<uint16_t*>(bb.host_ptr());
    for (size_t i = 0; i < orig.size(); ++i) orig[i] = f32_to_bf16(std::sin(0.031f * i) * 2.5f + 0.7f);
    for (uint32_t d = 0; d < D; ++d) {
      wp[d] = f32_to_bf16(0.8f + 0.3f * std::cos(0.1f * d));
      bp[d] = f32_to_bf16(0.2f * std::sin(0.15f * d));
    }
    std::memcpy(bx.host_ptr(), orig.data(), orig.size() * 2);
    uint32_t eps = f32_bits(1e-6f);
    hrx_buffer_ref_t refs[3] = {bx.ref(), bw.ref(), bb.ref()};
    ctx.dispatch(mod, "layernorm_128_bf16", T, 1, 1, refs, 3, &eps, 4);
    ctx.sync();
    const auto* got = static_cast<const uint16_t*>(bx.host_ptr());
    float max_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      float mean = 0.0f, var = 0.0f;
      for (uint32_t d = 0; d < D; ++d) mean += bf16_to_f32(orig[t * D + d]);
      mean /= D;
      for (uint32_t d = 0; d < D; ++d) { float v = bf16_to_f32(orig[t * D + d]) - mean; var += v * v; }
      float inv = 1.0f / std::sqrt(var / D + 1e-6f);
      for (uint32_t d = 0; d < D; ++d) {
        float ref = (bf16_to_f32(orig[t * D + d]) - mean) * inv * bf16_to_f32(wp[d]) + bf16_to_f32(bp[d]);
        max_err = std::max(max_err, std::fabs(ref - bf16_to_f32(got[t * D + d])));
      }
    }
    std::printf("[layernorm_128 ] max_err=%.3e -> %s\n", max_err, max_err < 5e-3f ? "PASS" : "FAIL");
    if (max_err >= 3e-2f) return 1;
  }

  // 5) fwht128_nosu_bf16 (N=16 rows)
  {
    constexpr uint32_t N = 16;
    auto bx = ctx.alloc_buffer(N * 128 * 2, true);
    std::vector<uint16_t> orig(N * 128);
    for (size_t i = 0; i < orig.size(); ++i) orig[i] = f32_to_bf16(std::sin(0.029f * i) * 1.5f);
    std::memcpy(bx.host_ptr(), orig.data(), orig.size() * 2);
    hrx_buffer_ref_t refs[1] = {bx.ref()};
    ctx.dispatch(mod, "fwht128_nosu_bf16", N, 1, 1, refs, 1);
    ctx.sync();
    const auto* got = static_cast<const uint16_t*>(bx.host_ptr());
    float max_err = 0.0f;
    for (uint32_t r = 0; r < N; ++r) {
      float buf[128];
      for (int i = 0; i < 128; ++i) buf[i] = bf16_to_f32(orig[r * 128 + i]);
      for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; i += 2 * len)
          for (int j = 0; j < len; ++j) { float a = buf[i+j], b = buf[i+j+len]; buf[i+j]=a+b; buf[i+j+len]=a-b; }
      for (int i = 0; i < 128; ++i) {
        float ref = buf[i] / std::sqrt(128.0f); float e = std::fabs(ref - bf16_to_f32(got[r * 128 + i])); max_err = std::max(max_err, e / std::max(1.0f, std::fabs(ref)));
      }
    }
    std::printf("[fwht128_nosu  ] max_rel=%.3e -> %s\n", max_err, max_err < 5e-3f ? "PASS" : "FAIL");
    if (max_err >= 3e-2f) return 1;
  }

  std::printf("=== ALL MILESTONE 3D ATTENTION-HELPER KERNELS PASSED ===\n");
  return 0;
}
