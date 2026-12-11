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
  uint32_t f;
  if (e == 0) {
    if (m == 0) f = s << 31;
    else {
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

static void cpu_fwht128(float* v) {
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += 2 * len) {
      for (int j = 0; j < len; ++j) {
        float a = v[i + j], b = v[i + j + len];
        v[i + j] = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
}

int main() {
  using namespace htr;
  auto ctx = HrxContext::create({.enable_npu = false});
  auto mod = ctx.load_hsaco("build/ernie_ops_glue.hsaco");
  std::printf("=== Milestone 3A: ERNIE-5.5 Glue .loom Kernels Parity Test ===\n");
  std::printf("Exports:");
  for (const auto& e : mod.list_exports()) std::printf(" %s", e.c_str());
  std::printf("\n");

  // 1) RMSNorm 512, 1024, 2048, 4096
  constexpr uint32_t T = 8;
  float eps = 1e-6f;
  uint32_t eps_u32 = 0; std::memcpy(&eps_u32, &eps, 4);
  for (uint32_t D : {512u, 1024u, 2048u, 4096u}) {
    auto bx = ctx.alloc_buffer(T * D * 2, true);
    auto bw = ctx.alloc_buffer(D * 2, true);
    auto bo = ctx.alloc_buffer(T * D * 2, true);
    auto* xp = static_cast<uint16_t*>(bx.host_ptr());
    auto* wp = static_cast<uint16_t*>(bw.host_ptr());
    for (uint32_t i = 0; i < T * D; ++i) xp[i] = f32_to_bf16(std::sin(0.017f * i) * 3.0f);
    for (uint32_t i = 0; i < D; ++i) wp[i] = f32_to_bf16(0.5f + 0.5f * std::cos(0.011f * i));
    hrx_buffer_ref_t refs[3] = {bx.ref(), bw.ref(), bo.ref()};
    ctx.dispatch(mod, "rmsnorm_bf16_" + std::to_string(D), T, 1, 1, refs, 3, &eps_u32, 4);
    ctx.sync();
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr());
    float max_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      double ss = 0;
      for (uint32_t d = 0; d < D; ++d) { double v = bf16_to_f32(xp[t * D + d]); ss += v * v; }
      double inv = 1.0 / std::sqrt(ss / D + eps);
      for (uint32_t d = 0; d < D; ++d) {
        float ref = static_cast<float>(bf16_to_f32(xp[t * D + d]) * inv * bf16_to_f32(wp[d]));
        max_err = std::max(max_err, std::fabs(ref - bf16_to_f32(op[t * D + d])));
      }
    }
    std::printf("[RMSNorm D=%4u] max_err=%.3e -> %s\n", D, max_err, max_err < 2e-2f ? "PASS" : "FAIL");
    if (max_err >= 2e-2f) return 1;
  }

  // 2) bf16_vec_add, sigmoid_mul_bf16, situ_and_mul_bf16
  constexpr uint32_t N = 4096 * 4;
  auto ba = ctx.alloc_buffer(N * 2, true);
  auto bb = ctx.alloc_buffer(N * 2, true);
  auto bo = ctx.alloc_buffer(N * 2, true);
  auto* ap = static_cast<uint16_t*>(ba.host_ptr());
  auto* bp = static_cast<uint16_t*>(bb.host_ptr());
  for (uint32_t i = 0; i < N; ++i) {
    ap[i] = f32_to_bf16(std::sin(0.013f * i) * 6.0f);
    bp[i] = f32_to_bf16(std::cos(0.019f * i) * 10.0f);
  }
  hrx_buffer_ref_t r3[3] = {ba.ref(), bb.ref(), bo.ref()};
  // vec_add
  ctx.dispatch(mod, "bf16_vec_add", N / 2048, 1, 1, r3, 3);
  ctx.sync();
  {
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr());
    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
      float ref = bf16_to_f32(ap[i]) + bf16_to_f32(bp[i]);
      max_err = std::max(max_err, std::fabs(ref - bf16_to_f32(op[i])));
    }
    std::printf("[bf16_vec_add  ] max_err=%.3e -> %s\n", max_err, max_err < 1e-1f ? "PASS" : "FAIL");
    if (max_err >= 1e-1f) return 1;
  }
  // sigmoid_mul_bf16
  ctx.dispatch(mod, "sigmoid_mul_bf16", N / 2048, 1, 1, r3, 3);
  ctx.sync();
  {
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr());
    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
      float g = bf16_to_f32(ap[i]), x = bf16_to_f32(bp[i]);
      float ref = (1.0f / (1.0f + std::exp(-g))) * x;
      max_err = std::max(max_err, std::fabs(ref - bf16_to_f32(op[i])));
    }
    std::printf("[sigmoid_mul   ] max_err=%.3e -> %s\n", max_err, max_err < 5e-2f ? "PASS" : "FAIL");
    if (max_err >= 5e-2f) return 1;
  }
  // situ_and_mul_bf16
  ctx.dispatch(mod, "situ_and_mul_bf16", N / 2048, 1, 1, r3, 3);
  ctx.sync();
  {
    const auto* op = static_cast<const uint16_t*>(bo.host_ptr());
    float max_err = 0.0f, max_rel = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
      float g = bf16_to_f32(ap[i]), u = bf16_to_f32(bp[i]);
      float ref = (4.0f * std::tanh(g * 0.25f) / (1.0f + std::exp(-g))) * (25.0f * std::tanh(u * 0.04f));
      float got = bf16_to_f32(op[i]);
      float err = std::fabs(ref - got);
      max_err = std::max(max_err, err);
      max_rel = std::max(max_rel, err / std::max(1.0f, std::fabs(ref)));
    }
    std::printf("[situ_and_mul  ] max_err=%.3e max_rel=%.3e -> %s\n",
                max_err, max_rel, max_rel < 1e-2f ? "PASS" : "FAIL");
    if (max_rel >= 1e-2f) return 1;
  }

  // 3) htr_prologue_fwht128_bf16 (T=6, N_in=4096 -> 32 blocks of 128!)
  constexpr uint32_t TP = 6, NIN = 4096;
  auto bx = ctx.alloc_buffer(TP * NIN * 2, true);
  auto bsu = ctx.alloc_buffer(NIN / 8, true);
  auto bxt = ctx.alloc_buffer(TP * NIN * 2, true);
  auto* xp = static_cast<uint16_t*>(bx.host_ptr());
  auto* sup = static_cast<uint8_t*>(bsu.host_ptr());
  for (uint32_t i = 0; i < TP * NIN; ++i) xp[i] = f32_to_bf16(std::sin(0.023f * i) * 2.5f);
  for (uint32_t i = 0; i < NIN / 8; ++i) sup[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFF);
  int32_t row_bytes = NIN * 2;
  hrx_buffer_ref_t fw_refs[3] = {bx.ref(), bsu.ref(), bxt.ref()};
  ctx.dispatch(mod, "htr_prologue_fwht128_bf16", NIN / 128, TP, 1, fw_refs, 3, &row_bytes, 4);
  ctx.sync();

  const auto* xtp = static_cast<const uint16_t*>(bxt.host_ptr());
  float max_err = 0.0f;
  const float inv128 = 1.0f / std::sqrt(128.0f);
  for (uint32_t t = 0; t < TP; ++t) {
    for (uint32_t blk = 0; blk < NIN / 128; ++blk) {
      float buf[128];
      for (uint32_t j = 0; j < 128; ++j) {
        uint32_t col = blk * 128 + j;
        float v = bf16_to_f32(xp[t * NIN + col]);
        if ((sup[col >> 3] >> (col & 7)) & 1u) v = -v;
        buf[j] = v;
      }
      cpu_fwht128(buf);
      for (uint32_t j = 0; j < 128; ++j) {
        float ref = buf[j] * inv128;
        float got = f16_to_f32(xtp[t * NIN + blk * 128 + j]);
        max_err = std::max(max_err, std::fabs(ref - got));
      }
    }
  }
  std::printf("[fwht128_bf16  ] max_err=%.3e -> %s\n", max_err, max_err < 2e-2f ? "PASS" : "FAIL");
  if (max_err >= 2e-2f) return 1;

  std::printf("=== ALL MILESTONE 3A GLUE KERNELS PASSED ===\n");
  return 0;
}
