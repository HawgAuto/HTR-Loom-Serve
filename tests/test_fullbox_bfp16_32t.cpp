#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "hrx_ctx.hpp"

static inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  htr::HrxOptions opts; opts.enable_npu = true;
  auto ctx = htr::HrxContext::create(opts);
  if (!ctx.has_npu()) {
    std::fprintf(stderr, "ERROR: XDNA2 NPU not available!\n");
    return 1;
  }
  std::printf("[FullBox-32T] GPU=%s | NPU=%s (%s)\n",
              ctx.gpu_name().c_str(), ctx.npu_name().c_str(), ctx.npu_arch().c_str());

  auto xmod = ctx.load_xdna("build/aie2p_bfp16_gemm_32t.xdna");

  // Layout:
  //   LHS: [8 cols, 4 m8, 16 k8, 8 m_in, 8 k_in] bf16  = 8 * 4 * 16 * 64 * 2 = 65,536 B
  //   RHS: [4 rows, 4 n8, 16 k8, 8 n_in, 8 k_in] bf16  = 4 * 4 * 16 * 64 * 2 = 32,768 B
  //   OUT: [8 cols, 4 rows, 4 m8, 4 n8, 8 m_in, 8 n_in] f32 = 32 * 16 * 64 * 4 = 131,072 B
  constexpr size_t LHS_N = 8 * 4 * 16 * 64;
  constexpr size_t RHS_N = 4 * 4 * 16 * 64;
  constexpr size_t OUT_N = 8 * 4 * 16 * 64;

  std::vector<uint16_t> h_lhs(LHS_N), h_rhs(RHS_N);
  for (size_t i = 0; i < LHS_N; ++i) {
    float v = 0.05f * static_cast<float>((static_cast<int>((i * 131 + 17) % 41) - 20));
    h_lhs[i] = f32_to_bf16(v);
  }
  for (size_t i = 0; i < RHS_N; ++i) {
    float v = 0.05f * static_cast<float>((static_cast<int>((i * 97 + 29) % 37) - 18));
    h_rhs[i] = f32_to_bf16(v);
  }

  auto d_lhs = ctx.alloc_shared_buffer(LHS_N * 2);
  auto d_rhs = ctx.alloc_shared_buffer(RHS_N * 2);
  auto d_out = ctx.alloc_shared_buffer(OUT_N * 4);
  ctx.copy_h2d(h_lhs.data(), d_lhs, 0, LHS_N * 2);
  ctx.copy_h2d(h_rhs.data(), d_rhs, 0, RHS_N * 2);

  hrx_buffer_ref_t refs[3] = {d_lhs.ref(), d_rhs.ref(), d_out.ref()};

  // Warmup + correctness run
  ctx.dispatch_npu(xmod, "bfp16_gemm_32t", 1, 1, 1, refs, 3);
  ctx.sync_npu();

  std::vector<float> h_out(OUT_N, 0.0f);
  ctx.copy_d2h(d_out, 0, h_out.data(), OUT_N * 4);

  // Verify against exact FP32 reference across ALL 32 tiles (32,768 outputs)!
  double max_abs_err = 0.0, max_rel_err = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
  int bad = 0;
  for (int c = 0; c < 8; ++c) {
    for (int r = 0; r < 4; ++r) {
      for (int mi = 0; mi < 4; ++mi) {
        for (int ni = 0; ni < 4; ++ni) {
          for (int m = 0; m < 8; ++m) {
            for (int n = 0; n < 8; ++n) {
              float ref = 0.0f;
              for (int ki = 0; ki < 16; ++ki) {
                const size_t lbase = ((((size_t)c * 4 + mi) * 16 + ki) * 64);
                const size_t rbase = ((((size_t)r * 4 + ni) * 16 + ki) * 64);
                for (int k = 0; k < 8; ++k) {
                  float a = bf16_to_f32(h_lhs[lbase + m * 8 + k]);
                  float b = bf16_to_f32(h_rhs[rbase + n * 8 + k]);
                  ref += a * b;
                }
              }
              const size_t oidx = ((((size_t)c * 4 + r) * 16 + (mi * 4 + ni)) * 64 + m * 8 + n);
              float got = h_out[oidx];
              double err = std::fabs(double(got) - double(ref));
              if (err > max_abs_err) max_abs_err = err;
              if (std::fabs(ref) > 1e-3 && err / std::fabs(ref) > max_rel_err) max_rel_err = err / std::fabs(ref);
              sum_sq_err += err * err;
              sum_sq_ref += double(ref) * double(ref);
              if (err > 0.08) ++bad;
            }
          }
        }
      }
    }
  }
  double nrmse = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
  std::printf("[FullBox-32T VERIFY] 32,768 outputs: max_abs=%.5f nrmse=%.6f bad(>0.08)=%d | sample[0..3]=%.4f %.4f %.4f %.4f\n",
              max_abs_err, nrmse, bad, h_out[0], h_out[1], h_out[2], h_out[3]);

  // Latency & throughput benchmark (200 back-to-back dispatches)
  constexpr int ITERS = 200;
  auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < ITERS; ++it) {
    ctx.dispatch_npu(xmod, "bfp16_gemm_32t", 1, 1, 1, refs, 3);
  }
  ctx.sync_npu();
  double elapsed_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  double us_per = elapsed_us / ITERS;
  double flops = 2.0 * 256.0 * 128.0 * 128.0;  // 8,388,608 FLOPs per dispatch
  double gflops = (flops / (us_per * 1e-6)) / 1e9;
  std::printf("[FullBox-32T PERF] 200 pipelined iters: %.2f us/iter -> %.2f GFLOPS (8.39 MFLOPs/call)\n",
              us_per, gflops);
  return (nrmse < 0.02) ? 0 : 2;
}
