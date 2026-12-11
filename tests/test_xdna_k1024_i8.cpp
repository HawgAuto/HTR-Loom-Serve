#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "hrx_ctx.hpp"

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  htr::HrxOptions opts;
  opts.enable_npu = true;
  auto ctx = htr::HrxContext::create(opts);
  auto xmod = ctx.load_xdna("build/aie2p_gemm_128x64x1024_i8_32t.xdna");

  // LHS: [8 cols, 2 m8, 128 k8, 8 m_in, 8 k_in] i8 = 8 * 16384 = 131,072 B
  // RHS: [4 rows, 2 n8, 128 k8, 8 n_in, 8 k_in] i8 = 4 * 16384 =  65,536 B
  // OUT: [8 cols, 4 rows, 4 blocks (m2 x n2), 8 m_in, 8 n_in] i32 = 32 * 1024 = 32,768 B
  constexpr size_t LHS_N = 8 * 2 * 128 * 64;
  constexpr size_t RHS_N = 4 * 2 * 128 * 64;
  constexpr size_t OUT_N = 8 * 4 * 4 * 64;

  std::vector<int8_t> h_lhs(LHS_N), h_rhs(RHS_N);
  for (size_t i = 0; i < LHS_N; ++i) h_lhs[i] = static_cast<int8_t>((int((i * 73 + 11) % 15) - 7));
  for (size_t i = 0; i < RHS_N; ++i) h_rhs[i] = static_cast<int8_t>((int((i * 59 + 23) % 15) - 7));

  auto d_lhs = ctx.alloc_shared_buffer(LHS_N);
  auto d_rhs = ctx.alloc_shared_buffer(RHS_N);
  auto d_out = ctx.alloc_shared_buffer(OUT_N * 4);
  ctx.copy_h2d(h_lhs.data(), d_lhs, 0, LHS_N);
  ctx.copy_h2d(h_rhs.data(), d_rhs, 0, RHS_N);
  hrx_buffer_ref_t refs[3] = {d_lhs.ref(), d_rhs.ref(), d_out.ref()};

  ctx.dispatch_npu(xmod, "gemm_128x64x1024_i8_32t", 1, 1, 1, refs, 3);
  ctx.sync_npu();

  std::vector<int32_t> h_out(OUT_N, 0);
  ctx.copy_d2h(d_out, 0, h_out.data(), OUT_N * 4);

  int mismatches = 0;
  for (int c = 0; c < 8; ++c) {
    for (int r = 0; r < 4; ++r) {
      for (int mi = 0; mi < 2; ++mi) {
        for (int ni = 0; ni < 2; ++ni) {
          for (int m = 0; m < 8; ++m) {
            for (int n = 0; n < 8; ++n) {
              int32_t ref = 0;
              for (int ki = 0; ki < 128; ++ki) {
                size_t lb = (((size_t)c * 2 + mi) * 128 + ki) * 64;
                size_t rb = (((size_t)r * 2 + ni) * 128 + ki) * 64;
                for (int k = 0; k < 8; ++k) {
                  ref += int32_t(h_lhs[lb + m * 8 + k]) * int32_t(h_rhs[rb + k * 8 + n]);
                }
              }
              size_t oi = ((((size_t)c * 4 + r) * 4 + (mi * 2 + ni)) * 64) + m * 8 + n;
              if (h_out[oi] != ref) {
                if (mismatches < 5)
                  std::printf("  MISMATCH c=%d r=%d mi=%d ni=%d m=%d n=%d got=%d ref=%d\n",
                              c, r, mi, ni, m, n, h_out[oi], ref);
                ++mismatches;
              }
            }
          }
        }
      }
    }
  }
  std::printf("[XDNA-K1024-I8 VERIFY] 8,192 EXACT INT32 outputs: mismatches=%d | sample[0..3]=%d %d %d %d\n",
              mismatches, h_out[0], h_out[1], h_out[2], h_out[3]);

  constexpr int ITERS = 200;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < ITERS; ++i) ctx.dispatch_npu(xmod, "gemm_128x64x1024_i8_32t", 1, 1, 1, refs, 3);
  ctx.sync_npu();
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double ops = double(ITERS) * 2.0 * 128.0 * 64.0 * 1024.0;
  std::printf("[XDNA-K1024-I8 PERF] 200 calls in %.2f ms -> %.2f us/call -> %.2f GOPS\n",
              sec * 1000.0, (sec * 1e6) / ITERS, (ops / sec) / 1e9);
  return mismatches == 0 ? 0 : 2;
}
