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
  std::printf("[FullBox-Concurrent] GPU=%s | NPU=%s (%s)\n",
              ctx.gpu_name().c_str(), ctx.npu_name().c_str(), ctx.npu_arch().c_str());

  // 1) Measure sustained 32-tile AIE2P peak (512 reps = 4.295 GOPS/call!)
  auto bench_npu = [&](const char* label, const char* path, const char* entry, size_t lhs_b, size_t rhs_b, int iters) {
    auto xmod = ctx.load_xdna(path);
    constexpr size_t OUT_B = 8 * 4 * 16 * 64 * 4;
    auto d_lhs = ctx.alloc_shared_buffer(lhs_b);
    auto d_rhs = ctx.alloc_shared_buffer(rhs_b);
    auto d_out = ctx.alloc_shared_buffer(OUT_B);
    std::vector<uint8_t> init(lhs_b, 0x01);
    ctx.copy_h2d(init.data(), d_lhs, 0, lhs_b);
    ctx.copy_h2d(init.data(), d_rhs, 0, rhs_b);
    hrx_buffer_ref_t refs[3] = {d_lhs.ref(), d_rhs.ref(), d_out.ref()};
    for (int i = 0; i < 3; ++i) ctx.dispatch_npu(xmod, entry, 1, 1, 1, refs, 3);
    ctx.sync_npu();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ctx.dispatch_npu(xmod, entry, 1, 1, 1, refs, 3);
    ctx.sync_npu();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double ops_per = 512.0 * 2.0 * 256.0 * 128.0 * 128.0;  // 4.295 GOPS/call
    double tops = (ops_per * iters / sec) / 1e12;
    std::printf("  [NPU-32T %-16s] %d calls (%.1f GOPS) in %6.2f ms -> %7.2f us/call -> %5.2f TOPS/TFLOPS\n",
                label, iters, (ops_per * iters) / 1e9, sec * 1000.0, (sec * 1e6) / iters, tops);
    return sec * 1000.0;
  };

  bench_npu("2x2 BF16->BFP16", "build/aie2p_bfp16_2x2_32t_512.xdna", "bfp16_gemm_32t_bench", 8*8192, 4*8192, 50);
  bench_npu("2x2 INT8",        "build/aie2p_i8_2x2_32t_512.xdna",    "i8_2x2_32t_bench",     8*4096, 4*4096, 50);

  // 2) TRUE SIMULTANEOUS GPU (40-CU gfx1151 K=5 WMMA GEMM) + NPU (32-tile AIE2P BFP16EBS8 GEMM)!
  auto gmod = ctx.load_hsaco("build/htr_k5_prod.hsaco");
  auto xmod = ctx.load_xdna("build/aie2p_bfp16_2x2_32t_512.xdna");

  // GPU workload: [T=1024, K=4096] @ [M=4096, K=4096]^T -> [1024, 4096] BF16 (34.36 GFLOPs/call!)
  const int T = 1024, M = 4096, K = 4096;
  const int mt = M / 16, nt = K / 16;
  auto gx  = ctx.alloc_buffer(size_t(T) * K * 2, false);
  auto gqw = ctx.alloc_buffer(size_t(mt) * (nt / 16) * 5 * 32 * 4 * 4, false);
  auto gsc = ctx.alloc_buffer(size_t(mt) * nt * 2, false);
  auto gsv = ctx.alloc_buffer(size_t(M), false);
  auto go  = ctx.alloc_buffer(size_t(T) * M * 2, false);
  hrx_buffer_ref_t grefs[5] = {gx.ref(), gqw.ref(), gsc.ref(), gsv.ref(), go.ref()};
  struct { int32_t T, M, K, add; } gargs{T, M, K, 0};
  uint32_t g_gx = (M + 127) / 128;
  uint32_t g_gy = (T + 127) / 128;

  // NPU workload: 32-tile 2x2 BF16->BFP16 (4.295 GFLOPs/call)
  auto nlhs = ctx.alloc_shared_buffer(8 * 8192);
  auto nrhs = ctx.alloc_shared_buffer(4 * 8192);
  auto nout = ctx.alloc_shared_buffer(8 * 4 * 16 * 64 * 4);
  hrx_buffer_ref_t nrefs[3] = {nlhs.ref(), nrhs.ref(), nout.ref()};

  // Warmup both
  ctx.dispatch(gmod, "htr_k5_wmma_t128_w32soa4_bf16", g_gx, g_gy, 1, grefs, 5, &gargs, sizeof(gargs));
  ctx.dispatch_npu(xmod, "bfp16_gemm_32t_bench", 1, 1, 1, nrefs, 3);
  ctx.sync();
  ctx.sync_npu();

  constexpr int G_IT = 20;   // 20 * 34.36 = 687.2 GFLOPs on GPU
  constexpr int N_IT = 40;   // 40 *  4.295 = 171.8 GFLOPs on NPU

  // GPU-only
  auto tg0 = std::chrono::steady_clock::now();
  for (int i = 0; i < G_IT; ++i)
    ctx.dispatch(gmod, "htr_k5_wmma_t128_w32soa4_bf16", g_gx, g_gy, 1, grefs, 5, &gargs, sizeof(gargs));
  ctx.sync();
  double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();

  // NPU-only
  auto tn0 = std::chrono::steady_clock::now();
  for (int i = 0; i < N_IT; ++i)
    ctx.dispatch_npu(xmod, "bfp16_gemm_32t_bench", 1, 1, 1, nrefs, 3);
  ctx.sync_npu();
  double npu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();

  // SIMULTANEOUS GPU + 32-TILE NPU!
  auto tc0 = std::chrono::steady_clock::now();
  for (int i = 0; i < N_IT; ++i)
    ctx.dispatch_npu(xmod, "bfp16_gemm_32t_bench", 1, 1, 1, nrefs, 3);
  ctx.flush_npu();
  for (int i = 0; i < G_IT; ++i)
    ctx.dispatch(gmod, "htr_k5_wmma_t128_w32soa4_bf16", g_gx, g_gy, 1, grefs, 5, &gargs, sizeof(gargs));
  ctx.flush();
  ctx.sync();
  ctx.sync_npu();
  double both_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

  double g_gflops = G_IT * 2.0 * T * M * K / 1e9;
  double n_gflops = N_IT * 512.0 * 2.0 * 256.0 * 128.0 * 128.0 / 1e9;
  std::printf("\n=== SIMULTANEOUS FULL-BOX GPU (40 CUs) + NPU (32 AIE2P TILES) ===\n");
  std::printf("  GPU-only   (%.1f GFLOPs): %6.2f ms (%.2f TFLOPS)\n", g_gflops, gpu_ms, g_gflops / gpu_ms);
  std::printf("  NPU-only   (%.1f GFLOPs): %6.2f ms (%.2f TFLOPS)\n", n_gflops, npu_ms, n_gflops / npu_ms);
  std::printf("  Serial sum (%.1f GFLOPs): %6.2f ms\n", g_gflops + n_gflops, gpu_ms + npu_ms);
  std::printf("  CONCURRENT (%.1f GFLOPs): %6.2f ms -> %.2f TFLOPS combined (%.2fx vs serial, overlap=%.1f%%!)\n",
              g_gflops + n_gflops, both_ms, (g_gflops + n_gflops) / both_ms,
              (gpu_ms + npu_ms) / both_ms, 100.0 * (gpu_ms + npu_ms - both_ms) / std::min(gpu_ms, npu_ms));
  return 0;
}
