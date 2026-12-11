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

  auto bench = [&](const char* label, const char* path, const char* entry, size_t lhs_b, size_t rhs_b) {
    auto xmod = ctx.load_xdna(path);
    constexpr size_t OUT_B = 8 * 4 * 16 * 64 * 4;
    auto d_lhs = ctx.alloc_shared_buffer(lhs_b);
    auto d_rhs = ctx.alloc_shared_buffer(rhs_b);
    auto d_out = ctx.alloc_shared_buffer(OUT_B);
    std::vector<uint8_t> init(lhs_b, 0x3F);
    ctx.copy_h2d(init.data(), d_lhs, 0, lhs_b);
    ctx.copy_h2d(init.data(), d_rhs, 0, rhs_b);
    hrx_buffer_ref_t refs[3] = {d_lhs.ref(), d_rhs.ref(), d_out.ref()};
    for (int i = 0; i < 5; ++i) ctx.dispatch_npu(xmod, entry, 1, 1, 1, refs, 3);
    ctx.sync_npu();
    constexpr int ITERS = 100;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < ITERS; ++i) ctx.dispatch_npu(xmod, entry, 1, 1, 1, refs, 3);
    ctx.sync_npu();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double flops_per = 64.0 * 2.0 * 256.0 * 128.0 * 128.0;  // 536.87 MFLOPs
    double tflops = (flops_per * ITERS / sec) / 1e12;
    std::printf("[FullBox-32T %-16s] 100 calls (53.69 GFLOPs) in %6.2f ms -> %6.2f us/call -> %5.2f TFLOPS\n",
                label, sec * 1000.0, (sec * 1e6) / ITERS, tflops);
  };

  bench("1x1 BF16->BFP16", "build/aie2p_bfp16_gemm_32t_bench.xdna", "bfp16_gemm_32t_bench", 8*8192, 4*8192);
  bench("2x2 BF16->BFP16", "build/aie2p_bfp16_2x2_32t_bench.xdna", "bfp16_gemm_32t_bench", 8*8192, 4*8192);
  bench("2x2 PREPACK BFP", "build/aie2p_bfp16_prepacked_32t_bench.xdna", "bfp16_prepacked_32t_bench", 8*4608, 4*4608);
  return 0;
}
