#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include "hrx_ctx.hpp"

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  htr::HrxOptions opts;
  opts.enable_npu = true;
  auto ctx = htr::HrxContext::create(opts);
  std::printf("[FULLBOX] GPU: %s (%s, %u CUs, %.1f GiB)\n",
              ctx.gpu_name().c_str(), ctx.gpu_arch().c_str(),
              ctx.compute_units(), double(ctx.total_memory_bytes()) / (1024.0 * 1024.0 * 1024.0));
  std::printf("[FULLBOX] NPU: %s (%s, has_npu=%d)\n",
              ctx.npu_name().c_str(), ctx.npu_arch().c_str(), int(ctx.has_npu()));

  auto xmod = ctx.load_xdna("/tmp/smoke_aie2p.xdna");
  auto a = ctx.alloc_shared_buffer(4096);
  auto b = ctx.alloc_shared_buffer(4096);
  auto c = ctx.alloc_shared_buffer(4096);
  std::vector<int32_t> ha(16), hb(16), hc(16, -1);
  for (int i = 0; i < 16; ++i) { ha[i] = i + 2; hb[i] = 10 + i; }
  ctx.copy_h2d(ha.data(), a, 0, 64);
  ctx.copy_h2d(hb.data(), b, 0, 64);
  ctx.copy_h2d(hc.data(), c, 0, 64);

  // Also test host_ptr direct read vs copy_d2h AND check export info for mul_i32!
  const auto& exp = xmod.get_export("mul_i32");
  std::printf("[FULLBOX] mul_i32 ordinal=%u wg=(%u,%u,%u) bindings=%u flags=%u\n",
              exp.ordinal, exp.info.workgroup_size[0], exp.info.workgroup_size[1],
              exp.info.workgroup_size[2], exp.info.binding_count, exp.info.flags);

  hrx_buffer_ref_t refs[3] = {a.ref(0, 64), b.ref(0, 64), c.ref(0, 64)};
  auto t0 = std::chrono::steady_clock::now();
  ctx.dispatch_npu(xmod, "mul_i32", 1, 1, 1, refs, 3);
  ctx.sync_npu();
  double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

  ctx.copy_d2h(c, 0, hc.data(), 64);
  int mm = 0;
  for (int i = 0; i < 16; ++i) {
    if (hc[i] != ha[i] * hb[i]) ++mm;
  }
  std::printf("[FULLBOX] NPU mul_i32 first run: %.1f us | mismatches=%d/16 | hc[0..3]=%d,%d,%d,%d (exp 20,33,48,65)\n",
              us, mm, hc[0], hc[1], hc[2], hc[3]);

  auto tw0 = std::chrono::steady_clock::now();
  for (int it = 0; it < 50; ++it) {
    ctx.dispatch_npu(xmod, "mul_i32", 1, 1, 1, refs, 3);
    ctx.sync_npu();
  }
  double warm_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tw0).count() / 50.0;
  std::printf("[FULLBOX] Warm NPU mul_i32 (50 iters): %.1f us/iter | %s\n",
              warm_us, mm == 0 ? "PASS" : "FAIL");
  return mm == 0 ? 0 : 1;
}
