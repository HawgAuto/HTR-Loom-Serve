#include "hrx_ctx.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

int main() {
  using namespace htr;
  auto ctx = HrxContext::create({.enable_npu = false});
  std::printf("=== htr-loom-serve Milestone 1: Bare-Host libhrx + .loom HSACO ===\n");
  std::printf("GPU: %s | arch=%s | CUs=%u | Mem=%.2f GiB\n",
              ctx.gpu_name().c_str(), ctx.gpu_arch().c_str(),
              ctx.compute_units(),
              static_cast<double>(ctx.total_memory_bytes()) / (1024.0 * 1024.0 * 1024.0));

  auto mod = ctx.load_hsaco("build/ernie_ops_basic.hsaco");
  std::printf("Loaded build/ernie_ops_basic.hsaco exports:");
  for (const auto& name : mod.list_exports()) std::printf(" %s", name.c_str());
  std::printf("\n");

  // --- Test 1: embed_gather_bf16 (vocab=256, H=4096, T=8) ---
  constexpr uint32_t V = 256, H = 4096, T = 8;
  auto b_table = ctx.alloc_buffer(V * H * 2, true);
  auto b_ids = ctx.alloc_buffer(T * 4, true);
  auto b_emb = ctx.alloc_buffer(T * H * 2, true);

  auto* table_p = static_cast<uint16_t*>(b_table.host_ptr());
  for (uint32_t v = 0; v < V; ++v) {
    for (uint32_t h = 0; h < H; ++h) {
      float val = std::sin(0.013f * (v * 31 + h)) * 2.0f;
      table_p[v * H + h] = f32_to_bf16(val);
    }
  }
  auto* ids_p = static_cast<int32_t*>(b_ids.host_ptr());
  const int32_t toks[T] = {0, 17, 42, 128, 255, 3, 99, 200};
  std::memcpy(ids_p, toks, sizeof(toks));

  hrx_buffer_ref_t emb_refs[3] = {b_table.ref(), b_ids.ref(), b_emb.ref()};
  int32_t h_words = H / 2;  // 2048 i32 words = 4096 bf16
  ctx.dispatch(mod, "embed_gather_bf16", T, h_words / 256, 1,
               emb_refs, 3, &h_words, sizeof(h_words));
  ctx.sync();

  const auto* emb_p = static_cast<const uint16_t*>(b_emb.host_ptr());
  uint32_t emb_mismatches = 0;
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t h = 0; h < H; ++h) {
      if (emb_p[t * H + h] != table_p[toks[t] * H + h]) ++emb_mismatches;
    }
  }
  std::printf("[Test 1] embed_gather_bf16: mismatches=%u/%u -> %s\n",
              emb_mismatches, T * H, emb_mismatches == 0 ? "PASS (BIT-EXACT)" : "FAIL");
  if (emb_mismatches != 0) return 1;

  // --- Test 2: rmsnorm_bf16_4096 + HrxGraph capture & replay ---
  auto b_w = ctx.alloc_buffer(H * 2, true);
  auto b_out = ctx.alloc_buffer(T * H * 2, true);
  auto* w_p = static_cast<uint16_t*>(b_w.host_ptr());
  for (uint32_t h = 0; h < H; ++h) {
    w_p[h] = f32_to_bf16(0.5f + 0.5f * std::cos(0.007f * h));
  }
  float eps = 1e-6f;
  uint32_t eps_u32 = 0;
  std::memcpy(&eps_u32, &eps, 4);

  hrx_buffer_ref_t rms_refs[3] = {b_emb.ref(), b_w.ref(), b_out.ref()};

  HrxGraph graph;
  graph.begin(ctx.gpu());
  graph.add_kernel(mod, "rmsnorm_bf16_4096", T, 1, 1, rms_refs, 3, &eps_u32, sizeof(eps_u32));
  graph.instantiate(ctx.compute_queue());

  hrx_event_t ev0 = ctx.create_event(true);
  hrx_event_t ev1 = ctx.create_event(true);
  graph.launch(ctx.stream());  // warmup
  ctx.sync();
  ctx.record_event(ev0);
  for (int it = 0; it < 200; ++it) graph.launch(ctx.stream());
  ctx.record_event(ev1);
  ctx.sync();
  float ms = ctx.elapsed_ms(ev0, ev1) / 200.0f;
  hrx_event_release(ev0);
  hrx_event_release(ev1);

  const auto* out_p = static_cast<const uint16_t*>(b_out.host_ptr());
  float max_err = 0.0f;
  for (uint32_t t = 0; t < T; ++t) {
    double ss = 0.0;
    for (uint32_t h = 0; h < H; ++h) {
      double v = bf16_to_f32(emb_p[t * H + h]);
      ss += v * v;
    }
    double inv = 1.0 / std::sqrt(ss / H + eps);
    for (uint32_t h = 0; h < H; ++h) {
      float ref = static_cast<float>(bf16_to_f32(emb_p[t * H + h]) * inv * bf16_to_f32(w_p[h]));
      float got = bf16_to_f32(out_p[t * H + h]);
      float err = std::fabs(ref - got);
      if (err > max_err) max_err = err;
    }
  }
  std::printf("[Test 2] rmsnorm_bf16_4096 (HrxGraph replay): max_err=%.3e, %.2f us/call -> %s\n",
              max_err, ms * 1000.0f, max_err < 2e-2f ? "PASS" : "FAIL");
  if (max_err >= 2e-2f) return 1;

  std::printf("=== ALL MILESTONE 1 CHECKS PASSED ===\n");
  return 0;
}
