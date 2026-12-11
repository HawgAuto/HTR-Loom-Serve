#include "ernie55_engine.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

static float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f; std::memcpy(&f, &u, 4); return f;
}
template <typename T>
static std::vector<T> read_bin(const std::string& p) {
  std::ifstream ifs(p, std::ios::binary | std::ios::ate);
  size_t sz = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0);
  std::vector<T> out(sz / sizeof(T));
  ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz));
  return out;
}
static double cosine_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    float fa = bf16_to_f32(a[i]), fb = bf16_to_f32(b[i]);
    dot += double(fa) * double(fb); na += double(fa) * double(fa); nb += double(fb) * double(fb);
  }
  return dot / (std::sqrt(na * nb) + 1e-12);
}

int main() {
  auto ref_in0  = read_bin<uint16_t>("testdata/attn_in0_bf16.bin");  // [4, 4096]
  auto ref_mlp0 = read_bin<uint16_t>("testdata/mlp_out0_bf16.bin");
  auto ref_moe1 = read_bin<uint16_t>("testdata/moe_out1_bf16.bin");

  // 1) Test w32soa4 repack_b128=true parity & decode timing (T=1, 4, 6) + real LM head!
  {
    htr::EngineConfig cfg;
    cfg.max_layers = 2; cfg.load_experts = true; cfg.repack_b128 = true;
    cfg.max_seqs = 1; cfg.max_seq_len = 512; cfg.max_batch_tokens = 64;
    htr::Ernie55Engine eng(cfg);
    if (!eng.init()) return 1;

    std::memcpy(eng.scratch().layer_in.host_ptr(), ref_in0.data(), ref_in0.size() * 2);
    eng.run_dense_mlp(0, eng.scratch().layer_in, eng.scratch().sub_out, 4);
    eng.context().sync();
    double c_mlp = cosine_bf16(static_cast<const uint16_t*>(eng.scratch().sub_out.host_ptr()),
                               ref_mlp0.data(), ref_mlp0.size());
    std::printf("[w32soa4 L0 MLP ] cos=%.6f -> %s\n", c_mlp, c_mlp > 0.9995 ? "PASS" : "FAIL");
    if (c_mlp <= 0.9995) return 1;

    eng.run_moe_block(1, eng.scratch().layer_in, eng.scratch().sub_out, 4);
    eng.context().sync();
    double c_moe = cosine_bf16(static_cast<const uint16_t*>(eng.scratch().sub_out.host_ptr()),
                               ref_moe1.data(), ref_moe1.size());
    std::printf("[w32soa4 L1 MoE ] cos=%.6f -> %s\n", c_moe, c_moe > 0.9990 ? "PASS" : "FAIL");
    if (c_moe <= 0.9990) return 1;

    for (int t_b : {1, 4, 6}) {
      for (int i = 0; i < 5; ++i) eng.run_moe_block(1, eng.scratch().layer_in, eng.scratch().sub_out, t_b);
      eng.context().sync();
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 20; ++i) eng.run_moe_block(1, eng.scratch().layer_in, eng.scratch().sub_out, t_b);
      eng.context().sync();
      double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
      std::printf("[w32soa4 MoE T=%d] %.1f us/layer (42L = %.2f ms)\n", t_b, us, us * 42.0 / 1000.0);
    }

    // Real 201,216-vocab LM head + fused MultiMax + 2-stage Argmax timing (T=1)
    eng.run_mhc_broadcast(1);
    for (int i = 0; i < 3; ++i) eng.run_lm_head_and_argmax(eng.scratch().res_a, 1);
    eng.context().sync();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) eng.run_lm_head_and_argmax(eng.scratch().res_a, 1);
    eng.context().sync();
    double lm_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10.0;
    int32_t tok0 = static_cast<const int32_t*>(eng.scratch().out_tok.host_ptr())[0];
    std::printf("[w32soa4 LM+MM+Argmax T=1] %.1f us (201,216 vocab K=5, top_tok=%d)\n", lm_us, tok0);
  }

  // 2) Test T=32 WMMA Prefill path (native weights) for BOTH L0 Dense MLP and L1 512-Expert MoE!
  {
    htr::EngineConfig cfg;
    cfg.max_layers = 2; cfg.load_experts = true; cfg.repack_b128 = false;
    cfg.max_seqs = 1; cfg.max_seq_len = 512; cfg.max_batch_tokens = 64;
    htr::Ernie55Engine eng(cfg);
    if (!eng.init()) return 1;

    // Tile the 4 golden tokens x8 -> T=32 so every 4th token matches golden exactly!
    auto* inp = static_cast<uint16_t*>(eng.scratch().layer_in.host_ptr());
    for (int r = 0; r < 8; ++r) std::memcpy(inp + r * ref_in0.size(), ref_in0.data(), ref_in0.size() * 2);

    eng.run_dense_mlp(0, eng.scratch().layer_in, eng.scratch().sub_out, 32);
    eng.context().sync();
    double c_mlp32 = cosine_bf16(static_cast<const uint16_t*>(eng.scratch().sub_out.host_ptr()),
                                 ref_mlp0.data(), ref_mlp0.size());
    std::printf("[WMMA T=32 L0 MLP] cos=%.6f -> %s\n", c_mlp32, c_mlp32 > 0.9995 ? "PASS" : "FAIL");
    if (c_mlp32 <= 0.9995) return 1;

    eng.run_moe_block(1, eng.scratch().layer_in, eng.scratch().sub_out, 32);
    eng.context().sync();
    double c_moe32 = cosine_bf16(static_cast<const uint16_t*>(eng.scratch().sub_out.host_ptr()),
                                 ref_moe1.data(), ref_moe1.size());
    std::printf("[WMMA T=32 L1 MoE] cos=%.6f -> %s\n", c_moe32, c_moe32 > 0.9990 ? "PASS" : "FAIL");
    if (c_moe32 <= 0.9990) return 1;

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) eng.run_moe_block(1, eng.scratch().layer_in, eng.scratch().sub_out, 32);
    eng.context().sync();
    double w_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10.0;
    std::printf("[WMMA T=32 L1 MoE Timing] %.1f us/layer (%.1f tok/s MoE-only @ T=32)\n",
                w_us, 32.0 * 1e6 / (w_us * 42.0));
  }

  std::printf("=== ALL W32SOA4 + WMMA PREFILL + LM_HEAD SHOOTOUT TESTS PASSED ===\n");
  return 0;
}
