#include "ernie55_engine.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

static float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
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

static double cosine_bf16(const uint16_t* a, const uint16_t* b, size_t n, float& max_err) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  max_err = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float fa = bf16_to_f32(a[i]), fb = bf16_to_f32(b[i]);
    dot += double(fa) * double(fb);
    na += double(fa) * double(fa);
    nb += double(fb) * double(fb);
    max_err = std::max(max_err, std::fabs(fa - fb));
  }
  return dot / (std::sqrt(na * nb) + 1e-12);
}

int main() {
  std::printf("=== REAL-CHECKPOINT PRIORITY 1 LIVE GFX1151 PARITY (mHC + L0 Dense MLP + L1 Full 512-Expert MoE) ===\n");
  htr::EngineConfig cfg;
  cfg.max_layers = 2;
  cfg.load_experts = true;   // Load ALL 512 REAL K=3 experts in Layer 1!
  cfg.max_seqs = 1;
  cfg.max_seq_len = 512;
  cfg.max_batch_tokens = 16;

  htr::Ernie55Engine eng(cfg);
  if (!eng.init()) return 1;

  auto tok_ids   = read_bin<int32_t>("testdata/tok_ids.bin");
  auto ref_in0   = read_bin<uint16_t>("testdata/attn_in0_bf16.bin");
  auto ref_post0 = read_bin<float>("testdata/post0_f32.bin");
  auto ref_comb0 = read_bin<float>("testdata/comb0_f32.bin");
  auto ref_mlp0  = read_bin<uint16_t>("testdata/mlp_out0_bf16.bin");
  auto ref_res0  = read_bin<uint16_t>("testdata/res_after0_bf16.bin");
  auto ref_moe1  = read_bin<uint16_t>("testdata/moe_out1_bf16.bin");

  const int T = static_cast<int>(tok_ids.size());  // T = 4

  // 1) Embed + mHC_broadcast + mHC_attn_pre (L0)
  eng.run_embed(tok_ids.data(), T);
  eng.run_mhc_broadcast(T);
  eng.run_mhc_proj_and_pre(eng.weights().layers[0].hc_attn, eng.weights().layers[0].input_norm,
                           eng.scratch().res_a, T);
  eng.context().sync();

  float err = 0.0f;
  double cos_in0 = cosine_bf16(static_cast<const uint16_t*>(eng.scratch().layer_in.host_ptr()),
                               ref_in0.data(), ref_in0.size(), err);
  float post_err = 0.0f, comb_err = 0.0f;
  const auto* gp = static_cast<const float*>(eng.scratch().post_mix.host_ptr());
  const auto* gc = static_cast<const float*>(eng.scratch().comb_mix.host_ptr());
  for (size_t i = 0; i < ref_post0.size(); ++i) post_err = std::max(post_err, std::fabs(gp[i] - ref_post0[i]));
  for (size_t i = 0; i < ref_comb0.size(); ++i) comb_err = std::max(comb_err, std::fabs(gc[i] - ref_comb0[i]));
  std::printf("[L0 mHC_pre    ] cos=%.6f max_err=%.3e post_err=%.3e comb_err=%.3e -> %s\n",
              cos_in0, err, post_err, comb_err, (cos_in0 > 0.9999 && post_err < 1e-2f && comb_err < 1e-2f) ? "PASS" : "FAIL");
  if (cos_in0 <= 0.9999 || post_err >= 1e-2f || comb_err >= 1e-2f) return 1;

  // 2) L0 Dense MLP (K=5 gate_proj + up_proj + SiTU + down_proj) on real attn_in0 -> mlp_out0
  eng.run_dense_mlp(0, eng.scratch().layer_in, eng.scratch().sub_out, T);
  eng.run_mhc_post_only(eng.scratch().sub_out, eng.scratch().res_a, eng.scratch().res_b, T);
  eng.context().sync();

  double cos_mlp = cosine_bf16(static_cast<const uint16_t*>(eng.scratch().sub_out.host_ptr()),
                               ref_mlp0.data(), ref_mlp0.size(), err);
  std::printf("[L0 Dense MLP  ] cos=%.6f max_err=%.3e -> %s\n",
              cos_mlp, err, cos_mlp > 0.9995 ? "PASS" : "FAIL");
  if (cos_mlp <= 0.9995) return 1;

  double cos_res = cosine_bf16(static_cast<const uint16_t*>(eng.scratch().res_b.host_ptr()),
                               ref_res0.data(), ref_res0.size(), err);
  std::printf("[L0 mHC_post   ] cos=%.6f max_err=%.3e -> %s\n",
              cos_res, err, cos_res > 0.9995 ? "PASS" : "FAIL");
  if (cos_res <= 0.9995) return 1;

  // 3) L1 FULL 512-EXPERT MoE BLOCK (router + fc1 + 10x K=3 routed w1/w3/SiTU/w2 + combine + latent_norm + shared + fused fc2)
  std::memcpy(eng.scratch().layer_in.host_ptr(), ref_in0.data(), ref_in0.size() * 2);
  eng.run_moe_block(1, eng.scratch().layer_in, eng.scratch().sub_out, T);
  eng.context().sync();

  double cos_moe = cosine_bf16(static_cast<const uint16_t*>(eng.scratch().sub_out.host_ptr()),
                               ref_moe1.data(), ref_moe1.size(), err);
  std::printf("[L1 512-Exp MoE] cos=%.6f max_err=%.3e -> %s\n",
              cos_moe, err, cos_moe > 0.9990 ? "PASS" : "FAIL");
  if (cos_moe <= 0.9990) return 1;

  // Quick timing of L1 512-Expert MoE block at T=1 & T=4 (native weights)
  for (int t_bench : {1, 4}) {
    for (int i = 0; i < 5; ++i) eng.run_moe_block(1, eng.scratch().layer_in, eng.scratch().sub_out, t_bench);
    eng.context().sync();
    auto t0 = std::chrono::steady_clock::now();
    constexpr int ITERS = 20;
    for (int i = 0; i < ITERS; ++i) eng.run_moe_block(1, eng.scratch().layer_in, eng.scratch().sub_out, t_bench);
    eng.context().sync();
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ITERS;
    std::printf("[L1 MoE Timing ] T=%d native: %.1f us/layer (42L proj = %.2f ms)\n", t_bench, us, us * 42.0 / 1000.0);
  }

  std::printf("=== ALL REAL-CHECKPOINT PRIORITY 1 PARITY TESTS PASSED ===\n");
  return 0;
}
