#include "paths.hpp"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "ernie55_engine.hpp"

using namespace htr;

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  EngineConfig cfg;
  cfg.model_dir = htr::model_dir();
  cfg.kernel_dir = htr::kernel_dir();
  cfg.max_seqs = 1;
  cfg.max_seq_len = 2048;
  cfg.max_batch_tokens = 128;
  cfg.repack_b128 = true;
  cfg.use_decode_graph = true;
  cfg.dspark_k = 5;
  cfg.io_threads = 8;

  auto t0 = std::chrono::steady_clock::now();
  Ernie55Engine eng(cfg);
  if (!eng.init()) {
    std::fprintf(stderr, "Failed to init Ernie55Engine\n");
    return 1;
  }
  double boot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("[BOOT] Target (43L) + DSpark Draft (3L K=2) cold boot: %.2f s | dspark_enabled=%d\n",
              boot_s, int(eng.dspark_enabled()));
  if (!eng.dspark_enabled()) {
    std::fprintf(stderr, "DSpark failed to enable!\n");
    return 1;
  }

  // Prompt: 128-token technical explanation (same prompt as Milestone 4A!)
  std::vector<ChatMessage> msgs = {
      {"user", "Explain how unified memory benefits GPU inference on an APU in 4 concise bullet points.", ""}
  };
  std::vector<int32_t> prompt_ids = eng.tokenizer().encode_chat(msgs);
  std::printf("[PROMPT] %zu tokens\n", prompt_ids.size());

  // 1) Baseline K=0 (T=1 HrxGraph, 64 tokens for exact parity reference)
  eng.set_dspark_k(0);
  std::vector<int32_t> ref_toks;
  GenerationRequest req_ref;
  req_ref.prompt_ids = prompt_ids;
  req_ref.max_tokens = 64;
  auto st_ref = eng.generate(req_ref, [&](int32_t tid) { ref_toks.push_back(tid); return true; });
  double tps_k0 = (st_ref.completion_tokens > 1)
      ? (st_ref.completion_tokens - 1) / (st_ref.decode_ms / 1000.0) : 0.0;
  std::printf("[BASELINE K=0] %d tok | prefill=%.1f ms | decode=%.1f ms (%.2f tok/s)\n",
              st_ref.completion_tokens, st_ref.prefill_ms, st_ref.decode_ms, tps_k0);

  // 2) Warmup + Exact Parity Test K=5 (64 tokens -> assert 100% bit-exact match to ref_toks!)
  eng.set_dspark_k(5);
  std::vector<int32_t> ds_toks;
  auto st_ds_warm = eng.generate(req_ref, [&](int32_t tid) { ds_toks.push_back(tid); return true; });
  int mismatches = 0;
  int min_n = static_cast<int>(std::min(ref_toks.size(), ds_toks.size()));
  for (int i = 0; i < min_n; ++i) {
    if (ref_toks[i] != ds_toks[i]) {
      if (mismatches < 5)
        std::printf("  [MISMATCH pos %d] ref=%d vs dspark=%d\n", i, ref_toks[i], ds_toks[i]);
      ++mismatches;
    }
  }
  double tps_k5_w = (st_ds_warm.completion_tokens > 1)
      ? (st_ds_warm.completion_tokens - 1) / (st_ds_warm.decode_ms / 1000.0) : 0.0;
  std::printf("[PARITY K=5] len=%zu vs %zu, mismatches=%d -> %s | warmup %.2f tok/s\n",
              ds_toks.size(), ref_toks.size(), mismatches,
              (mismatches == 0 && ds_toks.size() == ref_toks.size()) ? "100% BIT-EXACT PASS" : "FAIL",
              tps_k5_w);
  if (mismatches != 0 || ds_toks.size() != ref_toks.size()) return 1;

  // 3) Steady-state 128-token benchmark: K=5 (graphs already warm!)
  GenerationRequest req_bench;
  req_bench.prompt_ids = prompt_ids;
  req_bench.max_tokens = 128;
  std::vector<int32_t> bench5;
  auto st5 = eng.generate(req_bench, [&](int32_t tid) { bench5.push_back(tid); return true; });
  double tps5 = (st5.completion_tokens > 1)
      ? (st5.completion_tokens - 1) / (st5.decode_ms / 1000.0) : 0.0;
  std::printf("[BENCH K=5 WARM] %d tok | prefill=%.1f ms | decode=%.1f ms -> %.2f tok/s (%.2fx vs K=0!)\n",
              st5.completion_tokens, st5.prefill_ms, st5.decode_ms, tps5, tps5 / std::max(0.01, tps_k0));

  // 4) Also test K=6 (ERNIE-5.5 dspark_block_size=7 -> K=6 draft + 1 anchor = 7!)
  eng.set_dspark_k(6);
  std::vector<int32_t> bench6_w, bench6;
  eng.generate(req_ref, [&](int32_t tid) { bench6_w.push_back(tid); return true; });
  auto st6 = eng.generate(req_bench, [&](int32_t tid) { bench6.push_back(tid); return true; });
  double tps6 = (st6.completion_tokens > 1)
      ? (st6.completion_tokens - 1) / (st6.decode_ms / 1000.0) : 0.0;
  int mm6 = 0;
  for (int i = 0; i < static_cast<int>(std::min(bench5.size(), bench6.size())); ++i)
    if (bench5[i] != bench6[i]) ++mm6;
  std::printf("[BENCH K=6 WARM] %d tok | prefill=%.1f ms | decode=%.1f ms -> %.2f tok/s | parity_vs_K5=%d mm\n",
              st6.completion_tokens, st6.prefill_ms, st6.decode_ms, tps6, mm6);

  std::printf("\n=== SAMPLE OUTPUT (K=5) ===\n%s\n", eng.tokenizer().decode(bench5).c_str());
  return mm6 == 0 ? 0 : 1;
}
