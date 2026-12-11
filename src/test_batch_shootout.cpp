#include "paths.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "ernie55_scheduler.hpp"

using namespace htr;

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  EngineConfig cfg;
  cfg.model_dir = htr::model_dir();
  cfg.kernel_dir = htr::kernel_dir();
  cfg.max_seqs = 8;
  cfg.max_seq_len = 2048;
  cfg.max_batch_tokens = 128;
  cfg.repack_b128 = true;
  cfg.use_decode_graph = true;
  cfg.dspark_k = 5;
  cfg.io_threads = 8;

  Ernie55Engine eng(cfg);
  if (!eng.init()) return 1;
  Ernie55Scheduler sched(eng, 8);
  sched.start();

  const char* prompts[8] = {
      "Explain how unified memory benefits GPU inference on an APU in 4 concise bullet points.",
      "Write a short Python function implementing binary search with edge-case checks and explain its complexity.",
      "List 5 key architectural advantages of Mixture-of-Experts models over dense transformers.",
      "Compare TCP and UDP in terms of reliability, ordering, congestion control, and ideal use cases.",
      "Explain why quantized KV caches reduce memory bandwidth bottlenecks during long-context LLM decoding.",
      "Summarize the main steps of an HTTP/1.1 Server-Sent Events streaming response.",
      "Describe how speculative decoding preserves exact output distribution while speeding up autoregressive generation.",
      "Explain the difference between L1 cache, L2 cache, and shared unified DRAM on modern integrated GPUs."
  };

  auto run_conc = [&](int B, int max_tok, int dspark_k) {
    eng.set_dspark_k(dspark_k);
    std::vector<std::thread> ths;
    std::vector<GenerationStats> stats(B);
    std::vector<std::vector<int32_t>> outs(B);
    auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < B; ++b) {
      ths.emplace_back([&, b]() {
        GenerationRequest req;
        req.prompt_ids = eng.tokenizer().encode_chat({{"user", prompts[b % 8], ""}});
        req.max_tokens = max_tok;
        stats[b] = sched.generate(req, [&](int32_t tid) { outs[b].push_back(tid); return true; });
      });
    }
    for (auto& th : ths) th.join();
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int tot_tok = 0;
    double max_dec_ms = 0.0;
    for (int b = 0; b < B; ++b) {
      tot_tok += stats[b].completion_tokens;
      max_dec_ms = std::max(max_dec_ms, stats[b].decode_ms);
    }
    double e2e_tps = tot_tok / std::max(1e-6, wall_s);
    double dec_tps = std::max(0, tot_tok - B) / std::max(1e-6, max_dec_ms / 1000.0);
    std::printf("[SHOOTOUT B=%d dspark=%d] tot_tok=%d | wall=%.2fs | e2e=%.2f tok/s | decode_agg=%.2f tok/s (%.2f tok/s/req)\n",
                B, dspark_k, tot_tok, wall_s, e2e_tps, dec_tps, dec_tps / B);
    if (B == 8) {
      std::printf("  [B=8 req0 sample] %s\n", eng.tokenizer().decode(outs[0]).substr(0, 220).c_str());
      std::printf("  [B=8 req7 sample] %s\n", eng.tokenizer().decode(outs[7]).substr(0, 220).c_str());
    }
  };

  // Warmup + B=1 / B=2 / B=4 / B=8 shootout!
  run_conc(1, 64, 5);   // warmup + B=1 K=5 (with 0.63ms MALL INT4 Markov!)
  int mt = std::getenv("HTR_MAX_TOK") ? std::atoi(std::getenv("HTR_MAX_TOK")) : 96;
  run_conc(1, mt, 5);   // steady B=1 K=5
  run_conc(2, mt, 5);   // B=2 (auto K=3)
  run_conc(4, mt, 5);   // B=4 (auto K=2, T_verify=12)
  run_conc(8, mt, 5);   // B=8 (auto K=2, T_verify=24 -> 28.3 TF/s w32soa4 WMMA MoE!)
  if (!std::getenv("HTR_SKIP_K0")) run_conc(8, mt, 0);   // B=8 K=0 baseline

  sched.stop();
  return 0;
}
