#include "paths.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "ernie55_engine.hpp"
#include "ernie55_scheduler.hpp"

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  htr::EngineConfig cfg;
  cfg.model_dir = htr::model_dir();
  cfg.kernel_dir = htr::kernel_dir();
  cfg.max_seqs = 4;
  cfg.max_seq_len = 2048;
  cfg.max_batch_tokens = 128;
  cfg.repack_b128 = true;
  cfg.dspark_k = 5;
  cfg.use_decode_graph = true;
  cfg.io_threads = 8;

  htr::Ernie55Engine eng(cfg);
  if (!eng.init()) {
    std::fprintf(stderr, "Engine init failed!\n");
    return 1;
  }

  const auto& tok = eng.tokenizer();
  std::vector<htr::ChatMessage> msgs = {
      {"user", "Write a concise, clear explanation of how unified memory architectures benefit MoE LLM inference on modern APUs.", ""}};
  auto prompt_ids = tok.encode_chat(msgs);
  std::printf("[ProbDSpark] prompt_tokens=%zu\n", prompt_ids.size());

  // 1) Baseline B=1 greedy T=0.0 for direct reference
  {
    htr::GenerationRequest req;
    req.prompt_ids = prompt_ids;
    req.max_tokens = 128;
    req.temperature = 0.0f;
    std::vector<int32_t> out;
    auto st = eng.generate(req, [&](int32_t id) { out.push_back(id); return true; });
    double tps = (st.decode_ms > 0.0) ? (1000.0 * st.completion_tokens / st.decode_ms) : 0.0;
    std::string text = tok.decode(out, true);
    if (text.size() > 140) text = text.substr(0, 140) + "...";
    std::printf("[B=1 T=0.0 greedy] toks=%d decode=%.1f ms -> %.2f tok/s | sample: %s\n",
                st.completion_tokens, st.decode_ms, tps, text.c_str());
  }

  // 2) Sweep B=1 T=0.7, top_p=0.9, top_k=50 across confidence truncation thresholds
  const float taus[] = {0.0f, 0.15f, 0.25f, 0.35f};
  for (float tau : taus) {
    htr::GenerationRequest req;
    req.prompt_ids = prompt_ids;
    req.max_tokens = 128;
    req.temperature = 0.7f;
    req.top_p = 0.9f;
    req.top_k = 50;
    req.seed = 42;
    req.conf_trunc_thresh = tau;

    std::vector<int32_t> out;
    auto st = eng.generate(req, [&](int32_t id) { out.push_back(id); return true; });
    double tps = (st.decode_ms > 0.0) ? (1000.0 * st.completion_tokens / st.decode_ms) : 0.0;
    std::string text = tok.decode(out, true);
    if (text.size() > 140) text = text.substr(0, 140) + "...";
    std::printf("[B=1 T=0.7 tau=%.2f] toks=%d decode=%.1f ms -> %.2f tok/s | sample: %s\n",
                tau, st.completion_tokens, st.decode_ms, tps, text.c_str());
  }

  // 3) Test B=4 concurrent T=0.7 + mixed T=0.0 through Ernie55Scheduler!
  htr::Ernie55Scheduler sched(eng, 4);
  sched.start();
  const char* prompts[4] = {
      "Explain why wave32 execution helps sparse MoE kernels in 3 bullet points.",
      "List 4 practical tips for benchmarking LPDDR5X bandwidth accurately.",
      "Write a short haiku about speculative decoding on unified memory.",
      "Summarize the tradeoff between KV cache quantization and recall accuracy."
  };
  const float temps[4] = {0.7f, 0.7f, 0.7f, 0.0f};
  std::vector<std::thread> threads;
  std::vector<htr::GenerationStats> stats(4);
  std::vector<std::string> texts(4);
  auto t_all0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([&, i]() {
      htr::GenerationRequest r;
      r.prompt_ids = tok.encode_chat({{"user", prompts[i], ""}});
      r.max_tokens = 96;
      r.temperature = temps[i];
      r.top_p = 0.9f;
      r.top_k = 50;
      r.seed = 100 + i;
      std::vector<int32_t> ids;
      stats[i] = sched.generate(r, [&](int32_t id) { ids.push_back(id); return true; });
      texts[i] = tok.decode(ids, true);
      if (texts[i].size() > 100) texts[i] = texts[i].substr(0, 100) + "...";
    });
  }
  for (auto& th : threads) th.join();
  double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
  int tot_toks = 0;
  double max_dec = 0.0;
  for (int i = 0; i < 4; ++i) {
    tot_toks += stats[i].completion_tokens;
    max_dec = std::max(max_dec, stats[i].decode_ms);
    std::printf("  [B=4 req%d T=%.1f] toks=%d prefill=%.1f ms decode=%.1f ms | %s\n",
                i, temps[i], stats[i].completion_tokens, stats[i].prefill_ms, stats[i].decode_ms, texts[i].c_str());
  }
  std::printf("[B=4 MIXED T=0.7/0.0] total_toks=%d decode_agg=%.2f tok/s e2e=%.2f tok/s (wall=%.1f ms)\n",
              tot_toks, 1000.0 * tot_toks / std::max(1.0, max_dec), 1000.0 * tot_toks / std::max(1.0, wall_ms), wall_ms);
  sched.stop();
  return 0;
}
