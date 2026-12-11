#include "ernie55_engine.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  htr::EngineConfig cfg;
  cfg.max_layers = 43;
  cfg.load_experts = true;
  cfg.repack_b128 = true;
  cfg.use_decode_graph = true;
  cfg.max_seqs = 1;
  cfg.max_seq_len = 256;
  cfg.max_batch_tokens = 64;
  cfg.io_threads = 8;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-graph") == 0) cfg.use_decode_graph = false;
    else if (std::strcmp(argv[i], "--native") == 0) cfg.repack_b128 = false;
  }

  std::printf("=== FULL 43L BARE-HOST ERNIE-5.5 E2E (w32soa4=%d, HrxGraph=%d) ===\n",
              int(cfg.repack_b128), int(cfg.use_decode_graph));
  auto t_init0 = std::chrono::steady_clock::now();
  htr::Ernie55Engine eng(cfg);
  if (!eng.init()) return 1;
  double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();
  std::printf("[COLD START] Total init: %.2f s\n", init_s);

  // Prompt 1: Short direct math (verifies graph match + exact answer)
  {
    std::vector<htr::ChatMessage> msgs = {{"user", "What is 2 + 2? Answer in one short sentence.", ""}};
    htr::ChatRenderOptions ropts; ropts.add_generation_prompt = true; ropts.enable_thinking = false;
    htr::GenerationRequest req; req.prompt_ids = eng.tokenizer().encode_chat(msgs, ropts); req.max_tokens = 32;
    std::printf("\n[PROMPT 1] %zu tok -> [OUT] ", req.prompt_ids.size());
    std::fflush(stdout);
    auto st = eng.generate(req, [&](int32_t tid) {
      std::printf("%s", eng.tokenizer().decode_token(tid, false).c_str());
      std::fflush(stdout);
      return true;
    });
    double tps = (st.completion_tokens > 1) ? ((st.completion_tokens - 1) * 1000.0 / st.decode_ms) : 0.0;
    std::printf("\n[STATS 1] prompt=%d (%.1f ms) gen=%d (%.1f ms = %.2f tok/s, %.2f ms/tok)\n",
                st.prompt_tokens, st.prefill_ms, st.completion_tokens, st.decode_ms, tps,
                st.completion_tokens > 1 ? st.decode_ms / (st.completion_tokens - 1) : 0.0);
  }

  // Prompt 2: Longer 80-token generation (steady-state warm HrxGraph tok/s measurement!)
  {
    std::vector<htr::ChatMessage> msgs = {{"user", "Explain how GPU unified memory works in 3 concise bullet points.", ""}};
    htr::ChatRenderOptions ropts; ropts.add_generation_prompt = true; ropts.enable_thinking = false;
    htr::GenerationRequest req; req.prompt_ids = eng.tokenizer().encode_chat(msgs, ropts); req.max_tokens = 80;
    std::printf("\n[PROMPT 2] %zu tok -> [OUT] ", req.prompt_ids.size());
    std::fflush(stdout);
    auto st = eng.generate(req, [&](int32_t tid) {
      std::printf("%s", eng.tokenizer().decode_token(tid, false).c_str());
      std::fflush(stdout);
      return true;
    });
    double tps = (st.completion_tokens > 1) ? ((st.completion_tokens - 1) * 1000.0 / st.decode_ms) : 0.0;
    std::printf("\n[STATS 2] prompt=%d (%.1f ms) gen=%d (%.1f ms = %.2f tok/s, %.2f ms/tok) finish=%s\n",
                st.prompt_tokens, st.prefill_ms, st.completion_tokens, st.decode_ms, tps,
                st.completion_tokens > 1 ? st.decode_ms / (st.completion_tokens - 1) : 0.0,
                st.finish_reason.c_str());
  }

  // Per-component timing profile at pos=64
  eng.profile_decode_t1(0, 1233, 64);
  return 0;
}
