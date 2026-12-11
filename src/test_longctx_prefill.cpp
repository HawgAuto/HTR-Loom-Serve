#include "paths.hpp"
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "ernie55_engine.hpp"

int main(int argc, char** argv) {
  htr::EngineConfig cfg;
  if (argc > 1) cfg.mode = argv[1];
  else if (const char* m = std::getenv("HTR_MODE")) cfg.mode = m;
  cfg.kernel_dir = htr::kernel_dir();
  cfg.max_seqs = 1;
  cfg.max_seq_len = 32768 + 256;
  cfg.max_batch_tokens = 4096;
  cfg.repack_b128 = true;
  cfg.dspark_k = 5;
  cfg.use_decode_graph = true;

  htr::Ernie55Engine eng(cfg);
  if (!eng.init()) return 1;

  const auto& tok = eng.tokenizer();
  std::string filler =
      "The AMD Strix Halo APU integrates 16 Zen 5 CPU cores, a 40-CU RDNA 3.5 GPU, "
      "and a 32-tile XDNA2 NPU over a unified 256-bit LPDDR5X-8000 memory fabric with a 32 MiB MALL cache. ";
  auto filler_ids = tok.encode(filler);

  if (!std::getenv("HTR_PROFILE_ONLY") || std::atoi(std::getenv("HTR_PROFILE_ONLY")) == 0)
  for (int target_len : {4096, 16384, 32768}) {
    std::string user_msg = "Remember this secret code: HAWG-LOOM-7749.\n\n";
    // Approximate repeats to hit exact target_len tokens after chat render
    htr::ChatRenderOptions ropts;
    ropts.add_generation_prompt = true;
    auto base_ids = tok.encode_chat({{"user", user_msg + "\n\nWhat is the exact secret code mentioned at the very start? Reply with ONLY the code.", ""}}, ropts);
    int need = std::max(0, target_len - static_cast<int>(base_ids.size()));
    int n_rep = (need + static_cast<int>(filler_ids.size()) - 1) / static_cast<int>(filler_ids.size());
    std::string body = user_msg;
    body.reserve(user_msg.size() + size_t(n_rep) * filler.size() + 256);
    for (int r = 0; r < n_rep; ++r) body += filler;
    body += "\n\nWhat is the exact secret code mentioned at the very start? Reply with ONLY the code.";
    auto prompt = tok.encode_chat({{"user", body, ""}}, ropts);
    if (static_cast<int>(prompt.size()) > target_len) {
      // Keep prefix + suffix intact by trimming filler from middle
      int keep_head = 64;
      int keep_tail = 64;
      int trim = static_cast<int>(prompt.size()) - target_len;
      if (keep_head + trim + keep_tail < static_cast<int>(prompt.size())) {
        prompt.erase(prompt.begin() + keep_head, prompt.begin() + keep_head + trim);
      }
    }

    htr::GenerationRequest req;
    req.prompt_ids = prompt;
    req.max_tokens = 48;
    std::vector<int32_t> gen;
    auto st = eng.generate(req, [&](int32_t tid) {
      gen.push_back(tid);
      return true;
    });
    double pf_tps = double(st.prompt_tokens) / (st.prefill_ms / 1000.0);
    double dec_tps = double(st.completion_tokens) / (st.decode_ms / 1000.0);
    std::string text = tok.decode(gen, true);
    std::printf("[LONGCTX %d] prefill=%.1f ms (%.1f tok/s) | decode=%d tok in %.1f ms (%.2f tok/s) | out=\"%s\"\n",
                st.prompt_tokens, st.prefill_ms, pf_tps, st.completion_tokens, st.decode_ms, dec_tps,
                text.c_str());
    std::fflush(stdout);
  }
  eng.profile_t(4096, 0);
  eng.profile_t(4096, 16384);
  eng.profile_t(6, 128);
  eng.profile_t(12, 128);
  eng.profile_t(24, 128);
  return 0;
}
