#include "paths.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "ernie55_engine.hpp"

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  htr::EngineConfig cfg;
  cfg.model_dir = htr::model_dir();
  cfg.kernel_dir = htr::kernel_dir();
  cfg.max_seqs = 1;
  cfg.max_seq_len = 4608;
  cfg.max_batch_tokens = 4096;
  cfg.repack_b128 = true;
  cfg.dspark_k = 5;
  cfg.use_decode_graph = true;
  cfg.io_threads = 8;

  htr::Ernie55Engine eng(cfg);
  if (!eng.init()) return 1;
  const auto& tok = eng.tokenizer();

  // Build a realistic ~4096-token shared document + Turn 1 question, then Turn 2 follow-up sharing the 4096 prefix!
  std::string doc = "System engineering log for Strix Halo unified memory serving. ";
  for (int i = 0; i < 160; ++i) {
    doc += "Entry " + std::to_string(i) + ": LPDDR5X bandwidth and wave32 kernel occupancy measured at 54W PPT. ";
    if (i == 92) doc += "CRITICAL CODE: HAWG-CACHE-9942 is the verified anchor token. ";
  }
  auto turn1 = tok.encode_chat({{"user", doc + "\nQuestion 1: What is the critical code in Entry 92?", ""}});
  auto turn2 = tok.encode_chat({{"user", doc + "\nQuestion 2: Summarize Entry 92 and state the critical code.", ""}});
  int shared = 0;
  while (shared < (int)turn1.size() && shared < (int)turn2.size() && turn1[shared] == turn2[shared]) ++shared;
  std::printf("[PrefixCache] turn1=%zu toks, turn2=%zu toks, shared_prefix=%d toks (block128=%d)\n",
              turn1.size(), turn2.size(), shared, (shared / 128) * 128);

  // 1) Cold reference on turn2 (cache empty -> cleared right after)
  eng.prefix_cache().clear();
  std::vector<int32_t> ref_out;
  {
    htr::GenerationRequest r;
    r.prompt_ids = turn2;
    r.max_tokens = 64;
    r.temperature = 0.0f;
    auto st = eng.generate(r, [&](int32_t id) { ref_out.push_back(id); return true; });
    std::printf("[COLD Turn2] prefill=%.1f ms decode=%.1f ms | %s\n",
                st.prefill_ms, st.decode_ms, tok.decode(ref_out, true).substr(0, 120).c_str());
  }

  // 2) Clear cache, run Turn 1 (populates Block-128 cache), then run Turn 2 (hits cache!)
  eng.prefix_cache().clear();
  {
    htr::GenerationRequest r;
    r.prompt_ids = turn1;
    r.max_tokens = 32;
    r.temperature = 0.0f;
    std::vector<int32_t> o1;
    auto st = eng.generate(r, [&](int32_t id) { o1.push_back(id); return true; });
    std::printf("[POPULATE Turn1] prefill=%.1f ms cache_entries=%zu cache_mb=%.2f\n",
                st.prefill_ms, eng.prefix_cache().num_entries(),
                eng.prefix_cache().used_bytes() / (1024.0 * 1024.0));
  }
  std::vector<int32_t> cached_out;
  {
    htr::GenerationRequest r;
    r.prompt_ids = turn2;
    r.max_tokens = 64;
    r.temperature = 0.0f;
    auto st = eng.generate(r, [&](int32_t id) { cached_out.push_back(id); return true; });
    std::printf("[CACHED Turn2] prefill=%.1f ms decode=%.1f ms | %s\n",
                st.prefill_ms, st.decode_ms, tok.decode(cached_out, true).substr(0, 120).c_str());
  }

  int match = 0;
  for (size_t i = 0; i < std::min(ref_out.size(), cached_out.size()); ++i) {
    if (ref_out[i] == cached_out[i]) ++match;
  }
  std::printf("[PARITY CHECK] matched %d / %zu tokens (exact=%s)\n",
              match, ref_out.size(), (ref_out == cached_out) ? "YES" : "NO");

  // 3) Quick check of faster T=0.7 tau=0.25 without redundant greedy Markov pass!
  {
    auto p = tok.encode_chat({{"user", "Write a concise, clear explanation of how unified memory architectures benefit MoE LLM inference on modern APUs.", ""}});
    htr::GenerationRequest r;
    r.prompt_ids = p;
    r.max_tokens = 128;
    r.temperature = 0.7f;
    r.top_p = 0.9f;
    r.top_k = 50;
    r.seed = 42;
    r.conf_trunc_thresh = 0.25f;
    std::vector<int32_t> o;
    auto st = eng.generate(r, [&](int32_t id) { o.push_back(id); return true; });
    std::printf("[FAST T=0.7 tau=0.25] toks=%d decode=%.1f ms -> %.2f tok/s\n",
                st.completion_tokens, st.decode_ms, 1000.0 * st.completion_tokens / std::max(1.0, st.decode_ms));
  }
  return (ref_out == cached_out) ? 0 : 2;
}
