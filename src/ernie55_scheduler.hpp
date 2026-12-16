#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include "ernie55_engine.hpp"
#include "dual_sam.hpp"
#include "serve_metrics.hpp"

namespace htr {

// Continuous-batching B=1..8 scheduler with dynamic DSpark K tiers:
//   B == 1 -> K = min(cfg_k, 5)
//   B == 2 -> K = min(cfg_k, 3)
//   B >= 3 -> K = min(cfg_k, 2)
class Ernie55Scheduler {
 public:
  explicit Ernie55Scheduler(Ernie55Engine& engine, int max_seqs = 8);
  ~Ernie55Scheduler();

  void start();
  void stop();
  void set_k_tiers(int k_b2, int k_b4, int k_b8) {
    k_b2_.store(k_b2, std::memory_order_relaxed);
    k_b4_.store(k_b4, std::memory_order_relaxed);
    k_b8_.store(k_b8, std::memory_order_relaxed);
  }
  void set_conf_head_tau(float tau) { conf_head_tau_.store(tau, std::memory_order_relaxed); }
  void set_prefill_yield(bool enabled) { prefill_yield_.store(enabled, std::memory_order_relaxed); }
  void set_tree_enabled(bool enabled) { tree_enabled_.store(enabled, std::memory_order_relaxed); }
  void set_adapt_k_enabled(bool enabled) { adapt_k_enabled_.store(enabled, std::memory_order_relaxed); }

  // Thread-safe GenerationFn target for OpenAiHttpServer (blocks caller until completion, streaming via emit).
  GenerationStats generate(const GenerationRequest& req, const TokenEmitFn& emit);

 private:
  struct Job {
    GenerationRequest req;
    TokenEmitFn emit;
    GenerationStats stats;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    int seq_id = -1;
    int cur_pos = 0;
    int32_t next_tok = 0;
    SamplingParams sp;
    SamplerRng rng{0};
    bool is_prob() const { return sp.temperature > 1e-6f; }
    std::chrono::steady_clock::time_point t_decode_start;
    std::chrono::steady_clock::time_point t_last_emit;  // /metrics decode-time accounting
    std::unique_ptr<SuffixDraftMatcher> sam;
    int sam_cooldown = 0;
    int sam_streak = 0;
    int hi_cooldown = 0;
    // S4.3 AdaptiveSpecController per-job EMA state (B=1 sampled)
    float ema_acc = 2.0f;
    int adapt_steps = 0;
    int adapt_m1_probe = 0;
    float ema_spec_ms_per_tok = 0.0f;
    static int context_bucket(int pos) {
      if (pos < 2048) return 0;
      if (pos < 32768) return 1;
      if (pos < 131072) return 2;
      return 3;
    }
    // S6.1 --think-budget per-job state
    bool in_think = false;
    int think_limit = 0;
    int think_used = 0;
    std::vector<int32_t> forced_close_ids;
    // PHOTON Mid-<think> Hop-2 Lazy Island Refresh state
    bool is_photon = false;
    bool photon_in_think = false;
    int photon_hop2_budget = 0;
    int photon_hop2_next_idx = 0;
    std::vector<int> photon_hop2_triggers;
    std::vector<int32_t> hop2_toks;
  };

  void worker_loop();
  void finish_job(const std::shared_ptr<Job>& job, const char* reason);
  bool emit_token(const std::shared_ptr<Job>& job, int32_t tok);
  bool maybe_force_close_think(const std::shared_ptr<Job>& job, int max_seq,
                               std::vector<float>& w_logits, SparseProbs& w_probs,
                               SamplerScratch& w_scratch);

  Ernie55Engine& eng_;
  float calibrated_m1_ms_[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int max_seqs_ = 8;
  std::atomic<bool> running_{false};
  std::thread worker_;
  std::mutex q_mu_;
  std::condition_variable q_cv_;
  std::queue<std::shared_ptr<Job>> pending_;
  std::atomic<int> k_b2_{3};
  std::atomic<int> k_b4_{3};
  std::atomic<int> k_b8_{3};
  std::atomic<int> k_b16_{1};
  std::atomic<int> k_b32_{0};
  std::atomic<float> conf_head_tau_{0.35f};
  std::atomic<bool> prefill_yield_{false};
  std::atomic<bool> tree_enabled_{true};
  std::atomic<bool> adapt_k_enabled_{true};
};

}  // namespace htr
