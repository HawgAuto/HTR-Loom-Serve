#include "ernie55_scheduler.hpp"

#include <algorithm>
#include <limits>
#include <cstdio>
#include <cstdlib>

namespace htr {

Ernie55Scheduler::Ernie55Scheduler(Ernie55Engine& engine, int max_seqs)
    : eng_(engine), max_seqs_(std::max(1, max_seqs)) {
  if (const char* ev = std::getenv("HTR_K_B2")) k_b2_.store(std::atoi(ev), std::memory_order_relaxed);
  if (const char* ev = std::getenv("HTR_K_B4")) k_b4_.store(std::atoi(ev), std::memory_order_relaxed);
  if (const char* ev = std::getenv("HTR_K_B8")) k_b8_.store(std::atoi(ev), std::memory_order_relaxed);
  if (const char* ev = std::getenv("HTR_DSPARK_CONF_HEAD_TAU")) conf_head_tau_.store(std::strtof(ev, nullptr), std::memory_order_relaxed);
  if (const char* ev = std::getenv("HTR_PREFILL_YIELD")) prefill_yield_.store(std::atoi(ev) != 0, std::memory_order_relaxed);
}

Ernie55Scheduler::~Ernie55Scheduler() { stop(); }

void Ernie55Scheduler::start() {
  if (running_.exchange(true)) return;
  worker_ = std::thread(&Ernie55Scheduler::worker_loop, this);
}

void Ernie55Scheduler::stop() {
  if (!running_.exchange(false)) return;
  q_cv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

GenerationStats Ernie55Scheduler::generate(const GenerationRequest& req, const TokenEmitFn& emit) {
  auto job = std::make_shared<Job>();
  job->req = req;
  job->emit = emit;
  job->stats.prompt_tokens = static_cast<int>(req.prompt_ids.size());
  job->sp.temperature = req.temperature;
  job->sp.top_p = req.top_p;
  job->sp.top_k = req.top_k;
  job->sp.seed = req.seed;
  static const float env_conf_trunc = std::getenv("HTR_DSPARK_CONF_TRUNC")
                                          ? static_cast<float>(std::atof(std::getenv("HTR_DSPARK_CONF_TRUNC")))
                                          : 0.0f;
  job->sp.conf_trunc_thresh = (req.conf_trunc_thresh > 0.0f) ? req.conf_trunc_thresh : env_conf_trunc;
  job->rng = SamplerRng(req.seed);
  {
    auto& sm = ServeMetrics::get();
    sm.requests_total.fetch_add(1, std::memory_order_relaxed);
    sm.queued.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(q_mu_);
    pending_.push(job);
  }
  q_cv_.notify_one();

  std::unique_lock<std::mutex> lk(job->mu);
  job->cv.wait(lk, [&]() { return job->done; });
  return job->stats;
}

void Ernie55Scheduler::finish_job(const std::shared_ptr<Job>& job, const char* reason) {
  auto t_end = std::chrono::steady_clock::now();
  job->stats.decode_ms = std::chrono::duration<double, std::milli>(t_end - job->t_decode_start).count();
  job->stats.finish_reason = reason;
  {
    auto& sm = ServeMetrics::get();
    sm.active.fetch_sub(1, std::memory_order_relaxed);
    const std::string r(reason);
    (r == "stop" ? sm.requests_finished_stop : r == "length" ? sm.requests_finished_length : sm.requests_finished_abort)
        .fetch_add(1, std::memory_order_relaxed);
  }
  {
    std::lock_guard<std::mutex> lk(job->mu);
    job->done = true;
  }
  job->cv.notify_one();
}

bool Ernie55Scheduler::emit_token(const std::shared_ptr<Job>& job, int32_t tok) {
  if (tok == eng_.tokenizer().eos_id() || tok == eng_.tokenizer().im_end_id()) {
    finish_job(job, "stop");
    return false;
  }
  if (!job->emit(tok)) {
    finish_job(job, "abort");
    return false;
  }
  ++job->stats.completion_tokens;
  {
    auto& sm = ServeMetrics::get();
    const auto now = std::chrono::steady_clock::now();
    sm.output_tokens.fetch_add(1, std::memory_order_relaxed);
    sm.decode_ns.fetch_add(static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - job->t_last_emit).count()), std::memory_order_relaxed);
    job->t_last_emit = now;
  }
  if (job->stats.completion_tokens >= job->req.max_tokens) {
    finish_job(job, "length");
    return false;
  }
  return true;
}

void Ernie55Scheduler::worker_loop() {
  constexpr int V = Ernie55Config::VOCAB_SIZE;
  std::vector<int> free_seqs;
  for (int i = max_seqs_ - 1; i >= 0; --i) free_seqs.push_back(i);
  std::vector<std::shared_ptr<Job>> active;
  int batch_steps = 0, batch_acc_sum = 0, batch_req_sum = 0;
  double batch_draft_ms = 0, batch_verify_ms = 0, batch_ctx_ms = 0;
  static const bool e3_prof = (std::getenv("HTR_E3_PROF") && std::atoi(std::getenv("HTR_E3_PROF")) != 0);
  double e3_draft_gpu_ms = 0, e3_draft_d2h_ms = 0, e3_draft_cpu_ms = 0;
  double e3_verify_d2h_ms = 0, e3_verify_cpu_ms = 0;
  // E2 persistent worker-owned scratch buffers (zero steady-state mmap/munmap churn)
  SamplerScratch w_scratch;
  std::vector<float> w_step_logits, w_t_logits, w_p_logits, w_confs;
  SparseProbs w_p_probs, w_t_probs;
  std::vector<SparseProbs> w_b1_draft_probs;
  std::vector<std::vector<SparseProbs>> w_batch_draft_probs;
  std::vector<std::vector<int32_t>> w_drafts;
  std::vector<int32_t> w_prev_vec, w_prev_all, w_out_toks, w_b1_draft_toks, w_b1_target_pred, w_b1_vin;
  std::vector<uint8_t> w_seq_done;
  std::vector<int> w_k_effs, w_valid_lens, w_sids, w_cpos;
  std::vector<int32_t> w_anchors;
  std::vector<BatchSeqSpec> w_vbatch;
  std::shared_ptr<Job> pf_job;
  Ernie55Engine::PrefillCursor pf_cur;
  std::chrono::steady_clock::time_point pf_t0;

  while (true) {
    // 1) Admit pending requests into free seq_id slots (with E6 chunk-yielding when active streams exist)
    {
      const bool do_yield = prefill_yield_.load(std::memory_order_relaxed);
      std::unique_lock<std::mutex> lk(q_mu_);
      if (active.empty() && !pf_job) {
        q_cv_.wait(lk, [&]() { return !pending_.empty() || !running_.load(); });
      }
      if (!running_.load() && active.empty() && pending_.empty() && !pf_job) break;

      while (pf_job || (!pending_.empty() && !free_seqs.empty())) {
        const int max_seq = eng_.max_seq_len();
        if (!pf_job) {
          auto job = pending_.front();
          pending_.pop();
          auto min_it = std::min_element(free_seqs.begin(), free_seqs.end());
          job->seq_id = *min_it;
          free_seqs.erase(min_it);
          lk.unlock();
          ServeMetrics::get().queued.fetch_sub(1, std::memory_order_relaxed);
          ServeMetrics::get().active.fetch_add(1, std::memory_order_relaxed);

          const int prompt_n = static_cast<int>(job->req.prompt_ids.size());
          if (prompt_n <= 0 || prompt_n > max_seq || job->req.max_tokens <= 0) {
            finish_job(job, "length");
            free_seqs.push_back(job->seq_id);
            lk.lock();
            continue;
          }
          pf_job = std::move(job);
          pf_cur = Ernie55Engine::PrefillCursor{};
          pf_cur.seq_id = pf_job->seq_id;
          pf_cur.use_dspark = eng_.dspark_enabled() && (pf_job->req.max_tokens > 1) && (prompt_n < max_seq);
          pf_t0 = std::chrono::steady_clock::now();
        } else {
          lk.unlock();
        }

        bool finished_pf = false;
        if (do_yield && !active.empty()) {
          finished_pf = eng_.prefill_prompt_chunk(pf_cur, pf_job->req.prompt_ids);
        } else {
          while (!eng_.prefill_prompt_chunk(pf_cur, pf_job->req.prompt_ids)) {}
          finished_pf = true;
        }

        if (!finished_pf) {
          // Yield after one complete chunk so active decode streams run one step with bounded pause!
          break;
        }

        auto job = std::move(pf_job);
        const int prefix_hit = pf_cur.start_pos;
        int32_t first_tok = pf_cur.first_tok;
        if (job->is_prob() || !job->req.first_token_ban.empty()) {
          eng_.copy_target_logits_f32(1, w_p_logits);
          for (int32_t b : job->req.first_token_ban) {
            if (b >= 0 && b < V) w_p_logits[static_cast<size_t>(b)] = -std::numeric_limits<float>::infinity();
          }
          if (job->is_prob()) {
            (void)compute_filtered_probs_sparse(w_p_logits.data(), V, job->sp, w_p_probs, w_scratch);
            first_tok = sample_from_sparse_probs(w_p_probs, job->rng);
          } else {
            first_tok = static_cast<int32_t>(std::max_element(w_p_logits.begin(), w_p_logits.begin() + V) - w_p_logits.begin());
          }
        }
        auto t1 = std::chrono::steady_clock::now();
        job->stats.prefill_ms = std::chrono::duration<double, std::milli>(t1 - pf_t0).count();
        job->t_decode_start = t1;
        job->t_last_emit = t1;
        {
          auto& sm = ServeMetrics::get();
          const uint64_t n_prompt = job->req.prompt_ids.size();
          const uint64_t n_hit = static_cast<uint64_t>(std::clamp<int64_t>(prefix_hit, 0, static_cast<int64_t>(n_prompt)));
          sm.input_tokens.fetch_add(n_prompt, std::memory_order_relaxed);
          sm.prefix_cached.fetch_add(n_hit, std::memory_order_relaxed);
          sm.prefill_computed.fetch_add(n_prompt - n_hit, std::memory_order_relaxed);
          sm.prefill_ns.fetch_add(static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - pf_t0).count()), std::memory_order_relaxed);
        }
        job->cur_pos = job->stats.prompt_tokens;
        job->next_tok = first_tok;
        if (!std::getenv("HTR_DUAL_SAM") || std::atoi(std::getenv("HTR_DUAL_SAM")) != 0) {
          job->sam = std::make_unique<SuffixDraftMatcher>();
          job->sam->push_many(job->req.prompt_ids.data(), job->req.prompt_ids.size());
          job->sam->push(first_tok);
        }
        {
          const int n_chk = std::min(32, static_cast<int>(job->req.prompt_ids.size()));
          for (int i = static_cast<int>(job->req.prompt_ids.size()) - n_chk; i < static_cast<int>(job->req.prompt_ids.size()); ++i) {
            if (job->req.prompt_ids[i] >= 65536) { job->hi_cooldown = 32; break; }
          }
          if (first_tok >= 65536) job->hi_cooldown = 32;
        }

        if (emit_token(job, first_tok)) {
          if (job->cur_pos >= max_seq) {
            finish_job(job, "length");
            free_seqs.push_back(job->seq_id);
          } else {
            active.push_back(job);
            std::sort(active.begin(), active.end(),
                      [](const std::shared_ptr<Job>& a, const std::shared_ptr<Job>& b) {
                        return a->seq_id < b->seq_id;
                      });
          }
        } else {
          free_seqs.push_back(job->seq_id);
        }

        if (do_yield && !active.empty()) {
          // After completing one prefill while active streams exist, give them a decode turn before admitting another!
          break;
        }
        lk.lock();
      }
    }

    if (active.empty()) continue;
    const int max_seq = eng_.max_seq_len();
    {
      std::vector<std::shared_ptr<Job>> still_alive;
      still_alive.reserve(active.size());
      for (auto& j : active) {
        if (j->cur_pos >= max_seq) {
          finish_job(j, "length");
          free_seqs.push_back(j->seq_id);
        } else {
          still_alive.push_back(std::move(j));
        }
      }
      active.swap(still_alive);
      if (active.empty()) continue;
    }

    const int B = static_cast<int>(active.size());
    const bool use_ds = eng_.dspark_enabled();
    int K = 0;
    if (use_ds) {
      if (B == 1) K = 5;
      else if (B <= 2) K = k_b2_.load(std::memory_order_relaxed);
      else if (B <= 4) K = k_b4_.load(std::memory_order_relaxed);
      else K = k_b8_.load(std::memory_order_relaxed);
      // E0 hard pre-draft clamp: keep BOTH draft [cur_pos..cur_pos+K-1] and verify [cur_pos..cur_pos+K] strictly < max_seq!
      int min_room = K;
      for (int b = 0; b < B; ++b) {
        const int ctx_room = std::max(0, max_seq - 1 - active[b]->cur_pos);
        const int tok_room = std::max(0, active[b]->req.max_tokens - active[b]->stats.completion_tokens - 1);
        min_room = std::min(min_room, std::min(ctx_room, tok_room));
      }
      K = std::max(0, min_room);
    }

    // 2) Single-sequence fast path (uses HrxGraph when seq_id == 0!)
    if (B == 1 && active[0]->seq_id == 0) {
      auto& job = active[0];
      if (K == 0) {
        int32_t tok = eng_.forward_step(0, {job->next_tok}, job->cur_pos++);
        if (job->is_prob()) {
          eng_.copy_target_logits_f32(1, w_p_logits);
          (void)compute_filtered_probs_sparse(w_p_logits.data(), V, job->sp, w_p_probs, w_scratch);
          tok = sample_from_sparse_probs(w_p_probs, job->rng);
        }
        job->next_tok = tok;
        if (!emit_token(job, tok)) {
          free_seqs.push_back(job->seq_id);
          active.clear();
        }
      } else if (!job->is_prob()) {
        std::vector<int32_t> draft_toks, target_pred;
        int k_eff = K;
        bool used_sam = false;
        static const int sam_min_m = std::getenv("HTR_DUAL_SAM_MIN") ? std::max(4, std::atoi(std::getenv("HTR_DUAL_SAM_MIN"))) : 4;
        if (job->sam && job->sam_cooldown == 0) {
          int n_sam = job->sam->propose(K, sam_min_m, draft_toks);
          if (n_sam >= 2) { k_eff = n_sam; used_sam = true; }
        }
        if (!used_sam) {
          eng_.run_dspark_draft(0, job->next_tok, job->cur_pos, K, draft_toks, /*allow_shortlist=*/(job->hi_cooldown == 0));
          static const float b1_conf_tau = []() {
            const char* ev = std::getenv("HTR_DSPARK_CONF_HEAD_TAU");
            return ev ? std::strtof(ev, nullptr) : 0.35f;
          }();
          static const int b1_conf_min_k = []() {
            const char* ev = std::getenv("HTR_DSPARK_CONF_MIN_K");
            return ev ? std::max(0, std::atoi(ev)) : 0;
          }();
          if (b1_conf_tau > 0.0f && eng_.has_dspark_conf_head()) {
            std::vector<int32_t> prev_toks(K);
            prev_toks[0] = job->next_tok;
            for (int i = 1; i < K; ++i) prev_toks[i] = draft_toks[i - 1];
            std::vector<float> confs;
            eng_.compute_dspark_confidence_head(1, K, prev_toks.data(), confs);
            for (int i = b1_conf_min_k; i < K; ++i) {
              if (confs[i] < b1_conf_tau) { k_eff = i; break; }
            }
          }
        }
        const int b1g_room = std::max(0, std::min(max_seq - 1 - job->cur_pos,
                                                  job->req.max_tokens - job->stats.completion_tokens - 1));
        if (k_eff > b1g_room) k_eff = b1g_room;
        std::vector<int32_t> vin(k_eff + 1);
        vin[0] = job->next_tok;
        for (int i = 0; i < k_eff; ++i) vin[i + 1] = draft_toks[i];
        eng_.forward_step_ex(0, vin, job->cur_pos, true, true, &target_pred);
        int n_acc = 0;
        while (n_acc < k_eff && target_pred[n_acc] == draft_toks[n_acc]) ++n_acc;
        int32_t bonus = target_pred[n_acc];
        ServeMetrics::get().note_draft(k_eff, n_acc);
        if (job->sam) {
          for (int i = 0; i < n_acc; ++i) job->sam->push(draft_toks[i]);
          job->sam->push(bonus);
          if (used_sam) { if (n_acc < 2) job->sam_cooldown = 2; }
          else if (job->sam_cooldown > 0) --job->sam_cooldown;
        }
        if (bonus >= 65536) job->hi_cooldown = 32;
        else if (job->hi_cooldown > 0) job->hi_cooldown = std::max(0, job->hi_cooldown - (n_acc + 1));
        bool alive = true;
        for (int i = 0; i < n_acc && alive; ++i) alive = emit_token(job, draft_toks[i]);
        if (alive) alive = emit_token(job, bonus);
        if (alive) {
          eng_.commit_c128_tokens(0, job->cur_pos, 0, n_acc + 1);
          eng_.precompute_draft_context_kv(0, job->cur_pos, n_acc + 1, 0);
          // Disjoint draft_ctx_{pos,slots} buffers + same in-order stream -> no sync before next draft_graph!
          job->cur_pos += (n_acc + 1);
          job->next_tok = bonus;
        } else {
          free_seqs.push_back(job->seq_id);
          active.clear();
        }
      } else {
        // Exact T > 0 probabilistic rejection sampling + optional confidence-based verify truncation
        w_b1_draft_toks.clear();
        w_b1_target_pred.clear();
        int k_eff = 0;
        bool used_sam = false;
        static const int sam_min_mp = std::getenv("HTR_DUAL_SAM_MIN") ? std::max(4, std::atoi(std::getenv("HTR_DUAL_SAM_MIN"))) : 4;
        if (job->sam && job->sam_cooldown == 0) {
          int n_sam = job->sam->propose(K, sam_min_mp, w_b1_draft_toks);
          if (n_sam >= 2) { k_eff = n_sam; used_sam = true; }
        }
        if (!used_sam) {
          eng_.run_dspark_draft_prob_sparse(0, job->next_tok, job->cur_pos, K, job->sp, job->rng,
                                            w_b1_draft_toks, w_b1_draft_probs, k_eff,
                                            /*allow_shortlist=*/(job->hi_cooldown == 0));
          const float b1p_conf_tau = conf_head_tau_.load(std::memory_order_relaxed);
          static const int b1p_conf_min_k = []() {
            const char* ev = std::getenv("HTR_DSPARK_CONF_MIN_K");
            return ev ? std::max(0, std::atoi(ev)) : 0;
          }();
          if (b1p_conf_tau > 0.0f && eng_.has_dspark_conf_head() && k_eff > b1p_conf_min_k) {
            w_prev_all.resize(static_cast<size_t>(K));
            w_prev_all[0] = job->next_tok;
            for (int i = 1; i < K; ++i) {
              w_prev_all[static_cast<size_t>(i)] = (i - 1 < k_eff) ? w_b1_draft_toks[static_cast<size_t>(i - 1)] : 0;
            }
            eng_.compute_dspark_confidence_head(1, K, w_prev_all.data(), w_confs);
            for (int i = b1p_conf_min_k; i < k_eff; ++i) {
              if (w_confs[static_cast<size_t>(i)] < b1p_conf_tau) { k_eff = i; break; }
            }
          }
        }
        const int b1p_room = std::max(0, std::min(max_seq - 1 - job->cur_pos,
                                                  job->req.max_tokens - job->stats.completion_tokens - 1));
        if (k_eff > b1p_room) k_eff = b1p_room;
        w_b1_vin.resize(static_cast<size_t>(k_eff + 1));
        w_b1_vin[0] = job->next_tok;
        for (int i = 0; i < k_eff; ++i) w_b1_vin[static_cast<size_t>(i + 1)] = w_b1_draft_toks[static_cast<size_t>(i)];
        eng_.forward_step_ex(0, w_b1_vin, job->cur_pos, true, true, &w_b1_target_pred);

        eng_.copy_target_logits_f32(k_eff + 1, w_t_logits);

        int n_acc = 0;
        int32_t bonus = 0;
        bool rejected = false;
        for (int i = 0; i < k_eff; ++i) {
          (void)compute_filtered_probs_sparse(w_t_logits.data() + static_cast<size_t>(i) * V, V, job->sp, w_t_probs, w_scratch);
          const int32_t x = w_b1_draft_toks[static_cast<size_t>(i)];
          const float px = w_t_probs.prob_of(x);
          if (used_sam) {
            if (job->rng.next_f32() < px) {
              ++n_acc;
            } else {
              bonus = sample_excluding_sparse_probs(w_t_probs, x, job->rng);
              rejected = true;
              break;
            }
          } else {
            const float qx = w_b1_draft_probs[static_cast<size_t>(i)].prob_of(x);
            const float acc_p = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
            if (job->rng.next_f32() < acc_p) {
              ++n_acc;
            } else {
              bonus = sample_residual_sparse_probs(w_t_probs, w_b1_draft_probs[static_cast<size_t>(i)], job->rng);
              rejected = true;
              break;
            }
          }
        }
        if (!rejected) {
          (void)compute_filtered_probs_sparse(w_t_logits.data() + static_cast<size_t>(k_eff) * V, V, job->sp, w_t_probs, w_scratch);
          bonus = sample_from_sparse_probs(w_t_probs, job->rng);
        }
        const auto& draft_toks = w_b1_draft_toks;
        ServeMetrics::get().note_draft(k_eff, n_acc);

        if (job->sam) {
          for (int i = 0; i < n_acc; ++i) job->sam->push(draft_toks[i]);
          job->sam->push(bonus);
          if (used_sam) { if (n_acc < 2) job->sam_cooldown = 2; }
          else if (job->sam_cooldown > 0) --job->sam_cooldown;
        }
        if (bonus >= 65536) job->hi_cooldown = 32;
        else if (job->hi_cooldown > 0) job->hi_cooldown = std::max(0, job->hi_cooldown - (n_acc + 1));
        bool alive = true;
        for (int i = 0; i < n_acc && alive; ++i) alive = emit_token(job, draft_toks[i]);
        if (alive) alive = emit_token(job, bonus);
        if (alive) {
          eng_.commit_c128_tokens(0, job->cur_pos, 0, n_acc + 1);
          eng_.precompute_draft_context_kv(0, job->cur_pos, n_acc + 1, 0);
          job->cur_pos += (n_acc + 1);
          job->next_tok = bonus;
        } else {
          free_seqs.push_back(job->seq_id);
          active.clear();
        }
      }
      if (active.empty() && batch_steps > 0) {
        std::printf("  [BATCH-DSpark] steps=%d mean_acc=%.2f (+1=%.2f) | draft=%.1f ms verify=%.1f ms ctx=%.1f ms\n",
                    batch_steps, double(batch_acc_sum) / std::max(1, batch_req_sum),
                    1.0 + double(batch_acc_sum) / std::max(1, batch_req_sum),
                    batch_draft_ms / batch_steps, batch_verify_ms / batch_steps, batch_ctx_ms / batch_steps);
        if (e3_prof) {
          std::printf("  [E3-PROF] per-step ms: draft_gpu=%.2f draft_d2h=%.2f draft_cpu=%.2f | verify_d2h=%.2f verify_cpu=%.2f\n",
                      e3_draft_gpu_ms / batch_steps, e3_draft_d2h_ms / batch_steps, e3_draft_cpu_ms / batch_steps,
                      e3_verify_d2h_ms / batch_steps, e3_verify_cpu_ms / batch_steps);
        }
        batch_steps = batch_acc_sum = batch_req_sum = 0;
        batch_draft_ms = batch_verify_ms = batch_ctx_ms = 0;
        e3_draft_gpu_ms = e3_draft_d2h_ms = e3_draft_cpu_ms = e3_verify_d2h_ms = e3_verify_cpu_ms = 0;
      }
      continue;
    }

    // 3) Multi-sequence continuous batch step (B >= 2, or B==1 on seq_id > 0)
    bool any_prob = false;
    for (int b = 0; b < B; ++b) {
      if (active[b]->is_prob()) { any_prob = true; break; }
    }

    if (K == 0) {
      std::vector<BatchSeqSpec> batch(B);
      for (int b = 0; b < B; ++b) {
        batch[b].seq_id = active[b]->seq_id;
        batch[b].start_pos = active[b]->cur_pos;
        batch[b].tokens = {active[b]->next_tok};
      }
      std::vector<int32_t> out_toks;
      eng_.forward_batch_step(batch, false, true, out_toks);
      if (any_prob) {
        eng_.copy_target_logits_f32(B, w_t_logits);
        for (int b = 0; b < B; ++b) {
          if (active[b]->is_prob()) {
            (void)compute_filtered_probs_sparse(w_t_logits.data() + static_cast<size_t>(batch[b].tok_off) * V,
                                                V, active[b]->sp, w_t_probs, w_scratch);
            out_toks[batch[b].tok_off] = sample_from_sparse_probs(w_t_probs, active[b]->rng);
          }
        }
      }
      std::vector<int> ones(B, 1);
      eng_.commit_c128_batch(batch, ones);
      std::vector<std::shared_ptr<Job>> next_active;
      for (int b = 0; b < B; ++b) {
        int32_t tok = out_toks[batch[b].tok_off];
        active[b]->cur_pos += 1;
        active[b]->next_tok = tok;
        if (emit_token(active[b], tok)) next_active.push_back(active[b]);
        else free_seqs.push_back(active[b]->seq_id);
      }
      active.swap(next_active);
    } else {
      w_sids.resize(static_cast<size_t>(B));
      w_cpos.resize(static_cast<size_t>(B));
      w_anchors.resize(static_cast<size_t>(B));
      for (int b = 0; b < B; ++b) {
        w_sids[static_cast<size_t>(b)] = active[b]->seq_id;
        w_cpos[static_cast<size_t>(b)] = active[b]->cur_pos;
        w_anchors[static_cast<size_t>(b)] = active[b]->next_tok;
      }
      auto& sids = w_sids;
      auto& cpos = w_cpos;
      auto& anchors = w_anchors;
      auto& drafts = w_drafts;
      w_k_effs.assign(static_cast<size_t>(B), K);
      auto& k_effs = w_k_effs;

      auto bt0 = std::chrono::steady_clock::now();
      static const bool use_prob_sl_bat = (std::getenv("HTR_DSPARK_PROB_SHORTLIST") && std::atoi(std::getenv("HTR_DSPARK_PROB_SHORTLIST")) != 0);
      bool bat_allow_sl = true;
      for (int b = 0; b < B; ++b) {
        if (active[b]->hi_cooldown > 0 || anchors[b] >= 65536) { bat_allow_sl = false; break; }
      }
      const bool do_bat_sl = (!any_prob) ? bat_allow_sl : (use_prob_sl_bat && bat_allow_sl);
      const int V_draft = (eng_.dspark_shortlist_enabled() && do_bat_sl) ? 65536 : V;
      eng_.run_dspark_draft_batch(sids, anchors, cpos, K, drafts, /*allow_shortlist=*/do_bat_sl, /*run_markov_argmax=*/!any_prob);
      if (any_prob) {
        if (static_cast<int>(w_batch_draft_probs.size()) < B) w_batch_draft_probs.resize(static_cast<size_t>(B));
        w_prev_vec.resize(static_cast<size_t>(B));
        w_seq_done.assign(static_cast<size_t>(B), 0);
        for (int b = 0; b < B; ++b) {
          w_prev_vec[static_cast<size_t>(b)] = anchors[static_cast<size_t>(b)];
          drafts[static_cast<size_t>(b)].clear();
          if (active[b]->is_prob() && static_cast<int>(w_batch_draft_probs[static_cast<size_t>(b)].size()) < K) {
            w_batch_draft_probs[static_cast<size_t>(b)].resize(static_cast<size_t>(K));
          }
        }
        for (int i = 0; i < K; ++i) {
          bool any_alive = false;
          for (int b = 0; b < B; ++b) if (!w_seq_done[static_cast<size_t>(b)]) { any_alive = true; break; }
          if (!any_alive) break;
          eng_.run_dspark_draft_step_logits_gpu(
              w_prev_vec, i, K, B, w_step_logits,
              e3_prof ? &e3_draft_gpu_ms : nullptr,
              e3_prof ? &e3_draft_d2h_ms : nullptr,
              V_draft);
          auto tc0 = e3_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
          for (int b = 0; b < B; ++b) {
            if (w_seq_done[static_cast<size_t>(b)]) continue;
            const float* row = w_step_logits.data() + static_cast<size_t>(b) * V_draft;
            if (!active[b]->is_prob()) {
              int32_t best_id = 0;
              float best_v = row[0];
              for (int v = 1; v < V_draft; ++v) {
                if (row[v] > best_v) { best_v = row[v]; best_id = v; }
              }
              drafts[static_cast<size_t>(b)].push_back(best_id);
              w_prev_vec[static_cast<size_t>(b)] = best_id;
            } else {
              auto& q_probs = w_batch_draft_probs[static_cast<size_t>(b)][static_cast<size_t>(i)];
              (void)compute_filtered_probs_sparse(row, V_draft, active[b]->sp, q_probs, w_scratch);
              int32_t tok = sample_from_sparse_probs(q_probs, active[b]->rng);
              float tok_conf = q_probs.prob_of(tok);
              drafts[static_cast<size_t>(b)].push_back(tok);
              w_prev_vec[static_cast<size_t>(b)] = tok;
              if (active[b]->sp.conf_trunc_thresh > 0.0f && (i + 1) < K &&
                  tok_conf < active[b]->sp.conf_trunc_thresh) {
                w_seq_done[static_cast<size_t>(b)] = 1;
              }
            }
          }
          if (e3_prof) {
            e3_draft_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
          }
        }
        for (int b = 0; b < B; ++b) {
          k_effs[static_cast<size_t>(b)] = static_cast<int>(drafts[static_cast<size_t>(b)].size());
        }
      }
      // Trained DSparkConfidenceHead per-sequence truncation (works on BOTH T=0 greedy AND T>0 prob!)
      const float conf_head_tau = conf_head_tau_.load(std::memory_order_relaxed);
      const int conf_min_k = []() {
        const char* ev = std::getenv("HTR_DSPARK_CONF_MIN_K");
        return ev ? std::max(0, std::atoi(ev)) : 0;
      }();
      if (conf_head_tau > 0.0f && eng_.has_dspark_conf_head()) {
        std::vector<int32_t> prev_all(static_cast<size_t>(B) * K, 0);
        for (int b = 0; b < B; ++b) {
          prev_all[static_cast<size_t>(b) * K + 0] = anchors[b];
          for (int i = 1; i < K; ++i) {
            prev_all[static_cast<size_t>(b) * K + i] = (i - 1 < k_effs[b]) ? drafts[b][i - 1] : 0;
          }
        }
        std::vector<float> confs;
        eng_.compute_dspark_confidence_head(B, K, prev_all.data(), confs);
        // Compute mean confidence at each draft position i across the batch -> uniform k_eff_batch
        // so HrxGraph cache has ONLY K+1 entries (ZERO graph thrashing!) and 100% uniform batch shapes!
        int k_min_cur = K;
        for (int b = 0; b < B; ++b) k_min_cur = std::min(k_min_cur, k_effs[b]);
        int k_uniform = k_min_cur;
        for (int i = conf_min_k; i < k_min_cur; ++i) {
          float sum_c = 0.0f;
          for (int b = 0; b < B; ++b) sum_c += confs[static_cast<size_t>(b) * K + i];
          if (sum_c / float(B) < conf_head_tau) { k_uniform = i; break; }
        }
        for (int b = 0; b < B; ++b) k_effs[b] = k_uniform;
      }
      auto bt1 = std::chrono::steady_clock::now();
      batch_draft_ms += std::chrono::duration<double, std::milli>(bt1 - bt0).count();

      for (int b = 0; b < B; ++b) {
        const int room = std::max(0, std::min(max_seq - 1 - cpos[b],
                                              active[b]->req.max_tokens - active[b]->stats.completion_tokens - 1));
        if (k_effs[b] > room) k_effs[b] = room;
      }
      std::vector<BatchSeqSpec> vbatch(B);
      int T_total = 0;
      for (int b = 0; b < B; ++b) {
        vbatch[b].seq_id = sids[b];
        vbatch[b].start_pos = cpos[b];
        vbatch[b].tokens.resize(k_effs[b] + 1);
        vbatch[b].tokens[0] = anchors[b];
        for (int i = 0; i < k_effs[b]; ++i) vbatch[b].tokens[i + 1] = drafts[b][i];
        T_total += (k_effs[b] + 1);
      }
      std::vector<int32_t> out_toks;
      auto bv0 = std::chrono::steady_clock::now();
      eng_.forward_batch_step(vbatch, true, true, out_toks);
      auto bv1 = std::chrono::steady_clock::now();
      batch_verify_ms += std::chrono::duration<double, std::milli>(bv1 - bv0).count();

      if (any_prob) {
        auto tv0 = e3_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        eng_.copy_target_logits_f32(T_total, w_t_logits);
        if (e3_prof) {
          e3_verify_d2h_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        }
      }

      w_valid_lens.assign(static_cast<size_t>(B), 0);
      auto& valid_lens = w_valid_lens;
      std::vector<std::shared_ptr<Job>> next_active;
      auto tvc0 = (e3_prof && any_prob) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      for (int b = 0; b < B; ++b) {
        const int off = vbatch[b].tok_off;
        const int kb = k_effs[b];
        int n_acc = 0;
        int32_t bonus = 0;
        if (!active[b]->is_prob()) {
          while (n_acc < kb && out_toks[off + n_acc] == drafts[b][n_acc]) ++n_acc;
          bonus = out_toks[off + n_acc];
        } else {
          bool rejected = false;
          for (int i = 0; i < kb; ++i) {
            (void)compute_filtered_probs_sparse(w_t_logits.data() + static_cast<size_t>(off + i) * V,
                                                V, active[b]->sp, w_t_probs, w_scratch);
            const int32_t x = drafts[b][i];
            const float px = w_t_probs.prob_of(x);
            const float qx = w_batch_draft_probs[static_cast<size_t>(b)][static_cast<size_t>(i)].prob_of(x);
            const float acc_p = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
            if (active[b]->rng.next_f32() < acc_p) {
              ++n_acc;
            } else {
              bonus = sample_residual_sparse_probs(w_t_probs, w_batch_draft_probs[static_cast<size_t>(b)][static_cast<size_t>(i)], active[b]->rng);
              rejected = true;
              break;
            }
          }
          if (!rejected) {
            (void)compute_filtered_probs_sparse(w_t_logits.data() + static_cast<size_t>(off + kb) * V,
                                                V, active[b]->sp, w_t_probs, w_scratch);
            bonus = sample_from_sparse_probs(w_t_probs, active[b]->rng);
          }
        }
        if (e3_prof && active[b]->is_prob()) {
          auto tvc1 = std::chrono::steady_clock::now();
          e3_verify_cpu_ms += std::chrono::duration<double, std::milli>(tvc1 - tvc0).count();
          tvc0 = tvc1;
        }
        batch_acc_sum += n_acc; ++batch_req_sum;
        ServeMetrics::get().note_draft(kb, n_acc);
        if (bonus >= 65536) active[b]->hi_cooldown = 32;
        else if (active[b]->hi_cooldown > 0) active[b]->hi_cooldown = std::max(0, active[b]->hi_cooldown - (n_acc + 1));
        bool alive = true;
        for (int i = 0; i < n_acc && alive; ++i) alive = emit_token(active[b], drafts[b][i]);
        if (alive) alive = emit_token(active[b], bonus);
        if (alive) {
          valid_lens[b] = n_acc + 1;
          active[b]->cur_pos += (n_acc + 1);
          active[b]->next_tok = bonus;
          next_active.push_back(active[b]);
        } else {
          valid_lens[b] = 0;
          free_seqs.push_back(active[b]->seq_id);
        }
      }
      ++batch_steps;
      if (!next_active.empty()) {
        auto bc0 = std::chrono::steady_clock::now();
        eng_.commit_c128_batch(vbatch, valid_lens);
        eng_.precompute_draft_context_kv_batch(vbatch, valid_lens);
        batch_ctx_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bc0).count();
      } else if (batch_steps > 0) {
        std::printf("  [BATCH-DSpark] steps=%d mean_acc=%.2f (+1=%.2f) | draft=%.1f ms verify=%.1f ms ctx=%.1f ms\n",
                    batch_steps, double(batch_acc_sum) / std::max(1, batch_req_sum),
                    1.0 + double(batch_acc_sum) / std::max(1, batch_req_sum),
                    batch_draft_ms / batch_steps, batch_verify_ms / batch_steps, batch_ctx_ms / batch_steps);
        if (e3_prof) {
          std::printf("  [E3-PROF] per-step ms: draft_gpu=%.2f draft_d2h=%.2f draft_cpu=%.2f | verify_d2h=%.2f verify_cpu=%.2f\n",
                      e3_draft_gpu_ms / batch_steps, e3_draft_d2h_ms / batch_steps, e3_draft_cpu_ms / batch_steps,
                      e3_verify_d2h_ms / batch_steps, e3_verify_cpu_ms / batch_steps);
        }
        batch_steps = batch_acc_sum = batch_req_sum = 0;
        batch_draft_ms = batch_verify_ms = batch_ctx_ms = 0;
        e3_draft_gpu_ms = e3_draft_d2h_ms = e3_draft_cpu_ms = e3_verify_d2h_ms = e3_verify_cpu_ms = 0;
      }
      active.swap(next_active);
    }
  }
}

}  // namespace htr
