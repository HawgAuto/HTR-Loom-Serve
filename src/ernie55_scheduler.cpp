#include "ernie55_scheduler.hpp"

#include <algorithm>
#include <limits>
#include <cstdio>
#include <cstdlib>

namespace htr {

namespace {
// Spec v27.0 Deep-SAM Dynamic Escalation (100% lossless 0-TV / bit-exact):
// Escalates suffix-matched draft length up to K in {K_base, 11, 15, 23, 31} (T in {<=6, 12, 16, 24, 32})
// verified in a single HrxGraph pass, clamped strictly inside the current 128-token HCA c128 block.
int propose_deep_sam_b1(SuffixDraftMatcher* sam, int K_base, int min_m, int room, int cur_pos,
                        int streak, std::vector<int32_t>& out_draft) {
  static const bool deep_on = (!std::getenv("HTR_DEEP_SAM") || std::atoi(std::getenv("HTR_DEEP_SAM")) != 0);
  static const int deep_max_k = []() {
    const char* ev = std::getenv("HTR_DEEP_SAM_MAX_K");
    return ev ? std::max(5, std::min(47, std::atoi(ev))) : 47;
  }();
  if (!sam || room < 2) return 0;
  const int c128_rem = 127 - (cur_pos & 127);
  const int safe_room = deep_on ? std::min(room, c128_rem) : room;
  if (safe_room < 2) return 0;
  const int probe_k = deep_on ? std::min(deep_max_k, safe_room) : std::min(K_base, safe_room);
  int mlen = 0;
  const int n_sam = sam->propose(probe_k, min_m, out_draft, &mlen);
  if (n_sam < 2) return 0;
  if (!deep_on || n_sam <= K_base) {
    const int k_use = std::min(n_sam, K_base);
    out_draft.resize(static_cast<size_t>(k_use));
    return k_use;
  }
  // Strict cold-start gate (streak==0 requires mlen>=6) prevents false-positive stalls on free-form text;
  // once a verbatim copy streak is confirmed (streak>=1), escalate straight to T=32 / T=48!
  int k_want = K_base;
  if (streak >= 2 && n_sam >= 47)                      k_want = 47;
  else if ((streak >= 1 || mlen >= 10) && n_sam >= 31) k_want = 31;
  else if ((streak >= 1 || mlen >= 8) && n_sam >= 23)  k_want = 23;
  else if ((streak >= 1 || mlen >= 7) && n_sam >= 15)  k_want = 15;
  else if (mlen >= 6 && n_sam >= 11)                   k_want = 11;
  // Snap down to fixed graph-friendly rungs {47, 31, 23, 15, 11, K_base}
  const int cap = std::min({k_want, n_sam, safe_room, deep_max_k});
  int k_snap = std::min(n_sam, K_base);
  for (int rung : {47, 31, 23, 15, 11}) {
    if (rung <= cap && rung > K_base) { k_snap = rung; break; }
  }
  out_draft.resize(static_cast<size_t>(k_snap));
  return k_snap;
}

inline void update_deep_sam_state(bool used_sam, int k_eff, int n_acc, int& streak, int& cooldown) {
  if (used_sam) {
    if (n_acc >= 5 || (n_acc == k_eff && k_eff >= 4)) {
      streak = std::min(streak + 1, 4);
    } else if (n_acc >= 2) {
      streak = 0;
    } else {
      streak = 0;
      cooldown = (k_eff >= 11) ? 3 : 2;
    }
  } else {
    streak = 0;
    if (cooldown > 0) --cooldown;
  }
}
}  // namespace

Ernie55Scheduler::Ernie55Scheduler(Ernie55Engine& engine, int max_seqs)
    : eng_(engine), max_seqs_(std::max(1, max_seqs)) {
  if (const char* ev = std::getenv("HTR_K_B2")) k_b2_.store(std::atoi(ev), std::memory_order_relaxed);
  if (const char* ev = std::getenv("HTR_K_B4")) k_b4_.store(std::atoi(ev), std::memory_order_relaxed);
  if (const char* ev = std::getenv("HTR_K_B8")) k_b8_.store(std::atoi(ev), std::memory_order_relaxed);
  if (const char* ev = std::getenv("HTR_K_B16")) k_b16_.store(std::atoi(ev), std::memory_order_relaxed);
  if (const char* ev = std::getenv("HTR_K_B32")) k_b32_.store(std::atoi(ev), std::memory_order_relaxed);
  if (const char* ev = std::getenv("HTR_DSPARK_CONF_HEAD_TAU")) conf_head_tau_.store(std::strtof(ev, nullptr), std::memory_order_relaxed);
  if (const char* ev = std::getenv("HTR_DSPARK_TREE")) tree_enabled_.store(std::atoi(ev) != 0, std::memory_order_relaxed);
  if (const char* ev = std::getenv("HTR_DSPARK_ADAPT_K")) adapt_k_enabled_.store(std::atoi(ev) != 0, std::memory_order_relaxed);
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
  if (job->in_think) {
    if (tok == eng_.tokenizer().think_end_id()) {
      job->in_think = false;
    } else {
      ++job->think_used;
    }
  }
  if (job->is_photon && job->photon_in_think) {
    if (eng_.tokenizer().think_end_id() >= 0 && tok == eng_.tokenizer().think_end_id()) {
      job->photon_in_think = false;
      eng_.set_photon_live_dsa_active(job->seq_id, false);
    } else if (job->hop2_toks.size() < 2048) {
      job->hop2_toks.push_back(tok);
    }
  }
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

bool Ernie55Scheduler::maybe_force_close_think(const std::shared_ptr<Job>& job, int max_seq,
                                               std::vector<float>& w_logits, SparseProbs& w_probs,
                                               SamplerScratch& w_scratch) {
  if (!job->in_think || job->think_limit <= 0 || job->think_used < job->think_limit ||
      job->forced_close_ids.empty()) {
    return true;
  }
  job->in_think = false;
  const int f_len = static_cast<int>(job->forced_close_ids.size());
  const int rem_tok = job->req.max_tokens - job->stats.completion_tokens;
  const int rem_ctx = max_seq - job->cur_pos;
  if (rem_tok <= f_len || rem_ctx <= f_len + 1) {
    return true;
  }

  std::vector<int32_t> forced_seq;
  forced_seq.reserve(static_cast<size_t>(f_len + 1));
  forced_seq.push_back(job->next_tok);
  forced_seq.insert(forced_seq.end(), job->forced_close_ids.begin(), job->forced_close_ids.end());

  constexpr int V = Ernie55Config::VOCAB_SIZE;
  int32_t post_tok = eng_.forward_step_ex(job->seq_id, forced_seq, job->cur_pos,
                                          /*cap_aux=*/true, /*all_logits=*/false, nullptr);
  if (job->is_prob()) {
    eng_.copy_target_logits_f32(1, w_logits);
    (void)compute_filtered_probs_sparse(w_logits.data(), V, job->sp, w_probs, w_scratch);
    post_tok = sample_from_sparse_probs(w_probs, job->rng);
  }

  bool alive = true;
  for (int32_t ft : job->forced_close_ids) {
    if (!emit_token(job, ft)) { alive = false; break; }
  }
  if (alive) alive = emit_token(job, post_tok);
  if (!alive) return false;

  const int n_commit = static_cast<int>(forced_seq.size());
  if (eng_.dspark_enabled()) {
    eng_.precompute_draft_context_kv(job->seq_id, job->cur_pos, n_commit, 0);
  }
  job->cur_pos += n_commit;
  job->next_tok = post_tok;
  if (job->sam) {
    for (int32_t ft : job->forced_close_ids) job->sam->push(ft);
    job->sam->push(post_tok);
  }
  if (post_tok >= 65536) job->hi_cooldown = 32;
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
  std::vector<float> w_step_logits, w_t_logits, w_p_logits, w_confs, w_sf_deltas, w_sf_row_fb;
  SparseProbs w_p_probs, w_t_probs;
  std::vector<SparseProbs> w_b1_draft_probs;
  std::vector<std::vector<SparseProbs>> w_batch_draft_probs;
  std::vector<std::vector<int32_t>> w_drafts;
  std::vector<int32_t> w_prev_vec, w_prev_all, w_out_toks, w_b1_draft_toks, w_b1_target_pred, w_b1_vin;
  std::vector<float> w_tr_logits0, w_tr_logits1;
  SparseProbs w_tr_qb0, w_tr_qb1, w_tr_pres1;
  uint64_t tr_steps = 0, tr_forks = 0, tr_b_hits = 0, tr_b_toks = 0;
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
        job->is_photon = pf_cur.is_photon;
        int hops = eng_.photon_hops();
        if (const char* eh = std::getenv("HTR_PHOTON_HOPS")) hops = std::atoi(eh);
        if (const char* e2 = std::getenv("HTR_PHOTON_HOP2")) {
          if (std::atoi(e2) == 0) hops = std::min(hops, 1);
          else if (hops < 2) hops = 2;
        }
        eng_.set_photon_live_dsa_active(job->seq_id, false);
        if (job->is_photon && eng_.photon_enabled() && hops >= 2) {
          job->photon_in_think = true;
          job->photon_hop2_budget = 2560;
          if (const char* hb = std::getenv("HTR_PHOTON_HOP2_BUDGET")) {
            job->photon_hop2_budget = std::max(0, std::atoi(hb));
          }
          if (const char* ha = std::getenv("HTR_PHOTON_HOP2_AT")) {
            std::string trig_s(ha);
            size_t p0 = 0;
            while (p0 < trig_s.size()) {
              size_t comma = trig_s.find(',', p0);
              std::string part = (comma == std::string::npos) ? trig_s.substr(p0) : trig_s.substr(p0, comma - p0);
              int tv = std::atoi(part.c_str());
              if (tv >= 32) job->photon_hop2_triggers.push_back(tv);
              if (comma == std::string::npos) break;
              p0 = comma + 1;
            }
          } else {
            // hops=2 -> 1 mid-<think> hop (160); hops=3 -> 2 mid-<think> hops (160, 480); hops>=4 -> 3 (160, 480, 1024)
            static constexpr int DEF_TRIGS[3] = {160, 480, 1024};
            const int n_extra = std::min(3, hops - 1);
            for (int ti = 0; ti < n_extra; ++ti) job->photon_hop2_triggers.push_back(DEF_TRIGS[ti]);
          }
          if (!job->photon_hop2_triggers.empty()) {
            eng_.set_photon_live_dsa_active(job->seq_id, true);
          }
        }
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

        if (job->req.enable_thinking && job->req.think_budget > 0 && eng_.tokenizer().think_end_id() >= 0) {
          job->in_think = true;
          job->think_limit = job->req.think_budget;
          job->think_used = 0;
          const auto& tok_ref = eng_.tokenizer();
          std::vector<int32_t> fc;
          if (job->req.max_tokens <= 256) {
            auto pre = tok_ref.encode_text("\n");
            auto suf = tok_ref.encode_text("\n");
            fc.insert(fc.end(), pre.begin(), pre.end());
            fc.push_back(tok_ref.think_end_id());
            fc.insert(fc.end(), suf.begin(), suf.end());
          } else {
            auto pre = tok_ref.encode_text(
                "\n\nI have reached my thinking budget, so I will stop reasoning here and act on what I have.\n");
            auto suf = tok_ref.encode_text("\n\n");
            fc.insert(fc.end(), pre.begin(), pre.end());
            fc.push_back(tok_ref.think_end_id());
            fc.insert(fc.end(), suf.begin(), suf.end());
          }
          job->forced_close_ids = std::move(fc);
        }

        if (emit_token(job, first_tok) &&
            maybe_force_close_think(job, max_seq, w_p_logits, w_p_probs, w_scratch)) {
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
      for (auto& j : active) {
        if (j->is_photon && j->photon_in_think &&
            j->photon_hop2_next_idx < static_cast<int>(j->photon_hop2_triggers.size())) {
          const int trig = j->photon_hop2_triggers[static_cast<size_t>(j->photon_hop2_next_idx)];
          if (static_cast<int>(j->hop2_toks.size()) >= trig) {
            eng_.refresh_photon_hop2_islands(j->seq_id, j->req.prompt_ids, j->hop2_toks,
                                             j->cur_pos, j->photon_hop2_budget);
            ++j->photon_hop2_next_idx;
            if (j->photon_hop2_next_idx >= static_cast<int>(j->photon_hop2_triggers.size())) {
              eng_.set_photon_live_dsa_active(j->seq_id, false);
            }
          }
        }
      }
    }

    const int B = static_cast<int>(active.size());
    const bool use_ds = eng_.dspark_enabled();
    int K = 0;
    if (use_ds) {
      if (B == 1) K = 5;
      else if (B <= 2) K = k_b2_.load(std::memory_order_relaxed);
      else if (B <= 4) K = k_b4_.load(std::memory_order_relaxed);
      else if (B <= 8) K = k_b8_.load(std::memory_order_relaxed);
      else if (B <= 16) K = k_b16_.load(std::memory_order_relaxed);
      else K = k_b32_.load(std::memory_order_relaxed);
      // Spec v27.0: keep B*(K+1) <= 50 so every multi-seq step stays inside 43L HrxGraph & T_dec(64)!
      while (K > 0 && B * (K + 1) > 50) --K;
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
          float d0 = can_gpu_sparse_filter(job->sp, V) ? (18.1f * job->sp.temperature) : -1.0f;
          bool gf = (d0 >= 0.0f) && eng_.run_gpu_sparse_filter(1, V, &d0);
          if (!gf) eng_.copy_target_logits_f32(1, w_p_logits);
          (void)eng_.resolve_filtered_probs_row(0, V, job->sp, gf, w_p_logits.data(), w_p_probs, w_scratch, w_sf_row_fb);
          tok = sample_from_sparse_probs(w_p_probs, job->rng);
        }
        job->next_tok = tok;
        if (!emit_token(job, tok) ||
            !maybe_force_close_think(job, max_seq, w_p_logits, w_p_probs, w_scratch)) {
          free_seqs.push_back(job->seq_id);
          active.clear();
        }
      } else if (!job->is_prob()) {
        std::vector<int32_t> draft_toks, target_pred;
        int k_eff = K;
        bool used_sam = false;
        const int b1g_troom_pre = (job->in_think && job->think_limit > 0)
                                      ? std::max(0, job->think_limit - job->think_used - 1)
                                      : std::numeric_limits<int>::max();
        const int b1g_room_pre = std::max(0, std::min({max_seq - 1 - job->cur_pos,
                                                       job->req.max_tokens - job->stats.completion_tokens - 1,
                                                       b1g_troom_pre}));
        static const int sam_min_m = std::getenv("HTR_DUAL_SAM_MIN") ? std::max(4, std::atoi(std::getenv("HTR_DUAL_SAM_MIN"))) : 4;
        if (job->sam && job->sam_cooldown == 0) {
          int n_sam = propose_deep_sam_b1(job->sam.get(), K, sam_min_m, b1g_room_pre, job->cur_pos, job->sam_streak, draft_toks);
          if (n_sam >= 2) { k_eff = n_sam; used_sam = true; }
        }
        float conf0 = 1.0f;
        const bool do_g_sl = (eng_.dspark_shortlist_enabled() && job->hi_cooldown == 0 && job->next_tok < 65536);
        const bool use_adapt_g = adapt_k_enabled_.load(std::memory_order_relaxed);
        int k_cap_g = K;
        const int g_ctx_bkt = Job::context_bucket(job->cur_pos);
        const auto t_step_g0 = std::chrono::steady_clock::now();
        if (use_adapt_g && !used_sam && job->adapt_steps >= 4) {
          if (job->ema_acc >= 1.35f)      k_cap_g = K;
          else if (job->ema_acc >= 0.85f) k_cap_g = std::min(K, 3);
          else if (job->ema_acc >= 0.50f) k_cap_g = std::min(K, 2);
          else                            k_cap_g = std::min(K, 1);
          const float m1_ref = calibrated_m1_ms_[g_ctx_bkt];
          if (m1_ref > 0.0f && job->ema_spec_ms_per_tok > m1_ref * 1.06f && k_cap_g > 1) {
            k_cap_g = std::max(1, k_cap_g - 1);
          }
        }
        if (!used_sam) {
          k_eff = k_cap_g;
          eng_.run_dspark_draft(0, job->next_tok, job->cur_pos, k_cap_g, draft_toks, /*allow_shortlist=*/(job->hi_cooldown == 0));
          static const float b1_conf_tau = []() {
            const char* ev = std::getenv("HTR_DSPARK_CONF_HEAD_TAU");
            return ev ? std::strtof(ev, nullptr) : 0.35f;
          }();
          static const int b1_conf_min_k = []() {
            const char* ev = std::getenv("HTR_DSPARK_CONF_MIN_K");
            return ev ? std::max(0, std::atoi(ev)) : 0;
          }();
          if (b1_conf_tau > 0.0f && eng_.has_dspark_conf_head() && k_cap_g > 0) {
            std::vector<int32_t> prev_toks(static_cast<size_t>(k_cap_g));
            prev_toks[0] = job->next_tok;
            for (int i = 1; i < k_cap_g; ++i) prev_toks[static_cast<size_t>(i)] = draft_toks[static_cast<size_t>(i - 1)];
            std::vector<float> confs;
            eng_.compute_dspark_confidence_head(1, k_cap_g, prev_toks.data(), confs);
            if (!confs.empty()) conf0 = confs[0];
            for (int i = b1_conf_min_k; i < k_cap_g; ++i) {
              if (confs[static_cast<size_t>(i)] < b1_conf_tau) { k_eff = i; break; }
            }
          }
        }
        const int b1g_troom = (job->in_think && job->think_limit > 0)
                                  ? std::max(0, job->think_limit - job->think_used - 1)
                                  : std::numeric_limits<int>::max();
        const int b1g_room = std::max(0, std::min({max_seq - 1 - job->cur_pos,
                                                   job->req.max_tokens - job->stats.completion_tokens - 1,
                                                   b1g_troom}));
        if (k_eff > b1g_room) k_eff = b1g_room;

        // S3.1: Zero-extra-backbone DSpark 2-branch DDTree+SMART (T <= 7, 100% bit-exact greedy!)
        static const bool use_tree_g_env = (std::getenv("HTR_DSPARK_TREE_GREEDY") && std::atoi(std::getenv("HTR_DSPARK_TREE_GREEDY")) != 0);
        const bool use_tree_g = (use_tree_g_env && tree_enabled_.load(std::memory_order_relaxed));
        static const float g_fork_conf = []() {
          const char* ev = std::getenv("HTR_TREE_G_CONF");
          return ev ? std::strtof(ev, nullptr) : 0.65f;
        }();
        static const float g_min_b0 = []() {
          const char* ev = std::getenv("HTR_TREE_G_MIN_B0");
          return ev ? std::strtof(ev, nullptr) : 0.14f;
        }();
        const bool can_tree_g = (use_tree_g && !used_sam && k_eff >= 1 && K >= 2 && b1g_room >= 2 &&
                                 conf0 < g_fork_conf &&
                                 (job->cur_pos + 7 <= max_seq) && ((job->cur_pos & 127) <= 120));
        bool forked_g = false;
        int k_a = k_eff, k_b = 0;
        int32_t b0_tok = -1, b1_tok = -1;
        if (can_tree_g) {
          const int V_d = do_g_sl ? 65536 : V;
          std::vector<int32_t> p0_v(1, job->next_tok);
          eng_.run_dspark_draft_step_logits_gpu(p0_v, 0, K, 1, w_tr_logits0, nullptr, nullptr, V_d);
          float mx1 = -1e30f, mx2 = -1e30f;
          int32_t id1 = 0, id2 = 0;
          const float* lg0 = w_tr_logits0.data();
          for (int i = 0; i < V_d; ++i) {
            float v = lg0[i];
            if (v > mx1) { mx2 = mx1; id2 = id1; mx1 = v; id1 = i; }
            else if (v > mx2) { mx2 = v; id2 = i; }
          }
          int32_t cand_b0 = (id1 == draft_toks[0]) ? id2 : id1;
          float lb0 = lg0[cand_b0];
          double sum_e = 0.0;
          for (int i = 0; i < V_d; ++i) {
            float d = lg0[i] - mx1;
            if (d > -20.0f) sum_e += std::exp(static_cast<double>(d));
          }
          float pb0 = static_cast<float>(std::exp(static_cast<double>(lb0 - mx1)) / (sum_e + 1e-12));
          if (pb0 >= g_min_b0 && cand_b0 != draft_toks[0]) {
            forked_g = true;
            b0_tok = cand_b0;
            k_a = std::min(k_eff, 4);
            k_b = 1;
            if (1 + k_a + 2 <= 7 && b1g_room >= 2 && pb0 >= 0.20f) {
              std::vector<int32_t> p1_v(1, b0_tok);
              eng_.run_dspark_draft_step_logits_gpu(p1_v, 1, K, 1, w_tr_logits1, nullptr, nullptr, V_d);
              float m1 = -1e30f;
              int32_t best1 = 0;
              const float* lg1 = w_tr_logits1.data();
              for (int i = 0; i < V_d; ++i) {
                if (lg1[i] > m1) { m1 = lg1[i]; best1 = i; }
              }
              b1_tok = best1;
              k_b = 2;
            }
          }
        }

        std::vector<int32_t> vin;
        Ernie55Engine::TreeVerifySpec tspec;
        if (forked_g) {
          const int T_tr = 1 + k_a + k_b;
          vin.resize(static_cast<size_t>(T_tr));
          tspec.depths.resize(static_cast<size_t>(T_tr));
          tspec.masks.resize(static_cast<size_t>(T_tr));
          vin[0] = job->next_tok; tspec.depths[0] = 0; tspec.masks[0] = 1U;
          for (int i = 0; i < k_a; ++i) {
            vin[static_cast<size_t>(1 + i)] = draft_toks[static_cast<size_t>(i)];
            tspec.depths[static_cast<size_t>(1 + i)] = i + 1;
            tspec.masks[static_cast<size_t>(1 + i)] = static_cast<uint16_t>((1U << (i + 2)) - 1U);
          }
          const int b_base = 1 + k_a;
          vin[static_cast<size_t>(b_base)] = b0_tok;
          tspec.depths[static_cast<size_t>(b_base)] = 1;
          tspec.masks[static_cast<size_t>(b_base)] = static_cast<uint16_t>(1U | (1U << b_base));
          if (k_b == 2) {
            vin[static_cast<size_t>(b_base + 1)] = b1_tok;
            tspec.depths[static_cast<size_t>(b_base + 1)] = 2;
            tspec.masks[static_cast<size_t>(b_base + 1)] = static_cast<uint16_t>(1U | (1U << b_base) | (1U << (b_base + 1)));
          }
          eng_.forward_step_ex(0, vin, job->cur_pos, true, true, &target_pred, &tspec);
          ++tr_forks;
        } else {
          vin.resize(static_cast<size_t>(k_eff + 1));
          vin[0] = job->next_tok;
          for (int i = 0; i < k_eff; ++i) vin[static_cast<size_t>(i + 1)] = draft_toks[static_cast<size_t>(i)];
          eng_.forward_step_ex(0, vin, job->cur_pos, true, true, &target_pred);
        }
        ++tr_steps;

        int n_acc = 0;
        int32_t bonus = target_pred[0];
        std::vector<int32_t> acc_toks;
        std::vector<int> win_nodes = {0};
        if (forked_g && target_pred[0] != draft_toks[0] && target_pred[0] == b0_tok) {
          const int b_base = 1 + k_a;
          acc_toks.push_back(b0_tok);
          win_nodes.push_back(b_base);
          n_acc = 1;
          bonus = target_pred[static_cast<size_t>(b_base)];
          if (k_b == 2 && bonus == b1_tok) {
            acc_toks.push_back(b1_tok);
            win_nodes.push_back(b_base + 1);
            n_acc = 2;
            bonus = target_pred[static_cast<size_t>(b_base + 1)];
          }
          ++tr_b_hits;
          tr_b_toks += static_cast<uint64_t>(n_acc);
        } else {
          const int lim = forked_g ? k_a : k_eff;
          while (n_acc < lim && target_pred[static_cast<size_t>(n_acc)] == draft_toks[static_cast<size_t>(n_acc)]) {
            acc_toks.push_back(draft_toks[static_cast<size_t>(n_acc)]);
            win_nodes.push_back(n_acc + 1);
            ++n_acc;
          }
          bonus = target_pred[static_cast<size_t>(n_acc)];
        }
        ServeMetrics::get().note_draft(forked_g ? (k_a + k_b) : k_eff, n_acc);
        {
          const float step_ms = static_cast<float>(std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t_step_g0).count());
          const float ms_per_tok = step_ms / static_cast<float>(std::max(1, n_acc + 1));
          if (!used_sam && k_eff == 0) {
            calibrated_m1_ms_[g_ctx_bkt] = (calibrated_m1_ms_[g_ctx_bkt] <= 0.0f)
                ? ms_per_tok : (0.85f * calibrated_m1_ms_[g_ctx_bkt] + 0.15f * ms_per_tok);
          } else if (!used_sam && k_eff > 0) {
            if (job->adapt_steps == 0) {
              job->ema_acc = static_cast<float>(n_acc);
              job->ema_spec_ms_per_tok = ms_per_tok;
            } else {
              job->ema_acc = 0.8f * job->ema_acc + 0.2f * static_cast<float>(n_acc);
              job->ema_spec_ms_per_tok = 0.8f * job->ema_spec_ms_per_tok + 0.2f * ms_per_tok;
            }
            ++job->adapt_steps;
          }
        }
        if (job->sam) {
          for (int i = 0; i < n_acc; ++i) job->sam->push(acc_toks[static_cast<size_t>(i)]);
          job->sam->push(bonus);
          update_deep_sam_state(used_sam, k_eff, n_acc, job->sam_streak, job->sam_cooldown);
          if (used_sam && k_eff >= 11 && std::getenv("HTR_DEEP_SAM_PROF")) {
            std::printf("  [DEEP-SAM] pos=%d K=%d acc=%d/%d streak=%d\n", job->cur_pos, k_eff, n_acc, k_eff, job->sam_streak);
            std::fflush(stdout);
          }
        }
        if (bonus >= 65536) job->hi_cooldown = 32;
        else if (job->hi_cooldown > 0) job->hi_cooldown = std::max(0, job->hi_cooldown - (n_acc + 1));
        bool alive = true;
        for (int i = 0; i < n_acc && alive; ++i) alive = emit_token(job, acc_toks[static_cast<size_t>(i)]);
        if (alive) alive = emit_token(job, bonus);
        if (alive) {
          if (forked_g && win_nodes.size() > 1 && win_nodes[1] != 1) {
            eng_.compact_tree_branch_kv(0, job->cur_pos, win_nodes);
          }
          eng_.commit_c128_tokens(0, job->cur_pos, 0, n_acc + 1);
          eng_.precompute_draft_context_kv(0, job->cur_pos, n_acc + 1, 0);
          // Disjoint draft_ctx_{pos,slots} buffers + same in-order stream -> no sync before next draft_graph!
          job->cur_pos += (n_acc + 1);
          job->next_tok = bonus;
          if (!maybe_force_close_think(job, max_seq, w_p_logits, w_p_probs, w_scratch)) {
            free_seqs.push_back(job->seq_id);
            active.clear();
          }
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
        const int b1p_troom_pre = (job->in_think && job->think_limit > 0)
                                      ? std::max(0, job->think_limit - job->think_used - 1)
                                      : std::numeric_limits<int>::max();
        const int b1p_room_pre = std::max(0, std::min({max_seq - 1 - job->cur_pos,
                                                       job->req.max_tokens - job->stats.completion_tokens - 1,
                                                       b1p_troom_pre}));
        static const int sam_min_mp = std::getenv("HTR_DUAL_SAM_MIN") ? std::max(4, std::atoi(std::getenv("HTR_DUAL_SAM_MIN"))) : 4;
        if (job->sam && job->sam_cooldown == 0) {
          int n_sam = propose_deep_sam_b1(job->sam.get(), K, sam_min_mp, b1p_room_pre, job->cur_pos, job->sam_streak, w_b1_draft_toks);
          if (n_sam >= 2) { k_eff = n_sam; used_sam = true; }
        }
        // S4.3 AdaptiveSpecController: dynamic K ladder {K, 3, 2, 0(M=1)} from per-job EMA acceptance
        const bool use_adapt_k = adapt_k_enabled_.load(std::memory_order_relaxed);
        const int p_ctx_bkt = Job::context_bucket(job->cur_pos);
        const auto t_step_p0 = std::chrono::steady_clock::now();
        int k_cap = K;
        if (use_adapt_k && !used_sam && job->adapt_steps >= 4) {
          if (job->ema_acc >= 1.35f) {
            k_cap = K;
          } else if (job->ema_acc >= 0.85f) {
            k_cap = std::min(K, 3);
          } else if (job->ema_acc >= 0.50f) {
            k_cap = std::min(K, 2);
          } else {
            if (job->adapt_m1_probe > 0) {
              --job->adapt_m1_probe;
              k_cap = 0;
            } else {
              k_cap = std::min(K, 2);
              job->adapt_m1_probe = 16;
            }
          }
          const float m1_ref = calibrated_m1_ms_[p_ctx_bkt];
          if (m1_ref > 0.0f && job->ema_spec_ms_per_tok > m1_ref * 1.06f && k_cap > 0) {
            if (k_cap > 2) k_cap = std::max(2, k_cap - 1);
            else if (job->adapt_m1_probe > 0) { --job->adapt_m1_probe; k_cap = 0; }
            else { job->adapt_m1_probe = 16; }
          }
        }
        if (!used_sam && k_cap > 0) {
          eng_.run_dspark_draft_prob_sparse(0, job->next_tok, job->cur_pos, k_cap, job->sp, job->rng,
                                            w_b1_draft_toks, w_b1_draft_probs, k_eff,
                                            /*allow_shortlist=*/(job->hi_cooldown == 0));
          const float b1p_conf_tau = conf_head_tau_.load(std::memory_order_relaxed);
          static const int b1p_conf_min_k = []() {
            const char* ev = std::getenv("HTR_DSPARK_CONF_MIN_K");
            return ev ? std::max(0, std::atoi(ev)) : 0;
          }();
          if (b1p_conf_tau > 0.0f && eng_.has_dspark_conf_head() && k_eff > b1p_conf_min_k) {
            w_prev_all.resize(static_cast<size_t>(k_cap));
            w_prev_all[0] = job->next_tok;
            for (int i = 1; i < k_cap; ++i) {
              w_prev_all[static_cast<size_t>(i)] = (i - 1 < k_eff) ? w_b1_draft_toks[static_cast<size_t>(i - 1)] : 0;
            }
            eng_.compute_dspark_confidence_head(1, k_cap, w_prev_all.data(), w_confs);
            for (int i = b1p_conf_min_k; i < k_eff; ++i) {
              if (w_confs[static_cast<size_t>(i)] < b1p_conf_tau) { k_eff = i; break; }
            }
          }
        }
        const int b1p_troom = (job->in_think && job->think_limit > 0)
                                  ? std::max(0, job->think_limit - job->think_used - 1)
                                  : std::numeric_limits<int>::max();
        const int b1p_room = std::max(0, std::min({max_seq - 1 - job->cur_pos,
                                                   job->req.max_tokens - job->stats.completion_tokens - 1,
                                                   b1p_troom}));
        if (k_eff > b1p_room) k_eff = b1p_room;

        // S3.1: Zero-extra-backbone DSpark 2-branch DDTree+SMART (T <= 7, proven 0-TV exact!)
        const bool use_tree_s = tree_enabled_.load(std::memory_order_relaxed);
        static const float s_fork_pa0 = []() {
          const char* ev = std::getenv("HTR_TREE_S_PA0");
          return ev ? std::strtof(ev, nullptr) : 0.72f;
        }();
        static const float s_min_b0 = []() {
          const char* ev = std::getenv("HTR_TREE_S_MIN_B0");
          return ev ? std::strtof(ev, nullptr) : 0.14f;
        }();
        const bool can_tree_s = (use_tree_s && !used_sam && k_eff >= 1 && K >= 2 && b1p_room >= 2 &&
                                 (job->cur_pos + 7 <= max_seq) && ((job->cur_pos & 127) <= 120));
        bool forked_s = false;
        int k_a = k_eff, k_b = 0;
        int32_t b0_tok = -1, b1_tok = -1;
        if (can_tree_s) {
          const int32_t a0 = w_b1_draft_toks[0];
          const float pa0 = w_b1_draft_probs[0].prob_of(a0);
          if (pa0 <= s_fork_pa0 && build_excluded_sparse_probs(w_b1_draft_probs[0], a0, w_tr_qb0)) {
            int32_t cand_b0 = sample_from_sparse_probs(w_tr_qb0, job->rng);
            float pb0_cond = w_tr_qb0.prob_of(cand_b0);
            float pb0_uncond = (1.0f - pa0) * pb0_cond;
            if (pb0_uncond >= s_min_b0 && cand_b0 != a0) {
              if (1 + k_eff + 1 <= 7) {
              forked_s = true;
              b0_tok = cand_b0;
              k_a = k_eff;
              k_b = 1;
              if (1 + k_a + 2 <= 7 && b1p_room >= 2 && (1.0f - pa0) >= 0.30f && pb0_uncond >= 0.10f) {
                static const bool use_psl_tr = (!std::getenv("HTR_DSPARK_PROB_SHORTLIST") || std::atoi(std::getenv("HTR_DSPARK_PROB_SHORTLIST")) != 0);
                const bool do_sl_tr = (eng_.dspark_shortlist_enabled() && use_psl_tr && job->hi_cooldown == 0 && job->next_tok < 65536);
                const int V_d = do_sl_tr ? 65536 : V;
                std::vector<int32_t> p1_v(1, b0_tok);
                float d_tr = can_gpu_sparse_filter(job->sp, V_d) ? (18.1f * job->sp.temperature) : -1.0f;
                bool gf_tr = eng_.run_dspark_draft_step_filtered_gpu(p1_v, 1, k_cap, 1, V_d, &d_tr, w_tr_logits1);
                (void)eng_.resolve_filtered_probs_row(0, V_d, job->sp, gf_tr, w_tr_logits1.data(), w_tr_qb1, w_scratch, w_sf_row_fb);
                b1_tok = sample_from_sparse_probs(w_tr_qb1, job->rng);
                if (w_tr_qb1.prob_of(b1_tok) >= 0.25f) k_b = 2;
              }
              }
            }
          }
        }

        const int T_ver = forked_s ? (1 + k_a + k_b) : (k_eff + 1);
        Ernie55Engine::TreeVerifySpec tspec_s;
        if (forked_s) {
          w_b1_vin.resize(static_cast<size_t>(T_ver));
          tspec_s.depths.resize(static_cast<size_t>(T_ver));
          tspec_s.masks.resize(static_cast<size_t>(T_ver));
          w_b1_vin[0] = job->next_tok; tspec_s.depths[0] = 0; tspec_s.masks[0] = 1U;
          for (int i = 0; i < k_a; ++i) {
            w_b1_vin[static_cast<size_t>(1 + i)] = w_b1_draft_toks[static_cast<size_t>(i)];
            tspec_s.depths[static_cast<size_t>(1 + i)] = i + 1;
            tspec_s.masks[static_cast<size_t>(1 + i)] = static_cast<uint16_t>((1U << (i + 2)) - 1U);
          }
          const int b_base = 1 + k_a;
          w_b1_vin[static_cast<size_t>(b_base)] = b0_tok;
          tspec_s.depths[static_cast<size_t>(b_base)] = 1;
          tspec_s.masks[static_cast<size_t>(b_base)] = static_cast<uint16_t>(1U | (1U << b_base));
          if (k_b == 2) {
            w_b1_vin[static_cast<size_t>(b_base + 1)] = b1_tok;
            tspec_s.depths[static_cast<size_t>(b_base + 1)] = 2;
            tspec_s.masks[static_cast<size_t>(b_base + 1)] = static_cast<uint16_t>(1U | (1U << b_base) | (1U << (b_base + 1)));
          }
          eng_.forward_step_ex(0, w_b1_vin, job->cur_pos, true, true, &w_b1_target_pred, &tspec_s);
          ++tr_forks;
        } else {
          w_b1_vin.resize(static_cast<size_t>(T_ver));
          w_b1_vin[0] = job->next_tok;
          for (int i = 0; i < k_eff; ++i) w_b1_vin[static_cast<size_t>(i + 1)] = w_b1_draft_toks[static_cast<size_t>(i)];
          eng_.forward_step_ex(0, w_b1_vin, job->cur_pos, true, true, &w_b1_target_pred);
        }
        ++tr_steps;

        const float b1_d = can_gpu_sparse_filter(job->sp, V) ? (18.1f * job->sp.temperature) : -1.0f;
        w_sf_deltas.assign(static_cast<size_t>(T_ver), b1_d);
        const bool b1_gf = (b1_d >= 0.0f) && eng_.run_gpu_sparse_filter(T_ver, V, w_sf_deltas.data());
        if (!b1_gf) eng_.copy_target_logits_f32(T_ver, w_t_logits);
        auto b1_get_probs = [&](int row_idx) {
          (void)eng_.resolve_filtered_probs_row(row_idx, V, job->sp, b1_gf, w_t_logits.data(),
                                                w_t_probs, w_scratch, w_sf_row_fb);
        };

        int n_acc = 0;
        int32_t bonus = 0;
        std::vector<int32_t> acc_toks;
        std::vector<int> win_nodes = {0};
        if (forked_s) {
          b1_get_probs(0);
          const int32_t a0 = w_b1_draft_toks[0];
          const float px0 = w_t_probs.prob_of(a0);
          const float qx0 = w_b1_draft_probs[0].prob_of(a0);
          const float acc_a0 = (qx0 > 0.0f) ? std::min(1.0f, px0 / qx0) : 0.0f;
          if (job->rng.next_f32() < acc_a0) {
            acc_toks.push_back(a0);
            win_nodes.push_back(1);
            n_acc = 1;
            bool rej_a = false;
            for (int i = 1; i < k_a; ++i) {
              b1_get_probs(i);
              const int32_t x = w_b1_draft_toks[static_cast<size_t>(i)];
              const float px = w_t_probs.prob_of(x);
              const float qx = w_b1_draft_probs[static_cast<size_t>(i)].prob_of(x);
              const float acc_p = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
              if (job->rng.next_f32() < acc_p) {
                acc_toks.push_back(x);
                win_nodes.push_back(i + 1);
                ++n_acc;
              } else {
                bonus = sample_residual_sparse_probs(w_t_probs, w_b1_draft_probs[static_cast<size_t>(i)], job->rng);
                rej_a = true;
                break;
              }
            }
            if (!rej_a) {
              b1_get_probs(k_a);
              bonus = sample_from_sparse_probs(w_t_probs, job->rng);
            }
          } else {
            if (build_residual_sparse_probs(w_t_probs, w_b1_draft_probs[0], w_tr_pres1)) {
              const float pb_t = w_tr_pres1.prob_of(b0_tok);
              const float qb_d = w_tr_qb0.prob_of(b0_tok);
              const float acc_b0 = (qb_d > 0.0f) ? std::min(1.0f, pb_t / qb_d) : 0.0f;
              if (job->rng.next_f32() < acc_b0) {
                const int b_base = 1 + k_a;
                acc_toks.push_back(b0_tok);
                win_nodes.push_back(b_base);
                n_acc = 1;
                if (k_b == 2) {
                  b1_get_probs(b_base);
                  const float px1 = w_t_probs.prob_of(b1_tok);
                  const float qx1 = w_tr_qb1.prob_of(b1_tok);
                  const float acc_b1 = (qx1 > 0.0f) ? std::min(1.0f, px1 / qx1) : 0.0f;
                  if (job->rng.next_f32() < acc_b1) {
                    acc_toks.push_back(b1_tok);
                    win_nodes.push_back(b_base + 1);
                    n_acc = 2;
                    b1_get_probs(b_base + 1);
                    bonus = sample_from_sparse_probs(w_t_probs, job->rng);
                  } else {
                    bonus = sample_residual_sparse_probs(w_t_probs, w_tr_qb1, job->rng);
                  }
                } else {
                  b1_get_probs(b_base);
                  bonus = sample_from_sparse_probs(w_t_probs, job->rng);
                }
                ++tr_b_hits;
                tr_b_toks += static_cast<uint64_t>(n_acc);
              } else {
                bonus = sample_residual_sparse_probs(w_tr_pres1, w_tr_qb0, job->rng);
              }
            } else {
              bonus = sample_from_sparse_probs(w_t_probs, job->rng);
            }
          }
        } else {
          bool rejected = false;
          for (int i = 0; i < k_eff; ++i) {
            b1_get_probs(i);
            const int32_t x = w_b1_draft_toks[static_cast<size_t>(i)];
            const float px = w_t_probs.prob_of(x);
            if (used_sam) {
              if (job->rng.next_f32() < px) {
                acc_toks.push_back(x);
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
                acc_toks.push_back(x);
                ++n_acc;
              } else {
                bonus = sample_residual_sparse_probs(w_t_probs, w_b1_draft_probs[static_cast<size_t>(i)], job->rng);
                rejected = true;
                break;
              }
            }
          }
          if (!rejected) {
            b1_get_probs(k_eff);
            bonus = sample_from_sparse_probs(w_t_probs, job->rng);
          }
        }
        ServeMetrics::get().note_draft(forked_s ? (k_a + k_b) : k_eff, n_acc);
        {
          const float step_ms = static_cast<float>(std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t_step_p0).count());
          const float ms_per_tok = step_ms / static_cast<float>(std::max(1, n_acc + 1));
          if (!used_sam && k_eff == 0) {
            calibrated_m1_ms_[p_ctx_bkt] = (calibrated_m1_ms_[p_ctx_bkt] <= 0.0f)
                ? ms_per_tok : (0.85f * calibrated_m1_ms_[p_ctx_bkt] + 0.15f * ms_per_tok);
          } else if (!used_sam && k_cap > 0 && k_eff > 0) {
            const float obs = (n_acc >= k_cap && k_cap < K) ? static_cast<float>(k_cap + 1) : static_cast<float>(n_acc);
            if (job->adapt_steps == 0) {
              job->ema_acc = obs;
              job->ema_spec_ms_per_tok = ms_per_tok;
            } else {
              job->ema_acc = 0.75f * job->ema_acc + 0.25f * obs;
              job->ema_spec_ms_per_tok = 0.8f * job->ema_spec_ms_per_tok + 0.2f * ms_per_tok;
            }
            ++job->adapt_steps;
          }
        }

        if (job->sam) {
          for (int i = 0; i < n_acc; ++i) job->sam->push(acc_toks[static_cast<size_t>(i)]);
          job->sam->push(bonus);
          update_deep_sam_state(used_sam, k_eff, n_acc, job->sam_streak, job->sam_cooldown);
          if (used_sam && k_eff >= 11 && std::getenv("HTR_DEEP_SAM_PROF")) {
            std::printf("  [DEEP-SAM] pos=%d K=%d acc=%d/%d streak=%d\n", job->cur_pos, k_eff, n_acc, k_eff, job->sam_streak);
            std::fflush(stdout);
          }
        }
        if (bonus >= 65536) job->hi_cooldown = 32;
        else if (job->hi_cooldown > 0) job->hi_cooldown = std::max(0, job->hi_cooldown - (n_acc + 1));
        bool alive = true;
        for (int i = 0; i < n_acc && alive; ++i) alive = emit_token(job, acc_toks[static_cast<size_t>(i)]);
        if (alive) alive = emit_token(job, bonus);
        if (alive) {
          if (forked_s && win_nodes.size() > 1 && win_nodes[1] != 1) {
            eng_.compact_tree_branch_kv(0, job->cur_pos, win_nodes);
          }
          eng_.commit_c128_tokens(0, job->cur_pos, 0, n_acc + 1);
          eng_.precompute_draft_context_kv(0, job->cur_pos, n_acc + 1, 0);
          job->cur_pos += (n_acc + 1);
          job->next_tok = bonus;
          if (!maybe_force_close_think(job, max_seq, w_p_logits, w_p_probs, w_scratch)) {
            free_seqs.push_back(job->seq_id);
            active.clear();
          }
        } else {
          free_seqs.push_back(job->seq_id);
          active.clear();
        }
      }
      if (active.empty() && tr_steps > 0 && std::getenv("HTR_TREE_PROF")) {
        std::printf("  [TREE-PROF] steps=%llu forks=%llu (%.1f%%) branchB_hits=%llu (%.1f%% of forks) branchB_toks=%llu\n",
                    (unsigned long long)tr_steps, (unsigned long long)tr_forks,
                    100.0 * double(tr_forks) / double(tr_steps),
                    (unsigned long long)tr_b_hits,
                    tr_forks ? 100.0 * double(tr_b_hits) / double(tr_forks) : 0.0,
                    (unsigned long long)tr_b_toks);
        std::fflush(stdout);
        tr_steps = tr_forks = tr_b_hits = tr_b_toks = 0;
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
      eng_.forward_batch_step(batch, use_ds, true, out_toks);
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
      if (use_ds) eng_.precompute_draft_context_kv_batch(batch, ones);
      std::vector<std::shared_ptr<Job>> next_active;
      for (int b = 0; b < B; ++b) {
        int32_t tok = out_toks[batch[b].tok_off];
        if (active[b]->sam) active[b]->sam->push(tok);
        active[b]->cur_pos += 1;
        active[b]->next_tok = tok;
        if (emit_token(active[b], tok) &&
            maybe_force_close_think(active[b], max_seq, w_p_logits, w_p_probs, w_scratch)) {
          next_active.push_back(active[b]);
        } else {
          free_seqs.push_back(active[b]->seq_id);
        }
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
      // S7.2: Uniform-Shape Batch AdaptiveSpecController + All-Hit Dual-SAM in B >= 2 (ZERO HrxGraph thrashing!)
      static const int sam_min_b = std::getenv("HTR_DUAL_SAM_MIN") ? std::max(4, std::atoi(std::getenv("HTR_DUAL_SAM_MIN"))) : 4;
      const bool use_adapt_b = adapt_k_enabled_.load(std::memory_order_relaxed);
      std::vector<uint8_t> used_sam_b(static_cast<size_t>(B), 0);
      std::vector<std::vector<int32_t>> sam_drafts_b(static_cast<size_t>(B));
      bool all_sam_b = !any_prob;
      int min_sam_len = K;
      if (all_sam_b) {
        for (int b = 0; b < B; ++b) {
          if (active[b]->sam && active[b]->sam_cooldown == 0) {
            int n_sam = active[b]->sam->propose(K, sam_min_b, sam_drafts_b[static_cast<size_t>(b)]);
            if (n_sam >= 3) {
              used_sam_b[static_cast<size_t>(b)] = 1;
              if (n_sam < min_sam_len) min_sam_len = n_sam;
              continue;
            }
          }
          all_sam_b = false;
          break;
        }
      }

      // Compute uniform batch K_bat from mean EMA across warmed slots (keeps HrxGraph cache <= K+1 entries!)
      int K_bat = K;
      if (!all_sam_b && use_adapt_b) {
        int warmed = 0;
        float sum_ema = 0.0f;
        for (int b = 0; b < B; ++b) {
          if (active[b]->adapt_steps >= 4) { sum_ema += active[b]->ema_acc; ++warmed; }
        }
        if (warmed == B) {
          const float mean_ema = sum_ema / float(B);
          if (mean_ema >= 1.35f)      K_bat = K;
          else if (mean_ema >= 0.85f) K_bat = std::min(K, 3);
          else                        K_bat = std::min(K, 2);
        }
      }

      if (static_cast<int>(drafts.size()) != B) drafts.resize(static_cast<size_t>(B));
      if (all_sam_b) {
        for (int b = 0; b < B; ++b) {
          drafts[static_cast<size_t>(b)].assign(sam_drafts_b[static_cast<size_t>(b)].begin(),
                                                sam_drafts_b[static_cast<size_t>(b)].begin() + min_sam_len);
          k_effs[static_cast<size_t>(b)] = min_sam_len;
        }
      } else {
        std::fill(used_sam_b.begin(), used_sam_b.end(), 0);
        static const bool use_prob_sl_bat = (!std::getenv("HTR_DSPARK_PROB_SHORTLIST") || std::atoi(std::getenv("HTR_DSPARK_PROB_SHORTLIST")) != 0);
        bool bat_allow_sl = true;
        for (int b = 0; b < B; ++b) {
          if (active[b]->hi_cooldown > 0 || anchors[b] >= 65536) { bat_allow_sl = false; break; }
        }
        const bool do_bat_sl = (!any_prob) ? bat_allow_sl : (use_prob_sl_bat && bat_allow_sl);
        const int V_draft = (eng_.dspark_shortlist_enabled() && do_bat_sl) ? 65536 : V;
        eng_.run_dspark_draft_batch(sids, anchors, cpos, K_bat, drafts, /*allow_shortlist=*/do_bat_sl, /*run_markov_argmax=*/!any_prob);
        if (any_prob) {
          if (static_cast<int>(w_batch_draft_probs.size()) < B) w_batch_draft_probs.resize(static_cast<size_t>(B));
          w_prev_vec.resize(static_cast<size_t>(B));
          w_seq_done.assign(static_cast<size_t>(B), 0);
          for (int b = 0; b < B; ++b) {
            w_prev_vec[static_cast<size_t>(b)] = anchors[static_cast<size_t>(b)];
            drafts[static_cast<size_t>(b)].clear();
            if (active[b]->is_prob() && static_cast<int>(w_batch_draft_probs[static_cast<size_t>(b)].size()) < K_bat) {
              w_batch_draft_probs[static_cast<size_t>(b)].resize(static_cast<size_t>(K_bat));
            }
          }
          for (int i = 0; i < K_bat; ++i) {
            bool any_alive = false;
            w_sf_deltas.assign(static_cast<size_t>(B), -1.0f);
            for (int b = 0; b < B; ++b) {
              if (!w_seq_done[static_cast<size_t>(b)]) {
                any_alive = true;
                if (!active[b]->is_prob()) w_sf_deltas[static_cast<size_t>(b)] = 0.0f;
                else if (can_gpu_sparse_filter(active[b]->sp, V_draft)) w_sf_deltas[static_cast<size_t>(b)] = 18.1f * active[b]->sp.temperature;
              }
            }
            if (!any_alive) break;
            const bool d_gf = eng_.run_dspark_draft_step_filtered_gpu(
                w_prev_vec, i, K_bat, B, V_draft, w_sf_deltas.data(), w_step_logits,
                e3_prof ? &e3_draft_gpu_ms : nullptr,
                e3_prof ? &e3_draft_d2h_ms : nullptr);
            auto tc0 = e3_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            static const bool bat_uniform_conf_trunc =
                (!std::getenv("HTR_BAT_UNIFORM_CONF_TRUNC") || std::atoi(std::getenv("HTR_BAT_UNIFORM_CONF_TRUNC")) != 0);
            bool all_low_conf = true;
            bool any_has_thresh = false;
            for (int b = 0; b < B; ++b) {
              if (w_seq_done[static_cast<size_t>(b)]) continue;
              if (!active[b]->is_prob()) {
                int32_t best_id = eng_.resolve_argmax_row(b, V_draft, d_gf, w_step_logits.data(), w_sf_row_fb);
                drafts[static_cast<size_t>(b)].push_back(best_id);
                w_prev_vec[static_cast<size_t>(b)] = best_id;
                all_low_conf = false;
              } else {
                auto& q_probs = w_batch_draft_probs[static_cast<size_t>(b)][static_cast<size_t>(i)];
                (void)eng_.resolve_filtered_probs_row(b, V_draft, active[b]->sp, d_gf, w_step_logits.data(),
                                                      q_probs, w_scratch, w_sf_row_fb);
                int32_t tok = sample_from_sparse_probs(q_probs, active[b]->rng);
                float tok_conf = q_probs.prob_of(tok);
                drafts[static_cast<size_t>(b)].push_back(tok);
                w_prev_vec[static_cast<size_t>(b)] = tok;
                if (active[b]->sp.conf_trunc_thresh > 0.0f && (i + 1) < K_bat) {
                  any_has_thresh = true;
                  if (tok_conf < active[b]->sp.conf_trunc_thresh) {
                    if (!bat_uniform_conf_trunc) w_seq_done[static_cast<size_t>(b)] = 1;
                  } else {
                    all_low_conf = false;
                  }
                } else {
                  all_low_conf = false;
                }
              }
            }
            if (bat_uniform_conf_trunc && any_has_thresh && all_low_conf) {
              std::fill(w_seq_done.begin(), w_seq_done.end(), 1);
            }
            if (e3_prof) {
              e3_draft_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            }
          }
          for (int b = 0; b < B; ++b) {
            k_effs[static_cast<size_t>(b)] = static_cast<int>(drafts[static_cast<size_t>(b)].size());
          }
        } else {
          for (int b = 0; b < B; ++b) k_effs[static_cast<size_t>(b)] = K_bat;
        }
        // Trained DSparkConfidenceHead uniform batch truncation (ZERO HrxGraph thrashing!)
        const float conf_head_tau = conf_head_tau_.load(std::memory_order_relaxed);
        const int conf_min_k = []() {
          const char* ev = std::getenv("HTR_DSPARK_CONF_MIN_K");
          return ev ? std::max(0, std::atoi(ev)) : 0;
        }();
        if (conf_head_tau > 0.0f && eng_.has_dspark_conf_head() && K_bat > 0) {
          std::vector<int32_t> prev_all(static_cast<size_t>(B) * K_bat, 0);
          for (int b = 0; b < B; ++b) {
            prev_all[static_cast<size_t>(b) * K_bat + 0] = anchors[b];
            for (int i = 1; i < K_bat; ++i) {
              prev_all[static_cast<size_t>(b) * K_bat + i] = (i - 1 < k_effs[b]) ? drafts[b][i - 1] : 0;
            }
          }
          std::vector<float> confs;
          eng_.compute_dspark_confidence_head(B, K_bat, prev_all.data(), confs);
          int k_min_cur = K_bat;
          for (int b = 0; b < B; ++b) k_min_cur = std::min(k_min_cur, k_effs[b]);
          int k_uniform = k_min_cur;
          for (int i = conf_min_k; i < k_min_cur; ++i) {
            float sum_c = 0.0f;
            for (int b = 0; b < B; ++b) sum_c += confs[static_cast<size_t>(b) * K_bat + i];
            if (sum_c / float(B) < conf_head_tau) { k_uniform = i; break; }
          }
          for (int b = 0; b < B; ++b) k_effs[b] = k_uniform;
        }
      }
      auto bt1 = std::chrono::steady_clock::now();
      batch_draft_ms += std::chrono::duration<double, std::milli>(bt1 - bt0).count();

      for (int b = 0; b < B; ++b) {
        const int troom = (active[b]->in_think && active[b]->think_limit > 0)
                              ? std::max(0, active[b]->think_limit - active[b]->think_used - 1)
                              : std::numeric_limits<int>::max();
        const int room = std::max(0, std::min({max_seq - 1 - cpos[b],
                                               active[b]->req.max_tokens - active[b]->stats.completion_tokens - 1,
                                               troom}));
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

      bool v_gf = false;
      if (any_prob) {
        auto tv0 = e3_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        w_sf_deltas.assign(static_cast<size_t>(T_total), -1.0f);
        bool any_sf = false;
        for (int b = 0; b < B; ++b) {
          if (active[b]->is_prob() && can_gpu_sparse_filter(active[b]->sp, V)) {
            const float db = 18.1f * active[b]->sp.temperature;
            for (int i = 0; i <= k_effs[b]; ++i) w_sf_deltas[static_cast<size_t>(vbatch[b].tok_off + i)] = db;
            any_sf = true;
          }
        }
        v_gf = any_sf && eng_.run_gpu_sparse_filter(T_total, V, w_sf_deltas.data());
        if (!v_gf) eng_.copy_target_logits_f32(T_total, w_t_logits);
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
            (void)eng_.resolve_filtered_probs_row(off + i, V, active[b]->sp, v_gf, w_t_logits.data(),
                                                  w_t_probs, w_scratch, w_sf_row_fb);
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
            (void)eng_.resolve_filtered_probs_row(off + kb, V, active[b]->sp, v_gf, w_t_logits.data(),
                                                  w_t_probs, w_scratch, w_sf_row_fb);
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
        if (!used_sam_b[static_cast<size_t>(b)] && kb > 0) {
          if (active[b]->adapt_steps == 0) active[b]->ema_acc = static_cast<float>(n_acc);
          else active[b]->ema_acc = 0.8f * active[b]->ema_acc + 0.2f * static_cast<float>(n_acc);
          ++active[b]->adapt_steps;
        }
        if (active[b]->sam) {
          for (int i = 0; i < n_acc; ++i) active[b]->sam->push(drafts[b][i]);
          active[b]->sam->push(bonus);
          if (used_sam_b[static_cast<size_t>(b)]) { if (n_acc < 2) active[b]->sam_cooldown = 2; }
          else if (active[b]->sam_cooldown > 0) --active[b]->sam_cooldown;
        }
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
        std::vector<std::shared_ptr<Job>> after_fc;
        after_fc.reserve(next_active.size());
        for (auto& j : next_active) {
          if (maybe_force_close_think(j, max_seq, w_p_logits, w_p_probs, w_scratch)) {
            after_fc.push_back(std::move(j));
          } else {
            free_seqs.push_back(j->seq_id);
          }
        }
        next_active.swap(after_fc);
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
