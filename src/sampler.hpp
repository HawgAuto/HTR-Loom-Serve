#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace htr {

struct SamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 0;               // 0 = disabled (full vocab)
  uint64_t seed = 0;           // 0 = auto random seed
  float conf_trunc_thresh = 0.0f;  // >0: truncate draft tail when q_i(x_i) < thresh (i >= 1)
};

// Deterministic fast xorshift64* PRNG for exact reproducible T>0 sampling.
struct SamplerRng {
  uint64_t state;
  explicit SamplerRng(uint64_t seed = 0);
  uint64_t next_u64();
  // Uniform float in [0, 1).
  float next_f32();
};

// Reusable scratch workspace for zero-allocation filtered probability computation.
struct SamplerScratch {
  struct Cand {
    float z;
    int32_t id;
  };
  std::vector<Cand> cands;
  std::vector<float> exps;
};

struct SparseProbEntry {
  int32_t id;
  float prob;
};

// Exact representation of a filtered probability distribution:
// - Filtered paths (greedy, top_k, top_p): sparse entries strictly sorted by ascending id.
// - Unfiltered full-softmax path (top_k <= 0 && top_p >= 1.0): dense [V] buffer.
struct SparseProbs {
  bool is_dense = false;
  int vocab_size = 0;
  std::vector<SparseProbEntry> entries;
  std::vector<float> dense;

  float prob_of(int32_t tok) const noexcept;
};

// Legacy dense API (retained for compatibility and parity reference).
float compute_filtered_probs(const float* logits, int V, const SamplingParams& params,
                             std::vector<float>& probs_out);
int32_t sample_from_probs(const float* probs, int V, SamplerRng& rng);
int32_t sample_residual_probs(const float* p_target, const float* p_draft, int V, SamplerRng& rng);

// E2 sparse/reusable-scratch API — bit-for-bit identical draws to the dense API above.
struct SparseLogitCand {
  int32_t id;
  float logit;
};

inline bool can_gpu_sparse_filter(const SamplingParams& params, int V) noexcept {
  if (params.temperature <= 0.0f || V <= 0) return false;
  const bool need_topk = (params.top_k > 0 && params.top_k < V);
  const bool need_topp = (params.top_p > 0.0f && params.top_p < 0.9999f);
  return need_topk || need_topp;
}

float compute_filtered_probs_sparse(const float* logits, int V, const SamplingParams& params,
                                    SparseProbs& probs_out, SamplerScratch& scratch);

// S4.1: Exact same filtered SparseProbs from GPU-pre-filtered (id, logit) candidates.
float compute_filtered_probs_from_cands(const SparseLogitCand* cands_in, int count, float max_logit,
                                        int V, const SamplingParams& params,
                                        SparseProbs& probs_out, SamplerScratch& scratch);
int32_t sample_from_sparse_probs(const SparseProbs& probs, SamplerRng& rng);
int32_t sample_residual_sparse_probs(const SparseProbs& p_target, const SparseProbs& p_draft,
                                     SamplerRng& rng);
// Exact deterministic-proposal rejection sampling: sample from p_target with exclude_tok zeroed & renormalized.
int32_t sample_excluding_sparse_probs(SparseProbs& p_target, int32_t exclude_tok, SamplerRng& rng);
// Exact 0-TV multi-candidate tree helpers:
bool build_excluded_sparse_probs(const SparseProbs& q, int32_t exclude_tok, SparseProbs& out);
bool build_residual_sparse_probs(const SparseProbs& p_target, const SparseProbs& p_draft, SparseProbs& out);

// Compute full-vocab FP32 draft logits = multimax(base_bf16 + markov_w2_q4(markov_w1_t[prev_tok]))
// matching dspark_markov_q4_multimax_argmax_s1 bit-for-bit on CPU (used only for T > 0 probabilistic mode).
void compute_dspark_markov_logits_cpu(int32_t prev_tok,
                                      const uint16_t* markov_w1_t,
                                      const uint32_t* markov_w2_q4,
                                      const uint16_t* markov_w2_sc,
                                      const uint16_t* base_logits_bf16,
                                      const float* mm_ranges,
                                      const float* mm_ts,
                                      int V,
                                      std::vector<float>& out_logits_f32);

}  // namespace htr
