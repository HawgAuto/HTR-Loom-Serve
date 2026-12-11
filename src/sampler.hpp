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

// Apply temperature, top_k, and top_p filtering to FP32 logits [V] -> normalized probability vector probs [V].
// Returns top-1 probability (confidence) before sampling.
float compute_filtered_probs(const float* logits, int V, const SamplingParams& params,
                             std::vector<float>& probs_out);

// Sample a token ID from normalized probability distribution probs [V].
int32_t sample_from_probs(const float* probs, int V, SamplerRng& rng);

// Exact speculative residual sampling: sample from norm(max(0, p_target - p_draft)).
// Falls back to p_target if residual mass <= 1e-12.
int32_t sample_residual_probs(const float* p_target, const float* p_draft, int V, SamplerRng& rng);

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
