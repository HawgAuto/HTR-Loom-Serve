#pragma once

#include "paths.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ernie55_config.hpp"
#include "ernie55_kv.hpp"
#include "ernie55_photon.hpp"
#include "ernie55_weights.hpp"
#include "hrx_ctx.hpp"
#include "http_server.hpp"
#include "tokenizer.hpp"
#include "sampler.hpp"
#include "prefix_cache.hpp"
#include "fullbox_shared_expert.hpp"
#include "fullbox_attn_offload.hpp"
#include "fullbox_routed_moe.hpp"

namespace htr {

struct EngineConfig {
  std::string model_dir = htr::model_dir();
  std::string draft_dir = "";  // auto-detected as model_dir + "/draft" when dspark_k > 0
  std::string kernel_dir = "build";
  std::string mode = "strix-gpu";  // "strix-gpu" or "strix-fullbox"
  int max_seqs = 8;
  int max_seq_len = 8192;
  int max_batch_tokens = 256;
  int max_layers = Ernie55Config::NUM_LAYERS;
  bool load_experts = true;
  bool repack_b128 = true;   // Wave32-SoA-B128 weight repack: required by all fast prefill/decode/full-box kernels
  bool use_decode_graph = true;
  int dspark_k = 0;            // 0 = disabled, 5 = ERNIE-5.5 DSpark 3L K=2 speculation
  std::string photon_adapter_path;
  int photon_min_len = 8192;
  int photon_dsa_budget = 0;   // 0 = auto-scale 1024..3072 (~3% n_mid), <0 = off, >0 = exact
  int photon_hops = 1;         // 0=Stage 2a only, 1=Prefill islands, 2=+1 think hop, 3=+2 think hops (up to 4)
  bool dspark_shortlist = true; // Adaptive 65K draft lm_head+Markov shortlist (auto-full 201K on tok>=65536)
  int prefix_cache_mb = -1;     // -1 = env HTR_PREFIX_CACHE_MB or default 1024 MiB
  std::string kv_cache_dir;     // Spec v27.0 NVMe Tier-2 persistent KV cache directory (empty = off)
  int kv_cache_gb = 0;          // Spec v27.0 NVMe Tier-2 budget in GiB (default 16 when kv_cache_dir set)
  int io_threads = 8;
};

// Pre-allocated GPU scratchpad (zero per-step allocations; HrxGraph-friendly).
struct Ernie55Scratchpad {
  int max_tokens = 256;
  HrxBuffer tok_ids;       // [T] i32
  HrxBuffer positions;     // [T] i32
  HrxBuffer x_bf16;        // [T, 4096] bf16
  HrxBuffer res_a;         // [T, 4, 4096] bf16
  HrxBuffer res_b;         // [T, 4, 4096] bf16
  HrxBuffer ss_buf;        // [T] f32
  HrxBuffer mhc_part;      // [T, 32, 25] f32 (mhc_proj / mhc_post_proj partial sums)
  HrxBuffer post_mix;      // [T, 4] f32
  HrxBuffer comb_mix;      // [T, 16] f32
  HrxBuffer layer_in;      // [T, 4096] bf16
  HrxBuffer sub_out;       // [T, 4096] bf16
  HrxBuffer xt_f16;        // [T, 16384] f16 (shared FWHT-128 prologue buffer, slot 0)
  HrxBuffer xt_ascale;     // [T] f32 (Bundle P16 per-row INT8 scale = 4.0 * amax / 127)
  HrxBuffer xt_abias;      // [T] f32 (Bundle P16 per-row INT8 bias  = -127.5 * sum_s8)
  HrxBuffer xt_f16_dec[3];
  HrxBuffer k5_sk_part[4];  // 4x 1 MiB Split-K FP32 partials (zero DAG alias!) // [64, 16384] f16 x 3 (slots 1..3 for parallel DAG branches!)
  // Attention scratch
  HrxBuffer q_c;           // [T, 1024] bf16
  HrxBuffer q_full;        // [T, 32768] bf16
  HrxBuffer kv_c;          // [T, 576] bf16
  HrxBuffer attn_out;      // [T, 32768] bf16
  HrxBuffer vha_out;       // [T, 32768] bf16
  HrxBuffer o_gate;        // [T, 16384] bf16
  HrxBuffer wo_a;          // [T, 8192] bf16
  HrxBuffer wo_a_in_t;     // [8, T, 4096] bf16 (transposed VHA out for 8-group wo_a)
  HrxBuffer wo_a_out_t;    // [8, T, 1024] bf16
  HrxBuffer dsa_q_nope;    // [T, 64, 192] bf16
  HrxBuffer dsa_q_pe;      // [T, 64, 64] bf16
  HrxBuffer dsa_q_abs_np;  // [T, 64, 512] bf16
  HrxBuffer dsa_q_abs_f16; // [T, 64, 576] f16
  HrxBuffer dsa_attn_abs;  // [T, 64, 512] bf16
  HrxBuffer dsa_kv_norm;   // [T, 512] bf16
  HrxBuffer dsa_k_pe;      // [T, 64] bf16
  // HCA & DSA Split-KV + slot metadata scratch
  HrxBuffer swa_slots;     // [T] i32
  HrxBuffer swa_beg;       // [T] i32
  HrxBuffer swa_len;       // [T] i32
  HrxBuffer comp_len;      // [T] i32
  HrxBuffer seq_ids;       // [T] i32 (per-token sequence id for batched HCA)
  HrxBuffer dsa_slots;     // [T] i32
  HrxBuffer dsa_lens;      // [T] i32
  static constexpr int DSA_IDX_STRIDE = 2176;  // 2048 top-k + 128 SWA (multiple of 16)
  static constexpr int C128_MAX_SAVE_T = 64;
  static constexpr int IDX_SCORE_TILE = 512;
  HrxBuffer dsa_idx;       // [T, 2176] i32
  HrxBuffer dsa_idx_l7;    // [8, 2176] i32 (L7 exact live demand-paging capture, 69 KiB)
  HrxBuffer dsa_lens_l7;   // [8] i32
  // HCA c128 compressor scratch (37 target HCA layers)
  HrxBuffer comp_kv_in;        // [T, 512] bf16
  HrxBuffer comp_gate_in;      // [T, 512] bf16
  HrxBuffer comp_out;          // [T, 512] bf16
  HrxBuffer comp_prefill_slots;// [T/128 + 4] i32 (host-visible chunk indices)
  HrxBuffer comp_emit_slots;   // [T] i32 (device scratch)
  HrxBuffer c128_kv_save;      // [37, C128_MAX_SAVE_T, 512] bf16 (deferred accepted-token commit)
  HrxBuffer c128_gate_save;    // [37, C128_MAX_SAVE_T, 512] bf16
  HrxBuffer c128_b_seq;        // [64] i32 (batched c128 decode metadata)
  HrxBuffer c128_b_pos;        // [64] i32
  HrxBuffer c128_b_off;        // [64] i32
  HrxBuffer c128_b_cnt;        // [64] i32
  HrxBuffer c128_tok_seq;      // [C128_MAX_SAVE_T] i32
  HrxBuffer draft_ctx_pos;     // [256] i32 (async draft ctx KV precompute metadata)
  HrxBuffer draft_ctx_slots;   // [256] i32
  HrxBuffer draft_ctx_seq;     // [256] i32
  // DSA FlashIndexer scratch (6 DSA layers)
  HrxBuffer idx_q;             // [T, 64, 128] bf16
  HrxBuffer idx_k;             // [T, 128] bf16
  HrxBuffer idx_w;             // [T, 64] bf16
  HrxBuffer idx_fi_gates;      // [T, 64] bf16
  HrxBuffer idx_head_ids;      // [T, 8] i32
  HrxBuffer idx_w_sel;         // [T, 8] f32
  HrxBuffer idx_key_lens;      // [T] i32 (host-visible)
  HrxBuffer idx_scores;        // [T, max_seq_len] f32
  int max_seq_len_alloc = 8192;
  HrxBuffer attn_part_o;   // [T, 64, 4, 512] f32
  HrxBuffer attn_part_m;   // [T, 64, 4] f32
  HrxBuffer attn_part_l;   // [T, 64, 4] f32
  // Dense MLP / MoE scratch
  HrxBuffer mlp_g;         // [T, 14336] bf16
  HrxBuffer mlp_u;         // [T, 14336] bf16
  HrxBuffer mlp_act;       // [T, 14336] bf16
  HrxBuffer router_logits; // [T, 1024] f32
  HrxBuffer topk_ids;      // [T, 10] i32
  HrxBuffer topk_w;        // [T, 10] f32
  HrxBuffer moe_lat;       // [T, 2048] bf16
  HrxBuffer moe_w1_out;    // [T * 10, 2048] bf16
  HrxBuffer moe_w3_out;    // [T * 10, 2048] bf16
  HrxBuffer moe_act;       // [T * 10, 2048] bf16
  HrxBuffer moe_w2_out;    // [T * 10, 2048] bf16
  HrxBuffer moe_red;       // [T, 2048] bf16
  HrxBuffer moe_normed;    // [T, 2048] bf16
  HrxBuffer moe_sh_g;      // [T, 2048] bf16
  HrxBuffer moe_sh_u;      // [T, 2048] bf16
  HrxBuffer moe_sh_act;    // [T, 2048] bf16
  // MoE WMMA prefill grouping buffers
  HrxBuffer moe_xt_f16;    // [T * 10, 2048] f16
  HrxBuffer moe_grp_e;     // [512 + T*10] i32
  HrxBuffer moe_grp_off;   // [512 + T*10] i32
  HrxBuffer moe_grp_cnt;   // [512 + T*10] i32
  HrxBuffer moe_sorted;    // [T * 10] i32
  HrxBuffer moe_sorted_tk; // [T * 10] i32
  HrxBuffer moe_num_grp;   // [16] i32
  HrxBuffer moe_ascale;    // [T * 10] f32 (Bundle P28 INT8 MoE per-slot scale)
  HrxBuffer moe_abias;     // [T * 10] f32 (Bundle P28 INT8 MoE per-slot bias)
  // Final head + argmax
  HrxBuffer final_h;       // [T, 4096] bf16
  HrxBuffer logits_bf16;   // [T, 201216] bf16
  HrxBuffer logits_f32;    // [T, 201216] f32
  HrxBuffer argmax_pv;     // [T, 786] f32
  HrxBuffer argmax_pi;     // [T, 786] i32
  HrxBuffer out_tok;       // [T] i32
  // DSpark 3L speculative decoding scratch
  HrxBuffer dspark_aux_cat;   // [T, 3 * 4096] bf16 (captured at target layers 40, 41, 42)
  HrxBuffer dspark_main_x;    // [T, 4096] bf16
  HrxBuffer dspark_tok_buf;   // [16] i32 ([0]=anchor, [1..K]=drafted tokens)
  // S4.1 Zero-D2H GPU Sparse Logits Filter host-visible scratch
  HrxBuffer sf_delta;         // [T_dec] f32
  HrxBuffer sf_meta;          // [T_dec * 2] u32 ({max_logit_u32, raw_count})
  HrxBuffer sf_cands;         // [T_dec * 2048] u64 ({i32 id, f32 logit})
  int sf_max_t = 0;
  uint64_t total_bytes = 0;

  static Ernie55Scratchpad allocate(const HrxContext& ctx, int max_tokens, int max_seq_len = 8192);
};

struct BatchSeqSpec {
  int seq_id = 0;
  int start_pos = 0;
  int tok_off = 0;
  int t_len = 0;
  std::vector<int32_t> tokens;
};

struct BatchGraphKey {
  int B = 0;
  int T_total = 0;
  bool capture_aux = false;
  bool all_logits = false;
  bool use_indexer = false;
  int idx_max_keys = 0;
  int vocab_v = 0;
  std::vector<int> seq_ids;
  std::vector<int> t_lens;
  bool operator==(const BatchGraphKey& o) const = default;
};

struct PhotonTeacherDoc {
  int n_front = 0;
  int n_mid = 0;
  int compress_factor = 4;
  int stage1_layers = 3;
  int num_dsa = 6;
  int num_hca = 34;
  std::vector<uint16_t> h_s1;                             // [n_mid, 4, 4096] BF16 (exact post-S1 mHC state)
  std::vector<std::vector<uint16_t>> dsa_teacher;         // [num_dsa][n_mid * 704] BF16
  std::vector<std::vector<uint16_t>> dsa_coarse;          // [num_dsa][(n_mid/C) * 704] BF16
  std::vector<std::vector<uint16_t>> hca_teacher;         // [num_hca][(n_mid/128) * 512] BF16
  std::vector<std::vector<uint16_t>> hca_coarse;          // [num_hca][(n_mid/128) * 512] BF16
};

class Ernie55Engine {
 public:
  explicit Ernie55Engine(EngineConfig cfg);

  bool init();
  const ErnieTokenizer& tokenizer() const { return tok_; }
  const HrxContext& context() const { return *ctx_; }
  const Ernie55Weights& weights() const { return weights_; }
  Ernie55Scratchpad& scratch() { return scratch_; }
  const Ernie55Scratchpad& scratch() const { return scratch_; }

  // Verified Priority 1 + glue building blocks
  void run_embed(const int32_t* token_ids, int T);
  void run_mhc_broadcast(int T);
  void run_mhc_proj_and_pre(const MhcWeights& hc, const HrxBuffer& norm_w,
                            const HrxBuffer& res_in, int T);
  void run_mhc_fused_post_pre(const HrxBuffer& sub_out, const HrxBuffer& res_in,
                              const HrxBuffer& res_out, const MhcWeights& hc,
                              const HrxBuffer& norm_w, int T);
  void run_mhc_post_only(const HrxBuffer& sub_out, const HrxBuffer& res_in,
                         const HrxBuffer& res_out, int T);
  void run_mhc_head_contract(const HrxBuffer& res_in, const HrxBuffer& out_bf16, int T);
  void run_mhc_head_contract_w(const HrxBuffer& res_in, const HrxBuffer& fn_f32,
                               const HrxBuffer& base_f32, const HrxBuffer& scale_f32,
                               const HrxBuffer& out_bf16, int T);

  void run_htr_k5_linear_ref(const HtrLinearWeight& w, hrx_buffer_ref_t x_bf16,
                             hrx_buffer_ref_t out_bf16, int T, bool add_out = false, int m_override = 0, int xt_slot = 0, bool pre_rotated = false, bool pre_rotated_i8 = false);
  void run_htr_k5_linear(const HtrLinearWeight& w, const HrxBuffer& x_bf16,
                         const HrxBuffer& out_bf16, int T, bool add_out = false, int m_override = 0, int xt_slot = 0, bool pre_rotated = false, bool pre_rotated_i8 = false);
  void run_fwht128_su2(const HrxBuffer& x_bf16, const HrxBuffer& su0, const HrxBuffer& su1,
                       int slot0, int slot1, int T, int N_in);
  void run_fwht128_su3(const HrxBuffer& x_bf16, const HrxBuffer& su0, const HrxBuffer& su1,
                       const HrxBuffer& su2, int slot0, int slot1, int slot2, int T, int N_in);
  void run_fwht128_su4(const HrxBuffer& x_bf16, const HrxBuffer& su0, const HrxBuffer& su1,
                       const HrxBuffer& su2, const HrxBuffer& su3,
                       int slot0, int slot1, int slot2, int slot3, int T, int N_in);
  void run_dense_mlp(int layer_idx, const HrxBuffer& x_bf16, const HrxBuffer& out_bf16, int T);
  void run_router(int layer_idx, const HrxBuffer& x_bf16, int T);
  void run_router_w(const MoeWeights& moe, const HrxBuffer& x_bf16, int T);
  void run_moe_block(int layer_idx, const HrxBuffer& x_bf16, const HrxBuffer& out_bf16, int T);
  void run_moe_layer(const MoeWeights& moe, const HrxBuffer& x_bf16, const HrxBuffer& out_bf16, int T, int fullbox_layer = -1);

  void run_situ_and_mul(const HrxBuffer& gate, const HrxBuffer& up, const HrxBuffer& out, int n_elems);
  void run_rmsnorm(const HrxBuffer& x, const HrxBuffer& w, const HrxBuffer& out, int T, int dim);
  void run_argmax_logits(int T);
  void run_lm_head_and_argmax(const HrxBuffer& res_in, int T);
  void run_hca_pre_proj(int layer_idx, const HrxBuffer& x_bf16, int T);
  void run_hca_post_proj(int layer_idx, const HrxBuffer& attn_out_bf16, const HrxBuffer& out_bf16, int T);
  void run_dsa_pre_proj(int layer_idx, const HrxBuffer& x_bf16, int T);
  void run_dsa_post_proj(int layer_idx, const HrxBuffer& attn_abs_bf16, const HrxBuffer& out_bf16, int T, bool fb_ogate = false);
  void run_hca_post_proj_w(const HcaAttnWeights& hca, const HrxBuffer& attn_out_bf16, const HrxBuffer& out_bf16, int T, int fullbox_layer = -1);
  void run_hca_layer(const HcaAttnWeights& hca, const HcaLayerKv& lkv, int seq_id,
                     const HrxBuffer& x_bf16, const HrxBuffer& out_bf16, int T, int start_pos,
                     bool force_decode_path = false, int hca_idx = -1, bool defer_c128 = false, int fullbox_layer = -1);
  void run_hca_full(int layer_idx, int seq_id, const HrxBuffer& x_bf16, const HrxBuffer& out_bf16,
                    int T, int start_pos, bool defer_c128 = false);
  void run_dsa_full(int layer_idx, int seq_id, const HrxBuffer& x_bf16, const HrxBuffer& out_bf16,
                    int T, int start_pos, int idx_stride, bool use_indexer = false, int idx_max_keys = 0);
  void commit_c128_tokens(int seq_id, int start_pos, int tok_off, int count);
  void commit_c128_batch(const std::vector<BatchSeqSpec>& batch, const std::vector<int>& valid_lens);
  void run_lm_head_last_token(const HrxBuffer& res_in, int T);

  int32_t forward_step(int seq_id, const std::vector<int32_t>& token_ids, int start_pos);
  // Block-128 Prefix-Cached prompt prefill (100% bit-exact!). Returns first predicted token & populates draft SWA KV if use_dspark.
  struct PrefillCursor {
    int seq_id = -1;
    bool use_dspark = false;
    bool started = false;
    bool done = false;
    bool is_photon = false;
    int start_pos = 0;
    int off = 0;
    int p_save = 0;
    int tail_after_save = 0;
    int chunk_sz = 4096;
    int32_t first_tok = 0;
  };
  // E6 chunk-yielding prefill: executes at most one complete chunk_sz prefill chunk.
  // Returns true when prefill is complete (first_tok set, draft context ready, prefix saved if eligible).
  // Returns false when yielding between complete chunks (no global scratch owned across yields).
  bool prefill_prompt_chunk(PrefillCursor& cur, const std::vector<int32_t>& prompt_ids);
  int32_t prefill_prompt(int seq_id, const std::vector<int32_t>& prompt_ids, bool use_dspark,
                         int* out_prefix_hit = nullptr);
  Ernie55PrefixCache& prefix_cache() { return prefix_cache_; }
  int max_seq_len() const { return kv_.max_seq_len; }
  void set_mhc_p14_min_t(int t) { mhc_p14_min_t_ = t; }
  void set_max_batch_graphs(size_t cap) { max_batch_graphs_ = std::max<size_t>(1, cap); }
  void print_and_reset_graph_stats(const char* tag = "E4");
  struct TreeVerifySpec {
    std::vector<int32_t> depths;   // size T, depths[0] == 0
    std::vector<uint16_t> masks;   // size T, bit j == 1 iff node i attends to node j
  };

  int32_t forward_step_ex(int seq_id, const std::vector<int32_t>& token_ids, int start_pos,
                          bool capture_aux, bool all_logits, std::vector<int32_t>* out_all_toks = nullptr,
                          const TreeVerifySpec* tree = nullptr);

  // Compact winning tree branch KV + C128 save + DSpark aux slots into contiguous [start_pos..start_pos+len-1].
  void compact_tree_branch_kv(int seq_id, int start_pos, const std::vector<int>& winning_nodes);
  void precompute_draft_context_kv(int seq_id, int start_pos, int num_ctx, int aux_src_offset = 0);
  void precompute_draft_anchor_kv(int seq_id, int n_anc);
  void refresh_draft_anchor_comp_kv(int seq_id, int cur_pos, int K, int n_anc, int batch_slot = 0);
  void run_dspark_draft(int seq_id, int32_t anchor_tok, int cur_pos, int K, std::vector<int32_t>& out_draft, bool allow_shortlist = true, bool run_markov_argmax = true);
  // Exact T>0 probabilistic DSpark draft + optional confidence-based verify tail truncation.
  void run_dspark_draft_prob(int seq_id, int32_t anchor_tok, int cur_pos, int K,
                             const SamplingParams& sp, SamplerRng& rng,
                             std::vector<int32_t>& out_draft,
                             std::vector<std::vector<float>>& out_probs,
                             int& out_k_eff);
  // E2 zero-allocation sparse-probability variant (bit-for-bit identical draws to run_dspark_draft_prob).
  void run_dspark_draft_prob_sparse(int seq_id, int32_t anchor_tok, int cur_pos, int K,
                                    const SamplingParams& sp, SamplerRng& rng,
                                    std::vector<int32_t>& out_draft,
                                    std::vector<SparseProbs>& out_probs,
                                    int& out_k_eff, bool allow_shortlist = false);
  // Batched GPU Markov+MultiMax FP32 logits for B sequences at draft step `step` (0..K-1) -> [B, V].
  // Optional out_gpu_ms / out_d2h_ms separate GPU kernel+sync wait from synchronous D2H copy (E3 profiling).
  void run_dspark_draft_step_logits_gpu(const std::vector<int32_t>& prev_toks,
                                        int step, int K, int B,
                                        std::vector<float>& out_logits_f32,
                                        double* out_gpu_ms = nullptr,
                                        double* out_d2h_ms = nullptr,
                                        int vocab_v = Ernie55Config::VOCAB_SIZE);
  // Copy post-MultiMax target FP32 logits [T, VOCAB_SIZE] to host (used only when temperature > 0).
  void copy_target_logits_f32(int T, std::vector<float>& out_logits, int vocab_v = Ernie55Config::VOCAB_SIZE) const;
  void copy_target_logits_f32_row(int row, std::vector<float>& out_row, int vocab_v = Ernie55Config::VOCAB_SIZE) const;
  // S4.1 Zero-D2H GPU Sparse Logits Filter (100% bit-exact / 0-TV, opt-out HTR_GPU_SPARSE_FILTER=0)
  static constexpr int SF_CAP = 4096;
  bool gpu_sparse_filter_enabled() const;
  void set_gpu_sparse_filter(bool on) { sf_override_ = on ? 1 : 0; }
  void print_and_reset_sf_stats(const char* tag) const;
  void set_v24_flags(bool mhc, bool hca, bool dsa) { use_e24_mhc_ = mhc; use_e24_hca_ = hca; use_e24_dsa_ = dsa; }
  void set_v25_flags(bool moe_db) { use_e25_moe_db_ = moe_db; }
  bool photon_enabled() const noexcept { return photon_ && photon_->loaded(); }
  const ErniePhotonTelemetry& photon_telemetry() const noexcept { return photon_->last_telemetry; }
  void set_photon_dsa_budget(int b) noexcept { cfg_.photon_dsa_budget = b; }
  int photon_hops() const noexcept { return cfg_.photon_hops; }
  void set_photon_live_dsa_active(int seq_id, bool active);
  bool dump_photon_teacher_doc(const std::vector<int32_t>& prompt_ids, int n_front, int n_mid,
                               int compress_factor, int stage1_layers, PhotonTeacherDoc& out);
  int32_t prefill_photon(int seq_id, const std::vector<int32_t>& prompt_ids, bool use_dspark);
  void refresh_photon_hop2_islands(int seq_id, const std::vector<int32_t>& prompt_ids,
                                   const std::vector<int32_t>& think_toks, int cur_pos, int budget_toks);
  bool run_gpu_sparse_filter(int T, int V, const float* deltas, double* out_gpu_ms = nullptr) const;
  bool run_dspark_draft_step_filtered_gpu(const std::vector<int32_t>& prev_toks,
                                          int step, int K, int B, int V,
                                          const float* deltas,
                                          std::vector<float>& fallback_logits_f32,
                                          double* out_gpu_ms = nullptr,
                                          double* out_d2h_ms = nullptr);
  float resolve_filtered_probs_row(int row, int V, const SamplingParams& sp,
                                   bool gpu_filtered, const float* fallback_all_logits,
                                   SparseProbs& out_probs, SamplerScratch& scratch,
                                   std::vector<float>& row_fallback_buf) const;
  int32_t resolve_argmax_row(int row, int V, bool gpu_filtered,
                             const float* fallback_all_logits,
                             std::vector<float>& row_fallback_buf) const;
  // Copy raw draft BF16 base logits [T, VOCAB_SIZE] to host (used only when temperature > 0).
  void copy_draft_base_logits_bf16(int T, std::vector<uint16_t>& out_logits) const;
  const Ernie55DraftWeights& draft_weights() const { return draft_; }
  const Ernie55Weights& target_weights() const { return weights_; }
  void run_hca_layer_batch(const HcaAttnWeights& hca, const HcaLayerKv& lkv,
                           const std::vector<BatchSeqSpec>& batch,
                           const HrxBuffer& x_bf16, const HrxBuffer& out_bf16, int T_total,
                           int hca_idx = -1);
  void run_dsa_full_batch(int layer_idx, const std::vector<BatchSeqSpec>& batch,
                          const HrxBuffer& x_bf16, const HrxBuffer& out_bf16,
                          int T_total, int idx_stride, bool use_indexer = false, int idx_max_keys = 0);
  int last_prefill_chunk_len() const { return last_prefill_chunk_len_; }
  void forward_batch_step(std::vector<BatchSeqSpec>& batch, bool capture_aux, bool all_logits,
                          std::vector<int32_t>& out_toks);
  void precompute_draft_context_kv_batch(const std::vector<BatchSeqSpec>& batch,
                                         const std::vector<int>& valid_lens);
  void run_dspark_draft_batch(const std::vector<int>& seq_ids,
                              const std::vector<int32_t>& anchor_toks,
                              const std::vector<int>& cur_pos, int K,
                              std::vector<std::vector<int32_t>>& out_drafts,
                              bool allow_shortlist = true, bool run_markov_argmax = true);
  bool dspark_enabled() const { return cfg_.dspark_k > 0 && draft_.loaded && has_dspark_ops_; }
  bool dspark_shortlist_enabled() const { return cfg_.dspark_shortlist; }
  bool has_dspark_conf_head() const { return !draft_.conf_head_w.empty(); }
  void compute_dspark_confidence_head(int B, int K, const int32_t* prev_toks,
                                      std::vector<float>& out_conf) const;
  void set_dspark_k(int k) { cfg_.dspark_k = k; }
  void profile_decode_t1(int seq_id, int32_t token_id, int pos);
  void profile_t(int T, int start_pos = 0);
  void profile_layer1_subops(int T);
  void profile_dsa_and_moe_hist(int T, int pos);
  void test_fullbox_routed_l1_parity();
  GenerationStats generate(const GenerationRequest& req, const TokenEmitFn& emit);

  bool has_core_kernels() const {
    return has_mhc_prod_ && has_k5_prod_ && has_moe_prod_ && has_hca_prod_ && has_dsa_prod_;
  }

 private:
  bool try_load_module(const std::string& filename, HrxModule& out);

  EngineConfig cfg_;
  std::unique_ptr<HrxContext> ctx_;
  ErnieTokenizer tok_;
  Ernie55Weights weights_;
  Ernie55DraftWeights draft_;
  Ernie55KvCache kv_;
  Ernie55Scratchpad scratch_;

  HrxModule mod_basic_;
  HrxModule mod_glue_;
  HrxModule mod_attn_moe_;
  HrxModule mod_misc_;
  HrxModule mod_attn_helpers_;

  HrxModule mod_mhc_prod_;
  HrxModule mod_k5_prod_;
  HrxModule mod_k5_splitk_;
  HrxModule mod_moe_prod_;
  HrxModule mod_hca_prod_;
  HrxModule mod_dsa_prod_;
  HrxModule mod_dspark_ops_;
  HrxModule mod_bf16_mt_;
  HrxModule mod_moe_dedup_;
  HrxModule mod_moe_dedup8_;
  HrxModule mod_moe_dedup16_;
  HrxModule mod_moe_wmma16_;
  HrxModule mod_moe_v22_;
  HrxModule mod_moe_k2_v23_;
  HrxModule mod_k5_splitk_v22_;
  HrxModule mod_dec_v28_;
  HrxModule mod_router_v21_;
  HrxModule mod_mhc_v21_;
  HrxModule mod_hca_s1_v21_;
  HrxModule mod_sparse_filter_;
  HrxModule mod_c128_idx_;
  HrxModule mod_bf16_wmma_;
  HrxModule mod_bf16_wmma_v2_;
  HrxModule mod_vha_wmma_;
  HrxModule mod_mhc_prefill_;
  HrxModule mod_p12_;
  HrxModule mod_dsa_f16_;
  HrxModule mod_hca_f16_p13_;
  HrxModule mod_dsa_idx_p13_;
  HrxModule mod_mhc_p14_;
  HrxModule mod_p15a_;
  HrxModule mod_p16_iu8_;
  HrxModule mod_hca_p17_;
  HrxModule mod_p18_woa8g_;
  HrxModule mod_p19_dsa_;
  HrxModule mod_p21_moe_;
  HrxModule mod_p22_topk_;
  HrxModule mod_p23_dsa_;
  HrxModule mod_p27_idx_;
  HrxModule mod_p28_moe_;
  HrxModule mod_p29_dspark_;
  HrxModule mod_p30_moe_;
  HrxModule mod_hca_p31_;
  HrxModule mod_p33_moe_;
  HrxModule mod_p35_idx_;
  HrxModule mod_mhc_v24_;
  HrxModule mod_hca_v24_;
  HrxModule mod_dsa_v24_;
  HrxModule mod_db32k_v25_;
  bool has_mhc_prod_ = false;
  bool has_k5_prod_ = false;
  bool has_k5_splitk_ = false;
  bool has_moe_prod_ = false;
  bool has_hca_prod_ = false;
  bool has_dsa_prod_ = false;
  bool has_dspark_ops_ = false;
  bool has_bf16_mt_ = false;
  bool has_moe_dedup_ = false;
  bool has_moe_dedup8_ = false;
  bool has_moe_dedup16_ = false;
  bool has_moe_wmma16_ = false;
  bool has_moe_v22_ = false;
  bool has_moe_k2_v23_ = false;
  bool has_k5_splitk_v22_ = false;
  bool has_dec_v28_ = false;
  bool has_router_v21_ = false;
  bool has_mhc_v21_ = false;
  bool has_hca_s1_v21_ = false;
  bool has_sparse_filter_ = false;
  int sf_override_ = -1;
  mutable uint64_t sf_hits_ = 0, sf_ovfs_ = 0, sf_cand_sum_ = 0;
  bool has_c128_idx_ = false;
  bool has_bf16_wmma_ = false;
  bool has_bf16_wmma_v2_ = false;
  bool has_vha_wmma_ = false;
  bool has_mhc_prefill_ = false;
  bool has_p12_ = false;
  bool has_dsa_f16_ = false;
  bool has_hca_f16_p13_ = false;
  bool has_dsa_idx_p13_ = false;
  bool has_mhc_p14_ = false;
  bool has_p15a_ = false;
  bool has_p16_iu8_ = false;
  bool has_hca_p17_ = false;
  bool has_p18_woa8g_ = false;
  bool has_p19_dsa_ = false;
  bool has_p21_moe_ = false;
  bool has_p22_topk_ = false;
  bool has_p23_dsa_ = false;
  bool has_p27_idx_ = false;
  bool has_p28_moe_ = false;
  bool has_p29_dspark_ = false;
  bool has_p30_moe_ = false;
  bool has_hca_p31_ = false;
  bool has_mhc_v24_ = false;
  bool has_hca_v24_ = false;
  bool has_dsa_v24_ = false;
  bool has_db32k_v25_ = false;
  bool use_e24_mhc_ = true;
  bool use_e24_hca_ = true;
  bool use_e24_dsa_ = true;
  bool use_e25_moe_db_ = true;
  std::unique_ptr<ErniePhotonAdapter> photon_;
  // Active PHOTON hook state (zero overhead when photon_mode_ == 0)
  int photon_mode_ = 0;  // 0=normal, 1=teacher_cap, 2=stage2_coarse, 3=stage2c_dsa_island, 4=indexer_probe
  std::vector<float>* photon_probe_fg_scores_ = nullptr;
  std::vector<float>* photon_probe_bg_scores_ = nullptr;
  float photon_probe_fg_wsum_ = 0.0f;
  float photon_probe_bg_wsum_ = 0.0f;
  int photon_probe_focus_off_ = 0;
  int photon_probe_bg_start_ = 0;
  int photon_probe_comp_start_ = 0;
  int photon_probe_n_mid_ = 0;
  // Per-seq Hop-1 state for Mid-<think> Hop-2 Lazy Island Refresh
  std::vector<int> photon_n_mid_by_seq_;
  std::vector<std::vector<uint8_t>> photon_refreshed_tiles_;
  std::vector<std::vector<float>> photon_bg_tok_rate_;
  // Live Demand-Paged L42 dsa_idx page-fault accumulator per seq_id (0 ms extra probe!)
  std::vector<uint8_t> photon_live_dsa_active_;
  std::vector<std::vector<float>> photon_live_dsa_hits_;
  std::vector<float> photon_live_dsa_steps_;
  void record_photon_live_dsa_hits(int seq_id, int idx_stride);
  int photon_comp_start_ = 0;
  int photon_n_mid_ = 0;
  int photon_chunk_tok_off_ = 0;
  int photon_max_k_end_ = 0;
  int photon_c_ = 4;
  int photon_s1_layers_ = 3;
  PhotonTeacherDoc* photon_tdoc_ = nullptr;
  bool photon_rollout_write_ = false;
  const uint16_t* photon_hl2_sc_ = nullptr;  // [3 + photon_sc_toks_, 4, 4096] BF16
  int photon_sc_toks_ = 0;
  const float* photon_hblk_ = nullptr;
  HrxBuffer photon_skip_in_;
  HrxBuffer photon_skip_mid_;
  HrxBuffer photon_skip_out_;
  void run_photon_stage1_chunk(int seq_id, const std::vector<int32_t>& prompt_ids,
                               int start_pos, int T, int stage1_layers, uint16_t* out_h_s1_chunk);
  void run_photon_deep_from_res(int seq_id, const uint16_t* h_s1_in, int T, int start_layer,
                                const std::vector<int32_t>& positions,
                                const std::vector<int32_t>& dsa_slots,
                                int max_k_end, int mode,
                                const std::vector<int32_t>* island_local_idx = nullptr,
                                int swa_slot_base = 0);
  std::vector<float> run_photon_indexer_probe(int seq_id, const std::vector<int32_t>& prompt_ids,
                                              int comp_start, int n_mid, int swa_slot_base,
                                              const std::vector<int32_t>* hop2_think_toks = nullptr,
                                              int hop2_cur_pos = 0);
  void gather_photon_island_hs1(int seq_id, const std::vector<int32_t>& prompt_ids, int S1,
                                int swa_slot_base, const std::vector<ErniePhotonIsland>& islands,
                                const std::vector<size_t>& isl_off, int total_sel_toks,
                                std::vector<uint16_t>& island_hs1);
  void refresh_photon_islands_on_prefix_hit(int seq_id, const std::vector<int32_t>& prompt_ids,
                                            int prefix_len);
  bool has_p33_moe_ = false;
  bool has_p35_idx_ = false;
  int hca_layer_ord_[Ernie55Config::NUM_LAYERS]{};
  std::vector<int> hca_layer_ids_;
  int last_prefill_chunk_len_ = 0;
  std::vector<int> draft_anchor_len_;
  HrxGraph decode_graph_t1_;
  bool decode_graph_ready_ = false;
  bool decode_graph_idx_ = false;
  int decode_graph_mk_ = 0;
  struct VerifyGraphKey {
    int T = 0;
    bool use_indexer = false;
    int idx_max_keys = 0;
    bool operator==(const VerifyGraphKey& o) const = default;
  };
  struct VerifyGraphEntry {
    VerifyGraphKey key;
    std::unique_ptr<HrxGraph> graph;
  };
  static constexpr size_t MAX_CACHED_VERIFY_GRAPHS = 32;
  std::vector<VerifyGraphEntry> verify_graph_cache_;
  struct DraftGraphSlot {
    HrxGraph graph;
    int seq_id = -1;
    int K = 0;
    int V = 0;
    bool argmax = true;
  };
  std::vector<DraftGraphSlot> draft_graph_cache_;  // S8.3 LRU keyed on (seq_id, K, V, argmax)
  static constexpr size_t MAX_DRAFT_GRAPHS = 16;
  Ernie55PrefixCache prefix_cache_{0};
  SamplerScratch sampler_scratch_;
  std::vector<float> draft_step_logits_;
  struct BatchGraphEntry {
    BatchGraphKey key;
    std::unique_ptr<HrxGraph> graph;
  };
  static constexpr size_t MAX_CACHED_BATCH_GRAPHS = 64;
  size_t max_batch_graphs_ = MAX_CACHED_BATCH_GRAPHS;
  int mhc_p14_min_t_ = 128;
  uint64_t batch_verify_hits_ = 0, batch_verify_misses_ = 0, batch_verify_evicts_ = 0;
  uint64_t batch_draft_hits_ = 0, batch_draft_misses_ = 0, batch_draft_evicts_ = 0;
  std::vector<BatchGraphEntry> batch_verify_cache_;
  std::vector<BatchGraphEntry> batch_draft_cache_;
  std::unique_ptr<FullBoxSharedExpert> fullbox_sh_;
  std::unique_ptr<FullBoxAttnOffload> fullbox_attn_;
  std::unique_ptr<FullBoxRoutedMoE> fullbox_routed_;
};

}  // namespace htr
