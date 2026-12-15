#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ernie55_config.hpp"
#include "hrx_ctx.hpp"

namespace htr {

constexpr int ERNIE_PHOTON_H            = 4096;
constexpr int ERNIE_PHOTON_S            = 4;
constexpr int ERNIE_PHOTON_MAX_C        = 8;
constexpr int ERNIE_PHOTON_N_DSA_TOTAL  = 6;    // L7, L14, L21, L28, L35, L42
constexpr int ERNIE_PHOTON_N_HCA_TOTAL  = 34;   // L3..L42 excluding 6 DSA layers
constexpr int ERNIE_PHOTON_DSA_OUT      = 704;  // 512 post-norm c_kv + 64 pre-RoPE k_pe + 128 pre-norm idx_k
constexpr int ERNIE_PHOTON_DSA_IN       = 4800; // 4096 (per-layer 4-stream h_S1) + 704 (coarse704) = 75 * 64
constexpr int ERNIE_PHOTON_DSA_HID      = 2048;
constexpr int ERNIE_PHOTON_HCA_RANK     = 128;
constexpr int ERNIE_PHOTON_HCA_OUT      = 512;

struct ErniePhotonHdr {
  char     magic[4];         // "EFP3"
  uint32_t version;          // 3
  uint32_t hidden_size;      // 4096
  uint32_t num_streams;      // 4
  uint32_t compress_factor;  // 2 or 4 (or 8)
  uint32_t stage1_layers;    // 3 (L0..L2 exact) or 8 (L0..L7 exact, DSA#1 exact!)
  uint32_t num_dsa_layers;   // 6 (S1=3) or 5 (S1=8)
  uint32_t num_hca_deep;     // 34 (S1=3) or 30 (S1=8)
  uint32_t dsa_skip_in;      // 4800
  uint32_t dsa_skip_hidden;  // 2048
  uint32_t dsa_skip_out;     // 704
  uint32_t hca_skip_rank;    // 128
  uint32_t hca_out_dim;      // 512
};

struct ErniePhotonDsaLayer {
  std::vector<float> stream_w;       // [4 * 4096] per-layer per-channel 4-stream collapse
  std::vector<float> norm_w;         // [C * 4096]
  std::vector<float> pos_bias;       // [C * 4096]
  std::vector<float> conv_w;         // [4 * 4096]
  std::vector<float> diff_w;         // [4096]
  std::vector<float> c_norm_w;       // [C * 704]
  std::vector<float> coarse_alpha;   // [C * 3] for (c_kv, k_pe, idx_k)
  HrxBuffer          w1_bf16;        // [2048, 4800] BF16 on GPU
  std::vector<float> b1;             // [2048]
  HrxBuffer          w2_bf16;        // [704, 2048] BF16 on GPU
  std::vector<float> b2;             // [704]
};

struct ErniePhotonHcaLayer {
  std::vector<float> alpha_c;        // [512]
  std::vector<float> wc_res;         // [512 * 512] FP32
  std::vector<float> wh_down;        // [128 * 4096] FP32
  std::vector<float> wh_up;          // [512 * 128] FP32
  std::vector<float> b_out;          // [512]
};

struct ErniePhotonIsland {
  int start;       // inclusive start pos (includes left halo)
  int body_start;  // inclusive start of selected body
  int len;         // total island length (halo + body)
  int body_len;
};

struct ErniePhotonTelemetry {
  double ms_front  = 0.0;
  double ms_stage1 = 0.0;
  double ms_pool   = 0.0;
  double ms_stage2 = 0.0;
  double ms_skipkv = 0.0;
  double ms_probe  = 0.0;
  double ms_dsa    = 0.0;
  double ms_tail   = 0.0;
  int    n_mid     = 0;
  int    dsa_toks  = 0;
  int    dsa_islands = 0;
};

class ErniePhotonAdapter {
 public:
  bool load(HrxContext& ctx, const std::string& path);
  bool loaded() const noexcept { return loaded_; }

  int compress_factor() const noexcept { return static_cast<int>(hdr_.compress_factor); }
  int stage1_layers()   const noexcept { return static_cast<int>(hdr_.stage1_layers); }
  int num_dsa_layers()  const noexcept { return static_cast<int>(hdr_.num_dsa_layers); }
  int num_hca_deep()    const noexcept { return static_cast<int>(hdr_.num_hca_deep); }

  const float* collapse_w() const noexcept { return collapse_w_; }
  const ErniePhotonDsaLayer& dsa(int idx) const noexcept { return dsa_[idx]; }
  const ErniePhotonHcaLayer& hca(int idx) const noexcept { return hca_[idx]; }

  // Map layer_idx (0..42) -> adapter slot index (0..num_dsa-1 / 0..num_hca-1) or -1 if in Stage 1
  int dsa_slot(int layer_idx) const noexcept;
  int deep_hca_slot(int layer_idx) const noexcept;

  // Global ordinals independent of stage1_layers (for teacher dump)
  static int dsa_ord_global(int layer_idx) noexcept;
  static int deep_hca_ord_global(int layer_idx) noexcept;
  static int dsa_slot_for_s1(int layer_idx, int stage1_layers) noexcept;
  static int deep_hca_slot_for_s1(int layer_idx, int stage1_layers) noexcept;

  // Resolve effective PHOTON-DSA island budget: <0 -> 0 (off), 0 -> auto-scale 1024..3072 (~3% n_mid), >0 -> exact
  static int resolve_dsa_budget(int configured_budget, int n_mid) noexcept;

  // Stage 1 -> Stage 2a: RMS-preserving C-factor pooler (C in {2, 4, 8}) over h_S1 [n_toks, 4, 4096] BF16
  static void fast_rmspool_c(const uint16_t* h_s1_bf16, int n_toks, int C, const float collapse_w[4],
                             uint16_t* h_coarse_bf16, float* h_blk_f32);

  // Stage 2a HCA: (128/C)-coarse-token gated-softmax c128 pooler -> comp_out_coarse [num_chunks, 512] BF16
  static void hca_c128_coarse_pool(const uint16_t* kv_c_bf16, const uint16_t* gate_c_bf16,
                                   const float* comp_ape_f32, const uint16_t* comp_norm_bf16,
                                   int num_chunks, int C, uint16_t* out_bf16);

  // Apply trained EFP3 HCA c128 residual adapter to comp_out_coarse [num_chunks, 512] BF16
  void apply_hca_c128_adapter(int deep_hca_slot, const uint16_t* coarse_bf16,
                              const float* h_blk_f32, int num_chunks, uint16_t* out_bf16) const;

  // Prepare EFP3 DSA Skip-KV input [n_rows, 4800] BF16 for tile [t_off .. t_off+n_rows)
  void prep_dsa_skip_in_v4(int dsa_slot, const uint16_t* h_s1_with_halo,
                           const uint16_t* coarse704_bf16, int sc_toks,
                           int t_off, int n_rows, uint16_t* out_in_bf16) const;

  // Apply bias + SiLU in-place on [n_rows, 2048] BF16
  void apply_dsa_b1_silu(int dsa_slot, uint16_t* mid_bf16, int n_rows) const;

  // Apply bias2 + coarse_alpha residual + split [n_rows, 704] BF16
  void finish_dsa_skip_out(int dsa_slot, const uint16_t* raw704_bf16,
                           const uint16_t* coarse704_bf16, int t_off, int n_rows,
                           uint16_t* out_ckv_bf16, uint16_t* out_kpe_bf16,
                           uint16_t* out_idxk_bf16) const;

  // Stage 2c PHOTON-DSA: hybrid FlashIndexer-neural + recency-weighted IDF^2 submodular island selector
  // Optional custom_query_tokens (e.g. mid-<think> hop-2 tokens) and tile_already_sel mask (avoids re-refreshing prior hops).
  static std::vector<ErniePhotonIsland> select_dsa_islands(
      const int32_t* full_tokens, int total_len, int comp_start, int n_mid,
      int budget_toks, int halo_toks = 16, int* out_total_sel_toks = nullptr,
      const float* neural_tile_scores = nullptr,
      const int32_t* custom_query_tokens = nullptr, int custom_query_len = 0,
      std::vector<uint8_t>* tile_already_sel = nullptr,
      float lex_frac_override = -1.0f);

  mutable ErniePhotonTelemetry last_telemetry;

 private:
  bool loaded_ = false;
  ErniePhotonHdr hdr_{};
  float collapse_w_[ERNIE_PHOTON_S] = {0.25f, 0.25f, 0.25f, 0.25f};
  std::vector<ErniePhotonDsaLayer> dsa_;
  std::vector<ErniePhotonHcaLayer> hca_;
};

}  // namespace htr
