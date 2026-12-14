#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ernie55_config.hpp"
#include "hrx_ctx.hpp"

namespace htr {

constexpr int ERNIE_PHOTON_H          = 4096;
constexpr int ERNIE_PHOTON_S          = 4;
constexpr int ERNIE_PHOTON_C          = 8;
constexpr int ERNIE_PHOTON_N_DSA      = 6;   // L7, L14, L21, L28, L35, L42
constexpr int ERNIE_PHOTON_N_HCA_DEEP = 34;  // L3..L42 excluding 6 DSA layers
constexpr int ERNIE_PHOTON_DSA_HID    = 1024;
constexpr int ERNIE_PHOTON_DSA_OUT    = 704; // 512 post-norm c_kv + 64 pre-RoPE k_pe + 128 pre-norm idx_k
constexpr int ERNIE_PHOTON_HCA_RANK   = 128;
constexpr int ERNIE_PHOTON_HCA_OUT    = 512;

struct ErniePhotonHdr {
  char     magic[4];         // "EFP1"
  uint32_t version;          // 1
  uint32_t hidden_size;      // 4096
  uint32_t num_streams;      // 4
  uint32_t compress_factor;  // 8
  uint32_t num_dsa_layers;   // 6
  uint32_t num_hca_deep;     // 34
  uint32_t dsa_skip_hidden;  // 1024
  uint32_t dsa_skip_out;     // 704
  uint32_t hca_skip_rank;    // 128
  uint32_t hca_out_dim;      // 512
};

struct ErniePhotonDsaLayer {
  std::vector<float> norm_w;        // [8 * 4096]
  std::vector<float> pos_bias;      // [8 * 4096]
  std::vector<float> conv_w;        // [4 * 4096]
  std::vector<float> diff_w;        // [4096]
  float              coarse_alpha[8 * 3]; // [8, 3] for (c_kv, k_pe, idx_k)
  HrxBuffer          w1_bf16;       // [1024, 4096] BF16 on GPU
  std::vector<float> b1;            // [1024]
  HrxBuffer          w2_bf16;       // [704, 1024] BF16 on GPU
  std::vector<float> b2;            // [704]
};

struct ErniePhotonHcaLayer {
  std::vector<float> alpha_c;       // [512]
  std::vector<float> wc_res;        // [512 * 512] FP32 (tiny: 1 MiB, runs on 108 rows in <0.2ms!)
  std::vector<float> wh_down;       // [128 * 4096] FP32
  std::vector<float> wh_up;         // [512 * 128] FP32
  std::vector<float> b_out;         // [512]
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

  const float* collapse_w() const noexcept { return collapse_w_; }
  const ErniePhotonDsaLayer& dsa(int idx) const noexcept { return dsa_[idx]; }
  const ErniePhotonHcaLayer& hca(int idx) const noexcept { return hca_[idx]; }

  // Map layer_idx (0..42) -> dsa_idx (0..5) or -1; deep_hca_idx (0..33) for l>=3 non-DSA or -1
  static int dsa_ord(int layer_idx) noexcept;
  static int deep_hca_ord(int layer_idx) noexcept;

  // Stage 1 -> Stage 2a: RMS-preserving C=8 pooler over h_L2 [N_mid, 4, 4096] BF16
  // Produces:
  //   h_coarse_bf16: [N_mid/8, 4, 4096] BF16 (per-stream RMS-preserved mean for L3..L42)
  //   h_bar_f32    : [N_mid, 4096] FP32 (collapse_w-weighted stream collapse for DSA Skip-KV)
  //   h_mean_f32   : [N_mid/8, 4096] FP32 (chunk mean of h_bar)
  //   h_blk_f32    : [N_mid/128, 4096] FP32 (128-tok block mean of h_bar for HCA c128 adapter)
  static void fast_rmspool_c8(const uint16_t* h_l2_bf16, int n_mid, const float collapse_w[4],
                              uint16_t* h_coarse_bf16, float* h_bar_f32,
                              float* h_mean_f32, float* h_blk_f32);

  // Stage 2a HCA: 16-coarse-token gated-softmax c128 pooler -> comp_out_coarse [num_chunks, 512] BF16
  static void hca_c128_coarse_pool(const uint16_t* kv_c_bf16, const uint16_t* gate_c_bf16,
                                   const float* comp_ape_f32, const uint16_t* comp_norm_bf16,
                                   int num_chunks, uint16_t* out_bf16);

  // Apply trained EFP1 HCA c128 residual adapter to comp_out_coarse [num_chunks, 512] BF16 in-place
  void apply_hca_c128_adapter(int deep_hca_idx, const uint16_t* coarse_bf16,
                              const float* h_blk_f32, int num_chunks, uint16_t* out_bf16) const;

  // Prepare DSA Skip-KV input features [n_rows, 4096] BF16 for a tile [t_off .. t_off+n_rows)
  void prep_dsa_skip_in(int dsa_idx, const float* h_bar_f32, const float* h_mean_f32,
                        int n_mid, int t_off, int n_rows, uint16_t* out_in_bf16) const;

  // Apply bias + SiLU in-place on [n_rows, 1024] BF16
  void apply_dsa_b1_silu(int dsa_idx, uint16_t* mid_bf16, int n_rows) const;

  // Apply bias2 + coarse_alpha residual + split [n_rows, 704] BF16 ->
  //   out_ckv [n_rows, 512] BF16, out_kpe [n_rows, 64] BF16, out_idxk [n_rows, 128] BF16
  void finish_dsa_skip_out(int dsa_idx, const uint16_t* raw704_bf16,
                           const uint16_t* coarse704_bf16, int t_off, int n_rows,
                           uint16_t* out_ckv_bf16, uint16_t* out_kpe_bf16,
                           uint16_t* out_idxk_bf16) const;

  // Pure-C++ PHOTON-DSA delimiter-aware IDF^2 submodular island selector (adapted for ERNIE-5.5 tok<1216)
  static std::vector<ErniePhotonIsland> select_dsa_islands(
      const int32_t* full_tokens, int total_len, int comp_start, int n_mid,
      int budget_toks, int halo_toks = 16, int* out_total_sel_toks = nullptr);

  ErniePhotonTelemetry last_telemetry;

 private:
  bool loaded_ = false;
  ErniePhotonHdr hdr_{};
  float collapse_w_[4] = {0.25f, 0.25f, 0.25f, 0.25f};
  ErniePhotonDsaLayer dsa_[ERNIE_PHOTON_N_DSA];
  ErniePhotonHcaLayer hca_[ERNIE_PHOTON_N_HCA_DEEP];
};

}  // namespace htr
