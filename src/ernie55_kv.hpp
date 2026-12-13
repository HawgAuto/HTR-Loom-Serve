#pragma once

#include <cstdint>
#include <vector>

#include "ernie55_config.hpp"
#include "hrx_ctx.hpp"

namespace htr {

// Compute exact HTR-W1 rdna24 codebook RMS scale factor (double precision over 0..65535).
float htr_rdna24_cbscale();

// Exact CPU HTR-W1 dequantization (matches htr.wire.dequant): returns [mt*16, nt*16] float32.
void dequant_htr_w1_to_f32(const uint32_t* qweight, const uint16_t* scales_f16,
                           const uint8_t* su, const uint8_t* sv,
                           int mt, int nt, int K, float* out_f32);

// Build exact YaRN (cos, sin) lookup table [max_pos, rope_dim/2, 2] f32.
std::vector<float> build_yarn_cos_sin_table(int max_pos, int rope_dim, double rope_theta,
                                            double factor, double beta_fast, double beta_slow,
                                            int orig_max_pos, bool use_yarn = true, int pos_stride = 1);

// Repack native HTR-W1 K=2 [E, mt, nt, 16] u32 -> Wave32-SoA-B128 [E, mt, nt/16, 2, 32, 4] u32.
void repack_k2_to_w32soa_b128(const uint32_t* src, uint32_t* dst, int E, int mt, int nt);

// Repack native HTR-W1 K=3 [E, mt, nt, 24] u32 -> Wave32-SoA-B128 [E, mt, nt/16, 3, 32, 4] u32.
void repack_k3_to_w32soa_b128(const uint32_t* src, uint32_t* dst, int E, int mt, int nt);

// Repack native HTR-W1 K=5 [mt, nt, 40] u32 -> Wave32-SoA-B128 [mt, nt/16, 5, 32, 4] u32.
void repack_k5_to_w32soa_b128(const uint32_t* src, uint32_t* dst, int mt, int nt);

struct HcaLayerKv {
  // fp8_ds_mla: 584 B/slot (448B FP8 NOPE + 128B BF16 ROPE + 4B UE8M0 scales + 4B pad)
  HrxBuffer swa_kv;       // [max_seqs, swa_cap, 584] u8
  HrxBuffer comp_kv;      // [max_seqs, max_comp, 584] u8
  HrxBuffer comp_accum;   // [max_seqs, 512] f32 (partial c128 gated sum)
  HrxBuffer comp_gate;    // [max_seqs, 512] f32 (partial c128 softmax denominator)
  HrxBuffer comp_max;     // [max_seqs, 512] f32 (partial c128 running max)
};

struct DsaLayerKv {
  // nvfp4_ds_mla: 352 B/slot (256B E2M1 NOPE + 64B FP8 ROPE + 32B FP8 scales)
  HrxBuffer kv_nvfp4;     // [max_seqs, max_seq_len, 352] u8
  // FlashIndexer key cache: 132 B/slot (128B FP8 key + 4B f32 scale)
  HrxBuffer idx_k_fp8;    // [max_seqs, max_seq_len, 132] u8
};

struct Ernie55KvCache {
  int max_seqs = 1;
  int max_seq_len = 4096;
  int swa_cap = 256;
  int max_comp = 64;
  int num_layers = Ernie55Config::NUM_LAYERS;

  HrxBuffer rope_hca_cs;   // [max_seq_len, 32, 2] f32 (theta=8e6 plain RoPE; shared read-only by HCA & DSA)
  HrxBuffer rope_comp_cs;  // [max_comp + 2, 32, 2] f32 (theta=160k YaRN at stride 128)
  const HrxBuffer& rope_dsa() const noexcept { return rope_hca_cs; }

  std::vector<HcaLayerKv> hca_layers;  // indexed by layer_idx (allocated only for !is_dsa)
  std::vector<DsaLayerKv> dsa_layers;  // indexed by layer_idx (allocated only for is_dsa)
  std::vector<HcaLayerKv> draft_hca_layers;  // 3 DSpark SWA-only draft layers
  std::vector<HrxBuffer> draft_anchor_kvc;   // [max_seqs * 3] pre-RoPE BF16 [32, 512] anchor KV (96 KiB/seq)
  uint64_t total_kv_bytes = 0;

  static Ernie55KvCache allocate(const HrxContext& ctx, int max_seqs, int max_seq_len,
                                 int num_layers = Ernie55Config::NUM_LAYERS, int min_swa_cap = 256);
};

}  // namespace htr
