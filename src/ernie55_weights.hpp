#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ernie55_config.hpp"
#include "hrx_ctx.hpp"
#include "safetensors.hpp"

namespace htr {

// Packed HTR-W1 quantized linear weight on GPU (K=5 dense or K=3/K=2 expert).
struct HtrLinearWeight {
  HrxBuffer qweight;  // I32 [mt, nt, 8*K]
  HrxBuffer scales;   // F16 [M_out]
  HrxBuffer su;       // U8  [N_in / 8]
  HrxBuffer sv;       // U8  [M_out / 8]
  int M_out = 0;
  int N_in = 0;
  int K = 5;
};

// Per-sublayer mHC weights: hc_fn transposed to [24, 16384] and cast to BF16 (-69 MiB total!).
struct MhcWeights {
  HrxBuffer fn_bf16;   // BF16 [24, 16384]
  HrxBuffer base_f32;  // F32  [24]
  HrxBuffer scale_f32; // F32  [3] = {alpha_pre, alpha_post, alpha_res}
};

struct HcaAttnWeights {
  HtrLinearWeight q_down;      // [1024, 4096]
  HtrLinearWeight kv_proj;     // [512, 4096]
  HtrLinearWeight q_up;        // [32768, 1024]
  HtrLinearWeight o_gate;      // [8192, 1024]
  HtrLinearWeight wo_b;        // [4096, 8192]
  // Stacked 8 wo_a groups [8, 1024, 4096] in contiguous GPU buffers:
  HrxBuffer woa_qw;            // I32 [8, 64, 256, 40]
  HrxBuffer woa_scales;        // F16 [8, 1024]
  HrxBuffer woa_su;            // U8  [8, 512]
  HrxBuffer woa_sv;            // U8  [8, 128]
  // Compressor
  HtrLinearWeight comp_wkv;    // [512, 4096]
  HtrLinearWeight comp_wgate;  // [512, 4096]
  HrxBuffer comp_norm;         // BF16 [512]
  HrxBuffer comp_ape;          // F32  [128, 512]
  // Norms, sinks, folded VHA [64, 64] BF16 (I + V @ U^T)
  HrxBuffer q_norm;            // BF16 [1024]
  HrxBuffer kv_norm;           // BF16 [512]
  HrxBuffer attn_sink;         // F32  [64]
  HrxBuffer vha_m_bf16;        // BF16 [64, 64]
};

struct DsaAttnWeights {
  HtrLinearWeight q_a;         // [1024, 4096]
  HtrLinearWeight q_b;         // [16384, 1024]
  HrxBuffer w_uk_bf16;         // BF16 [64, 512, 192] (dequantized from kv_b_proj)
  HrxBuffer w_uv_bf16;         // BF16 [64, 256, 512] (dequantized from kv_b_proj)
  HtrLinearWeight o_gate;      // [16384, 1024]
  HtrLinearWeight o_proj;      // [4096, 16384]
  HrxBuffer kv_a_mqa;          // BF16 [576, 4096]
  HrxBuffer q_a_norm;          // BF16 [1024]
  HrxBuffer kv_a_norm;         // BF16 [512]
  HrxBuffer softmax_offset;    // F32  [64] (cast from BF16)
  HrxBuffer vha_m_bf16;        // BF16 [64, 64]
  // Indexer
  HrxBuffer idx_k_norm_w;      // BF16 [128]
  HrxBuffer idx_k_norm_b;      // BF16 [128]
  HrxBuffer idx_wk;            // BF16 [128, 4096]
  HrxBuffer idx_weights_proj;  // BF16 [64, 4096]
  HrxBuffer idx_wq_b;          // BF16 [8192, 1024]
  // FlashIndexer top-8 prefill gate (loaded from flashindexer/flashindexer.safetensors if present)
  HrxBuffer fi_gate_bf16;      // BF16 [64, 4096]
  HrxBuffer fi_bias_bf16;      // BF16 [64]
};

// Packed 512-expert MoE arena (single contiguous allocation per tensor kind!).
struct MoeWeights {
  HrxBuffer gate_bf16;         // BF16 [1024, 4096] (stacked weight + weight_1, cast from F32)
  HrxBuffer e_bias_f32;        // F32  [512]
  HrxBuffer routed_scale_f32;  // F32  [512]
  HtrLinearWeight fc1_latent;  // [2048, 4096]
  HrxBuffer latent_norm;       // BF16 [2048]
  HtrLinearWeight fc2_latent;  // [4096, 2048]
  HtrLinearWeight sh_w1;       // [2048, 4096]
  HtrLinearWeight sh_w3;       // [2048, 4096]
  HtrLinearWeight sh_w2;       // [4096, 2048]
  // Contiguous 512-expert routed arenas: [512, 128, 128, 8*K] I32
  HrxBuffer w1_qw, w3_qw, w2_qw;
  HrxBuffer w1_sc, w3_sc, w2_sc;  // F16 [512, 2048]
  HrxBuffer w1_su, w3_su, w2_su;  // U8  [512, 256]
  HrxBuffer w1_sv, w3_sv, w2_sv;  // U8  [512, 256]
  int expert_K = 3;
};

struct DenseMlpWeights {
  HtrLinearWeight gate_proj;   // [14336, 4096]
  HtrLinearWeight up_proj;     // [14336, 4096]
  HtrLinearWeight down_proj;   // [4096, 14336]
};

struct Ernie55LayerWeights {
  int layer_idx = 0;
  bool is_dsa = false;
  bool is_dense_mlp = false;
  HrxBuffer input_norm;        // BF16 [4096]
  HrxBuffer post_attn_norm;    // BF16 [4096]
  MhcWeights hc_attn;
  MhcWeights hc_ffn;
  HcaAttnWeights hca;
  DsaAttnWeights dsa;
  DenseMlpWeights dense_mlp;
  MoeWeights moe;
};

struct Ernie55LoadOptions {
  int max_layers = Ernie55Config::NUM_LAYERS;  // e.g., 8 for fast bringup parity!
  bool load_experts = true;
  bool load_lm_head = true;
  bool load_embed = true;
  int io_threads = 8;
  bool repack_b128 = false;  // true -> Wave32-SoA-B128 load-time repack
};

struct Ernie55Weights {
  HrxBuffer embed_tokens;      // BF16 [201216, 4096]
  HrxBuffer final_norm;        // BF16 [4096]
  HrxBuffer hc_head_fn_f32;    // F32  [4, 16384] (transposed from [16384, 4])
  HrxBuffer hc_head_fn_bf16;   // BF16 [4, 16384] (for fast bf16_gemv_f32)
  HrxBuffer hc_head_base_f32;  // F32  [4]
  HrxBuffer hc_head_scale_f32; // F32  [1]
  HtrLinearWeight lm_head;     // [201216, 4096] K=5
  HrxBuffer multimax_ranges;   // F32  [4]
  HrxBuffer multimax_ts;       // F32  [4]
  std::vector<Ernie55LayerWeights> layers;
  uint64_t total_gpu_bytes = 0;
  double load_seconds = 0.0;

  static Ernie55Weights load(const HrxContext& ctx, const std::string& model_dir,
                             const Ernie55LoadOptions& opts = Ernie55LoadOptions{});
};

struct Ernie55DraftWeights {
  HrxBuffer feature_proj;       // BF16 [4096, 12288] (100.66 MiB)
  HrxBuffer feature_norm;       // BF16 [4096]
  HrxBuffer final_norm;         // BF16 [4096]
  HrxBuffer hc_head_fn_f32;     // F32  [4, 16384] (transposed from [16384, 4])
  HrxBuffer hc_head_base_f32;   // F32  [4]
  HrxBuffer hc_head_scale_f32;  // F32  [1]
  HrxBuffer markov_w1_t;        // BF16 [201216, 256] (transposed from [256, 201216])
  HrxBuffer markov_w2_q4;       // U32  [201216, 32] (g=32 symmetric INT4, 25.76 MiB)
  HrxBuffer markov_w2_sc;       // F16  [201216, 8]  (g=32 F16 scales, 3.22 MiB -> 28.98 MiB MALL-resident!)
  std::vector<float> conf_head_w; // F32 [4352] pre-decoded from model.mtp.confidence_head.projection.weight
  std::vector<Ernie55LayerWeights> layers;  // 3 HCA (SWA-only) + K=2 MoE layers
  uint64_t total_gpu_bytes = 0;
  double load_seconds = 0.0;
  bool loaded = false;

  static Ernie55DraftWeights load(const HrxContext& ctx, const std::string& draft_dir,
                                  const Ernie55LoadOptions& opts = Ernie55LoadOptions{});
};

}  // namespace htr
