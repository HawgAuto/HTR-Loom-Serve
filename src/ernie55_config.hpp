#pragma once

#include <array>
#include <cstdint>

namespace htr {

struct Ernie55Config {
  static constexpr int NUM_LAYERS = 43;
  static constexpr int NUM_DRAFT_LAYERS = 3;
  static constexpr int HIDDEN_SIZE = 4096;
  static constexpr int INTERMEDIATE_SIZE = 14336;
  static constexpr int VOCAB_SIZE = 201216;
  static constexpr int HC_MULT = 4;
  static constexpr int HC_MIX = 24;   // (2 + 4) * 4
  static constexpr int HC_DIM = 16384; // 4 * 4096
  static constexpr int HC_SINKHORN_ITERS = 20;

  // MoE
  static constexpr int NUM_ROUTED_EXPERTS = 512;
  static constexpr int TOP_K = 10;
  static constexpr int MOE_LATENT_SIZE = 2048;
  static constexpr int MOE_INTERMEDIATE_SIZE = 2048;

  // HCA Attention (37 layers)
  static constexpr int HCA_NUM_HEADS = 64;
  static constexpr int HCA_HEAD_DIM = 512;
  static constexpr int HCA_NOPE_DIM = 448;
  static constexpr int HCA_ROPE_DIM = 64;
  static constexpr int HCA_Q_LORA_RANK = 1024;
  static constexpr int HCA_KV_LORA_RANK = 512;
  static constexpr int HCA_O_GROUPS = 8;
  static constexpr int HCA_O_LORA_RANK = 1024;
  static constexpr int HCA_SWA_WINDOW = 128;
  static constexpr int HCA_COMPRESS_RATIO = 128;

  // DSA Attention (6 layers: 7, 14, 21, 28, 35, 42)
  static constexpr int DSA_NUM_HEADS = 64;
  static constexpr int DSA_Q_LORA_RANK = 1024;
  static constexpr int DSA_KV_LORA_RANK = 512;
  static constexpr int DSA_NOPE_DIM = 192;
  static constexpr int DSA_ROPE_DIM = 64;
  static constexpr int DSA_V_HEAD_DIM = 256;
  static constexpr int DSA_INDEX_HEADS = 64;
  static constexpr int DSA_INDEX_DIM = 128;
  static constexpr int DSA_INDEX_TOPK = 2048;

  static constexpr float RMS_EPS = 1e-6f;
  static constexpr float HC_EPS = 1e-6f;
  static constexpr float HC_POST_ALPHA = 2.0f;
  static constexpr float SITU_BETA = 4.0f;
  static constexpr float SITU_LINEAR_BETA = 25.0f;
  static constexpr float ROPE_THETA = 8000000.0f;
  static constexpr float COMPRESS_ROPE_THETA = 160000.0f;

  static constexpr bool is_dsa_layer(int layer_idx) {
    return (layer_idx == 7 || layer_idx == 14 || layer_idx == 21 ||
            layer_idx == 28 || layer_idx == 35 || layer_idx == 42);
  }
  static constexpr bool is_dense_mlp(int layer_idx) {
    return layer_idx == 0;
  }
};

}  // namespace htr
