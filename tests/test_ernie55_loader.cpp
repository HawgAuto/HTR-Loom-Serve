#include "paths.hpp"
#include "ernie55_weights.hpp"
#include "hrx_ctx.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char** argv) {
  std::string model_dir = htr::model_dir();
  int load_layers = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--load-layers") == 0 && i + 1 < argc) {
      load_layers = std::atoi(argv[++i]);
    } else if (argv[i][0] != '-') {
      model_dir = argv[i];
    }
  }

  if (load_layers <= 0) {
    auto st = htr::ShardedSafetensors::open(model_dir);
    std::printf("Index OK: shards=%zu tensors=%zu total=%.2f GiB\n",
                st.num_shards(), st.num_tensors(),
                static_cast<double>(st.total_payload_bytes()) / (1024.0 * 1024.0 * 1024.0));
    return 0;
  }

  auto ctx = htr::HrxContext::create({.enable_npu = false});
  htr::Ernie55LoadOptions opts;
  opts.max_layers = load_layers;
  opts.load_experts = true;
  opts.load_embed = true;
  opts.load_lm_head = true;
  opts.io_threads = 8;

  auto w = htr::Ernie55Weights::load(ctx, model_dir, opts);
  std::printf("Verified GPU buffers: embed=%.2f MiB, lm_head_qw=%.2f MiB, layers=%zu\n",
              w.embed_tokens.size() / (1024.0 * 1024.0),
              w.lm_head.qweight.size() / (1024.0 * 1024.0),
              w.layers.size());
  for (const auto& L : w.layers) {
    std::printf("  L%02d (%s, %s): hc_attn_bf16=%.2f MiB%s\n",
                L.layer_idx, L.is_dsa ? "DSA" : "HCA",
                L.is_dense_mlp ? "Dense" : "MoE-512",
                L.hc_attn.fn_bf16.size() / (1024.0 * 1024.0),
                L.is_dense_mlp ? "" : ", w1_qw=768 MiB");
  }
  return 0;
}
