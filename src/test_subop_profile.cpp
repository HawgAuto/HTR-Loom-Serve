#include "paths.hpp"
#include <chrono>
#include <cstdio>
#include <vector>

#include "ernie55_engine.hpp"

int main() {
  htr::EngineConfig cfg;
  cfg.kernel_dir = htr::kernel_dir();
  cfg.max_seqs = 1;
  cfg.max_seq_len = 4096;
  cfg.max_batch_tokens = 2048;
  cfg.max_layers = 8;  // Layer 0 (HCA+Dense), Layer 1 (HCA+MoE), Layer 7 (DSA+MoE) -> loads in 8s!
  cfg.repack_b128 = true;
  cfg.dspark_k = 0;
  cfg.use_decode_graph = false;

  htr::Ernie55Engine eng(cfg);
  if (!eng.init()) return 1;

  for (int T : {6, 12, 24, 2048}) {
    eng.profile_t(T, 0); eng.profile_layer1_subops(T);
  }
  return 0;
}
