#include "ernie55_engine.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

template <typename T>
static std::vector<T> read_bin(const std::string& p) {
  std::ifstream ifs(p, std::ios::binary | std::ios::ate);
  size_t sz = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0);
  std::vector<T> out(sz / sizeof(T));
  ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz));
  return out;
}

int main() {
  htr::EngineConfig cfg;
  cfg.max_layers = 2;
  cfg.load_experts = false;
  cfg.max_seqs = 1;
  cfg.max_seq_len = 512;
  cfg.max_batch_tokens = 16;

  htr::Ernie55Engine eng(cfg);
  if (!eng.init()) return 1;

  auto tok_ids = read_bin<int32_t>("testdata/tok_ids.bin");
  auto ref_x0  = read_bin<uint16_t>("testdata/x0_bf16.bin");
  auto ref_in0 = read_bin<uint16_t>("testdata/attn_in0_bf16.bin");
  auto ref_ids = read_bin<int32_t>("testdata/router_ids1_i32.bin");
  auto ref_w   = read_bin<float>("testdata/router_w1_f32.bin");

  const int T = static_cast<int>(tok_ids.size());
  eng.run_embed(tok_ids.data(), T);
  eng.run_mhc_broadcast(T);
  eng.context().sync();

  // 1) Check embed bit-exactness
  const auto* got_x0 = static_cast<const uint16_t*>(eng.scratch().x_bf16.host_ptr());
  int emb_mm = 0;
  for (size_t i = 0; i < ref_x0.size(); ++i) if (got_x0[i] != ref_x0[i]) ++emb_mm;
  std::printf("[REAL CHECKPOINT Embed L0    ] bit_mm=%d/%zu -> %s\n",
              emb_mm, ref_x0.size(), emb_mm == 0 ? "PASS" : "FAIL");
  if (emb_mm != 0) return 1;

  // 2) Check L1 split-feature MoE router on real attn_in0 -> top-10 expert IDs & weights!
  std::memcpy(eng.scratch().layer_in.host_ptr(), ref_in0.data(), ref_in0.size() * 2);
  eng.run_router(1, eng.scratch().layer_in, T);
  eng.context().sync();

  const auto* got_ids = static_cast<const int32_t*>(eng.scratch().topk_ids.host_ptr());
  const auto* got_w   = static_cast<const float*>(eng.scratch().topk_w.host_ptr());
  int id_mm = 0;
  float w_err = 0.0f;
  for (int t = 0; t < T; ++t) {
    for (int r = 0; r < 10; ++r) {
      int gid = got_ids[t * 10 + r];
      int found = -1;
      for (int k = 0; k < 10; ++k) if (ref_ids[t * 10 + k] == gid) { found = k; break; }
      if (found < 0) ++id_mm;
      else w_err = std::max(w_err, std::fabs(got_w[t * 10 + r] - ref_w[t * 10 + found]));
    }
  }
  std::printf("[REAL CHECKPOINT Router L1   ] id_mm=%d/40 w_err=%.3e -> %s\n",
              id_mm, w_err, (id_mm == 0 && w_err < 2e-3f) ? "PASS" : "FAIL");
  if (id_mm != 0 || w_err >= 2e-3f) {
    for (int r = 0; r < 10; ++r) std::printf("  tok0[%d]: got=(%d,%.4f) ref=(%d,%.4f)\n",
        r, got_ids[r], got_w[r], ref_ids[r], ref_w[r]);
    return 1;
  }
  std::printf("=== REAL CHECKPOINT L0+L1 LIVE GFX1151 PARITY PASSED ===\n");
  return 0;
}
