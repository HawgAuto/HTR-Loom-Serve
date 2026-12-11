#include "paths.hpp"
#include <chrono>
#include <cstdio>
#include <vector>

#include "ernie55_engine.hpp"

using namespace htr;

static void profile_T(Ernie55Engine& eng, int T, const char* label) {
  auto& ctx = eng.context();
  auto& sc  = eng.scratch();
  const auto& w = eng.weights();

  std::vector<int32_t> tids(T, 100);
  auto* pos_p  = static_cast<int32_t*>(sc.positions.host_ptr());
  auto* sw_sl  = static_cast<int32_t*>(sc.swa_slots.host_ptr());
  auto* sw_beg = static_cast<int32_t*>(sc.swa_beg.host_ptr());
  auto* sw_len = static_cast<int32_t*>(sc.swa_len.host_ptr());
  auto* cp_len = static_cast<int32_t*>(sc.comp_len.host_ptr());
  auto* ds_sl  = static_cast<int32_t*>(sc.dsa_slots.host_ptr());
  auto* ds_len = static_cast<int32_t*>(sc.dsa_lens.host_ptr());
  auto* ds_idx = static_cast<int32_t*>(sc.dsa_idx.host_ptr());
  for (int i = 0; i < T; ++i) {
    int p = 64 + i;
    pos_p[i] = p;
    sw_sl[i] = p & 255;
    sw_len[i] = std::min(128, p + 1);
    sw_beg[i] = (p + 1 - sw_len[i]) & 255;
    cp_len[i] = 0;
    ds_sl[i] = p;
    ds_len[i] = p + 1;
    int32_t* row = ds_idx + size_t(i) * 2048;
    for (int j = 0; j < ds_len[i]; ++j) row[j] = j;
    for (int j = ds_len[i]; j < 2048; ++j) row[j] = -1;
  }

  auto ms = [&](auto&& fn) -> double {
    ctx.sync();
    auto t0 = std::chrono::steady_clock::now();
    fn();
    ctx.sync();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  double t_emb = ms([&]() { eng.run_embed(tids.data(), T); eng.run_mhc_broadcast(T); });
  double t_mhc = 0, t_hca = 0, t_dsa = 0, t_mlp = 0, t_moe = 0;
  const HrxBuffer* rc = &sc.res_a;
  const HrxBuffer* rn = &sc.res_b;
  for (int l = 0; l < static_cast<int>(w.layers.size()); ++l) {
    const auto& L = w.layers[l];
    t_mhc += ms([&]() {
      if (l == 0) eng.run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *rc, T);
      else { eng.run_mhc_fused_post_pre(sc.sub_out, *rc, *rn, L.hc_attn, L.input_norm, T); std::swap(rc, rn); }
    });
    if (L.is_dsa) t_dsa += ms([&]() { eng.run_dsa_full(l, 0, sc.layer_in, sc.sub_out, T, 64, 2048); });
    else          t_hca += ms([&]() { eng.run_hca_full(l, 0, sc.layer_in, sc.sub_out, T, 64); });
    t_mhc += ms([&]() {
      eng.run_mhc_fused_post_pre(sc.sub_out, *rc, *rn, L.hc_ffn, L.post_attn_norm, T);
      std::swap(rc, rn);
    });
    if (L.is_dense_mlp) t_mlp += ms([&]() { eng.run_dense_mlp(l, sc.layer_in, sc.sub_out, T); });
    else                t_moe += ms([&]() { eng.run_moe_block(l, sc.layer_in, sc.sub_out, T); });
  }
  double t_lm = ms([&]() {
    eng.run_mhc_post_only(sc.sub_out, *rc, *rn, T);
    eng.run_lm_head_and_argmax(*rn, T);
  });
  double tot = t_emb + t_mhc + t_hca + t_dsa + t_mlp + t_moe + t_lm;
  std::printf("[PROF %s T=%d] tot=%.2f ms | emb=%.2f mhc=%.2f hca37=%.2f dsa6=%.2f mlp0=%.2f moe42=%.2f lm=%.2f\n",
              label, T, tot, t_emb, t_mhc, t_hca, t_dsa, t_mlp, t_moe, t_lm);
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  EngineConfig cfg;
  cfg.model_dir = htr::model_dir();
  cfg.kernel_dir = htr::kernel_dir();
  cfg.max_seqs = 1;
  cfg.max_seq_len = 2048;
  cfg.max_batch_tokens = 128;
  cfg.repack_b128 = true;
  cfg.use_decode_graph = false;
  cfg.dspark_k = 0;
  cfg.io_threads = 8;

  Ernie55Engine eng(cfg);
  if (!eng.init()) return 1;
  // Warmup 1 pass
  eng.forward_step(0, std::vector<int32_t>(64, 100), 0);
  profile_T(eng, 1,  "K5-GEMV");
  profile_T(eng, 6,  "K5-WMMA64");
  profile_T(eng, 12, "K5-WMMA64");
  profile_T(eng, 24, "K5+MOE-WMMA64");
  return 0;
}
