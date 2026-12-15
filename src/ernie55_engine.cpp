#include "ernie55_engine.hpp"
#include "dual_sam.hpp"
#include "fullbox_routed_partition.hpp"

#include <algorithm>
#include <limits>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace htr {

namespace {
inline uint32_t f32_bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return u;
}
}  // namespace

Ernie55Scratchpad Ernie55Scratchpad::allocate(const HrxContext& ctx, int T, int max_seq_len) {
  Ernie55Scratchpad s;
  s.max_tokens = T;
  auto alloc = [&](size_t bytes, bool host = false) {
    s.total_bytes += bytes;
    return ctx.alloc_buffer(bytes, host, false);
  };
  s.tok_ids       = alloc(size_t(T) * 4, true);
  s.positions     = alloc(size_t(T) * 4, true);
  s.x_bf16        = alloc(size_t(T) * 4096 * 2, true);
  s.res_a         = alloc(size_t(T) * 4 * 4096 * 2, true);
  s.res_b         = alloc(size_t(T) * 4 * 4096 * 2, true);
  s.ss_buf        = alloc(size_t(T) * 4, true);
  s.mhc_part      = alloc(size_t(T) * 32 * 25 * 4, false);
  s.post_mix      = alloc(size_t(T) * 4 * 4, true);
  s.comb_mix      = alloc(size_t(T) * 16 * 4, true);
  s.layer_in      = alloc(size_t(T) * 4096 * 2, true);
  s.sub_out       = alloc(size_t(T) * 4096 * 2, true);
  s.xt_f16        = alloc(size_t(T) * 16384 * 2, false);  // max N_in = dsa.o_proj (16384)!
  s.xt_ascale     = alloc(size_t(T) * 8 * 4, false);
  s.xt_abias      = alloc(size_t(T) * 8 * 4, false);
  for (int i = 0; i < 3; ++i) s.xt_f16_dec[i] = alloc(size_t(std::min(T, 64)) * 16384 * 2, false);
  for (int i = 0; i < 4; ++i) s.k5_sk_part[i] = alloc(4ULL * 32 * 2048 * 4, false);
  s.q_c           = alloc(size_t(T) * 1024 * 2, false);
  s.q_full        = alloc(size_t(T) * 32768 * 2, false);
  s.kv_c          = alloc(size_t(T) * 576 * 2, false);
  s.attn_out      = alloc(size_t(T) * 32768 * 2, false);
  s.vha_out       = alloc(size_t(T) * 32768 * 2, false);
  s.o_gate        = alloc(size_t(T) * 16384 * 2, false);
  s.wo_a          = alloc(size_t(T) * 8192 * 2, false);
  s.wo_a_in_t     = alloc(size_t(std::min(T, 64)) * 8 * 4096 * 2, false);  // repack_b128 aliases attn_out!
  s.wo_a_out_t    = alloc(size_t(std::min(T, 64)) * 8 * 1024 * 2, false);
  s.dsa_q_nope    = alloc(size_t(T) * 64 * 192 * 2, false);
  s.dsa_q_pe      = alloc(size_t(T) * 64 * 64 * 2, false);
  s.dsa_q_abs_np  = alloc(4096, false);  // aliases attn_out
  s.dsa_q_abs_f16 = alloc(size_t(T) * 64 * 576 * 2, false);
  s.dsa_attn_abs  = alloc(4096, false);  // aliases vha_out
  s.dsa_kv_norm   = alloc(size_t(T) * 512 * 2, false);
  s.dsa_k_pe      = alloc(size_t(T) * 64 * 2, false);
  s.swa_slots     = alloc(size_t(T) * 4, true);
  s.swa_beg       = alloc(size_t(T) * 4, true);
  s.swa_len       = alloc(size_t(T) * 4, true);
  s.comp_len      = alloc(size_t(T) * 4, true);
  s.seq_ids       = alloc(size_t(T) * 4, true);
  s.dsa_slots     = alloc(size_t(T) * 4, true);
  s.dsa_lens      = alloc(size_t(T) * 4, true);
  s.max_seq_len_alloc = max_seq_len;
  s.dsa_idx         = alloc(size_t(T) * DSA_IDX_STRIDE * 4, true);
  s.dsa_idx_l7      = alloc(8ULL * DSA_IDX_STRIDE * 4ULL, true);
  s.dsa_lens_l7     = alloc(8ULL * 4ULL, true);
  s.comp_kv_in      = alloc(size_t(T) * 512 * 2, false);
  s.comp_gate_in    = alloc(size_t(T) * 512 * 2, false);
  s.comp_out        = alloc(size_t(T) * 512 * 2, false);
  s.comp_prefill_slots = alloc(size_t(std::max(T / 128 + 8, max_seq_len / 128 + 8)) * 4, true);
  s.comp_emit_slots = alloc(size_t(T) * 4, true);
  s.c128_kv_save    = alloc(size_t(37) * C128_MAX_SAVE_T * 512 * 2, false);
  s.c128_gate_save  = alloc(size_t(37) * C128_MAX_SAVE_T * 512 * 2, false);
  s.c128_b_seq      = alloc(64ULL * 4ULL, true);
  s.c128_b_pos      = alloc(64ULL * 4ULL, true);
  s.c128_b_off      = alloc(64ULL * 4ULL, true);
  s.c128_b_cnt      = alloc(64ULL * 4ULL, true);
  s.c128_tok_seq    = alloc(size_t(C128_MAX_SAVE_T) * 4ULL, true);
  s.draft_ctx_pos   = alloc(2176ULL * 4ULL, true);
  s.draft_ctx_slots = alloc(2176ULL * 4ULL, true);
  s.draft_ctx_seq   = alloc(256ULL * 4ULL, true);
  s.idx_q           = alloc(size_t(T) * 64 * 128 * 2, false);
  s.idx_k           = alloc(size_t(T) * 128 * 2, false);
  s.idx_w           = alloc(size_t(T) * 64 * 2, false);
  s.idx_fi_gates    = alloc(size_t(T) * 64 * 2, false);
  s.idx_head_ids    = alloc(size_t(T) * 8 * 4, false);
  s.idx_w_sel       = alloc(size_t(T) * 8 * 4, false);
  s.idx_key_lens    = alloc(size_t(T) * 4, true);
  // Indexer score scratch: sized for the largest tile the active kernels use at this context length
  //   P35 (u16): 320 x L x 2 B | P27/P22 (f32): 160 x L x 4 B (L > 8192) | tile-512 f32 at L <= 8192
  //   | small-batch decode/verify (<= 64 tokens) f32. Legacy f32 paths clamp their tile to this size.
  {
    const size_t L = static_cast<size_t>(max_seq_len);
    size_t need = std::max<size_t>(160 * L * 4, 320 * L * 2);
    need = std::max<size_t>(need, size_t(512) * std::min<size_t>(L, 8192) * 4);
    need = std::max<size_t>(need, size_t(std::min(T, 64)) * L * 4);
    s.idx_scores = alloc(std::min<size_t>(need, size_t(std::min(T, IDX_SCORE_TILE)) * L * 4), false);
  }
  const int T_dec = std::min(T, 64);
  s.attn_part_o   = alloc(size_t(T_dec) * 64 * 4 * 512 * 4, false);
  s.attn_part_m   = alloc(size_t(T_dec) * 64 * 4 * 4, false);
  s.attn_part_l   = alloc(size_t(T_dec) * 64 * 4 * 4, false);
  s.mlp_g         = alloc(size_t(T) * 14336 * 2, false);
  s.mlp_u         = alloc(size_t(T) * 14336 * 2, false);
  s.mlp_act       = alloc(size_t(T) * 14336 * 2, false);
  s.router_logits = alloc(size_t(T) * 1024 * 4, false);
  s.topk_ids      = alloc(size_t(T) * 10 * 4, true);
  s.topk_w        = alloc(size_t(T) * 10 * 4, true);
  s.moe_lat       = alloc(size_t(T) * 2048 * 2, false);
  s.moe_w1_out    = alloc(4096, false);  // aliases attn_out
  s.moe_w3_out    = alloc(4096, false);  // aliases vha_out
  s.moe_act       = alloc(4096, false);  // aliases attn_out (in-place situ)
  s.moe_w2_out    = alloc(4096, false);  // aliases vha_out
  s.moe_red       = alloc(size_t(T) * 2048 * 2, false);
  s.moe_normed    = alloc(size_t(T) * 2048 * 2, false);
  s.moe_sh_g      = alloc(size_t(T) * 2048 * 2, false);
  s.moe_sh_u      = alloc(size_t(T) * 2048 * 2, false);
  s.moe_sh_act    = alloc(size_t(T) * 2048 * 2, false);
  s.moe_xt_f16    = alloc(4096, false);  // aliases q_full
  s.moe_grp_e     = alloc(size_t(1024 + T * 10) * 4, true);
  s.moe_grp_off   = alloc(size_t(1024 + T * 10) * 4, true);
  s.moe_grp_cnt   = alloc(size_t(1024 + T * 10) * 4, true);
  s.moe_sorted    = alloc(size_t(T) * 10 * 4, true);
  s.moe_sorted_tk = alloc(size_t(T) * 10 * 4, false);
  s.moe_num_grp   = alloc(64, true);
  s.moe_ascale    = alloc(size_t(T) * 10 * 4, false);
  s.moe_abias     = alloc(size_t(T) * 10 * 4, false);
  s.final_h       = alloc(size_t(T) * 4096 * 2, false);
  s.logits_bf16   = alloc(size_t(T_dec) * 201216 * 2, false);
  s.logits_f32    = alloc(size_t(T_dec) * 201216 * 4, false);
  s.argmax_pv     = alloc(size_t(T_dec) * 786 * 4, false);
  s.argmax_pi     = alloc(size_t(T_dec) * 786 * 4, false);
  s.out_tok       = alloc(size_t(T) * 4, true);
  s.dspark_aux_cat = alloc(size_t(T) * 3 * 4096 * 2, false);
  s.dspark_main_x  = alloc(size_t(T) * 4096 * 2, false);
  s.dspark_tok_buf = alloc(1024 * 4, true);
  s.sf_max_t       = std::max(T_dec, 64);
  s.sf_delta       = alloc(size_t(s.sf_max_t) * 4, true);
  s.sf_meta        = alloc(size_t(s.sf_max_t) * 8, true);
  s.sf_cands       = alloc(size_t(s.sf_max_t) * 4096ULL * 8ULL, true);
  return s;
}

Ernie55Engine::Ernie55Engine(EngineConfig cfg) : cfg_(std::move(cfg)) {}

bool Ernie55Engine::try_load_module(const std::string& filename, HrxModule& out) {
  std::filesystem::path p = std::filesystem::path(cfg_.kernel_dir) / filename;
  if (!std::filesystem::exists(p)) return false;
  out = ctx_->load_hsaco(p.string());
  return true;
}

bool Ernie55Engine::init() {
  if (const char* m = std::getenv("HTR_MODE")) cfg_.mode = m;
  if (const char* sl = std::getenv("HTR_DSPARK_SHORTLIST")) cfg_.dspark_shortlist = (std::atoi(sl) != 0);
  const bool enable_npu = (cfg_.mode == "strix-fullbox");
  ctx_ = std::make_unique<HrxContext>(HrxContext::create({.enable_npu = enable_npu}));
  if (!tok_.load(cfg_.model_dir + "/tokenizer.json")) return false;

  mod_basic_    = ctx_->load_hsaco(cfg_.kernel_dir + "/ernie_ops_basic.hsaco");
  mod_glue_     = ctx_->load_hsaco(cfg_.kernel_dir + "/ernie_ops_glue.hsaco");
  mod_attn_moe_ = ctx_->load_hsaco(cfg_.kernel_dir + "/ernie_ops_attn_moe.hsaco");
  mod_misc_         = ctx_->load_hsaco(cfg_.kernel_dir + "/ernie_ops_misc.hsaco");
  mod_attn_helpers_ = ctx_->load_hsaco(cfg_.kernel_dir + "/ernie_ops_attn_helpers.hsaco");

  has_mhc_prod_ = try_load_module("ernie_mhc_prod.hsaco", mod_mhc_prod_);
  has_k5_prod_  = try_load_module("htr_k5_prod.hsaco", mod_k5_prod_);
  has_k5_splitk_ = try_load_module("htr_k5_splitk.hsaco", mod_k5_splitk_);
  has_moe_prod_ = try_load_module("htr_k3_k2_moe_prod.hsaco", mod_moe_prod_);
  has_hca_prod_ = try_load_module("ernie_hca_attn_gfx1151.hsaco", mod_hca_prod_);
  has_dsa_prod_   = try_load_module("ernie_dsa_prod.hsaco", mod_dsa_prod_);
  has_dspark_ops_ = try_load_module("ernie_ops_dspark.hsaco", mod_dspark_ops_);
  has_bf16_mt_    = try_load_module("ernie_ops_bf16_mt.hsaco", mod_bf16_mt_);
  has_moe_dedup_  = try_load_module("ernie_ops_moe_dedup.hsaco", mod_moe_dedup_);
  has_moe_dedup8_ = try_load_module("ernie_ops_moe_dedup8.hsaco", mod_moe_dedup8_);
  has_moe_dedup16_ = try_load_module("ernie_ops_moe_dedup16.hsaco", mod_moe_dedup16_);
  has_moe_wmma16_  = try_load_module("ernie_ops_moe_wmma16.hsaco", mod_moe_wmma16_);
  has_moe_v22_     = try_load_module("ernie_ops_moe_v22.hsaco", mod_moe_v22_);
  has_moe_k2_v23_  = try_load_module("ernie_ops_moe_k2_v23.hsaco", mod_moe_k2_v23_);
  has_k5_splitk_v22_ = try_load_module("htr_k5_splitk_v22.hsaco", mod_k5_splitk_v22_);
  has_dec_v28_       = try_load_module("ernie_ops_dec_v28.hsaco", mod_dec_v28_);
  has_router_v21_  = try_load_module("ernie_ops_router_v21.hsaco", mod_router_v21_);
  has_mhc_v21_     = try_load_module("ernie_mhc_v21.hsaco", mod_mhc_v21_);
  has_hca_s1_v21_  = try_load_module("ernie_hca_s1_v21.hsaco", mod_hca_s1_v21_);
  has_sparse_filter_ = try_load_module("ernie_ops_sparse_filter.hsaco", mod_sparse_filter_);
  has_c128_idx_   = try_load_module("ernie_ops_c128_indexer.hsaco", mod_c128_idx_);
  has_bf16_wmma_  = try_load_module("ernie_ops_bf16_wmma.hsaco", mod_bf16_wmma_);
  has_bf16_wmma_v2_ = try_load_module("ernie_ops_bf16_wmma_v2.hsaco", mod_bf16_wmma_v2_);
  has_vha_wmma_    = try_load_module("ernie_ops_vha_wmma.hsaco", mod_vha_wmma_);
  has_mhc_prefill_ = try_load_module("ernie_ops_mhc_prefill.hsaco", mod_mhc_prefill_);
  has_p12_         = try_load_module("ernie_ops_p12.hsaco", mod_p12_);
  has_dsa_f16_     = try_load_module("ernie_dsa_f16_p12.hsaco", mod_dsa_f16_);
  has_hca_f16_p13_ = try_load_module("ernie_hca_f16_p13.hsaco", mod_hca_f16_p13_);
  has_dsa_idx_p13_ = try_load_module("ernie_dsa_idx_p13.hsaco", mod_dsa_idx_p13_);
  has_mhc_p14_     = try_load_module("ernie_mhc_fused_p14.hsaco", mod_mhc_p14_);
  has_p15a_        = try_load_module("ernie_ops_p15a.hsaco", mod_p15a_);
  has_p16_iu8_     = try_load_module("ernie_ops_p16_iu8.hsaco", mod_p16_iu8_);
  has_hca_p17_     = try_load_module("ernie_hca_p17.hsaco", mod_hca_p17_);
  has_p18_woa8g_   = try_load_module("ernie_ops_p18_woa8g.hsaco", mod_p18_woa8g_);
  has_p19_dsa_     = try_load_module("ernie_ops_p19_dsa.hsaco", mod_p19_dsa_);
  has_p21_moe_     = try_load_module("ernie_ops_p21_moe_t64.hsaco", mod_p21_moe_);
  has_p22_topk_    = try_load_module("ernie_ops_p22_topk.hsaco", mod_p22_topk_);
  has_p23_dsa_     = try_load_module("ernie_dsa_f16_p23.hsaco", mod_p23_dsa_);
  has_p27_idx_     = try_load_module("ernie_dsa_idx_p27.hsaco", mod_p27_idx_);
  has_p28_moe_     = try_load_module("ernie_ops_p28_moe_iu8.hsaco", mod_p28_moe_);
  has_p29_dspark_  = try_load_module("ernie_ops_p29_dspark.hsaco", mod_p29_dspark_);
  has_p30_moe_     = try_load_module("ernie_ops_p30_moe_v2.hsaco", mod_p30_moe_);
  has_hca_p31_     = try_load_module("ernie_hca_p31.hsaco", mod_hca_p31_);
  has_mhc_v24_     = try_load_module("ernie_mhc_fused_v24.hsaco", mod_mhc_v24_);
  has_hca_v24_     = try_load_module("ernie_hca_v24.hsaco", mod_hca_v24_);
  has_dsa_v24_     = try_load_module("ernie_dsa_f16_v24.hsaco", mod_dsa_v24_);
  has_db32k_v25_   = try_load_module("ernie_ops_db32k_v25.hsaco", mod_db32k_v25_);
  if (const char* e = std::getenv("HTR_E25_MOE_DB")) use_e25_moe_db_ = (std::atoi(e) != 0);
  if (cfg_.photon_adapter_path.empty()) {
    if (const char* pa = std::getenv("HTR_PHOTON_ADAPTER")) cfg_.photon_adapter_path = pa;
  }
  if (const char* pm = std::getenv("HTR_PHOTON_MIN_LEN")) cfg_.photon_min_len = std::max(2560, std::atoi(pm));
  if (const char* pb = std::getenv("HTR_PHOTON_DSA_BUDGET")) cfg_.photon_dsa_budget = std::max(0, std::atoi(pb));
  if (!cfg_.photon_adapter_path.empty()) {
    photon_ = std::make_unique<ErniePhotonAdapter>();
    if (!photon_->load(*ctx_, cfg_.photon_adapter_path)) {
      photon_.reset();
    } else {
      constexpr int PT = 2048;
      photon_skip_in_  = ctx_->alloc_buffer(size_t(PT) * ERNIE_PHOTON_DSA_IN * 2ULL, false);
      photon_skip_mid_ = ctx_->alloc_buffer(size_t(PT) * ERNIE_PHOTON_DSA_HID * 2ULL, false);
      photon_skip_out_ = ctx_->alloc_buffer(size_t(PT) * ERNIE_PHOTON_DSA_OUT * 2ULL, false);
    }
  }
  use_e24_mhc_     = (!std::getenv("HTR_E24_MHC") || std::atoi(std::getenv("HTR_E24_MHC")) != 0);
  use_e24_hca_     = (!std::getenv("HTR_E24_HCA") || std::atoi(std::getenv("HTR_E24_HCA")) != 0);
  use_e24_dsa_     = (!std::getenv("HTR_E24_DSA") || std::atoi(std::getenv("HTR_E24_DSA")) != 0);
  has_p33_moe_     = try_load_module("ernie_ops_p33_moe.hsaco", mod_p33_moe_);
  has_p35_idx_     = try_load_module("ernie_dsa_idx_p35.hsaco", mod_p35_idx_);
  hca_layer_ids_.clear();
  for (int l = 0; l < Ernie55Config::NUM_LAYERS; ++l) {
    if (!Ernie55Config::is_dsa_layer(l)) {
      hca_layer_ord_[l] = static_cast<int>(hca_layer_ids_.size());
      hca_layer_ids_.push_back(l);
    } else {
      hca_layer_ord_[l] = -1;
    }
  }

  std::printf("[Ernie55Engine] mode=%s core_modules={mhc:%d k5:%d moe:%d hca:%d dsa:%d c128_idx:%d bf16_wmma:%d}\n",
              cfg_.mode.c_str(), int(has_mhc_prod_), int(has_k5_prod_), int(has_moe_prod_),
              int(has_hca_prod_), int(has_dsa_prod_), int(has_c128_idx_), int(has_bf16_wmma_));

  Ernie55LoadOptions lopts;
  lopts.max_layers = cfg_.max_layers;
  lopts.load_experts = cfg_.load_experts;
  lopts.io_threads = cfg_.io_threads;
  lopts.repack_b128 = cfg_.repack_b128;
  weights_ = Ernie55Weights::load(*ctx_, cfg_.model_dir, lopts);
  if (cfg_.dspark_k > 0 || !cfg_.draft_dir.empty()) {
    std::string ddir = cfg_.draft_dir.empty() ? (cfg_.model_dir + "/draft") : cfg_.draft_dir;
    if (std::filesystem::exists(ddir + "/model.safetensors.index.json")) {
      draft_ = Ernie55DraftWeights::load(*ctx_, ddir, lopts);
    } else {
      std::printf("[Ernie55Engine] DSpark draft dir not found: %s (falling back to K=0)\n", ddir.c_str());
    }
  }

  kv_ = Ernie55KvCache::allocate(*ctx_, cfg_.max_seqs, cfg_.max_seq_len, cfg_.max_layers, cfg_.max_batch_tokens + 256);
  draft_anchor_len_.assign(static_cast<size_t>(cfg_.max_seqs), 0);
  scratch_ = Ernie55Scratchpad::allocate(*ctx_, cfg_.max_batch_tokens, cfg_.max_seq_len);

  size_t pcache_mb = 1024;
  if (cfg_.prefix_cache_mb >= 0) {
    pcache_mb = static_cast<size_t>(cfg_.prefix_cache_mb);
  } else if (const char* ev = std::getenv("HTR_PREFIX_CACHE_MB")) {
    long long v = std::atoll(ev);
    pcache_mb = (v > 0) ? static_cast<size_t>(v) : 0;
  }
  prefix_cache_.set_max_bytes(pcache_mb * 1024ULL * 1024ULL);
  std::string kv_dir = cfg_.kv_cache_dir;
  if (kv_dir.empty()) {
    if (const char* ev = std::getenv("HTR_KV_CACHE_DIR"); ev && *ev) kv_dir = ev;
  }
  if (!kv_dir.empty()) {
    int kv_gb = cfg_.kv_cache_gb;
    if (kv_gb <= 0) {
      if (const char* ev = std::getenv("HTR_KV_CACHE_GB"); ev && *ev) kv_gb = std::atoi(ev);
    }
    if (kv_gb <= 0) kv_gb = 16;
    // Stable 64-bit model fingerprint across restarts (FNV-1a over model dir basename + KV geometry).
    auto fnv_mix = [](uint64_t h, const void* data, size_t n) {
      const auto* b = static_cast<const uint8_t*>(data);
      for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
      return h;
    };
    uint64_t fp = 14695981039346656037ULL;
    std::string mbase = std::filesystem::path(cfg_.model_dir).filename().string();
    if (mbase.empty()) mbase = cfg_.model_dir;
    fp = fnv_mix(fp, mbase.data(), mbase.size());
    uint32_t geom[6] = {
        static_cast<uint32_t>(cfg_.max_layers),
        static_cast<uint32_t>(kv_.hca_layers.size()),
        static_cast<uint32_t>(kv_.dsa_layers.size()),
        static_cast<uint32_t>(kv_.swa_cap),
        static_cast<uint32_t>(draft_.loaded ? 1 : 0),
        static_cast<uint32_t>(photon_enabled() ? 1 : 0),
    };
    fp = fnv_mix(fp, geom, sizeof(geom));
    prefix_cache_.configure_disk_tier(kv_dir, static_cast<size_t>(kv_gb) * 1024ULL * 1024ULL * 1024ULL, fp);
  }
  if (const char* ev = std::getenv("HTR_MHC_P14_MIN_T")) {
    int v = std::atoi(ev);
    if (v >= 1) mhc_p14_min_t_ = v;
  }
  if (const char* ev = std::getenv("HTR_MAX_BATCH_GRAPHS")) {
    int cap = std::atoi(ev);
    if (cap > 0) max_batch_graphs_ = static_cast<size_t>(cap);
  }
  if (cfg_.mode == "strix-fullbox" && ctx_->has_npu() && has_k5_prod_ && cfg_.max_batch_tokens >= 512) {
    auto eval_k5_chunked = [this](const HtrLinearWeight& w, const HrxBuffer& I_buf,
                                  const HrxBuffer& out_buf, int T_rows) {
      const int step = std::max(128, (cfg_.max_batch_tokens / 128) * 128);
      for (int off = 0; off < T_rows; off += step) {
        int cur = std::min(step, T_rows - off);
        hrx_buffer_ref_t xr{I_buf.handle(), size_t(off) * size_t(w.N_in) * 2ULL,
                            size_t(cur) * size_t(w.N_in) * 2ULL};
        hrx_buffer_ref_t yr{out_buf.handle(), size_t(off) * size_t(w.M_out) * 2ULL,
                            size_t(cur) * size_t(w.M_out) * 2ULL};
        run_htr_k5_linear_ref(w, xr, yr, cur, false);
      }
    };
    const int nlayers = static_cast<int>(weights_.layers.size());
    std::vector<bool> is_moe(static_cast<size_t>(nlayers), false);
    for (int l = 0; l < nlayers; ++l) is_moe[l] = !weights_.layers[l].is_dense_mlp;
    fullbox_sh_ = std::make_unique<FullBoxSharedExpert>();
    bool ok = fullbox_sh_->init(*ctx_, cfg_.kernel_dir, nlayers, cfg_.max_batch_tokens, is_moe,
        [this, &eval_k5_chunked](int l, int which, const HrxBuffer& I_buf, const HrxBuffer& out_buf, int K_in) {
          const auto& moe = weights_.layers[l].moe;
          const HtrLinearWeight& w = (which == 0) ? moe.sh_w1 : ((which == 1) ? moe.sh_w3 : moe.sh_w2);
          eval_k5_chunked(w, I_buf, out_buf, K_in);
        });
    if (!ok) fullbox_sh_.reset();
    const char* fb_moe_ev = std::getenv("HTR_FB_MOE_CHUNKS");
    const bool want_fb_routed = fb_moe_ev ? (std::atoi(fb_moe_ev) > 0) : false;
    if (want_fb_routed && cfg_.repack_b128) {
      fullbox_routed_ = std::make_unique<FullBoxRoutedMoE>();
      if (!fullbox_routed_->init(*ctx_, cfg_.kernel_dir)) {
        fullbox_routed_.reset();
      }
    }

    const bool want_fb_attn_full = (std::getenv("HTR_FULLBOX_ATTN") && std::atoi(std::getenv("HTR_FULLBOX_ATTN")) != 0);
    const bool want_fb_attn_lite = (!want_fb_attn_full && (!std::getenv("HTR_FULLBOX_ATTN_LITE") ||
                                    std::atoi(std::getenv("HTR_FULLBOX_ATTN_LITE")) != 0));
    if ((want_fb_attn_full || want_fb_attn_lite) && cfg_.repack_b128 && has_vha_wmma_) {
      std::vector<bool> is_dsa(static_cast<size_t>(nlayers), false);
      for (int l = 0; l < nlayers; ++l) is_dsa[l] = weights_.layers[l].is_dsa;
      fullbox_attn_ = std::make_unique<FullBoxAttnOffload>();
      bool aok = fullbox_attn_->init(*ctx_, cfg_.kernel_dir, nlayers, cfg_.max_batch_tokens, is_dsa,
          [this, &eval_k5_chunked](int l, int which, const HrxBuffer& I_buf, const HrxBuffer& out_buf, int T_rows) {
            if (which >= 10) {
              const auto& dsa = weights_.layers[l].dsa;
              const HtrLinearWeight& w = (which == 10) ? dsa.o_gate : dsa.q_b;
              eval_k5_chunked(w, I_buf, out_buf, T_rows);
            } else {
              const auto& hca = weights_.layers[l].hca;
              const HtrLinearWeight& w = (which == 0) ? hca.comp_wkv :
                                         (which == 1) ? hca.comp_wgate :
                                         (which == 2) ? hca.o_gate :
                                         (which == 3) ? hca.q_up : hca.wo_b;
              eval_k5_chunked(w, I_buf, out_buf, T_rows);
            }
          },
          [this](int l, const HrxBuffer& I_f16, const HrxBuffer& out_bf16, int T_rows) {
            const auto& hca = weights_.layers[l].hca;
            struct { int32_t T_d, G, M, K, add; } w8a{T_rows, 8, 1024, 4096, 0};
            hrx_buffer_ref_t w8r[5] = {I_f16.ref(), hca.woa_qw.ref(), hca.woa_scales.ref(),
                                       hca.woa_sv.ref(), out_bf16.ref()};
            ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_wmma_bn256_t128_w32soa4_bf16",
                           1024 / 256, static_cast<uint32_t>((T_rows + 127) / 128), 8,
                           w8r, 5, &w8a, sizeof(w8a));
          }, want_fb_attn_lite);
      if (!aok) fullbox_attn_.reset();
    }
  }
  std::printf("[Ernie55Engine] Ready: weights=%.2f GiB, kv=%.1f MiB, scratch=%.1f MiB\n",
              double(weights_.total_gpu_bytes) / (1024.0 * 1024.0 * 1024.0),
              double(kv_.total_kv_bytes) / (1024.0 * 1024.0),
              double(scratch_.total_bytes) / (1024.0 * 1024.0));
  return true;
}

void Ernie55Engine::run_embed(const int32_t* token_ids, int T) {
  std::memcpy(scratch_.tok_ids.host_ptr(), token_ids, size_t(T) * 4);
  hrx_buffer_ref_t refs[3] = {weights_.embed_tokens.ref(), scratch_.tok_ids.ref(), scratch_.x_bf16.ref()};
  int32_t hidden_i32_words = Ernie55Config::HIDDEN_SIZE / 2;
  ctx_->dispatch(mod_basic_, "embed_gather_bf16", static_cast<uint32_t>(T),
                 Ernie55Config::HIDDEN_SIZE / 512, 1, refs, 3, &hidden_i32_words, 4);
}

void Ernie55Engine::run_mhc_broadcast(int T) {
  hrx_buffer_ref_t refs[3] = {scratch_.x_bf16.ref(), scratch_.res_a.ref(), scratch_.ss_buf.ref()};
  ctx_->dispatch(mod_misc_, "mhc_broadcast_4x_bf16", static_cast<uint32_t>(T), 1, 1, refs, 3);
}

void Ernie55Engine::run_mhc_proj_and_pre(const MhcWeights& hc, const HrxBuffer& norm_w,
                                         const HrxBuffer& res_in, int T) {
  int32_t sk_iters = Ernie55Config::HC_SINKHORN_ITERS;
  if (T >= 16 && has_mhc_prefill_ && has_bf16_wmma_) {
    // run_mhc_broadcast already populated scratch_.ss_buf [T] f32!
    struct { int32_t T_d, M, K; } wargs{T, 24, Ernie55Config::HIDDEN_SIZE * 4};
    hrx_buffer_ref_t wrefs[3] = {res_in.ref(), hc.fn_bf16.ref(), scratch_.mhc_part.ref()};
    ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_f32", 1, static_cast<uint32_t>((T + 127) / 128), 1,
                   wrefs, 3, &wargs, sizeof(wargs));
    hrx_buffer_ref_t r_pre[9] = {
        scratch_.mhc_part.ref(), scratch_.ss_buf.ref(), res_in.ref(), hc.scale_f32.ref(), hc.base_f32.ref(),
        norm_w.ref(), scratch_.post_mix.ref(), scratch_.comb_mix.ref(), scratch_.layer_in.ref()};
    ctx_->dispatch(mod_mhc_prefill_, "mhc_sinkhorn_pre_direct_bf16", static_cast<uint32_t>(T), 1, 1,
                   r_pre, 9, &sk_iters, 4);
    return;
  }
  int32_t t_arg = T;
  uint32_t gy = static_cast<uint32_t>((T + 3) / 4);
  hrx_buffer_ref_t r_proj[3] = {res_in.ref(), hc.fn_bf16.ref(), scratch_.mhc_part.ref()};
  ctx_->dispatch(mod_mhc_prod_, "mhc_proj_only_bf16", 32, gy, 1, r_proj, 3, &t_arg, 4);

  hrx_buffer_ref_t r_pre[8] = {
      scratch_.mhc_part.ref(), res_in.ref(), hc.scale_f32.ref(), hc.base_f32.ref(),
      norm_w.ref(), scratch_.post_mix.ref(), scratch_.comb_mix.ref(), scratch_.layer_in.ref()};
  static const bool use_e21_mhc0 = (!std::getenv("HTR_E21_MHC") || std::atoi(std::getenv("HTR_E21_MHC")) != 0);
  if (has_mhc_v21_ && use_e21_mhc0) {
    ctx_->dispatch(mod_mhc_v21_, "mhc_sinkhorn_pre_v21_bf16", static_cast<uint32_t>(T), 1, 1,
                   r_pre, 8, &sk_iters, 4);
  } else {
    ctx_->dispatch(mod_mhc_prod_, "mhc_sinkhorn_pre_bf16", static_cast<uint32_t>(T), 1, 1,
                   r_pre, 8, &sk_iters, 4);
  }
}

void Ernie55Engine::run_mhc_fused_post_pre(const HrxBuffer& sub_out, const HrxBuffer& res_in,
                                           const HrxBuffer& res_out, const MhcWeights& hc,
                                           const HrxBuffer& norm_w, int T) {
  int32_t sk_iters = Ernie55Config::HC_SINKHORN_ITERS;
  static const bool use_p14_mhc = (!std::getenv("HTR_P14") || std::atoi(std::getenv("HTR_P14")) != 0);
  if (T >= mhc_p14_min_t_ && has_mhc_p14_ && use_p14_mhc) {
    struct { int32_t T_d, sk; } fargs{T, sk_iters};
    hrx_buffer_ref_t r_fus[10] = {
        sub_out.ref(), res_in.ref(), scratch_.post_mix.ref(), scratch_.comb_mix.ref(),
        hc.fn_bf16.ref(), res_out.ref(), hc.scale_f32.ref(), hc.base_f32.ref(),
        norm_w.ref(), scratch_.layer_in.ref()};
    if (has_mhc_v24_ && use_e24_mhc_) {
      ctx_->dispatch(mod_mhc_v24_, "mhc_fused_v24_nt2_bf16",
                     static_cast<uint32_t>((T + 1) / 2), 1, 1, r_fus, 10, &fargs, sizeof(fargs));
    } else {
      ctx_->dispatch(mod_mhc_p14_, "mhc_fused_post_sinkhorn_pre_dot2_bf16",
                     static_cast<uint32_t>((T + 1) / 2), 1, 1, r_fus, 10, &fargs, sizeof(fargs));
    }
    return;
  }
  if (T >= 128 && has_mhc_prefill_ && has_bf16_wmma_) {
    static const bool use_p9_mhc = (!std::getenv("HTR_P9") || std::atoi(std::getenv("HTR_P9")) != 0);
    if (use_p9_mhc) {
      int32_t t_arg = T;
      hrx_buffer_ref_t r_pp[8] = {
          sub_out.ref(), res_in.ref(), scratch_.post_mix.ref(), scratch_.comb_mix.ref(),
          hc.fn_bf16.ref(), res_out.ref(), scratch_.mhc_part.ref(), scratch_.ss_buf.ref()};
      ctx_->dispatch(mod_mhc_prefill_, "mhc_post_proj_ss_dot2_bf16",
                     static_cast<uint32_t>((T + 1) / 2), 1, 1, r_pp, 8, &t_arg, 4);
    } else {
      hrx_buffer_ref_t r_ps[6] = {
          sub_out.ref(), res_in.ref(), scratch_.post_mix.ref(), scratch_.comb_mix.ref(),
          res_out.ref(), scratch_.ss_buf.ref()};
      ctx_->dispatch(mod_mhc_prefill_, "mhc_post_ss_bf16", static_cast<uint32_t>(T), 1, 1, r_ps, 6);
      struct { int32_t T_d, M, K; } wargs{T, 24, Ernie55Config::HIDDEN_SIZE * 4};
      hrx_buffer_ref_t wrefs[3] = {res_out.ref(), hc.fn_bf16.ref(), scratch_.mhc_part.ref()};
      ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_f32", 1, static_cast<uint32_t>((T + 127) / 128), 1,
                     wrefs, 3, &wargs, sizeof(wargs));
    }
    hrx_buffer_ref_t r_pre[9] = {
        scratch_.mhc_part.ref(), scratch_.ss_buf.ref(), res_out.ref(), hc.scale_f32.ref(), hc.base_f32.ref(),
        norm_w.ref(), scratch_.post_mix.ref(), scratch_.comb_mix.ref(), scratch_.layer_in.ref()};
    ctx_->dispatch(mod_mhc_prefill_, "mhc_sinkhorn_pre_direct_bf16", static_cast<uint32_t>(T), 1, 1,
                   r_pre, 9, &sk_iters, 4);
    return;
  }
  int32_t t_arg = T;
  static const bool use_mhc_bt16 = (!std::getenv("HTR_MHC_BT16") || std::atoi(std::getenv("HTR_MHC_BT16")) != 0);
  hrx_buffer_ref_t r_pp[7] = {
      sub_out.ref(), res_in.ref(), scratch_.post_mix.ref(), scratch_.comb_mix.ref(),
      hc.fn_bf16.ref(), res_out.ref(), scratch_.mhc_part.ref()};
  static const int cfg_mhc_bt16_min_t = []() {
    const char* ev = std::getenv("HTR_MHC_BT16_MIN_T");
    return ev ? std::max(1, std::atoi(ev)) : 5;
  }();
  static const bool use_e21_mhc = (!std::getenv("HTR_E21_MHC") || std::atoi(std::getenv("HTR_E21_MHC")) != 0);
  if (use_mhc_bt16 && T >= cfg_mhc_bt16_min_t) {
    uint32_t gy16 = static_cast<uint32_t>((T + 15) / 16);
    if (has_mhc_v21_ && use_e21_mhc) {
      ctx_->dispatch(mod_mhc_v21_, "mhc_post_proj_v21_bt16", 32, gy16, 1, r_pp, 7, &t_arg, 4);
    } else {
      ctx_->dispatch(mod_mhc_prod_, "mhc_post_proj_bf16_bt16", 32, gy16, 1, r_pp, 7, &t_arg, 4);
    }
  } else {
    uint32_t gy = static_cast<uint32_t>((T + 3) / 4);
    if (has_mhc_v21_ && use_e21_mhc) {
      ctx_->dispatch(mod_mhc_v21_, "mhc_post_proj_v21_bf16", 32, gy, 1, r_pp, 7, &t_arg, 4);
    } else {
      ctx_->dispatch(mod_mhc_prod_, "mhc_post_proj_bf16", 32, gy, 1, r_pp, 7, &t_arg, 4);
    }
  }

  hrx_buffer_ref_t r_pre[8] = {
      scratch_.mhc_part.ref(), res_out.ref(), hc.scale_f32.ref(), hc.base_f32.ref(),
      norm_w.ref(), scratch_.post_mix.ref(), scratch_.comb_mix.ref(), scratch_.layer_in.ref()};
  if (has_mhc_v21_ && use_e21_mhc) {
    ctx_->dispatch(mod_mhc_v21_, "mhc_sinkhorn_pre_v21_bf16", static_cast<uint32_t>(T), 1, 1,
                   r_pre, 8, &sk_iters, 4);
  } else {
    ctx_->dispatch(mod_mhc_prod_, "mhc_sinkhorn_pre_bf16", static_cast<uint32_t>(T), 1, 1,
                   r_pre, 8, &sk_iters, 4);
  }
}

void Ernie55Engine::run_mhc_post_only(const HrxBuffer& sub_out, const HrxBuffer& res_in,
                                      const HrxBuffer& res_out, int T) {
  hrx_buffer_ref_t refs[5] = {
      sub_out.ref(), res_in.ref(), scratch_.post_mix.ref(), scratch_.comb_mix.ref(), res_out.ref()};
  ctx_->dispatch(mod_mhc_prod_, "mhc_post_only_bf16", static_cast<uint32_t>(T), 1, 1, refs, 5);
}

void Ernie55Engine::run_mhc_head_contract_w(const HrxBuffer& res_in, const HrxBuffer& fn_f32,
                                            const HrxBuffer& base_f32, const HrxBuffer& scale_f32,
                                            const HrxBuffer& out_bf16, int T) {
  hrx_buffer_ref_t refs[5] = {
      res_in.ref(), fn_f32.ref(), base_f32.ref(), scale_f32.ref(), out_bf16.ref()};
  ctx_->dispatch(mod_mhc_prod_, "mhc_head_contract_f32", static_cast<uint32_t>(T), 1, 1, refs, 5);
}

void Ernie55Engine::run_mhc_head_contract(const HrxBuffer& res_in, const HrxBuffer& out_bf16, int T) {
  run_mhc_head_contract_w(res_in, weights_.hc_head_fn_f32, weights_.hc_head_base_f32,
                          weights_.hc_head_scale_f32, out_bf16, T);
}

void Ernie55Engine::run_htr_k5_linear_ref(const HtrLinearWeight& w, hrx_buffer_ref_t x_bf16,
                                          hrx_buffer_ref_t out_bf16, int T, bool add_out, int m_override, int xt_slot, bool pre_rotated, bool pre_rotated_i8) {
  const int M_eff = (m_override > 0) ? m_override : w.M_out;
  const HrxBuffer& xt_buf = (xt_slot >= 1 && xt_slot <= 3 && T <= 64)
      ? scratch_.xt_f16_dec[xt_slot - 1]
      : scratch_.xt_f16;

  // Bundle P16: Direct INT8 WMMA (v_wmma_i32_16x16x16_iu8) on existing w32soa4 K=5 weights (0 extra RAM!)
  static const bool use_p16_iu8 = (!std::getenv("HTR_P16_IU8") || std::atoi(std::getenv("HTR_P16_IU8")) != 0);
  if (has_p16_iu8_ && use_p16_iu8 && cfg_.repack_b128 && T >= 128 && (M_eff % 256) == 0 &&
      (!std::getenv("HTR_P10") || std::atoi(std::getenv("HTR_P10")) != 0)) {
    const char* fk_i8 = nullptr;
    if (!pre_rotated) {
      if      (w.N_in == 1024)  fk_i8 = "htr_fwht128_su_bf16_to_i8_k1024";
      else if (w.N_in == 2048)  fk_i8 = "htr_fwht128_su_bf16_to_i8_k2048";
      else if (w.N_in == 4096)  fk_i8 = "htr_fwht128_su_bf16_to_i8_k4096";
      else if (w.N_in == 8192)  fk_i8 = "htr_fwht128_su_bf16_to_i8_k8192";
      else if (w.N_in == 14336) fk_i8 = "htr_fwht128_su_bf16_to_i8_k14336";
      else if (w.N_in == 16384) fk_i8 = "htr_fwht128_su_bf16_to_i8_k16384";
    }
    if (pre_rotated_i8 || (!pre_rotated && fk_i8 != nullptr)) {
      if (!pre_rotated) {
        hrx_buffer_ref_t prefs_i8[5] = {
            x_bf16, w.su.ref(), xt_buf.ref(), scratch_.xt_ascale.ref(), scratch_.xt_abias.ref()};
        ctx_->dispatch(mod_p16_iu8_, fk_i8, 1, static_cast<uint32_t>(T), 1, prefs_i8, 5);
      }
      struct { int32_t T_d, M, K, add; } wargs{T, M_eff, w.N_in, add_out ? 1 : 0};
      hrx_buffer_ref_t wrefs[7] = {
          xt_buf.ref(), scratch_.xt_ascale.ref(), scratch_.xt_abias.ref(),
          w.qweight.ref(), w.scales.ref(), w.sv.ref(), out_bf16};
      static const bool use_p16_nt = (!std::getenv("HTR_P16_NT") || std::atoi(std::getenv("HTR_P16_NT")) != 0);
      const char* k5_i8_k = (use_p16_nt && !add_out && (size_t(T) * size_t(M_eff) * 2ULL >= (64ULL << 20)))
          ? "htr_k5_wmma_iu8_bn256_t128_w32soa4_bf16_nt"
          : "htr_k5_wmma_iu8_bn256_t128_w32soa4_bf16";
      ctx_->dispatch(mod_p16_iu8_, k5_i8_k,
                     static_cast<uint32_t>(M_eff / 256), static_cast<uint32_t>((T + 127) / 128), 1,
                     wrefs, 7, &wargs, sizeof(wargs));
      return;
    }
  }
  // 1) Input prologue: su + FWHT-128 -> xt_buf [T, N_in] (skipped if fused upstream!)
  if (!pre_rotated) {
    static const bool use_p15_fwht = (!std::getenv("HTR_P15") || std::atoi(std::getenv("HTR_P15")) != 0);
    static const bool use_p15_fwht_nt = (!std::getenv("HTR_P15_FWHT_NT") || std::atoi(std::getenv("HTR_P15_FWHT_NT")) != 0);
    hrx_buffer_ref_t prefs[3] = {x_bf16, w.su.ref(), xt_buf.ref()};
    if (has_p15a_ && use_p15_fwht && T >= 64) {
      struct { int32_t T_d, N_d; } fargs{T, w.N_in};
      const char* fk = (use_p15_fwht_nt && (size_t(T) * size_t(w.N_in) * 2ULL >= (16ULL << 20)))
          ? "htr_fwht128_su_bf16_to_f16_v2_nt"
          : "htr_fwht128_su_bf16_to_f16_v2";
      ctx_->dispatch(mod_p15a_, fk,
                     static_cast<uint32_t>(w.N_in / 128), static_cast<uint32_t>((T + 31) / 32), 1,
                     prefs, 3, &fargs, sizeof(fargs));
    } else {
      int32_t n_arg = w.N_in;
      ctx_->dispatch(mod_k5_prod_, "htr_fwht128_su_bf16_to_f16",
                     static_cast<uint32_t>(w.N_in / 128), static_cast<uint32_t>(T), 1,
                     prefs, 3, &n_arg, 4);
    }
  }

  // Spec v28.0: T==1 K=1024 1-wave-per-128-rows zero-epilogue-barrier K5 GEMV (q_up +14.0%, o_gate +4.2%, 0 diffs!)
  static const bool use_dec_v28 = (!std::getenv("HTR_DEC_V28") || std::atoi(std::getenv("HTR_DEC_V28")) != 0);
  static const bool use_dec_v28_k1024 = (use_dec_v28 && (!std::getenv("HTR_DEC_V28_K1024") || std::atoi(std::getenv("HTR_DEC_V28_K1024")) != 0));
  if (cfg_.repack_b128 && has_dec_v28_ && use_dec_v28_k1024 && T == 1 && w.N_in == 1024) {
    if (M_eff >= 16384 && (M_eff % 1024) == 0) {
      struct { int32_t M, N, add; } gargs{M_eff, w.N_in, add_out ? 1 : 0};
      hrx_buffer_ref_t grefs[5] = {w.qweight.ref(), xt_buf.ref(), w.scales.ref(), w.sv.ref(), out_bf16};
      ctx_->dispatch(mod_dec_v28_, "htr_k5_gemv_k1024_w1_8w_bf16",
                     static_cast<uint32_t>(M_eff / 1024), 1u, 1u,
                     grefs, 5, &gargs, sizeof(gargs));
      return;
    }
    if (M_eff >= 4096 && (M_eff % 256) == 0) {
      struct { int32_t M, N, add; } gargs{M_eff, w.N_in, add_out ? 1 : 0};
      hrx_buffer_ref_t grefs[5] = {w.qweight.ref(), xt_buf.ref(), w.scales.ref(), w.sv.ref(), out_bf16};
      ctx_->dispatch(mod_dec_v28_, "htr_k5_gemv_k1024_pf_2w_bf16",
                     static_cast<uint32_t>(M_eff / 256), 1u, 1u,
                     grefs, 5, &gargs, sizeof(gargs));
      return;
    }
  }

  // 2a) Low-M Split-K (K1b): saturate 40 CUs on M<=1536 (M=512: S=4 -> 16 WGs, M=1024..1536: S=2 -> 16..24 WGs)
  static const int k5_sk_max_m = []() {
    const char* ev = std::getenv("HTR_K5_SPLITK");
    if (!ev) return 1536;
    int v = std::atoi(ev);
    return (v <= 0) ? 0 : (v == 1 ? 1536 : v);
  }();
  if (cfg_.repack_b128 && has_k5_splitk_ && k5_sk_max_m > 0 &&
      T >= 2 && T <= 32 && M_eff <= k5_sk_max_m && (M_eff % 128) == 0 && w.N_in >= 2048 && (w.N_in % 256) == 0) {
    const int nq = w.N_in / 256;
    const int S = (M_eff <= 512 && (nq % 4) == 0) ? 4 : (((nq % 2) == 0) ? 2 : 1);
    if (S > 1) {
      const int sk_slot = (xt_slot >= 0 && xt_slot <= 3) ? xt_slot : 0;
      const HrxBuffer& part_buf = scratch_.k5_sk_part[sk_slot];
      static const bool use_e22_k5_t32sk = (!std::getenv("HTR_E22_K5_T32SK") || std::atoi(std::getenv("HTR_E22_K5_T32SK")) != 0);
      struct { int32_t T_d, M, K, kp; } sk_args{T, M_eff, w.N_in, nq / S};
      hrx_buffer_ref_t sk_refs[5] = {xt_buf.ref(), w.qweight.ref(), w.scales.ref(), w.sv.ref(), part_buf.ref()};
      if (has_k5_splitk_v22_ && use_e22_k5_t32sk && T >= 17) {
        ctx_->dispatch(mod_k5_splitk_v22_, "htr_k5_wmma_t32_sk_w32soa4_f32",
                       static_cast<uint32_t>(M_eff / 128), 1u,
                       static_cast<uint32_t>(S), sk_refs, 5, &sk_args, sizeof(sk_args));
      } else {
        ctx_->dispatch(mod_k5_splitk_, "htr_k5_wmma_t16_sk_w32soa4_f32",
                       static_cast<uint32_t>(M_eff / 128), static_cast<uint32_t>((T + 15) / 16),
                       static_cast<uint32_t>(S), sk_refs, 5, &sk_args, sizeof(sk_args));
      }
      struct { int32_t T_d, M, S_d, add; } rd_args{T, M_eff, S, add_out ? 1 : 0};
      hrx_buffer_ref_t rd_refs[2] = {part_buf.ref(), out_bf16};
      if (has_k5_splitk_v22_ && use_e22_k5_t32sk) {
        ctx_->dispatch(mod_k5_splitk_v22_, "htr_k5_splitk_reduce_v2",
                       static_cast<uint32_t>(M_eff / 128), static_cast<uint32_t>(T), 1,
                       rd_refs, 2, &rd_args, sizeof(rd_args));
      } else {
        ctx_->dispatch(mod_k5_splitk_, "htr_k5_splitk_reduce_f32_to_bf16",
                       static_cast<uint32_t>(M_eff / 128), static_cast<uint32_t>(T), 1,
                       rd_refs, 2, &rd_args, sizeof(rd_args));
      }
      return;
    }
  }
  // 2) Core K=5: T=1 GEMV | 2<=T<=8 MT-8 GEMV (230 GB/s) | 9<=T<=32 WMMA-T32 (203 GB/s) | T>32 WMMA-T64 (25.5 TF/s)
  if (cfg_.repack_b128 && T >= 2 && T <= 8) {
    struct { int32_t T_d, M, N, add; } margs{T, M_eff, w.N_in, add_out ? 1 : 0};
    hrx_buffer_ref_t mrefs[5] = {
        w.qweight.ref(), xt_buf.ref(), w.scales.ref(), w.sv.ref(), out_bf16};
    ctx_->dispatch(mod_k5_prod_, "htr_k5_gemv_mt_w32soa4_bf16",
                   static_cast<uint32_t>(M_eff / 128), 1, 1,
                   mrefs, 5, &margs, sizeof(margs));
  } else if (cfg_.repack_b128 && T >= 9 && T <= 16) {
    struct { int32_t T_d, M, K, add; } wargs{T, M_eff, w.N_in, add_out ? 1 : 0};
    hrx_buffer_ref_t wrefs[5] = {
        xt_buf.ref(), w.qweight.ref(), w.scales.ref(), w.sv.ref(), out_bf16};
    ctx_->dispatch(mod_k5_prod_, "htr_k5_wmma_t16_w32soa4_bf16",
                   static_cast<uint32_t>(M_eff / 128), 1, 1,
                   wrefs, 5, &wargs, sizeof(wargs));
  } else if (cfg_.repack_b128 && T >= 17 && T <= 32) {
    struct { int32_t T_d, M, K, add; } wargs{T, M_eff, w.N_in, add_out ? 1 : 0};
    hrx_buffer_ref_t wrefs[5] = {
        xt_buf.ref(), w.qweight.ref(), w.scales.ref(), w.sv.ref(), out_bf16};
    ctx_->dispatch(mod_k5_prod_, "htr_k5_wmma_t32_w32soa4_bf16",
                   static_cast<uint32_t>(M_eff / 128), static_cast<uint32_t>((T + 31) / 32), 1,
                   wrefs, 5, &wargs, sizeof(wargs));
  } else if (cfg_.repack_b128 && T >= 128 && (M_eff % 256) == 0 && (!std::getenv("HTR_P10") || std::atoi(std::getenv("HTR_P10")) != 0)) {
    struct { int32_t T_d, M, K, add; } wargs{T, M_eff, w.N_in, add_out ? 1 : 0};
    hrx_buffer_ref_t wrefs[5] = {
        xt_buf.ref(), w.qweight.ref(), w.scales.ref(), w.sv.ref(), out_bf16};
    ctx_->dispatch(mod_k5_prod_, "htr_k5_wmma_bn256_t128_w32soa4_bf16",
                   static_cast<uint32_t>(M_eff / 256), static_cast<uint32_t>((T + 127) / 128), 1,
                   wrefs, 5, &wargs, sizeof(wargs));
  } else if (cfg_.repack_b128 && T >= 65 && M_eff >= 2048 && (!std::getenv("HTR_T128") || std::atoi(std::getenv("HTR_T128")) != 0)) {
    struct { int32_t T_d, M, K, add; } wargs{T, M_eff, w.N_in, add_out ? 1 : 0};
    hrx_buffer_ref_t wrefs[5] = {
        xt_buf.ref(), w.qweight.ref(), w.scales.ref(), w.sv.ref(), out_bf16};
    ctx_->dispatch(mod_k5_prod_, "htr_k5_wmma_t128_w32soa4_bf16",
                   static_cast<uint32_t>(M_eff / 128), static_cast<uint32_t>((T + 127) / 128), 1,
                   wrefs, 5, &wargs, sizeof(wargs));
  } else if (T >= 2) {
    struct { int32_t T_d, M, K, add; } wargs{T, M_eff, w.N_in, add_out ? 1 : 0};
    hrx_buffer_ref_t wrefs[5] = {
        xt_buf.ref(), w.qweight.ref(), w.scales.ref(), w.sv.ref(), out_bf16};
    const char* wk = cfg_.repack_b128 ? "htr_k5_wmma_prefill_w32soa4_bf16" : "htr_k5_wmma_prefill_bf16";
    ctx_->dispatch(mod_k5_prod_, wk,
                   static_cast<uint32_t>(M_eff / 128), static_cast<uint32_t>((T + 63) / 64), 1,
                   wrefs, 5, &wargs, sizeof(wargs));
  } else {
    struct { int32_t M, N, add; } gargs{M_eff, w.N_in, add_out ? 1 : 0};
    hrx_buffer_ref_t grefs[5] = {
        w.qweight.ref(), xt_buf.ref(), w.scales.ref(), w.sv.ref(), out_bf16};
    const char* kname = cfg_.repack_b128 ? "htr_k5_gemv_w32soa4_bf16" : "htr_k5_gemv_native_bf16";
    ctx_->dispatch(mod_k5_prod_, kname,
                   static_cast<uint32_t>(M_eff / 128), static_cast<uint32_t>(T), 1,
                   grefs, 5, &gargs, sizeof(gargs));
  }
}

void Ernie55Engine::run_htr_k5_linear(const HtrLinearWeight& w, const HrxBuffer& x_bf16,
                                      const HrxBuffer& out_bf16, int T, bool add_out, int m_override, int xt_slot, bool pre_rotated, bool pre_rotated_i8) {
  run_htr_k5_linear_ref(w, x_bf16.ref(), out_bf16.ref(), T, add_out, m_override, xt_slot, pre_rotated, pre_rotated_i8);
}

void Ernie55Engine::run_fwht128_su2(const HrxBuffer& x_bf16, const HrxBuffer& su0, const HrxBuffer& su1,
                                    int slot0, int slot1, int T, int N_in) {
  auto slot_ref = [&](int s) -> hrx_buffer_ref_t {
    return (s >= 1 && s <= 3) ? scratch_.xt_f16_dec[s - 1].ref() : scratch_.xt_f16.ref();
  };
  int32_t n_arg = N_in;
  hrx_buffer_ref_t refs[5] = {x_bf16.ref(), su0.ref(), su1.ref(), slot_ref(slot0), slot_ref(slot1)};
  ctx_->dispatch(mod_bf16_mt_, "htr_fwht128_su2_bf16_to_f16",
                 static_cast<uint32_t>(N_in / 128), static_cast<uint32_t>(T), 1, refs, 5, &n_arg, 4);
}

void Ernie55Engine::run_fwht128_su3(const HrxBuffer& x_bf16, const HrxBuffer& su0, const HrxBuffer& su1,
                                    const HrxBuffer& su2, int slot0, int slot1, int slot2, int T, int N_in) {
  auto slot_ref = [&](int s) -> hrx_buffer_ref_t {
    return (s >= 1 && s <= 3) ? scratch_.xt_f16_dec[s - 1].ref() : scratch_.xt_f16.ref();
  };
  int32_t n_arg = N_in;
  hrx_buffer_ref_t refs[7] = {x_bf16.ref(), su0.ref(), su1.ref(), su2.ref(),
                              slot_ref(slot0), slot_ref(slot1), slot_ref(slot2)};
  ctx_->dispatch(mod_bf16_mt_, "htr_fwht128_su3_bf16_to_f16",
                 static_cast<uint32_t>(N_in / 128), static_cast<uint32_t>(T), 1, refs, 7, &n_arg, 4);
}

void Ernie55Engine::run_fwht128_su4(const HrxBuffer& x_bf16, const HrxBuffer& su0, const HrxBuffer& su1,
                                    const HrxBuffer& su2, const HrxBuffer& su3,
                                    int slot0, int slot1, int slot2, int slot3, int T, int N_in) {
  auto slot_ref = [&](int s) -> hrx_buffer_ref_t {
    return (s >= 1 && s <= 3) ? scratch_.xt_f16_dec[s - 1].ref() : scratch_.xt_f16.ref();
  };
  int32_t n_arg = N_in;
  hrx_buffer_ref_t refs[9] = {x_bf16.ref(), su0.ref(), su1.ref(), su2.ref(), su3.ref(),
                              slot_ref(slot0), slot_ref(slot1), slot_ref(slot2), slot_ref(slot3)};
  ctx_->dispatch(mod_bf16_mt_, "htr_fwht128_su4_bf16_to_f16",
                 static_cast<uint32_t>(N_in / 128), static_cast<uint32_t>(T), 1, refs, 9, &n_arg, 4);
}

void Ernie55Engine::run_dense_mlp(int layer_idx, const HrxBuffer& x_bf16,
                                  const HrxBuffer& out_bf16, int T) {
  const auto& mlp = weights_.layers[layer_idx].dense_mlp;
  static const bool use_e19_fwht = (!std::getenv("HTR_E19_FWHT") || std::atoi(std::getenv("HTR_E19_FWHT")) != 0);
  if (use_e19_fwht && has_bf16_mt_ && T <= 32) {
    run_fwht128_su2(x_bf16, mlp.gate_proj.su, mlp.up_proj.su, 0, 1, T, mlp.gate_proj.N_in);
    run_htr_k5_linear(mlp.gate_proj, x_bf16, scratch_.mlp_g, T, false, 0, 0, true);
    run_htr_k5_linear(mlp.up_proj, x_bf16, scratch_.mlp_u, T, false, 0, 1, true);
  } else {
    run_htr_k5_linear(mlp.gate_proj, x_bf16, scratch_.mlp_g, T, false);
    run_htr_k5_linear(mlp.up_proj, x_bf16, scratch_.mlp_u, T, false);
  }
  run_situ_and_mul(scratch_.mlp_g, scratch_.mlp_u, scratch_.mlp_act, T * 14336);
  run_htr_k5_linear(mlp.down_proj, scratch_.mlp_act, out_bf16, T, false);
}

void Ernie55Engine::run_router(int layer_idx, const HrxBuffer& x_bf16, int T) {
  run_router_w(weights_.layers[layer_idx].moe, x_bf16, T);
}

void Ernie55Engine::run_router_w(const MoeWeights& moe, const HrxBuffer& x_bf16, int T) {
  hrx_buffer_ref_t grefs[3] = {x_bf16.ref(), moe.gate_bf16.ref(), scratch_.router_logits.ref()};
  static const bool use_bf16_v2_rt = (!std::getenv("HTR_BF16_V2") || std::atoi(std::getenv("HTR_BF16_V2")) != 0);
  static const bool use_e19_wmma_rt = (!std::getenv("HTR_E19_WMMA") || std::atoi(std::getenv("HTR_E19_WMMA")) != 0);
  static const bool use_dec_v28_rt = ((!std::getenv("HTR_DEC_V28") || std::atoi(std::getenv("HTR_DEC_V28")) != 0) &&
                                      (!std::getenv("HTR_DEC_V28_RT") || std::atoi(std::getenv("HTR_DEC_V28_RT")) != 0));
  if (T == 1 && has_dec_v28_ && use_dec_v28_rt) {
    struct { int32_t m_dim, k_bytes; } gargs{1024, 4096 * 2};
    ctx_->dispatch(mod_dec_v28_, "bf16_gemv_nt_v28_f32", 1024 / 8, 1, 1,
                   grefs, 3, &gargs, sizeof(gargs));
  } else if (T >= 2 && T <= 6 && has_dec_v28_ && use_dec_v28_rt) {
    struct { int32_t T_d, m_dim, k_bytes; } gargs{T, 1024, 4096 * 2};
    ctx_->dispatch(mod_dec_v28_, "bf16_gemv_nt_mt6_v28_f32", 1024 / 8, 1, 1,
                   grefs, 3, &gargs, sizeof(gargs));
  } else if (T >= 7 && T <= 8 && has_dec_v28_ && use_dec_v28_rt) {
    struct { int32_t T_d, m_dim, k_bytes; } gargs{T, 1024, 4096 * 2};
    ctx_->dispatch(mod_dec_v28_, "bf16_gemv_nt_mt8_v28_f32", 1024 / 8, 1, 1,
                   grefs, 3, &gargs, sizeof(gargs));
  } else if (T <= 32 && has_bf16_mt_ && use_e19_wmma_rt) {
    struct { int32_t T_d, m_dim, k_bytes; } gargs{T, 1024, 4096 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_wmma_t32_bm16_f32", 1024 / 16, 1, 1,
                   grefs, 3, &gargs, sizeof(gargs));
  } else if (T >= 64 && has_bf16_wmma_v2_ && use_bf16_v2_rt) {
    struct { int32_t T_d, M, K; } wargs{T, 1024, 4096};
    ctx_->dispatch(mod_bf16_wmma_v2_, "bf16_wmma_gemm_bm256_f32", (1024 + 255) / 256, static_cast<uint32_t>((T + 63) / 64), 1,
                   grefs, 3, &wargs, sizeof(wargs));
  } else if (T >= 17 && has_bf16_wmma_) {
    struct { int32_t T_d, M, K; } wargs{T, 1024, 4096};
    ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_f32", (1024 + 63) / 64, static_cast<uint32_t>((T + 127) / 128), 1,
                   grefs, 3, &wargs, sizeof(wargs));
  } else if (T >= 9 && T <= 16 && has_bf16_mt_) {
    struct { int32_t T_d, m_dim, k_bytes; } gargs{T, 1024, 4096 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t16_r2_f32", 1024 / 16, 1, 1,
                   grefs, 3, &gargs, sizeof(gargs));
  } else if (T >= 2 && has_bf16_mt_) {
    struct { int32_t T_d, m_dim, k_bytes; } gargs{T, 1024, 4096 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_f32", 1024 / 8, static_cast<uint32_t>((T + 7) / 8), 1,
                   grefs, 3, &gargs, sizeof(gargs));
  } else {
    struct { int32_t m_dim, k_bytes; } gargs{1024, 4096 * 2};
    ctx_->dispatch(mod_attn_moe_, "bf16_gemv_f32", 1024 / 8, static_cast<uint32_t>(T), 1,
                   grefs, 3, &gargs, sizeof(gargs));
  }
  hrx_buffer_ref_t rrefs[5] = {scratch_.router_logits.ref(), moe.e_bias_f32.ref(),
                               moe.routed_scale_f32.ref(), scratch_.topk_ids.ref(), scratch_.topk_w.ref()};
  static const bool use_e21_router = (!std::getenv("HTR_E21_ROUTER") || std::atoi(std::getenv("HTR_E21_ROUTER")) != 0);
  if (has_router_v21_ && use_e21_router) {
    ctx_->dispatch(mod_router_v21_, "router_split_sigmoid_topk10_v2", static_cast<uint32_t>(T), 1, 1, rrefs, 5);
  } else {
    ctx_->dispatch(mod_attn_moe_, "router_split_sigmoid_topk10", static_cast<uint32_t>(T), 1, 1, rrefs, 5);
  }
}

void Ernie55Engine::run_moe_block(int layer_idx, const HrxBuffer& x_bf16,
                                  const HrxBuffer& out_bf16, int T) {
  run_moe_layer(weights_.layers[layer_idx].moe, x_bf16, out_bf16, T, layer_idx);
}

void Ernie55Engine::run_moe_layer(const MoeWeights& moe, const HrxBuffer& x_bf16,
                                  const HrxBuffer& out_bf16, int T, int fullbox_layer) {
  constexpr int TOPK = 10;
  constexpr int H_MOE = Ernie55Config::MOE_LATENT_SIZE;     // 2048
  const bool use_dag = (ctx_->capturing_graph() && T <= 50);
  static const bool want_subprof = (std::getenv("HTR_SUBPROF") && std::atoi(std::getenv("HTR_SUBPROF")) != 0);
  const bool sp_on = (want_subprof && T == 4096 && fullbox_layer == 1);
  double sp_t0 = 0, sp_shl = 0, sp_rt = 0, sp_fc1 = 0, sp_plan = 0, sp_fwht = 0, sp_w13 = 0, sp_w2 = 0, sp_comb = 0, sp_fc2 = 0, sp_shw = 0;
  auto sp_mark = [&](double& acc) {
    if (!sp_on) return;
    ctx_->sync();
    double now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    acc = now - sp_t0;
    sp_t0 = now;
  };
  if (sp_on) {
    ctx_->sync();
    sp_t0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  static const int cfg_fb_min_t = []() {
    const char* ev = std::getenv("HTR_FB_MIN_T");
    return ev ? std::max(128, std::atoi(ev)) : 128;
  }();
  const bool use_fullbox_sh = (fullbox_layer >= 0 && fullbox_sh_ && fullbox_sh_->ready() &&
                               T >= cfg_fb_min_t && moe.expert_K == 3 && !ctx_->capturing_graph());
  if (use_fullbox_sh) {
    fullbox_sh_->launch_async(fullbox_layer, x_bf16, T);
  }

  static const bool use_e19_fwht_moe = (!std::getenv("HTR_E19_FWHT") || std::atoi(std::getenv("HTR_E19_FWHT")) != 0);
  const bool did_moe_su3 = (use_e19_fwht_moe && has_bf16_mt_ && T <= 32 && !use_fullbox_sh);
  if (did_moe_su3) {
    run_fwht128_su3(x_bf16, moe.fc1_latent.su, moe.sh_w1.su, moe.sh_w3.su, 0, 1, 2, T, moe.fc1_latent.N_in);
  }
  if (use_dag) ctx_->graph_fork_begin();

  // Branch A: Routed MoE - overlap (Router + TopK + GPU Plan) on stream2_ || fc1_latent on stream_!
  static const bool use_p25_mq_rt = (!std::getenv("HTR_P25_MQ") || std::atoi(std::getenv("HTR_P25_MQ")) != 0);
  static const bool use_p9_moe_gpu_rt = (!std::getenv("HTR_P9") || std::atoi(std::getenv("HTR_P9")) != 0);
  static const bool use_p8_env_rt = (!std::getenv("HTR_MOE_P8") || std::atoi(std::getenv("HTR_MOE_P8")) != 0);
  static const int p21_thresh_rt = []() {
    const char* ev = std::getenv("HTR_P21_THRESH");
    return ev ? std::max(0, std::min(64, std::atoi(ev))) : 64;
  }();
  static const int cfg_fb_moe_chunks = []() {
    const char* ev = std::getenv("HTR_FB_MOE_CHUNKS");
    return ev ? std::max(0, std::min(FullBoxRoutedMoE::MAX_CHUNKS, std::atoi(ev))) : 0;
  }();
  static const int cfg_fb_moe_min_t = []() {
    const char* ev = std::getenv("HTR_FB_MOE_MIN_T");
    return ev ? std::max(512, std::atoi(ev)) : 2560;
  }();
  const bool want_fb_routed = (fullbox_layer >= 0 && fullbox_routed_ && fullbox_routed_->ready() &&
                               cfg_.repack_b128 && T >= cfg_fb_moe_min_t && moe.expert_K == 3 &&
                               cfg_fb_moe_chunks > 0 && !ctx_->capturing_graph());
  static const int cfg_p33_min_t = []() {
    const char* ev = std::getenv("HTR_P33_MIN_T");
    return ev ? std::max(51, std::atoi(ev)) : 128;
  }();
  const bool do_p25_rt_plan = (use_p25_mq_rt && ctx_->has_q2() && !ctx_->capturing_graph() && !sp_on &&
                               cfg_.repack_b128 && T >= cfg_p33_min_t && moe.expert_K == 3 && TOPK == 10 &&
                               has_bf16_wmma_ && has_p15a_ && use_p8_env_rt && use_p9_moe_gpu_rt &&
                               !want_fb_routed);
  bool plan_done_on_q2 = false;
  if (do_p25_rt_plan) {
    const int nslots_rt = T * TOPK;
    const int max_g_rt = std::min(512 + nslots_rt / 128, nslots_rt);
    static const bool use_split3_rt = (std::getenv("HTR_P21_SPLIT3") && std::atoi(std::getenv("HTR_P21_SPLIT3")) != 0);
    static const int p21_th_sm_rt = []() {
      const char* ev = std::getenv("HTR_P21_TH_SM");
      return ev ? std::max(0, std::min(32, std::atoi(ev))) : 32;
    }();
    static const bool use_p30_env_rt = (!std::getenv("HTR_P30_MOE") || std::atoi(std::getenv("HTR_P30_MOE")) != 0);
    static const bool use_p28_env_rt = (!std::getenv("HTR_P28_MOE_IU8") || std::atoi(std::getenv("HTR_P28_MOE_IU8")) != 0);
    const bool use_p21_rt = (has_p21_moe_ && p21_thresh_rt > 0);
    const bool do_split3_rt = (use_p21_rt && use_split3_rt && p21_th_sm_rt > 0 && p21_thresh_rt > 32 &&
                               has_p28_moe_ && use_p28_env_rt && has_p30_moe_ && use_p30_env_rt);
    ctx_->gpu_to_q2_handoff();
    // Queue 2: router GEMM -> topk10 (+ GPU bucketer when not FullBox-routed) runs in parallel with fc1_latent on Q1!
    hrx_buffer_ref_t grefs[3] = {x_bf16.ref(), moe.gate_bf16.ref(), scratch_.router_logits.ref()};
    struct { int32_t T_d, M, K; } wargs_rt{T, 1024, 4096};
    ctx_->dispatch_q2(mod_bf16_wmma_, "bf16_wmma_gemm_f32", (1024 + 63) / 64,
                      static_cast<uint32_t>((T + 127) / 128), 1, grefs, 3, &wargs_rt, sizeof(wargs_rt));
    hrx_buffer_ref_t rrefs[5] = {scratch_.router_logits.ref(), moe.e_bias_f32.ref(),
                                 moe.routed_scale_f32.ref(), scratch_.topk_ids.ref(), scratch_.topk_w.ref()};
    static const bool use_e21_router_q2 = (!std::getenv("HTR_E21_ROUTER") || std::atoi(std::getenv("HTR_E21_ROUTER")) != 0);
    if (has_router_v21_ && use_e21_router_q2) {
      ctx_->dispatch_q2(mod_router_v21_, "router_split_sigmoid_topk10_v2", static_cast<uint32_t>(T), 1, 1, rrefs, 5);
    } else {
      ctx_->dispatch_q2(mod_attn_moe_, "router_split_sigmoid_topk10", static_cast<uint32_t>(T), 1, 1, rrefs, 5);
    }
    hrx_buffer_ref_t brefs_rt[6] = {
        scratch_.topk_ids.ref(), scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
        scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(), scratch_.moe_num_grp.ref()};
    if (do_split3_rt) {
      struct { int32_t ns, mt, th, th_sm, sm, xs; } bargs_rt{
          nslots_rt, 128, p21_thresh_rt, p21_th_sm_rt, max_g_rt, max_g_rt + 512};
      ctx_->dispatch_q2(mod_p21_moe_, "moe_plan_split3_gpu", 1, 1, 1, brefs_rt, 6, &bargs_rt, sizeof(bargs_rt));
    } else if (use_p21_rt) {
      struct { int32_t ns, mt, th, sm; } bargs_rt{nslots_rt, 128, p21_thresh_rt, max_g_rt};
      ctx_->dispatch_q2(mod_p21_moe_, "moe_plan_split64_gpu", 1, 1, 1, brefs_rt, 6, &bargs_rt, sizeof(bargs_rt));
    } else {
      struct { int32_t ns, mt; } bargs_rt{nslots_rt, 128};
      ctx_->dispatch_q2(mod_moe_prod_, "moe_plan_bucket128_gpu", 1, 1, 1, brefs_rt, 6, &bargs_rt, sizeof(bargs_rt));
    }
    ctx_->flush_q2();
    // Queue 1: fc1_latent (K=5) runs concurrently!
    run_htr_k5_linear(moe.fc1_latent, x_bf16, scratch_.moe_lat, T, false, 0, 0);
    ctx_->q2_to_gpu_handoff();
    plan_done_on_q2 = true;
    if (use_fullbox_sh) fullbox_sh_->enqueue_situ_and_w2(fullbox_layer, T);
  } else {
    if (use_fullbox_sh) fullbox_sh_->enqueue_situ_and_w2(fullbox_layer, T);
    if (use_dag) ctx_->graph_fork_begin();
    sp_mark(sp_shl);
    run_router_w(moe, x_bf16, T);
    sp_mark(sp_rt);
    if (use_dag) ctx_->graph_fork_branch();
    run_htr_k5_linear(moe.fc1_latent, x_bf16, scratch_.moe_lat, T, false, 0, 0, did_moe_su3);
    sp_mark(sp_fc1);
    if (use_dag) ctx_->graph_fork_join();
  }

  if (T >= 51 && moe.expert_K == 3) {
    static const bool use_p9_moe_gpu = (!std::getenv("HTR_P9") || std::atoi(std::getenv("HTR_P9")) != 0);
    const bool use_p8_env = (!std::getenv("HTR_MOE_P8") || std::atoi(std::getenv("HTR_MOE_P8")) != 0);
    const bool use_fb_routed = want_fb_routed;
    if (use_fb_routed) {
      // Bundle P34 + Spec v9.0 S9.1 (F2a/F3): Zero-alloc O(N) counting-sort partitioner!
      ctx_->sync();

      const int nslots = T * TOPK;
      const int max_g = std::min(512 + nslots / 128, nslots);
      const int sm_base = max_g;
      const auto* eids = static_cast<const int32_t*>(scratch_.topk_ids.host_ptr());
      auto* grp_e   = static_cast<int32_t*>(scratch_.moe_grp_e.host_ptr());
      auto* grp_off = static_cast<int32_t*>(scratch_.moe_grp_off.host_ptr());
      auto* grp_cnt = static_cast<int32_t*>(scratch_.moe_grp_cnt.host_ptr());
      auto* sorted  = static_cast<int32_t*>(scratch_.moe_sorted.host_ptr());
      auto* num_grp = static_cast<int32_t*>(scratch_.moe_num_grp.host_ptr());
      static thread_local FullBoxRoutedPartitionScratch fb_part_sc;
      const auto part = plan_fullbox_routed_partition(
          eids, nslots, Ernie55Config::NUM_ROUTED_EXPERTS, cfg_fb_moe_chunks, sm_base,
          grp_e, grp_off, grp_cnt, sorted, num_grp, fb_part_sc);
      const int G_lg = part.G_lg;
      const int G_sm = part.G_sm;
      const int gpu_slots = part.gpu_slots;
      const auto& npu_eids = fb_part_sc.npu_eids;
      const auto& npu_slots = fb_part_sc.npu_slots;
      sp_mark(sp_plan);

      // 2) Single symmetric INT8 FWHT-128 prologue for all nslots (sorted[0..gpu_slots-1] GPU, [gpu_slots..nslots-1] NPU)
      hrx_buffer_ref_t pr_i8[7] = {
          scratch_.moe_lat.ref(), scratch_.topk_ids.ref(), moe.w1_su.ref(),
          scratch_.moe_sorted.ref(), scratch_.q_full.ref(),
          scratch_.moe_ascale.ref(), scratch_.moe_abias.ref()};
      ctx_->dispatch(mod_p28_moe_, "htr_moe_fwht128_su_bf16_to_i8_sorted_k2048",
                     1, static_cast<uint32_t>(nslots), 1, pr_i8, 7);
      sp_mark(sp_fwht);

      // 3) Stage stolen weights/meta/X1(INT8 repack, ~0.2 ms) on GPU & launch XDNA2 asynchronously!
      int n_staged = fullbox_routed_->stage_gpu_async_i8(
          moe, scratch_.q_full, scratch_.moe_ascale, gpu_slots, npu_eids, npu_slots);
      if (n_staged > 0) {
        ctx_->sync();
        fullbox_routed_->launch_npu_async(use_fullbox_sh ? [this]() { fullbox_sh_->wait_npu_done(); }
                                                         : std::function<void()>{});
      }

      // 4) Launch GPU P33 IU8 (t128_p33bp + t64_p33) on EXACT G_lg / G_sm in true parallel with XDNA2!
      if (gpu_slots > 0) {
        struct { int32_t M, K; } wargs{H_MOE, H_MOE};
        const size_t sm_boff = static_cast<size_t>(sm_base) * 4ULL;
        const bool use_v25_fb = (has_p33_moe_ && has_db32k_v25_ && use_e25_moe_db_);
        HrxModule& moe_mod = has_p33_moe_ ? mod_p33_moe_ : mod_p30_moe_;
        HrxModule& moe_lg_mod = use_v25_fb ? mod_db32k_v25_ : moe_mod;
        const char* k13_lg = use_v25_fb
            ? "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t128_v25_db_bf16"
            : (has_p33_moe_
                ? "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t128_p33bp_gpu_w32soa4_bf16"
                : "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t128_opt_gpu_w32soa4_bf16");
        const char* k13_sm = has_p33_moe_
            ? "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t64_p33_gpu_w32soa4_bf16"
            : "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t64_opt_gpu_w32soa4_bf16";
        const char* k2_lg = use_v25_fb
            ? "htr_k3_moe_prefill_wmma_iu8_bn256_t128_v25_db_bf16"
            : (has_p33_moe_
                ? "htr_k3_moe_prefill_wmma_iu8_bn256_t128_p33bp_gpu_w32soa4_bf16"
                : "htr_k3_moe_prefill_wmma_iu8_bn256_t128_opt_gpu_w32soa4_bf16");
        const char* k2_sm = has_p33_moe_
            ? "htr_k3_moe_prefill_wmma_iu8_bn256_t64_p33_gpu_w32soa4_bf16"
            : "htr_k3_moe_prefill_wmma_iu8_bn256_t64_opt_gpu_w32soa4_bf16";
        hrx_buffer_ref_t wr13_lg[16] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
            moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(), moe.w2_su.ref(),
            scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
            scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(),
            scratch_.attn_out.ref(), scratch_.moe_num_grp.ref()};
        hrx_buffer_ref_t wr13_sm[16] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
            moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(), moe.w2_su.ref(),
            scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff),
            scratch_.moe_grp_cnt.ref(sm_boff), scratch_.moe_sorted.ref(),
            scratch_.attn_out.ref(), scratch_.moe_num_grp.ref(4)};
        if (G_lg > 0) ctx_->dispatch(moe_lg_mod, k13_lg, H_MOE / 128, static_cast<uint32_t>(G_lg), 1, wr13_lg, 16, &wargs, sizeof(wargs));
        if (G_sm > 0) ctx_->dispatch(moe_mod, k13_sm, H_MOE / 128, static_cast<uint32_t>(G_sm), 1, wr13_sm, 16, &wargs, sizeof(wargs));
        sp_mark(sp_w13);
        hrx_buffer_ref_t qr2[4] = {
            scratch_.attn_out.ref(), scratch_.q_full.ref(),
            scratch_.moe_ascale.ref(), scratch_.moe_abias.ref()};
        ctx_->dispatch(mod_p28_moe_, "htr_f16_to_i8_k2048",
                       1, static_cast<uint32_t>(gpu_slots), 1, qr2, 4);
        hrx_buffer_ref_t wr2_lg[12] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
            scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
            scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(),
            scratch_.vha_out.ref(), scratch_.moe_num_grp.ref()};
        hrx_buffer_ref_t wr2_sm[12] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
            scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff),
            scratch_.moe_grp_cnt.ref(sm_boff), scratch_.moe_sorted.ref(),
            scratch_.vha_out.ref(), scratch_.moe_num_grp.ref(4)};
        if (G_lg > 0) ctx_->dispatch(moe_lg_mod, k2_lg, H_MOE / 256, static_cast<uint32_t>(G_lg), 1, wr2_lg, 12, &wargs, sizeof(wargs));
        if (G_sm > 0) ctx_->dispatch(moe_mod, k2_sm, H_MOE / 256, static_cast<uint32_t>(G_sm), 1, wr2_sm, 12, &wargs, sizeof(wargs));
        sp_mark(sp_w2);
        ctx_->flush();
      }
      if (n_staged > 0) {
        fullbox_routed_->wait_and_scatter(scratch_.vha_out);
      }
    } else if (cfg_.repack_b128 && (T >= cfg_p33_min_t) && use_p8_env && use_p9_moe_gpu && has_p15a_ && TOPK == 10) {
      // ZERO-SYNC GPU MoE Prefill Bucketing (Bundle P9: eliminates ALL 42x ctx_->sync() GPU drain stalls!)
      const int nslots = T * TOPK;
      static const bool use_p30_env = []() {
        const char* ev = std::getenv("HTR_P30_MOE");
        return !ev || std::atoi(ev) != 0;
      }();
      const int max_g = std::min(512 + nslots / 128, nslots);
      static const int p21_thresh = []() {
        const char* ev = std::getenv("HTR_P21_THRESH");
        return ev ? std::max(0, std::min(64, std::atoi(ev))) : 64;
      }();
      static const bool use_split3_env = (std::getenv("HTR_P21_SPLIT3") && std::atoi(std::getenv("HTR_P21_SPLIT3")) != 0);
      static const int p21_th_sm = []() {
        const char* ev = std::getenv("HTR_P21_TH_SM");
        return ev ? std::max(0, std::min(32, std::atoi(ev))) : 32;
      }();
      static const bool use_p28_env0 = (!std::getenv("HTR_P28_MOE_IU8") || std::atoi(std::getenv("HTR_P28_MOE_IU8")) != 0);
      const bool use_p21 = (has_p21_moe_ && p21_thresh > 0);
      const bool use_split3 = (use_p21 && use_split3_env && p21_th_sm > 0 && p21_thresh > 32 &&
                               has_p28_moe_ && use_p28_env0 && has_p30_moe_ && use_p30_env);
      const int sm_base = max_g;
      const int xs_base = max_g + 512;
      if (!plan_done_on_q2) {
        hrx_buffer_ref_t brefs[6] = {
            scratch_.topk_ids.ref(), scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
            scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(), scratch_.moe_num_grp.ref()};
        if (use_split3) {
          struct { int32_t ns, mt, th, th_sm, sm, xs; } bargs{nslots, 128, p21_thresh, p21_th_sm, sm_base, xs_base};
          ctx_->dispatch(mod_p21_moe_, "moe_plan_split3_gpu", 1, 1, 1, brefs, 6, &bargs, sizeof(bargs));
        } else if (use_p21) {
          struct { int32_t ns, mt, th, sm; } bargs{nslots, 128, p21_thresh, sm_base};
          ctx_->dispatch(mod_p21_moe_, "moe_plan_split64_gpu", 1, 1, 1, brefs, 6, &bargs, sizeof(bargs));
        } else {
          struct { int32_t ns, mt; } bargs{nslots, 128};
          ctx_->dispatch(mod_moe_prod_, "moe_plan_bucket128_gpu", 1, 1, 1, brefs, 6, &bargs, sizeof(bargs));
        }
      }
      sp_mark(sp_plan);
      static const bool want_moe_hist = (std::getenv("HTR_MOE_HIST") && std::atoi(std::getenv("HTR_MOE_HIST")) != 0);
      if (want_moe_hist && T == 4096) {
        static int seen_4k_layers = 0;
        static int hist_layers = 0;
        static uint64_t b_bins[7] = {0}, b_toks[7] = {0}, e_bins[7] = {0}, tot_g = 0, tot_act_e = 0;
        // Skip first 10 chunks (16K=3x4096 + 32K=7x4096 = 10x42=420 layers) so 4K/16K/32K timings are 100% unpolluted!
        if (++seen_4k_layers > 420 && hist_layers < 42) {
          ctx_->sync();
          int32_t G = 0;
          ctx_->copy_d2h(scratch_.moe_num_grp, 0, &G, 4);
          if (G > max_g) G = max_g;
          std::vector<int32_t> ge_v(static_cast<size_t>(std::max(1, G)), 0);
          std::vector<int32_t> gc_v(static_cast<size_t>(std::max(1, G)), 0);
          if (G > 0) {
            ctx_->copy_d2h(scratch_.moe_grp_e, 0, ge_v.data(), static_cast<size_t>(G) * 4ULL);
            ctx_->copy_d2h(scratch_.moe_grp_cnt, 0, gc_v.data(), static_cast<size_t>(G) * 4ULL);
          }
          const auto* ge = ge_v.data();
          const auto* gc = gc_v.data();
          int ecnt[512] = {0};
          for (int g = 0; g < G; ++g) {
            int c = gc[g];
            if (ge[g] >= 0 && ge[g] < 512) ecnt[ge[g]] += c;
            int bi = (c <= 16) ? 0 : (c <= 32) ? 1 : (c <= 48) ? 2 : (c <= 64) ? 3 :
                     (c <= 96) ? 4 : (c < 128) ? 5 : 6;
            b_bins[bi]++; b_toks[bi] += c;
          }
          tot_g += G;
          for (int e = 0; e < 512; ++e) {
            int c = ecnt[e];
            if (c > 0) tot_act_e++;
            int ei = (c == 0) ? 0 : (c <= 16) ? 1 : (c <= 32) ? 2 : (c <= 64) ? 3 :
                     (c <= 128) ? 4 : (c <= 256) ? 5 : 6;
            e_bins[ei]++;
          }
          hist_layers++;
          if (hist_layers == 42) {
            std::printf("\n[MOE_HIST 42L T=4096] avg_G=%.1f avg_active_E=%.1f avg_splits=%.1f\n",
                        double(tot_g)/42.0, double(tot_act_e)/42.0, double(tot_g - tot_act_e)/42.0);
            const char* bl[7] = {"1..16", "17..32", "33..48", "49..64", "65..96", "97..127", "==128"};
            for (int i = 0; i < 7; ++i)
              std::printf("  bucket[%7s]: %6llu (%.1f%%) | slots=%8llu (%.1f%%)\n", bl[i],
                          (unsigned long long)b_bins[i], 100.0*b_bins[i]/tot_g,
                          (unsigned long long)b_toks[i], 100.0*b_toks[i]/(42.0*4096.0*10.0));
            const char* el[7] = {"0", "1..16", "17..32", "33..64", "65..128", "129..256", ">256"};
            for (int i = 0; i < 7; ++i)
              std::printf("  expert[%8s]: %6llu (%.1f%%)\n", el[i],
                          (unsigned long long)e_bins[i], 100.0*e_bins[i]/(42.0*512.0));
            std::fflush(stdout);
          }
        }
      }
      static const bool use_p28_env = []() {
        const char* ev = std::getenv("HTR_P28_MOE_IU8");
        return !ev || std::atoi(ev) != 0;
      }();
      const bool use_p28 = (has_p28_moe_ && use_p28_env && use_p21);
      const bool use_p30 = (use_p28 && has_p30_moe_ && use_p30_env && p21_thresh > 32);
      struct { int32_t M, K; } wargs{H_MOE, H_MOE};
      if (use_p30) {
        // Bundle P30: L1I-resident compact t128_opt (22 KiB, 115V) + 96V t64_opt (12 KiB, 4 WGs/WGP) with coalesced ascale/abias!
        const uint32_t max_g_lg = static_cast<uint32_t>(std::min(max_g, nslots / (p21_thresh + 1) + 1));
        const uint32_t max_g_sm = static_cast<uint32_t>(std::min(512, nslots));
        const size_t sm_boff = static_cast<size_t>(sm_base) * 4ULL;
        hrx_buffer_ref_t pr_i8[7] = {
            scratch_.moe_lat.ref(), scratch_.topk_ids.ref(), moe.w1_su.ref(),
            scratch_.moe_sorted.ref(), scratch_.q_full.ref(),
            scratch_.moe_ascale.ref(), scratch_.moe_abias.ref()};
        ctx_->dispatch(mod_p28_moe_, "htr_moe_fwht128_su_bf16_to_i8_sorted_k2048",
                       1, static_cast<uint32_t>(nslots), 1, pr_i8, 7);
        sp_mark(sp_fwht);
        hrx_buffer_ref_t wr13_i8[16] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
            moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
            moe.w2_su.ref(),
            scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
            scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(),
            scratch_.attn_out.ref(), scratch_.moe_num_grp.ref()};
        hrx_buffer_ref_t wr13_sm_i8[16] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
            moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
            moe.w2_su.ref(),
            scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff),
            scratch_.moe_grp_cnt.ref(sm_boff), scratch_.moe_sorted.ref(),
            scratch_.attn_out.ref(), scratch_.moe_num_grp.ref(4)};
        static const bool use_p33_env = []() {
          const char* ev = std::getenv("HTR_P33_MOE");
          return !ev || std::atoi(ev) != 0;
        }();
        static const bool use_p33_full = (std::getenv("HTR_P33_FULL") && std::atoi(std::getenv("HTR_P33_FULL")) != 0);
        const bool use_p33 = (has_p33_moe_ && use_p33_env);
        const bool use_v25_moe = (use_p33 && !use_p33_full && has_db32k_v25_ && use_e25_moe_db_);
        HrxModule& moe_mod = use_p33 ? mod_p33_moe_ : mod_p30_moe_;
        HrxModule& moe_lg_mod = use_v25_moe ? mod_db32k_v25_ : moe_mod;
        const char* k13_lg_nm = !use_p33
            ? "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t128_opt_gpu_w32soa4_bf16"
            : (use_v25_moe  ? "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t128_v25_db_bf16"
            : (use_p33_full ? "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t128_p33full_gpu_w32soa4_bf16"
                            : "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t128_p33bp_gpu_w32soa4_bf16"));
        const char* k13_sm_nm = use_p33
            ? "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t64_p33_gpu_w32soa4_bf16"
            : "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t64_opt_gpu_w32soa4_bf16";
        const char* k2_lg_nm = !use_p33
            ? "htr_k3_moe_prefill_wmma_iu8_bn256_t128_opt_gpu_w32soa4_bf16"
            : (use_v25_moe  ? "htr_k3_moe_prefill_wmma_iu8_bn256_t128_v25_db_bf16"
            : (use_p33_full ? "htr_k3_moe_prefill_wmma_iu8_bn256_t128_p33full_gpu_w32soa4_bf16"
                            : "htr_k3_moe_prefill_wmma_iu8_bn256_t128_p33bp_gpu_w32soa4_bf16"));
        const char* k2_sm_nm = use_p33
            ? "htr_k3_moe_prefill_wmma_iu8_bn256_t64_p33_gpu_w32soa4_bf16"
            : "htr_k3_moe_prefill_wmma_iu8_bn256_t64_opt_gpu_w32soa4_bf16";
        double sp_w13_lg = 0, sp_w13_sm = 0, sp_w13_xs = 0, sp_q2 = 0, sp_w2_lg = 0, sp_w2_sm = 0, sp_w2_xs = 0;
        const size_t xs_boff = static_cast<size_t>(xs_base) * 4ULL;
        const uint32_t max_g_xs = static_cast<uint32_t>(std::min(512, nslots));
        ctx_->dispatch(moe_lg_mod, k13_lg_nm, H_MOE / 128, max_g_lg, 1, wr13_i8, 16, &wargs, sizeof(wargs));
        sp_mark(sp_w13_lg);
        ctx_->dispatch(moe_mod, k13_sm_nm, H_MOE / 128, max_g_sm, 1, wr13_sm_i8, 16, &wargs, sizeof(wargs));
        sp_mark(sp_w13_sm);
        if (use_split3) {
          hrx_buffer_ref_t wr13_xs_i8[16] = {
              scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              moe.w2_su.ref(),
              scratch_.moe_grp_e.ref(xs_boff), scratch_.moe_grp_off.ref(xs_boff),
              scratch_.moe_grp_cnt.ref(xs_boff), scratch_.moe_sorted.ref(),
              scratch_.attn_out.ref(), scratch_.moe_num_grp.ref(8)};
          ctx_->dispatch(mod_p28_moe_, "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t32_gpu_w32soa4_bf16",
                         H_MOE / 128, max_g_xs, 1, wr13_xs_i8, 16, &wargs, sizeof(wargs));
          sp_mark(sp_w13_xs);
        }
        sp_w13 = sp_w13_lg + sp_w13_sm + sp_w13_xs;
        hrx_buffer_ref_t qr2[4] = {
            scratch_.attn_out.ref(), scratch_.q_full.ref(),
            scratch_.moe_ascale.ref(), scratch_.moe_abias.ref()};
        ctx_->dispatch(mod_p28_moe_, "htr_f16_to_i8_k2048",
                       1, static_cast<uint32_t>(nslots), 1, qr2, 4);
        sp_mark(sp_q2);
        hrx_buffer_ref_t wr2_i8[12] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
            scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
            scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(),
            scratch_.vha_out.ref(), scratch_.moe_num_grp.ref()};
        hrx_buffer_ref_t wr2_sm_i8[12] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
            scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff),
            scratch_.moe_grp_cnt.ref(sm_boff), scratch_.moe_sorted.ref(),
            scratch_.vha_out.ref(), scratch_.moe_num_grp.ref(4)};
        ctx_->dispatch(moe_lg_mod, k2_lg_nm, H_MOE / 256, max_g_lg, 1, wr2_i8, 12, &wargs, sizeof(wargs));
        sp_mark(sp_w2_lg);
        ctx_->dispatch(moe_mod, k2_sm_nm, H_MOE / 256, max_g_sm, 1, wr2_sm_i8, 12, &wargs, sizeof(wargs));
        sp_mark(sp_w2_sm);
        if (use_split3) {
          hrx_buffer_ref_t wr2_xs_i8[12] = {
              scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
              moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
              scratch_.moe_grp_e.ref(xs_boff), scratch_.moe_grp_off.ref(xs_boff),
              scratch_.moe_grp_cnt.ref(xs_boff), scratch_.moe_sorted.ref(),
              scratch_.vha_out.ref(), scratch_.moe_num_grp.ref(8)};
          ctx_->dispatch(mod_p28_moe_, "htr_k3_moe_prefill_wmma_iu8_bn256_t32_gpu_w32soa4_bf16",
                         H_MOE / 256, max_g_xs, 1, wr2_xs_i8, 12, &wargs, sizeof(wargs));
          sp_mark(sp_w2_xs);
        }
        sp_w2 = sp_q2 + sp_w2_lg + sp_w2_sm + sp_w2_xs;
        if (sp_on) {
          int32_t ng[3] = {0, 0, 0};
          ctx_->copy_d2h(scratch_.moe_num_grp, 0, ng, 12);
          std::printf("[SUBPROF P33] G={%d,%d,%d} | fwht=%.2f w13={%.2f,%.2f,%.2f} q2=%.2f w2={%.2f,%.2f,%.2f}\n",
                      ng[0], ng[1], ng[2], sp_fwht, sp_w13_lg, sp_w13_sm, sp_w13_xs, sp_q2, sp_w2_lg, sp_w2_sm, sp_w2_xs);
        }
      } else if (use_p28) {
        // Bundle P28: Direct INT8 WMMA K=3 Routed MoE (16 KiB LDS: 3-4 WGs/WGP = 48-64 waves/WGP!)
        const uint32_t max_g_lg = static_cast<uint32_t>(std::min(max_g, nslots / (p21_thresh + 1) + 1));
        const uint32_t max_g_sm = static_cast<uint32_t>(std::min(512, nslots));
        const size_t sm_boff = static_cast<size_t>(sm_base) * 4ULL;
        const char* k13_sm = (p21_thresh <= 32)
            ? "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t32_gpu_w32soa4_bf16"
            : "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t64_gpu_w32soa4_bf16";
        const char* k2_sm = (p21_thresh <= 32)
            ? "htr_k3_moe_prefill_wmma_iu8_bn256_t32_gpu_w32soa4_bf16"
            : "htr_k3_moe_prefill_wmma_iu8_bn256_t64_gpu_w32soa4_bf16";
        hrx_buffer_ref_t pr_i8[7] = {
            scratch_.moe_lat.ref(), scratch_.topk_ids.ref(), moe.w1_su.ref(),
            scratch_.moe_sorted.ref(), scratch_.q_full.ref(),
            scratch_.moe_ascale.ref(), scratch_.moe_abias.ref()};
        ctx_->dispatch(mod_p28_moe_, "htr_moe_fwht128_su_bf16_to_i8_sorted_k2048",
                       1, static_cast<uint32_t>(nslots), 1, pr_i8, 7);
        sp_mark(sp_fwht);
        hrx_buffer_ref_t wr13_i8[16] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
            moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
            moe.w2_su.ref(),
            scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
            scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(),
            scratch_.attn_out.ref(), scratch_.moe_num_grp.ref()};
        hrx_buffer_ref_t wr13_sm_i8[16] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
            moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
            moe.w2_su.ref(),
            scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff),
            scratch_.moe_grp_cnt.ref(sm_boff), scratch_.moe_sorted.ref(),
            scratch_.attn_out.ref(), scratch_.moe_num_grp.ref(4)};
        ctx_->dispatch(mod_p28_moe_, "htr_k3_moe_prefill_w1w3_situ_fwht_iu8_t128_gpu_w32soa4_bf16",
                       H_MOE / 128, max_g_lg, 1, wr13_i8, 16, &wargs, sizeof(wargs));
        ctx_->dispatch(mod_p28_moe_, k13_sm,
                       H_MOE / 128, max_g_sm, 1, wr13_sm_i8, 16, &wargs, sizeof(wargs));
        sp_mark(sp_w13);
        hrx_buffer_ref_t qr2[4] = {
            scratch_.attn_out.ref(), scratch_.q_full.ref(),
            scratch_.moe_ascale.ref(), scratch_.moe_abias.ref()};
        ctx_->dispatch(mod_p28_moe_, "htr_f16_to_i8_k2048",
                       1, static_cast<uint32_t>(nslots), 1, qr2, 4);
        hrx_buffer_ref_t wr2_i8[12] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
            scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
            scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(),
            scratch_.vha_out.ref(), scratch_.moe_num_grp.ref()};
        hrx_buffer_ref_t wr2_sm_i8[12] = {
            scratch_.q_full.ref(), scratch_.moe_ascale.ref(), scratch_.moe_abias.ref(),
            moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
            scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff),
            scratch_.moe_grp_cnt.ref(sm_boff), scratch_.moe_sorted.ref(),
            scratch_.vha_out.ref(), scratch_.moe_num_grp.ref(4)};
        ctx_->dispatch(mod_p28_moe_, "htr_k3_moe_prefill_wmma_iu8_bn256_t128_gpu_w32soa4_bf16",
                       H_MOE / 256, max_g_lg, 1, wr2_i8, 12, &wargs, sizeof(wargs));
        ctx_->dispatch(mod_p28_moe_, k2_sm,
                       H_MOE / 256, max_g_sm, 1, wr2_sm_i8, 12, &wargs, sizeof(wargs));
        sp_mark(sp_w2);
      } else {
      // Contiguous sorted q_full[sidx] eliminates 107.5 GiB/4K of random q_full gathers inside w1w3_t128_gpu!
      hrx_buffer_ref_t pr_s[5] = {scratch_.moe_lat.ref(), scratch_.topk_ids.ref(),
                                  moe.w1_su.ref(), scratch_.moe_sorted.ref(), scratch_.q_full.ref()};
      struct { int32_t ns, N; } pargs_s{nslots, H_MOE};
      ctx_->dispatch(mod_p15a_, "htr_moe_fwht128_su_bf16_to_f16_sorted", H_MOE / 128,
                     static_cast<uint32_t>((nslots + 31) / 32), 1, pr_s, 5, &pargs_s, sizeof(pargs_s));
      hrx_buffer_ref_t wr13[14] = {
          scratch_.q_full.ref(),
          moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
          moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
          moe.w2_su.ref(),
          scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
          scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(),
          scratch_.attn_out.ref(), scratch_.moe_num_grp.ref()};
      sp_mark(sp_fwht);
      if (use_p21) {
        const uint32_t max_g_lg = static_cast<uint32_t>(std::min(max_g, nslots / (p21_thresh + 1) + 1));
        const uint32_t max_g_sm = static_cast<uint32_t>(std::min(512, nslots));
        const size_t sm_boff = static_cast<size_t>(sm_base) * 4ULL;
        const char* k13_sm = (p21_thresh <= 32)
            ? "htr_k3_moe_prefill_w1w3_situ_fwht_t32_gpu_w32soa4_bf16"
            : "htr_k3_moe_prefill_w1w3_situ_fwht_t64_gpu_w32soa4_bf16";
        const char* k2_sm = (p21_thresh <= 32)
            ? "htr_k3_moe_prefill_wmma_bn256_t32_gpu_w32soa4_bf16"
            : "htr_k3_moe_prefill_wmma_bn256_t64_gpu_w32soa4_bf16";
        hrx_buffer_ref_t wr13_sm[14] = {
            scratch_.q_full.ref(),
            moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
            moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
            moe.w2_su.ref(),
            scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff),
            scratch_.moe_grp_cnt.ref(sm_boff), scratch_.moe_sorted.ref(),
            scratch_.attn_out.ref(), scratch_.moe_num_grp.ref(4)};
        hrx_buffer_ref_t wr2[10] = {
            scratch_.attn_out.ref(),
            moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
            scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
            scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(),
            scratch_.vha_out.ref(), scratch_.moe_num_grp.ref()};
        hrx_buffer_ref_t wr2_sm[10] = {
            scratch_.attn_out.ref(),
            moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
            scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff),
            scratch_.moe_grp_cnt.ref(sm_boff), scratch_.moe_sorted.ref(),
            scratch_.vha_out.ref(), scratch_.moe_num_grp.ref(4)};
        static const bool use_p25_mq = (std::getenv("HTR_P25_MQ") && std::atoi(std::getenv("HTR_P25_MQ")) != 0);
        if (use_p25_mq && ctx_->has_q2() && !ctx_->capturing_graph() && !sp_on) {
          ctx_->gpu_to_q2_handoff();
          ctx_->dispatch_q2(mod_p21_moe_, k13_sm,
                            H_MOE / 128, max_g_sm, 1, wr13_sm, 14, &wargs, sizeof(wargs));
          ctx_->dispatch_q2(mod_p21_moe_, k2_sm,
                            H_MOE / 256, max_g_sm, 1, wr2_sm, 10, &wargs, sizeof(wargs));
          ctx_->flush_q2();
          ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_w1w3_situ_fwht_t128_gpu_w32soa4_bf16",
                         H_MOE / 128, max_g_lg, 1, wr13, 14, &wargs, sizeof(wargs));
          ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_wmma_bn256_t128_gpu_w32soa4_bf16",
                         H_MOE / 256, max_g_lg, 1, wr2, 10, &wargs, sizeof(wargs));
          ctx_->q2_to_gpu_handoff();
        } else {
          ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_w1w3_situ_fwht_t128_gpu_w32soa4_bf16",
                         H_MOE / 128, max_g_lg, 1, wr13, 14, &wargs, sizeof(wargs));
          ctx_->dispatch(mod_p21_moe_, k13_sm,
                         H_MOE / 128, max_g_sm, 1, wr13_sm, 14, &wargs, sizeof(wargs));
          sp_mark(sp_w13);
          ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_wmma_bn256_t128_gpu_w32soa4_bf16",
                         H_MOE / 256, max_g_lg, 1, wr2, 10, &wargs, sizeof(wargs));
          ctx_->dispatch(mod_p21_moe_, k2_sm,
                         H_MOE / 256, max_g_sm, 1, wr2_sm, 10, &wargs, sizeof(wargs));
          sp_mark(sp_w2);
        }
      } else {
        ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_w1w3_situ_fwht_t128_gpu_w32soa4_bf16",
                       H_MOE / 128, static_cast<uint32_t>(max_g), 1, wr13, 14, &wargs, sizeof(wargs));
        sp_mark(sp_w13);
        hrx_buffer_ref_t wr2[10] = {
            scratch_.attn_out.ref(),
            moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
            scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
            scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(),
            scratch_.vha_out.ref(), scratch_.moe_num_grp.ref()};
        ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_wmma_bn256_t128_gpu_w32soa4_bf16",
                       H_MOE / 256, static_cast<uint32_t>(max_g), 1, wr2, 10, &wargs, sizeof(wargs));
        sp_mark(sp_w2);
      }
      }
    } else {
    // Legacy CPU-bucketed prefill WMMA path
    ctx_->sync();
    const int nslots = T * TOPK;
    const auto* eids = static_cast<const int32_t*>(scratch_.topk_ids.host_ptr());
    static thread_local std::vector<int32_t> buckets[Ernie55Config::NUM_ROUTED_EXPERTS];
    for (int e = 0; e < Ernie55Config::NUM_ROUTED_EXPERTS; ++e) buckets[e].clear();
    for (int s = 0; s < nslots; ++s) {
      int e = eids[s];
      if (e >= 0 && e < Ernie55Config::NUM_ROUTED_EXPERTS) buckets[e].push_back(s);
    }
    auto* grp_e   = static_cast<int32_t*>(scratch_.moe_grp_e.host_ptr());
    auto* grp_off = static_cast<int32_t*>(scratch_.moe_grp_off.host_ptr());
    auto* grp_cnt = static_cast<int32_t*>(scratch_.moe_grp_cnt.host_ptr());
    auto* sorted  = static_cast<int32_t*>(scratch_.moe_sorted.host_ptr());

    const bool use_p8_fused = cfg_.repack_b128 && (T >= 512) &&
                              (!std::getenv("HTR_MOE_P8") || std::atoi(std::getenv("HTR_MOE_P8")) != 0);
    if (use_p8_fused) {
      // Unified max_tile=128 bucketing (eliminates +44% weight reloads, 0 bucket splits, 100% 0-ULP!)
      int G = 0, cur_off = 0;
      for (int e = 0; e < Ernie55Config::NUM_ROUTED_EXPERTS; ++e) {
        const auto& b = buckets[e];
        for (size_t i = 0; i < b.size(); i += 128) {
          int cnt = static_cast<int>(std::min<size_t>(128, b.size() - i));
          for (int c = 0; c < cnt; ++c) sorted[cur_off + c] = b[i + c];
          grp_e[G] = e;
          grp_off[G] = cur_off;
          grp_cnt[G] = cnt;
          ++G;
          cur_off += cnt;
        }
      }
      // 1) Single FWHT-128 prologue (ERNIE-5.5 invariant: w1_su == w3_su across all 512 experts!)
      struct { int32_t N, topk, ips; } pargs{H_MOE, TOPK, 0};
      hrx_buffer_ref_t pr[4] = {scratch_.moe_lat.ref(), scratch_.topk_ids.ref(),
                                moe.w1_su.ref(), scratch_.q_full.ref()};
      ctx_->dispatch(mod_moe_prod_, "htr_moe_fwht128_su_bf16_to_f16", H_MOE / 128,
                     static_cast<uint32_t>(T), TOPK, pr, 4, &pargs, sizeof(pargs));
      // 2) Fused w1 + w3 + SiTU-GLU + su2 + FWHT-128 -> scratch_.attn_out [T*10, 2048] f16 (0-ULP, -26.9 GiB DRAM!)
      struct { int32_t M, K; } wargs{H_MOE, H_MOE};
      hrx_buffer_ref_t wr13[13] = {
          scratch_.q_full.ref(),
          moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
          moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
          moe.w2_su.ref(),
          scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
          scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(),
          scratch_.attn_out.ref()};
      ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_w1w3_situ_fwht_t128_w32soa4_bf16",
                     H_MOE / 128, static_cast<uint32_t>(G), 1, wr13, 13, &wargs, sizeof(wargs));
      // 3) Double-wide BN=256 w2 WMMA -> scratch_.vha_out [T*10, 2048] bf16 (halves xt reads + NT b128 stores!)
      hrx_buffer_ref_t wr2[9] = {
          scratch_.attn_out.ref(),
          moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
          scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
          scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(),
          scratch_.vha_out.ref()};
      ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_wmma_bn256_t128_w32soa4_bf16",
                     H_MOE / 256, static_cast<uint32_t>(G), 1, wr2, 9, &wargs, sizeof(wargs));
    } else {
      int G_small = 0, G_mid = 0, cur_off = 0;
      struct GrpItem { int32_t e, off, cnt; };
      static thread_local std::vector<GrpItem> mid_items;
      mid_items.clear();
      for (int e = 0; e < Ernie55Config::NUM_ROUTED_EXPERTS; ++e) {
        const auto& b = buckets[e];
        for (size_t i = 0; i < b.size(); i += 64) {
          int cnt = static_cast<int>(std::min<size_t>(64, b.size() - i));
          for (int c = 0; c < cnt; ++c) sorted[cur_off + c] = b[i + c];
          if (cfg_.repack_b128 && cnt <= 32) {
            grp_e[G_small] = e;
            grp_off[G_small] = cur_off;
            grp_cnt[G_small] = cnt;
            ++G_small;
          } else {
            mid_items.push_back({e, cur_off, cnt});
          }
          cur_off += cnt;
        }
      }
      G_mid = static_cast<int>(mid_items.size());
      const int G_mid_off = (G_small + 15) & ~15;
      for (int i = 0; i < G_mid; ++i) {
        grp_e[G_mid_off + i]   = mid_items[i].e;
        grp_off[G_mid_off + i] = mid_items[i].off;
        grp_cnt[G_mid_off + i] = mid_items[i].cnt;
      }
      auto run_wmma_gemm = [&](const HrxBuffer& qw, const HrxBuffer& sc,
                               const HrxBuffer& sv, const HrxBuffer& y_out) {
        struct { int32_t M, K; } wargs{H_MOE, H_MOE};
        if (G_small > 0) {
          hrx_buffer_ref_t wr_s[9] = {scratch_.q_full.ref(), qw.ref(), sc.ref(), sv.ref(),
                                      scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
                                      scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(), y_out.ref()};
          ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_wmma_t32_w32soa4_bf16", H_MOE / 128,
                         static_cast<uint32_t>(G_small), 1, wr_s, 9, &wargs, sizeof(wargs));
        }
        if (G_mid > 0) {
          const size_t moff = size_t(G_mid_off) * 4ULL;
          const size_t msz  = size_t(G_mid) * 4ULL;
          hrx_buffer_ref_t ge_m{scratch_.moe_grp_e.handle(), moff, msz};
          hrx_buffer_ref_t go_m{scratch_.moe_grp_off.handle(), moff, msz};
          hrx_buffer_ref_t gc_m{scratch_.moe_grp_cnt.handle(), moff, msz};
          hrx_buffer_ref_t wr_m[9] = {scratch_.q_full.ref(), qw.ref(), sc.ref(), sv.ref(),
                                      ge_m, go_m, gc_m, scratch_.moe_sorted.ref(), y_out.ref()};
          ctx_->dispatch(mod_moe_prod_, cfg_.repack_b128 ? "htr_k3_moe_prefill_wmma_w32soa4_bf16" : "htr_k3_moe_prefill_wmma_bf16", H_MOE / 128,
                         static_cast<uint32_t>(G_mid), 1, wr_m, 9, &wargs, sizeof(wargs));
        }
      };
      auto run_wmma_proj = [&](const HrxBuffer& x_in, const HrxBuffer& qw, const HrxBuffer& sc,
                               const HrxBuffer& su, const HrxBuffer& sv, const HrxBuffer& y_out,
                               int32_t in_per_slot) {
        struct { int32_t N, topk, ips; } pargs{H_MOE, TOPK, in_per_slot};
        hrx_buffer_ref_t pr[4] = {x_in.ref(), scratch_.topk_ids.ref(), su.ref(), scratch_.q_full.ref()};
        ctx_->dispatch(mod_moe_prod_, "htr_moe_fwht128_su_bf16_to_f16", H_MOE / 128,
                       static_cast<uint32_t>(T), TOPK, pr, 4, &pargs, sizeof(pargs));
        run_wmma_gemm(qw, sc, sv, y_out);
      };
      run_wmma_proj(scratch_.moe_lat, moe.w1_qw, moe.w1_sc, moe.w1_su, moe.w1_sv, scratch_.attn_out, 0);
      run_wmma_proj(scratch_.moe_lat, moe.w3_qw, moe.w3_sc, moe.w3_su, moe.w3_sv, scratch_.vha_out, 0);
      int32_t n_arg = H_MOE;
      hrx_buffer_ref_t sr[5] = {scratch_.attn_out.ref(), scratch_.vha_out.ref(),
                                scratch_.topk_ids.ref(), moe.w2_su.ref(), scratch_.q_full.ref()};
      ctx_->dispatch(mod_moe_prod_, "situ_mul_fwht128_su_bf16_to_f16", H_MOE / 128,
                     static_cast<uint32_t>(T * TOPK), 1, sr, 5, &n_arg, 4);
      run_wmma_gemm(moe.w2_qw, moe.w2_sc, moe.w2_sv, scratch_.vha_out);
    }
    }
  } else {
    if (T >= 2 && T <= 50 && cfg_.repack_b128 && has_moe_dedup_) {
      // 100% GPU-side expert deduplication (1..4 tokens/expert, ZERO CPU sync, HrxGraph-capturable!)
      struct { int32_t T_d, topk; } pargs{T, TOPK};
      hrx_buffer_ref_t prefs[7] = {
          scratch_.topk_ids.ref(), scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(),
          scratch_.moe_grp_cnt.ref(), scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(),
          scratch_.moe_num_grp.ref()};
      static const bool use_dedup8_env = (!std::getenv("HTR_MOE_DEDUP8") || std::atoi(std::getenv("HTR_MOE_DEDUP8")) != 0);
      static const bool use_dedup16_env = (!std::getenv("HTR_MOE_DEDUP16") || std::atoi(std::getenv("HTR_MOE_DEDUP16")) != 0);
      static const bool use_p9_dedup = (!std::getenv("HTR_P9") || std::atoi(std::getenv("HTR_P9")) != 0);
      const uint32_t max_g = static_cast<uint32_t>(T * TOPK);
      static const bool use_e23_k2_moe = (!std::getenv("HTR_E23_K2_MOE") || std::atoi(std::getenv("HTR_E23_K2_MOE")) != 0);
      const bool k2_v23_ok = (moe.expert_K == 2 && has_moe_k2_v23_ && use_e23_k2_moe && (H_MOE % 256) == 0);
      const bool use_dedup16 = (has_moe_dedup16_ && has_moe_dedup8_ && use_dedup16_env && use_dedup8_env && use_p9_dedup &&
                                (moe.expert_K == 3 || k2_v23_ok) && T >= 16);
      const bool use_dedup8 = (!use_dedup16 && has_moe_dedup8_ && use_dedup8_env && use_p9_dedup &&
                               (moe.expert_K == 3 || k2_v23_ok) && T >= 8);
      if (use_dedup16) {
        const int32_t sm_base = T * TOPK;
        const size_t sm_boff1 = static_cast<size_t>(sm_base) * 4ULL;
        const size_t sm_boff2 = static_cast<size_t>(sm_base) * 8ULL;
        const uint32_t max_g8  = static_cast<uint32_t>((T * TOPK) / 5 + 1);
        const uint32_t max_g16 = static_cast<uint32_t>((T * TOPK) / 9 + 1);
        struct { int32_t T_d, topk, sm; } p4816{T, TOPK, sm_base};
        ctx_->dispatch(mod_moe_dedup16_, "moe_plan_split4816_gpu", 1, 1, 1, prefs, 7, &p4816, sizeof(p4816));
        static const bool use_e20_wmma16 = (!std::getenv("HTR_E20_WMMA16") || std::atoi(std::getenv("HTR_E20_WMMA16")) != 0);
        static const bool use_e22_moe_fwht = (!std::getenv("HTR_E22_MOE_FWHT") || std::atoi(std::getenv("HTR_E22_MOE_FWHT")) != 0);
        const bool e22_16 = (k2_v23_ok || (moe.expert_K == 3 && has_moe_v22_ && use_e22_moe_fwht && has_moe_wmma16_ && use_e20_wmma16 && (H_MOE % 256) == 0));
        struct { int32_t M, N, ips; } da0{H_MOE, H_MOE, 0};
        struct { int32_t M, N, ips; } da1{H_MOE, H_MOE, 1};
        const bool use_w2_bn256 = (T >= 24 && (H_MOE % 256) == 0);
        const uint32_t gx_w2 = static_cast<uint32_t>(use_w2_bn256 ? (H_MOE / 256) : (H_MOE / 128));
        if (e22_16) {
          const HrxModule& m_v2x = k2_v23_ok ? mod_moe_k2_v23_ : mod_moe_v22_;
          hrx_buffer_ref_t d_w13_4[16] = {
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              scratch_.moe_lat.ref(), moe.w1_su.ref(),
              scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
              scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
              scratch_.attn_out.ref(), moe.w2_su.ref()};
          hrx_buffer_ref_t d_w13_8[16] = {
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              scratch_.moe_lat.ref(), moe.w1_su.ref(),
              scratch_.moe_grp_e.ref(sm_boff1), scratch_.moe_grp_off.ref(sm_boff1), scratch_.moe_grp_cnt.ref(sm_boff1),
              scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(4),
              scratch_.attn_out.ref(), moe.w2_su.ref()};
          hrx_buffer_ref_t d_w13_16[16] = {
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              scratch_.moe_lat.ref(), moe.w1_su.ref(),
              scratch_.moe_grp_e.ref(sm_boff2), scratch_.moe_grp_off.ref(sm_boff2), scratch_.moe_grp_cnt.ref(sm_boff2),
              scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(8),
              scratch_.attn_out.ref(), moe.w2_su.ref()};
          if (use_dag) ctx_->graph_fork_begin();
          ctx_->dispatch(m_v2x, k2_v23_ok ? "htr_k2_moe_gemv_dedup4_w1w3_situ_fwht_f16_w32soa4" : "htr_k3_moe_gemv_dedup4_w1w3_situ_fwht_f16_w32soa4",
                         H_MOE / 128, max_g, 1, d_w13_4, 16, &da0, sizeof(da0));
          if (use_dag) ctx_->graph_fork_branch();
          ctx_->dispatch(m_v2x, k2_v23_ok ? "htr_k2_moe_gemv_dedup8_w1w3_situ_fwht_f16_w32soa4" : "htr_k3_moe_gemv_dedup8_w1w3_situ_fwht_f16_w32soa4",
                         H_MOE / 128, max_g8, 1, d_w13_8, 16, &da0, sizeof(da0));
          if (use_dag) ctx_->graph_fork_branch();
          ctx_->dispatch(m_v2x, k2_v23_ok ? "htr_k2_moe_wmma_dedup16_w1w3_situ_fwht_f16_w32soa4" : "htr_k3_moe_wmma_dedup16_w1w3_situ_fwht_f16_w32soa4",
                         H_MOE / 128, max_g16, 1, d_w13_16, 16, &da0, sizeof(da0));
          if (use_dag) ctx_->graph_fork_join();
          hrx_buffer_ref_t d_w2_4[11] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
                                         scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
                                         scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
                                         scratch_.vha_out.ref()};
          hrx_buffer_ref_t d_w2_8[11] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
                                         scratch_.moe_grp_e.ref(sm_boff1), scratch_.moe_grp_off.ref(sm_boff1), scratch_.moe_grp_cnt.ref(sm_boff1),
                                         scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(4),
                                         scratch_.vha_out.ref()};
          hrx_buffer_ref_t d_w2_16[11] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
                                          scratch_.moe_grp_e.ref(sm_boff2), scratch_.moe_grp_off.ref(sm_boff2), scratch_.moe_grp_cnt.ref(sm_boff2),
                                          scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(8),
                                          scratch_.vha_out.ref()};
          const char* k_w2_4 = k2_v23_ok
              ? (use_w2_bn256 ? "htr_k2_moe_gemv_dedup4_w2_bn256_f16in_w32soa4_bf16" : "htr_k2_moe_gemv_dedup4_w2_bn128_f16in_w32soa4_bf16")
              : (use_w2_bn256 ? "htr_k3_moe_gemv_dedup4_w2_bn256_f16in_w32soa4_bf16" : "htr_k3_moe_gemv_dedup4_w2_bn128_f16in_w32soa4_bf16");
          const char* k_w2_8 = k2_v23_ok
              ? (use_w2_bn256 ? "htr_k2_moe_gemv_dedup8_w2_bn256_f16in_w32soa4_bf16" : "htr_k2_moe_gemv_dedup8_w2_bn128_f16in_w32soa4_bf16")
              : (use_w2_bn256 ? "htr_k3_moe_gemv_dedup8_w2_bn256_f16in_w32soa4_bf16" : "htr_k3_moe_gemv_dedup8_w2_bn128_f16in_w32soa4_bf16");
          if (use_dag) ctx_->graph_fork_begin();
          ctx_->dispatch(m_v2x, k_w2_4, gx_w2, max_g, 1, d_w2_4, 11, &da1, sizeof(da1));
          if (use_dag) ctx_->graph_fork_branch();
          ctx_->dispatch(m_v2x, k_w2_8, gx_w2, max_g8, 1, d_w2_8, 11, &da1, sizeof(da1));
          if (use_dag) ctx_->graph_fork_branch();
          ctx_->dispatch(m_v2x, k2_v23_ok ? "htr_k2_moe_wmma_dedup16_w2_bn256_f16in_w32soa4_bf16" : "htr_k3_moe_wmma_dedup16_w2_bn256_f16in_w32soa4_bf16",
                         static_cast<uint32_t>(H_MOE / 256), max_g16, 1, d_w2_16, 11, &da1, sizeof(da1));
          if (use_dag) ctx_->graph_fork_join();
        } else {
          hrx_buffer_ref_t d_w13_4[15] = {
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              scratch_.moe_lat.ref(), moe.w1_su.ref(),
              scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
              scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
              scratch_.attn_out.ref()};
          hrx_buffer_ref_t d_w13_8[15] = {
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              scratch_.moe_lat.ref(), moe.w1_su.ref(),
              scratch_.moe_grp_e.ref(sm_boff1), scratch_.moe_grp_off.ref(sm_boff1), scratch_.moe_grp_cnt.ref(sm_boff1),
              scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(4),
              scratch_.attn_out.ref()};
          hrx_buffer_ref_t d_w13_16[15] = {
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              scratch_.moe_lat.ref(), moe.w1_su.ref(),
              scratch_.moe_grp_e.ref(sm_boff2), scratch_.moe_grp_off.ref(sm_boff2), scratch_.moe_grp_cnt.ref(sm_boff2),
              scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(8),
              scratch_.attn_out.ref()};
          if (use_dag) ctx_->graph_fork_begin();
          ctx_->dispatch(mod_moe_dedup_, "htr_k3_moe_gemv_dedup4_w1w3_situ_w32soa4_bf16",
                         H_MOE / 128, max_g, 1, d_w13_4, 15, &da0, sizeof(da0));
          if (use_dag) ctx_->graph_fork_branch();
          ctx_->dispatch(mod_moe_dedup8_, "htr_k3_moe_gemv_dedup8_w1w3_situ_w32soa4_bf16",
                         H_MOE / 128, max_g8, 1, d_w13_8, 15, &da0, sizeof(da0));
          if (use_dag) ctx_->graph_fork_branch();
          if (has_moe_wmma16_ && use_e20_wmma16) {
            ctx_->dispatch(mod_moe_wmma16_, "htr_k3_moe_wmma_dedup16_w1w3_situ_w32soa4_bf16",
                           H_MOE / 128, max_g16, 1, d_w13_16, 15, &da0, sizeof(da0));
          } else {
            ctx_->dispatch(mod_moe_dedup16_, "htr_k3_moe_gemv_dedup16_w1w3_situ_w32soa4_bf16",
                           H_MOE / 128, max_g16, 1, d_w13_16, 15, &da0, sizeof(da0));
          }
          if (use_dag) ctx_->graph_fork_join();
          hrx_buffer_ref_t d_w2_4[12] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_su.ref(), moe.w2_sv.ref(),
                                         scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
                                         scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
                                         scratch_.vha_out.ref()};
          hrx_buffer_ref_t d_w2_8[12] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_su.ref(), moe.w2_sv.ref(),
                                         scratch_.moe_grp_e.ref(sm_boff1), scratch_.moe_grp_off.ref(sm_boff1), scratch_.moe_grp_cnt.ref(sm_boff1),
                                         scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(4),
                                         scratch_.vha_out.ref()};
          hrx_buffer_ref_t d_w2_16[12] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_su.ref(), moe.w2_sv.ref(),
                                          scratch_.moe_grp_e.ref(sm_boff2), scratch_.moe_grp_off.ref(sm_boff2), scratch_.moe_grp_cnt.ref(sm_boff2),
                                          scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(8),
                                          scratch_.vha_out.ref()};
          if (use_dag) ctx_->graph_fork_begin();
          ctx_->dispatch(mod_moe_dedup_,
                         use_w2_bn256 ? "htr_k3_moe_gemv_dedup4_w2_bn256_w32soa4_bf16" : "htr_k3_moe_gemv_dedup4_w32soa4_bf16",
                         gx_w2, max_g, 1, d_w2_4, 12, &da1, sizeof(da1));
          if (use_dag) ctx_->graph_fork_branch();
          ctx_->dispatch(mod_moe_dedup8_,
                         use_w2_bn256 ? "htr_k3_moe_gemv_dedup8_w2_bn256_w32soa4_bf16" : "htr_k3_moe_gemv_dedup8_w32soa4_bf16",
                         gx_w2, max_g8, 1, d_w2_8, 12, &da1, sizeof(da1));
          if (use_dag) ctx_->graph_fork_branch();
          if (has_moe_wmma16_ && use_e20_wmma16 && (H_MOE % 256) == 0) {
            ctx_->dispatch(mod_moe_wmma16_, "htr_k3_moe_wmma_dedup16_w2_bn256_w32soa4_bf16",
                           static_cast<uint32_t>(H_MOE / 256), max_g16, 1, d_w2_16, 12, &da1, sizeof(da1));
          } else {
            ctx_->dispatch(mod_moe_dedup16_,
                           use_w2_bn256 ? "htr_k3_moe_gemv_dedup16_w2_bn256_w32soa4_bf16" : "htr_k3_moe_gemv_dedup16_w32soa4_bf16",
                           gx_w2, max_g16, 1, d_w2_16, 12, &da1, sizeof(da1));
          }
          if (use_dag) ctx_->graph_fork_join();
        }
      } else if (use_dedup8) {
        static const bool use_e22_moe_fwht = (!std::getenv("HTR_E22_MOE_FWHT") || std::atoi(std::getenv("HTR_E22_MOE_FWHT")) != 0);
        const int32_t sm_base = T * TOPK;
        const size_t sm_boff = static_cast<size_t>(sm_base) * 4ULL;
        const uint32_t max_g8 = static_cast<uint32_t>((T * TOPK) / 5 + 1);
        struct { int32_t T_d, topk, sm; } p48{T, TOPK, sm_base};
        ctx_->dispatch(mod_moe_dedup8_, "moe_plan_split48_gpu", 1, 1, 1, prefs, 7, &p48, sizeof(p48));
        struct { int32_t M, N, ips; } da0{H_MOE, H_MOE, 0};
        struct { int32_t M, N, ips; } da1{H_MOE, H_MOE, 1};
        if (k2_v23_ok || (moe.expert_K == 3 && has_moe_v22_ && use_e22_moe_fwht)) {
          const HrxModule& m_v2x = k2_v23_ok ? mod_moe_k2_v23_ : mod_moe_v22_;
          hrx_buffer_ref_t d_w13_4[16] = {
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              scratch_.moe_lat.ref(), moe.w1_su.ref(),
              scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
              scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
              scratch_.attn_out.ref(), moe.w2_su.ref()};
          hrx_buffer_ref_t d_w13_8[16] = {
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              scratch_.moe_lat.ref(), moe.w1_su.ref(),
              scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff), scratch_.moe_grp_cnt.ref(sm_boff),
              scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(4),
              scratch_.attn_out.ref(), moe.w2_su.ref()};
          if (use_dag) ctx_->graph_fork_begin();
          ctx_->dispatch(m_v2x, k2_v23_ok ? "htr_k2_moe_gemv_dedup4_w1w3_situ_fwht_f16_w32soa4" : "htr_k3_moe_gemv_dedup4_w1w3_situ_fwht_f16_w32soa4",
                         H_MOE / 128, max_g, 1, d_w13_4, 16, &da0, sizeof(da0));
          if (use_dag) ctx_->graph_fork_branch();
          ctx_->dispatch(m_v2x, k2_v23_ok ? "htr_k2_moe_gemv_dedup8_w1w3_situ_fwht_f16_w32soa4" : "htr_k3_moe_gemv_dedup8_w1w3_situ_fwht_f16_w32soa4",
                         H_MOE / 128, max_g8, 1, d_w13_8, 16, &da0, sizeof(da0));
          if (use_dag) ctx_->graph_fork_join();
          hrx_buffer_ref_t d_w2_4[11] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
                                         scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
                                         scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
                                         scratch_.vha_out.ref()};
          hrx_buffer_ref_t d_w2_8[11] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
                                         scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff), scratch_.moe_grp_cnt.ref(sm_boff),
                                         scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(4),
                                         scratch_.vha_out.ref()};
          if (use_dag) ctx_->graph_fork_begin();
          ctx_->dispatch(m_v2x, k2_v23_ok ? "htr_k2_moe_gemv_dedup4_w2_bn128_f16in_w32soa4_bf16" : "htr_k3_moe_gemv_dedup4_w2_bn128_f16in_w32soa4_bf16",
                         H_MOE / 128, max_g, 1, d_w2_4, 11, &da1, sizeof(da1));
          if (use_dag) ctx_->graph_fork_branch();
          ctx_->dispatch(m_v2x, k2_v23_ok ? "htr_k2_moe_gemv_dedup8_w2_bn128_f16in_w32soa4_bf16" : "htr_k3_moe_gemv_dedup8_w2_bn128_f16in_w32soa4_bf16",
                         H_MOE / 128, max_g8, 1, d_w2_8, 11, &da1, sizeof(da1));
          if (use_dag) ctx_->graph_fork_join();
        } else {
          hrx_buffer_ref_t d_w13_4[15] = {
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              scratch_.moe_lat.ref(), moe.w1_su.ref(),
              scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
              scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
              scratch_.attn_out.ref()};
          hrx_buffer_ref_t d_w13_8[15] = {
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              scratch_.moe_lat.ref(), moe.w1_su.ref(),
              scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff), scratch_.moe_grp_cnt.ref(sm_boff),
              scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(4),
              scratch_.attn_out.ref()};
          if (use_dag) ctx_->graph_fork_begin();
          ctx_->dispatch(mod_moe_dedup_, "htr_k3_moe_gemv_dedup4_w1w3_situ_w32soa4_bf16",
                         H_MOE / 128, max_g, 1, d_w13_4, 15, &da0, sizeof(da0));
          if (use_dag) ctx_->graph_fork_branch();
          ctx_->dispatch(mod_moe_dedup8_, "htr_k3_moe_gemv_dedup8_w1w3_situ_w32soa4_bf16",
                         H_MOE / 128, max_g8, 1, d_w13_8, 15, &da0, sizeof(da0));
          if (use_dag) ctx_->graph_fork_join();
          hrx_buffer_ref_t d_w2_4[12] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_su.ref(), moe.w2_sv.ref(),
                                         scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
                                         scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
                                         scratch_.vha_out.ref()};
          hrx_buffer_ref_t d_w2_8[12] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_su.ref(), moe.w2_sv.ref(),
                                         scratch_.moe_grp_e.ref(sm_boff), scratch_.moe_grp_off.ref(sm_boff), scratch_.moe_grp_cnt.ref(sm_boff),
                                         scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(4),
                                         scratch_.vha_out.ref()};
          if (use_dag) ctx_->graph_fork_begin();
          ctx_->dispatch(mod_moe_dedup_, "htr_k3_moe_gemv_dedup4_w32soa4_bf16",
                         H_MOE / 128, max_g, 1, d_w2_4, 12, &da1, sizeof(da1));
          if (use_dag) ctx_->graph_fork_branch();
          ctx_->dispatch(mod_moe_dedup8_, "htr_k3_moe_gemv_dedup8_w32soa4_bf16",
                         H_MOE / 128, max_g8, 1, d_w2_8, 12, &da1, sizeof(da1));
          if (use_dag) ctx_->graph_fork_join();
        }
      } else {
      ctx_->dispatch(mod_moe_dedup_, "moe_plan_bucket4_gpu", 1, 1, 1, prefs, 7, &pargs, sizeof(pargs));
      const char* k_ded = (moe.expert_K == 2)
          ? "htr_k2_moe_gemv_dedup4_w32soa4_bf16"
          : "htr_k3_moe_gemv_dedup4_w32soa4_bf16";
      struct { int32_t M, N, ips; } da0{H_MOE, H_MOE, 0};
      if ((moe.expert_K == 3 && use_p9_dedup) || (moe.expert_K == 2 && has_p29_dspark_ && use_p9_dedup)) {
        hrx_buffer_ref_t d_w13[15] = {
            moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
            moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
            scratch_.moe_lat.ref(), moe.w1_su.ref(),
            scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
            scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
            scratch_.attn_out.ref()};
        static const bool use_e22_moe_fwht = (!std::getenv("HTR_E22_MOE_FWHT") || std::atoi(std::getenv("HTR_E22_MOE_FWHT")) != 0);
        if (k2_v23_ok || (moe.expert_K == 3 && has_moe_v22_ && use_e22_moe_fwht)) {
          const HrxModule& m_v2x = k2_v23_ok ? mod_moe_k2_v23_ : mod_moe_v22_;
          hrx_buffer_ref_t d_w13_v22[16] = {
              moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
              moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(),
              scratch_.moe_lat.ref(), moe.w1_su.ref(),
              scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
              scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
              scratch_.attn_out.ref(), moe.w2_su.ref()};
          ctx_->dispatch(m_v2x, k2_v23_ok ? "htr_k2_moe_gemv_dedup4_w1w3_situ_fwht_f16_w32soa4" : "htr_k3_moe_gemv_dedup4_w1w3_situ_fwht_f16_w32soa4",
                         H_MOE / 128, max_g, 1, d_w13_v22, 16, &da0, sizeof(da0));
          struct { int32_t M, N, ips; } da1{H_MOE, H_MOE, 1};
          hrx_buffer_ref_t d_w2_v22[11] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
                                           scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
                                           scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
                                           scratch_.vha_out.ref()};
          ctx_->dispatch(m_v2x, k2_v23_ok ? "htr_k2_moe_gemv_dedup4_w2_bn128_f16in_w32soa4_bf16" : "htr_k3_moe_gemv_dedup4_w2_bn128_f16in_w32soa4_bf16",
                         H_MOE / 128, max_g, 1, d_w2_v22, 11, &da1, sizeof(da1));
        } else {
          if (moe.expert_K == 3) {
            ctx_->dispatch(mod_moe_dedup_, "htr_k3_moe_gemv_dedup4_w1w3_situ_w32soa4_bf16",
                           H_MOE / 128, max_g, 1, d_w13, 15, &da0, sizeof(da0));
          } else {
            ctx_->dispatch(mod_p29_dspark_, "htr_k2_moe_gemv_dedup4_w1w3_situ_w32soa4_bf16",
                           H_MOE / 128, max_g, 1, d_w13, 15, &da0, sizeof(da0));
          }
          struct { int32_t M, N, ips; } da1{H_MOE, H_MOE, 1};
          hrx_buffer_ref_t d_w2[12] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_su.ref(), moe.w2_sv.ref(),
                                       scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
                                       scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
                                       scratch_.vha_out.ref()};
          ctx_->dispatch(mod_moe_dedup_, k_ded, H_MOE / 128, max_g, 1, d_w2, 12, &da1, sizeof(da1));
        }
      } else {
        hrx_buffer_ref_t d_w1[12] = {moe.w1_qw.ref(), scratch_.moe_lat.ref(), moe.w1_sc.ref(), moe.w1_su.ref(), moe.w1_sv.ref(),
                                     scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
                                     scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
                                     scratch_.attn_out.ref()};
        if (use_dag) ctx_->graph_fork_begin();
        ctx_->dispatch(mod_moe_dedup_, k_ded, H_MOE / 128, max_g, 1, d_w1, 12, &da0, sizeof(da0));
        if (use_dag) ctx_->graph_fork_branch();
        hrx_buffer_ref_t d_w3[12] = {moe.w3_qw.ref(), scratch_.moe_lat.ref(), moe.w3_sc.ref(), moe.w3_su.ref(), moe.w3_sv.ref(),
                                     scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
                                     scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
                                     scratch_.vha_out.ref()};
        ctx_->dispatch(mod_moe_dedup_, k_ded, H_MOE / 128, max_g, 1, d_w3, 12, &da0, sizeof(da0));
        if (use_dag) ctx_->graph_fork_join();
        run_situ_and_mul(scratch_.attn_out, scratch_.vha_out, scratch_.attn_out, T * TOPK * H_MOE);
        struct { int32_t M, N, ips; } da1{H_MOE, H_MOE, 1};
        hrx_buffer_ref_t d_w2[12] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), moe.w2_sc.ref(), moe.w2_su.ref(), moe.w2_sv.ref(),
                                     scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
                                     scratch_.moe_sorted.ref(), scratch_.moe_sorted_tk.ref(), scratch_.moe_num_grp.ref(),
                                     scratch_.vha_out.ref()};
        ctx_->dispatch(mod_moe_dedup_, k_ded, H_MOE / 128, max_g, 1, d_w2, 12, &da1, sizeof(da1));
      }
      }
    } else {
    // Decode path (fused su+FWHT128 prologue into 4 KiB LDS + fused epilogue!)
    const char* k_moe = (moe.expert_K == 2)
        ? (cfg_.repack_b128 ? "htr_k2_moe_gemv_w32soa4_bf16" : "htr_k2_moe_gemv_native_bf16")
        : (cfg_.repack_b128 ? "htr_k3_moe_gemv_w32soa4_bf16" : "htr_k3_moe_gemv_native_bf16");
    struct { int32_t M, N, topk, in_per_slot; } margs0{H_MOE, H_MOE, TOPK, 0};
    hrx_buffer_ref_t r_w1[7] = {moe.w1_qw.ref(), scratch_.moe_lat.ref(), scratch_.topk_ids.ref(),
                                moe.w1_sc.ref(), moe.w1_su.ref(), moe.w1_sv.ref(), scratch_.attn_out.ref()};
    if (use_dag) ctx_->graph_fork_begin();
    ctx_->dispatch(mod_moe_prod_, k_moe, H_MOE / 128, static_cast<uint32_t>(T), TOPK,
                   r_w1, 7, &margs0, sizeof(margs0));
    if (use_dag) ctx_->graph_fork_branch();
    hrx_buffer_ref_t r_w3[7] = {moe.w3_qw.ref(), scratch_.moe_lat.ref(), scratch_.topk_ids.ref(),
                                moe.w3_sc.ref(), moe.w3_su.ref(), moe.w3_sv.ref(), scratch_.vha_out.ref()};
    ctx_->dispatch(mod_moe_prod_, k_moe, H_MOE / 128, static_cast<uint32_t>(T), TOPK,
                   r_w3, 7, &margs0, sizeof(margs0));
    if (use_dag) ctx_->graph_fork_join();
    run_situ_and_mul(scratch_.attn_out, scratch_.vha_out, scratch_.attn_out, T * TOPK * H_MOE);
    struct { int32_t M, N, topk, in_per_slot; } margs1{H_MOE, H_MOE, TOPK, 1};
    hrx_buffer_ref_t r_w2[7] = {moe.w2_qw.ref(), scratch_.attn_out.ref(), scratch_.topk_ids.ref(),
                                moe.w2_sc.ref(), moe.w2_su.ref(), moe.w2_sv.ref(), scratch_.vha_out.ref()};
    ctx_->dispatch(mod_moe_prod_, k_moe, H_MOE / 128, static_cast<uint32_t>(T), TOPK,
                   r_w2, 7, &margs1, sizeof(margs1));
    }
  }

  static const bool use_moe_comb_i8 = (!std::getenv("HTR_MOE_COMB_I8") || std::atoi(std::getenv("HTR_MOE_COMB_I8")) != 0);
  const bool fuse_comb_i8 = (use_moe_comb_i8 && !use_dag && has_p16_iu8_ && cfg_.repack_b128 && T >= 128 &&
                             (!std::getenv("HTR_P16_IU8") || std::atoi(std::getenv("HTR_P16_IU8")) != 0));

  // 6) Top-K weighted combine -> moe_red [T, 2048] -> latent_norm -> moe_normed [T, 2048]
  //    (Skipped here when fuse_comb_i8=true: fused into 1-pass combine+RMSNorm+FWHT128->i8 right before fc2_latent!)
  if (!fuse_comb_i8) {
    struct { int32_t H, topk, add_out; } cargs{H_MOE, TOPK, 0};
    hrx_buffer_ref_t r_cmb[3] = {scratch_.vha_out.ref(), scratch_.topk_w.ref(), scratch_.moe_red.ref()};
    ctx_->dispatch(mod_moe_prod_, "moe_combine_topk_bf16", H_MOE / 128, static_cast<uint32_t>(T), 1,
                   r_cmb, 3, &cargs, sizeof(cargs));
    run_rmsnorm(scratch_.moe_red, moe.latent_norm, scratch_.moe_normed, T, H_MOE);
  }

  // 7) Branch B: Shared expert MLP (overlaps completely with Routed MoE in DAG mode!), then join before fc2_latent(add_out=1)!
  if (use_dag) {
    ctx_->graph_fork_branch();
    ctx_->graph_fork_begin();
    run_htr_k5_linear(moe.sh_w1, x_bf16, scratch_.moe_sh_g, T, false, 0, 1, did_moe_su3);
    ctx_->graph_fork_branch();
    run_htr_k5_linear(moe.sh_w3, x_bf16, scratch_.moe_sh_u, T, false, 0, 2, did_moe_su3);
    ctx_->graph_fork_join();
    run_situ_and_mul(scratch_.moe_sh_g, scratch_.moe_sh_u, scratch_.moe_sh_act, T * H_MOE);
    run_htr_k5_linear(moe.sh_w2, scratch_.moe_sh_act, out_bf16, T, false, 0, 1);
    ctx_->graph_fork_join();
  } else if (use_fullbox_sh) {
    // FullBox Mode 2: 32-tile XDNA2 NPU + Zen 5 computed shared_expert concurrently with GPU routed MoE!
    // Run fc2_latent(add_out=false) on GPU first to maximize NPU overlap window, then join + add!
    if (fuse_comb_i8) {
      hrx_buffer_ref_t fc_refs[7] = {
          scratch_.vha_out.ref(), scratch_.topk_w.ref(), moe.latent_norm.ref(),
          moe.fc2_latent.su.ref(), scratch_.xt_f16.ref(), scratch_.xt_ascale.ref(), scratch_.xt_abias.ref()};
      ctx_->dispatch(mod_p16_iu8_, "moe_combine_topk_rmsnorm_fwht128_su_to_i8_k2048",
                     1, static_cast<uint32_t>(T), 1, fc_refs, 7);
      sp_mark(sp_comb);
      run_htr_k5_linear(moe.fc2_latent, scratch_.moe_normed, out_bf16, T, false, 0, 0, true, true);
      sp_mark(sp_fc2);
    } else {
      run_htr_k5_linear(moe.fc2_latent, scratch_.moe_normed, out_bf16, T, false, 0, 0);
      sp_mark(sp_fc2);
    }
    ctx_->flush();  // Submit GPU routed MoE + fc2_latent to hardware BEFORE waiting on NPU!
    fullbox_sh_->wait_and_add(fullbox_layer, out_bf16, T);
    sp_mark(sp_shw);
    if (sp_on) {
      double tot = sp_shl + sp_rt + sp_fc1 + sp_plan + sp_fwht + sp_w13 + sp_w2 + sp_comb + sp_fc2 + sp_shw;
      std::printf("[SUBPROF MOE L1 T=4096] tot=%.2fms (x42=%.0fms) | sh_l=%.2f rt=%.2f fc1=%.2f plan=%.2f fwht=%.2f w1w3=%.2f w2=%.2f comb=%.2f fc2=%.2f sh_w=%.2f\n",
                  tot, tot*42.0, sp_shl, sp_rt, sp_fc1, sp_plan, sp_fwht, sp_w13, sp_w2, sp_comb, sp_fc2, sp_shw);
      std::fflush(stdout);
    }
    return;
  } else {
    run_htr_k5_linear(moe.sh_w1, x_bf16, scratch_.moe_sh_g, T, false, 0, did_moe_su3 ? 1 : 0, did_moe_su3);
    run_htr_k5_linear(moe.sh_w3, x_bf16, scratch_.moe_sh_u, T, false, 0, did_moe_su3 ? 2 : 0, did_moe_su3);
    run_situ_and_mul(scratch_.moe_sh_g, scratch_.moe_sh_u, scratch_.moe_sh_act, T * H_MOE);
    run_htr_k5_linear(moe.sh_w2, scratch_.moe_sh_act, out_bf16, T, false);
  }
  sp_mark(sp_shw);
  if (fuse_comb_i8) {
    hrx_buffer_ref_t fc_refs[7] = {
        scratch_.vha_out.ref(), scratch_.topk_w.ref(), moe.latent_norm.ref(),
        moe.fc2_latent.su.ref(), scratch_.xt_f16.ref(), scratch_.xt_ascale.ref(), scratch_.xt_abias.ref()};
    ctx_->dispatch(mod_p16_iu8_, "moe_combine_topk_rmsnorm_fwht128_su_to_i8_k2048",
                   1, static_cast<uint32_t>(T), 1, fc_refs, 7);
    sp_mark(sp_comb);
    run_htr_k5_linear(moe.fc2_latent, scratch_.moe_normed, out_bf16, T, true, 0, 0, true, true);
    sp_mark(sp_fc2);
  } else {
    run_htr_k5_linear(moe.fc2_latent, scratch_.moe_normed, out_bf16, T, true, 0, 0);
    sp_mark(sp_fc2);
  }
  if (sp_on) {
    double tot = sp_shl + sp_rt + sp_fc1 + sp_plan + sp_fwht + sp_w13 + sp_w2 + sp_shw + sp_comb + sp_fc2;
    std::printf("[SUBPROF MOE-GPU L1 T=%d] tot=%.2fms (x42=%.0fms) | rt=%.2f fc1=%.2f plan=%.2f fwht=%.2f w13=%.2f w2=%.2f sh=%.2f comb=%.2f fc2=%.2f\n",
                T, tot, tot*42.0, sp_rt, sp_fc1, sp_plan, sp_fwht, sp_w13, sp_w2, sp_shw, sp_comb, sp_fc2);
    std::fflush(stdout);
  }
}

void Ernie55Engine::run_rmsnorm(const HrxBuffer& x, const HrxBuffer& w, const HrxBuffer& out, int T, int dim) {
  const char* kname = "rmsnorm_bf16_4096";
  if (dim == 512) kname = "rmsnorm_bf16_512";
  else if (dim == 1024) kname = "rmsnorm_bf16_1024";
  else if (dim == 2048) kname = "rmsnorm_bf16_2048";
  uint32_t eps_u32 = f32_bits(1e-6f);
  hrx_buffer_ref_t refs[3] = {x.ref(), w.ref(), out.ref()};
  ctx_->dispatch(mod_glue_, kname, static_cast<uint32_t>(T), 1, 1, refs, 3, &eps_u32, 4);
}

void Ernie55Engine::run_situ_and_mul(const HrxBuffer& gate, const HrxBuffer& up,
                                     const HrxBuffer& out, int n_elems) {
  hrx_buffer_ref_t refs[3] = {gate.ref(), up.ref(), out.ref()};
  ctx_->dispatch(mod_glue_, "situ_and_mul_bf16", static_cast<uint32_t>(n_elems / 2048), 1, 1, refs, 3);
}

void Ernie55Engine::run_argmax_logits(int T) {
  constexpr int32_t V = Ernie55Config::VOCAB_SIZE;
  constexpr int32_t GX = V / 256;
  struct { int32_t v_dim, gx_dim; } a1{V, GX};
  int32_t gx = GX;
  hrx_buffer_ref_t r1[3] = {scratch_.logits_f32.ref(), scratch_.argmax_pv.ref(), scratch_.argmax_pi.ref()};
  hrx_buffer_ref_t r2[3] = {scratch_.argmax_pv.ref(), scratch_.argmax_pi.ref(), scratch_.out_tok.ref()};
  ctx_->dispatch(mod_misc_, "argmax_f32_stage1", GX, static_cast<uint32_t>(T), 1, r1, 3, &a1, sizeof(a1));
  ctx_->dispatch(mod_misc_, "argmax_f32_stage2", static_cast<uint32_t>(T), 1, 1, r2, 3, &gx, 4);
}

void Ernie55Engine::run_lm_head_and_argmax(const HrxBuffer& res_in, int T) {
  run_mhc_head_contract(res_in, scratch_.sub_out, T);
  run_rmsnorm(scratch_.sub_out, weights_.final_norm, scratch_.final_h, T, Ernie55Config::HIDDEN_SIZE);
  run_htr_k5_linear(weights_.lm_head, scratch_.final_h, scratch_.logits_bf16, T, false);
  int32_t v_dim = Ernie55Config::VOCAB_SIZE;
  hrx_buffer_ref_t mrefs[4] = {scratch_.logits_bf16.ref(), weights_.multimax_ranges.ref(),
                               weights_.multimax_ts.ref(), scratch_.logits_f32.ref()};
  ctx_->dispatch(mod_misc_, "bf16_to_f32_multimax", Ernie55Config::VOCAB_SIZE / 512,
                 static_cast<uint32_t>(T), 1, mrefs, 4, &v_dim, 4);
  run_argmax_logits(T);
}


void Ernie55Engine::run_hca_pre_proj(int layer_idx, const HrxBuffer& x_bf16, int T) {
  const auto& hca = weights_.layers[layer_idx].hca;
  // 1) q_c = rmsnorm(q_down(x)), kv_c = rmsnorm(kv_proj(x))
  run_htr_k5_linear(hca.q_down, x_bf16, scratch_.q_c, T, false);
  run_rmsnorm(scratch_.q_c, hca.q_norm, scratch_.q_c, T, Ernie55Config::HCA_Q_LORA_RANK);
  run_htr_k5_linear(hca.kv_proj, x_bf16, scratch_.kv_c, T, false);
  run_rmsnorm(scratch_.kv_c, hca.kv_norm, scratch_.kv_c, T, Ernie55Config::HCA_KV_LORA_RANK);
  // 2) o_gate = gate_proj(q_c) [T, 8192], q = q_up(q_c) [T, 64, 512]
  run_htr_k5_linear(hca.o_gate, scratch_.q_c, scratch_.o_gate, T, false);
  run_htr_k5_linear(hca.q_up, scratch_.q_c, scratch_.q_full, T, false);
  uint32_t eps_u32 = f32_bits(1e-6f);
  {
    static const bool use_p9_qnr = (!std::getenv("HTR_P9") || std::atoi(std::getenv("HTR_P9")) != 0);
    if (use_p9_qnr) {
      struct { uint32_t eps; int32_t sm; } qnr_a{eps_u32, 0};
      hrx_buffer_ref_t qnr_r[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref()};
      ctx_->dispatch(mod_attn_helpers_, "q_rmsnorm_rope_gptj64_bf16_512", 64, static_cast<uint32_t>(T), 1,
                     qnr_r, 3, &qnr_a, sizeof(qnr_a));
    } else {
      hrx_buffer_ref_t qn_ref[1] = {scratch_.q_full.ref()};
      ctx_->dispatch(mod_attn_helpers_, "rmsnorm_noweight_bf16_512", static_cast<uint32_t>(T * 64), 1, 1,
                     qn_ref, 1, &eps_u32, 4);
      struct { int32_t tok_s, head_s, roff, sm; } q_rargs{64 * 512 * 2, 512 * 2, 448 * 2, 0};
      hrx_buffer_ref_t qr_refs[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref()};
      ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 64, static_cast<uint32_t>(T), 1,
                     qr_refs, 3, &q_rargs, sizeof(q_rargs));
    }
  }
  struct { int32_t tok_s, head_s, roff, sm; } k_rargs{512 * 2, 512 * 2, 448 * 2, 0};
  hrx_buffer_ref_t kr_refs[3] = {scratch_.kv_c.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref()};
  ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 1, static_cast<uint32_t>(T), 1,
                 kr_refs, 3, &k_rargs, sizeof(k_rargs));
}

void Ernie55Engine::run_hca_post_proj(int layer_idx, const HrxBuffer& attn_out_bf16,
                                      const HrxBuffer& out_bf16, int T) {
  run_hca_post_proj_w(weights_.layers[layer_idx].hca, attn_out_bf16, out_bf16, T);
}

void Ernie55Engine::run_hca_post_proj_w(const HcaAttnWeights& hca, const HrxBuffer& attn_out_bf16,
                                        const HrxBuffer& out_bf16, int T, int fullbox_layer) {
  static const int cfg_fb_hca_min_t = []() {
    const char* ev = std::getenv("HTR_FB_MIN_T");
    return ev ? std::max(128, std::atoi(ev)) : 128;
  }();
  const bool use_fb_hca = (fullbox_layer >= 0 && fullbox_attn_ && fullbox_attn_->has_hca(fullbox_layer) &&
                           T >= cfg_fb_hca_min_t && cfg_.repack_b128 && has_vha_wmma_ && !ctx_->capturing_graph());
  const bool use_fb_hca_full = (use_fb_hca && !fullbox_attn_->is_lite());
  const bool use_fb_hca_lite = (use_fb_hca && fullbox_attn_->is_lite());
  // 1+2) Fused VHA post-mix + 8-group FWHT-128+su (Bundle P9: 0-ULP, eliminates 256 MiB vha_out round-trip!)
  static const bool use_p9_vha = (!std::getenv("HTR_P9") || std::atoi(std::getenv("HTR_P9")) != 0);
  static const bool use_p18_woa = (!std::getenv("HTR_P18_WOA") || std::atoi(std::getenv("HTR_P18_WOA")) != 0);
  static const bool want_subprof_post = (std::getenv("HTR_SUBPROF") && std::atoi(std::getenv("HTR_SUBPROF")) != 0);
  const bool sp_post = (want_subprof_post && T == 4096 && fullbox_layer == 1);
  double p_t0 = 0, p_vha = 0, p_woa = 0, p_og = 0, p_wob = 0;
  auto p_mark = [&](double& acc) {
    if (!sp_post) return;
    ctx_->sync();
    double now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    acc = now - p_t0;
    p_t0 = now;
  };
  if (sp_post) {
    ctx_->sync();
    p_t0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  if (cfg_.repack_b128 && !use_fb_hca_full && T >= 128 && has_p18_woa8g_ && use_p18_woa) {
    // Bundle P18: Fused VHA-Mix+FWHT-128->int8 (contiguous [8,T,4096]) + Direct INT8 WMMA woa_8g (39.7 TF/s!)
    int32_t t_arg = T;
    hrx_buffer_ref_t vf_refs[6] = {hca.vha_m_bf16.ref(), attn_out_bf16.ref(), hca.woa_su.ref(),
                                   scratch_.vha_out.ref(), scratch_.xt_ascale.ref(), scratch_.xt_abias.ref()};
    ctx_->dispatch(mod_p18_woa8g_, "vha_mix_fwht128_su_8g_wmma_i8", 2, static_cast<uint32_t>((T + 7) / 8), 1,
                   vf_refs, 6, &t_arg, 4);
    p_mark(p_vha);
    struct { int32_t T_d, G, M, K, add; } w8a{T, 8, 1024, 4096, 0};
    hrx_buffer_ref_t w8r[7] = {scratch_.vha_out.ref(), scratch_.xt_ascale.ref(), scratch_.xt_abias.ref(),
                               hca.woa_qw.ref(), hca.woa_scales.ref(), hca.woa_sv.ref(), scratch_.wo_a.ref()};
    ctx_->dispatch(mod_p18_woa8g_, "htr_k5_woa_8g_wmma_iu8_bn256_t128_contig_bf16", 1024 / 256,
                   static_cast<uint32_t>((T + 127) / 128), 8, w8r, 7, &w8a, sizeof(w8a));
    p_mark(p_woa);
  } else if (cfg_.repack_b128) {
    const HrxBuffer* woa_xt = &scratch_.attn_out;
    if (has_vha_wmma_ && use_p9_vha) {
      static const bool use_p15_vha = (!std::getenv("HTR_P15") || std::atoi(std::getenv("HTR_P15")) != 0);
      int32_t t_arg = T;
      hrx_buffer_ref_t vf_refs[4] = {hca.vha_m_bf16.ref(), attn_out_bf16.ref(), hca.woa_su.ref(), scratch_.vha_out.ref()};
      static const bool use_vha_1t = (!std::getenv("HTR_VHA_1T") || std::atoi(std::getenv("HTR_VHA_1T")) != 0);
      if (use_vha_1t && T <= 32) {
        ctx_->dispatch(mod_vha_wmma_, "vha_mix_fwht128_su_8g_wmma_f16_1t", 4, static_cast<uint32_t>(T), 1,
                       vf_refs, 4, &t_arg, 4);
      } else if (has_p15a_ && use_p15_vha && T >= 16) {
        ctx_->dispatch(mod_p15a_, "vha_mix_fwht128_su_8g_wmma_f16_v2", 4, static_cast<uint32_t>((T + 15) / 16), 1,
                       vf_refs, 4, &t_arg, 4);
      } else {
        ctx_->dispatch(mod_vha_wmma_, "vha_mix_fwht128_su_8g_wmma_f16", 4, static_cast<uint32_t>((T + 3) / 4), 1,
                       vf_refs, 4, &t_arg, 4);
      }
      woa_xt = &scratch_.vha_out;
    } else {
      int32_t d_bytes = 512 * 2;
      hrx_buffer_ref_t vrefs[3] = {hca.vha_m_bf16.ref(), attn_out_bf16.ref(), scratch_.vha_out.ref()};
      if (has_vha_wmma_) {
        struct { int32_t T_d, db; } va{T, d_bytes};
        ctx_->dispatch(mod_vha_wmma_, "vha_mix_wmma_bf16", 512 / 64, static_cast<uint32_t>((T + 3) / 4), 1,
                       vrefs, 3, &va, sizeof(va));
      } else {
        ctx_->dispatch(mod_attn_moe_, "vha_mix_bf16", 512 / 64, 8, static_cast<uint32_t>(T),
                       vrefs, 3, &d_bytes, 4);
      }
      struct { int32_t G, N; } f8a{8, 4096};
      hrx_buffer_ref_t f8r[3] = {scratch_.vha_out.ref(), hca.woa_su.ref(), scratch_.attn_out.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_fwht128_su_8g_bf16_to_f16", 4096 / 128, 8, static_cast<uint32_t>(T),
                     f8r, 3, &f8a, sizeof(f8a));
    }
    if (T >= 2 && T <= 8) {
      struct { int32_t T_d, G, M, N, add; } m8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t m8r[5] = {hca.woa_qw.ref(), woa_xt->ref(), hca.woa_scales.ref(),
                                 hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_mt_w32soa4_bf16", 1024 / 128, 8, 1,
                     m8r, 5, &m8a, sizeof(m8a));
    } else if (T >= 9 && T <= 16) {
      struct { int32_t T_d, G, M, K, add; } w8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t w8r[5] = {woa_xt->ref(), hca.woa_qw.ref(), hca.woa_scales.ref(),
                                 hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_wmma_t16_w32soa4_bf16", 1024 / 128,
                     1, 8, w8r, 5, &w8a, sizeof(w8a));
    } else if (T >= 17 && T <= 32) {
      struct { int32_t T_d, G, M, K, add; } w8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t w8r[5] = {woa_xt->ref(), hca.woa_qw.ref(), hca.woa_scales.ref(),
                                 hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_wmma_t32_w32soa4_bf16", 1024 / 128,
                     static_cast<uint32_t>((T + 31) / 32), 8, w8r, 5, &w8a, sizeof(w8a));
    } else if (use_fb_hca_full) {
      // Full-Box Phase 2A: GPU runs groups 0..4 || XDNA2 NPU runs groups 5..7 (in rotated FP16 vha_out basis!)
      fullbox_attn_->launch_hca_woa_npu3(fullbox_layer, *woa_xt, T);
      struct { int32_t T_d, G, M, K, add; } w8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t w8r[5] = {woa_xt->ref(), hca.woa_qw.ref(), hca.woa_scales.ref(),
                                 hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_wmma_bn256_t128_w32soa4_bf16", 1024 / 256,
                     static_cast<uint32_t>((T + 127) / 128), FullBoxAttnOffload::WOA_GPU_GROUPS,
                     w8r, 5, &w8a, sizeof(w8a));
    } else if (T >= 128 && (!std::getenv("HTR_P10") || std::atoi(std::getenv("HTR_P10")) != 0)) {
      struct { int32_t T_d, G, M, K, add; } w8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t w8r[5] = {woa_xt->ref(), hca.woa_qw.ref(), hca.woa_scales.ref(),
                                 hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_wmma_bn256_t128_w32soa4_bf16", 1024 / 256,
                     static_cast<uint32_t>((T + 127) / 128), 8, w8r, 5, &w8a, sizeof(w8a));
    } else if (T >= 65 && (!std::getenv("HTR_T128") || std::atoi(std::getenv("HTR_T128")) != 0)) {
      struct { int32_t T_d, G, M, K, add; } w8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t w8r[5] = {woa_xt->ref(), hca.woa_qw.ref(), hca.woa_scales.ref(),
                                 hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_wmma_t128_w32soa4_bf16", 1024 / 128,
                     static_cast<uint32_t>((T + 127) / 128), 8, w8r, 5, &w8a, sizeof(w8a));
    } else if (T > 32) {
      struct { int32_t T_d, G, M, K, add; } w8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t w8r[5] = {woa_xt->ref(), hca.woa_qw.ref(), hca.woa_scales.ref(),
                                 hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_wmma_w32soa4_bf16", 1024 / 128,
                     static_cast<uint32_t>((T + 63) / 64), 8, w8r, 5, &w8a, sizeof(w8a));
    } else {
      struct { int32_t G, M, N, add; } g8a{8, 1024, 4096, 0};
      hrx_buffer_ref_t g8r[5] = {hca.woa_qw.ref(), woa_xt->ref(), hca.woa_scales.ref(),
                                 hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_w32soa4_bf16", 1024 / 128, 8, static_cast<uint32_t>(T),
                     g8r, 5, &g8a, sizeof(g8a));
    }
  } else {
    int32_t d_bytes = 512 * 2;
    hrx_buffer_ref_t vrefs[3] = {hca.vha_m_bf16.ref(), attn_out_bf16.ref(), scratch_.vha_out.ref()};
    if (has_vha_wmma_) {
      struct { int32_t T_d, db; } va{T, d_bytes};
      ctx_->dispatch(mod_vha_wmma_, "vha_mix_wmma_bf16", 512 / 64, static_cast<uint32_t>((T + 3) / 4), 1,
                     vrefs, 3, &va, sizeof(va));
    } else {
      ctx_->dispatch(mod_attn_moe_, "vha_mix_bf16", 512 / 64, 8, static_cast<uint32_t>(T),
                     vrefs, 3, &d_bytes, 4);
    }
    const HrxBuffer* in_src = &scratch_.vha_out;
    const HrxBuffer* out_dst = &scratch_.wo_a;
    if (T > 1) {
      struct { int32_t a, b, db; } ta{T, 8, 4096 * 2};
      hrx_buffer_ref_t tr[2] = {scratch_.vha_out.ref(), scratch_.wo_a_in_t.ref()};
      ctx_->dispatch(mod_attn_helpers_, "transpose_2d_blk", (4096 * 2) / 2048, 8, static_cast<uint32_t>(T),
                     tr, 2, &ta, sizeof(ta));
      in_src = &scratch_.wo_a_in_t;
      out_dst = &scratch_.wo_a_out_t;
    }
    const size_t qw_g = 64ULL * 256ULL * 40ULL * 4ULL;
    const size_t sc_g = 1024ULL * 2ULL;
    const size_t su_g = 512ULL;
    const size_t sv_g = 128ULL;
    const size_t in_g = size_t(T) * 4096ULL * 2ULL;
    const size_t out_g = size_t(T) * 1024ULL * 2ULL;
    for (int g = 0; g < 8; ++g) {
      hrx_buffer_ref_t x_sl{in_src->handle(), g * in_g, in_g};
      hrx_buffer_ref_t su_sl{hca.woa_su.handle(), g * su_g, su_g};
      int32_t n_arg = 4096;
      hrx_buffer_ref_t pr[3] = {x_sl, su_sl, scratch_.xt_f16.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_fwht128_su_bf16_to_f16", 4096 / 128, static_cast<uint32_t>(T), 1,
                     pr, 3, &n_arg, 4);
      hrx_buffer_ref_t qw_sl{hca.woa_qw.handle(), g * qw_g, qw_g};
      hrx_buffer_ref_t sc_sl{hca.woa_scales.handle(), g * sc_g, sc_g};
      hrx_buffer_ref_t sv_sl{hca.woa_sv.handle(), g * sv_g, sv_g};
      hrx_buffer_ref_t y_sl{out_dst->handle(), g * out_g, out_g};
      if (T >= 16) {
        struct { int32_t T, M, K, add; } wa{T, 1024, 4096, 0};
        hrx_buffer_ref_t wr[5] = {scratch_.xt_f16.ref(), qw_sl, sc_sl, sv_sl, y_sl};
        ctx_->dispatch(mod_k5_prod_, "htr_k5_wmma_prefill_bf16", 1024 / 128,
                       static_cast<uint32_t>((T + 63) / 64), 1, wr, 5, &wa, sizeof(wa));
      } else {
        struct { int32_t M, N, add; } ga{1024, 4096, 0};
        hrx_buffer_ref_t gr[5] = {qw_sl, scratch_.xt_f16.ref(), sc_sl, sv_sl, y_sl};
        ctx_->dispatch(mod_k5_prod_, "htr_k5_gemv_native_bf16", 1024 / 128, static_cast<uint32_t>(T), 1,
                       gr, 5, &ga, sizeof(ga));
      }
    }
    if (T > 1) {
      struct { int32_t a, b, db; } tb{8, T, 1024 * 2};
      hrx_buffer_ref_t tr2[2] = {scratch_.wo_a_out_t.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_attn_helpers_, "transpose_2d_blk", (1024 * 2) / 2048, static_cast<uint32_t>(T), 8,
                     tr2, 2, &tb, sizeof(tb));
    }
  }
  // 3) sigmoid(o_gate) * wo_a -> wo_b [4096, 8192] -> out_bf16
  static const bool use_fb_fused_i8 = (!std::getenv("HTR_FB_FUSED_I8") || std::atoi(std::getenv("HTR_FB_FUSED_I8")) != 0);
  if (use_fb_hca_lite) {
    if (use_fb_fused_i8 && has_p16_iu8_ && cfg_.repack_b128 && T >= 128 &&
        (!std::getenv("HTR_P16_IU8") || std::atoi(std::getenv("HTR_P16_IU8")) != 0)) {
      fullbox_attn_->finish_hca_ogate_sigmul_fwht_i8_lite(
          fullbox_layer, scratch_.wo_a, hca.wo_b.su,
          scratch_.xt_f16, scratch_.xt_ascale, scratch_.xt_abias, T);
      p_mark(p_og);
      run_htr_k5_linear(hca.wo_b, scratch_.wo_a, out_bf16, T, false, 0, 0, true, true);
      p_mark(p_wob);
      if (sp_post) {
        std::printf("  [SUBPROF HCA_POST L1] vha=%.2f woa=%.2f og_f=%.2f wob=%.2f (tot=%.2fms)\n",
                    p_vha, p_woa, p_og, p_wob, p_vha+p_woa+p_og+p_wob);
        std::fflush(stdout);
      }
    } else {
      fullbox_attn_->finish_hca_ogate_sigmul_lite(fullbox_layer, scratch_.wo_a, T);
      run_htr_k5_linear(hca.wo_b, scratch_.wo_a, out_bf16, T, false);
    }
  } else if (use_fb_hca_full) {
    ctx_->flush();  // Submit GPU wo_a(0..4) immediately so GPU & NPU wo_a(5..7) run in parallel!
    fullbox_attn_->finish_hca_woa_and_sigmul_ogate(fullbox_layer, scratch_.wo_a, T);
    static const int cfg_wob_npu = []() {
      const char* ev = std::getenv("HTR_FB_WOB_NPU");
      return ev ? std::max(0, std::min(2048, (std::atoi(ev) / 512) * 512)) : 2048;
    }();
    int T_wob_npu = (T >= 1024) ? std::min(cfg_wob_npu, ((T - 512) / 512) * 512) : 0;
    if (T_wob_npu >= 512) {
      fullbox_attn_->launch_hca_wob_npu(fullbox_layer, scratch_.wo_a, T_wob_npu);
      int T_gpu = T - T_wob_npu;
      hrx_buffer_ref_t x_gpu{scratch_.wo_a.handle(), size_t(T_wob_npu) * 8192ULL * 2ULL,
                             size_t(T_gpu) * 8192ULL * 2ULL};
      hrx_buffer_ref_t o_gpu{out_bf16.handle(), size_t(T_wob_npu) * 4096ULL * 2ULL,
                             size_t(T_gpu) * 4096ULL * 2ULL};
      run_htr_k5_linear_ref(hca.wo_b, x_gpu, o_gpu, T_gpu, false);
      ctx_->flush();  // Submit GPU wo_b immediately so GPU & NPU wo_b run in parallel!
      fullbox_attn_->finish_hca_wob_npu(fullbox_layer, out_bf16, T_wob_npu);
    } else {
      run_htr_k5_linear(hca.wo_b, scratch_.wo_a, out_bf16, T, false);
    }
  } else {
    static const bool use_p12 = (!std::getenv("HTR_P12") || std::atoi(std::getenv("HTR_P12")) != 0);
    static const bool use_p16_iu8 = (!std::getenv("HTR_P16_IU8") || std::atoi(std::getenv("HTR_P16_IU8")) != 0);
    if (has_p16_iu8_ && use_p16_iu8 && cfg_.repack_b128 && T >= 128) {
      hrx_buffer_ref_t sfr[6] = {scratch_.o_gate.ref(), scratch_.wo_a.ref(), hca.wo_b.su.ref(),
                                 scratch_.xt_f16.ref(), scratch_.xt_ascale.ref(), scratch_.xt_abias.ref()};
      ctx_->dispatch(mod_p16_iu8_, "sigmoid_mul_fwht128_su_bf16_to_i8_k8192",
                     1, static_cast<uint32_t>(T), 1, sfr, 6);
      run_htr_k5_linear(hca.wo_b, scratch_.wo_a, out_bf16, T, false, 0, 0, true, true);
    } else if (has_p12_ && use_p12) {
      struct { int32_t T_d, N; } sfa{T, 8192};
      hrx_buffer_ref_t sfr[4] = {scratch_.o_gate.ref(), scratch_.wo_a.ref(), hca.wo_b.su.ref(), scratch_.xt_f16.ref()};
      ctx_->dispatch(mod_p12_, "sigmoid_mul_fwht128_su_bf16_to_f16_w4",
                     8192 / 512, static_cast<uint32_t>((T + 3) / 4), 1, sfr, 4, &sfa, sizeof(sfa));
      run_htr_k5_linear(hca.wo_b, scratch_.wo_a, out_bf16, T, false, 0, 0, true);
    } else {
      hrx_buffer_ref_t srefs[3] = {scratch_.o_gate.ref(), scratch_.wo_a.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_glue_, "sigmoid_mul_bf16", static_cast<uint32_t>((T * 8192) / 2048), 1, 1, srefs, 3);
      run_htr_k5_linear(hca.wo_b, scratch_.wo_a, out_bf16, T, false);
    }
  }
}

void Ernie55Engine::run_dsa_pre_proj(int layer_idx, const HrxBuffer& x_bf16, int T) {
  const auto& dsa = weights_.layers[layer_idx].dsa;
  // 1) q_c = rmsnorm(q_a(x)), kv_lora = bf16_gemv_bf16(x, kv_a_mqa) [T, 576]
  run_htr_k5_linear(dsa.q_a, x_bf16, scratch_.q_c, T, false);
  run_rmsnorm(scratch_.q_c, dsa.q_a_norm, scratch_.q_c, T, 1024);
  hrx_buffer_ref_t kvr[3] = {x_bf16.ref(), dsa.kv_a_mqa.ref(), scratch_.kv_c.ref()};
  static const bool use_bf16_v2_kv = (!std::getenv("HTR_BF16_V2") || std::atoi(std::getenv("HTR_BF16_V2")) != 0);
  static const bool use_e19_wmma_kv = (!std::getenv("HTR_E19_WMMA") || std::atoi(std::getenv("HTR_E19_WMMA")) != 0);
  if (T <= 32 && has_bf16_mt_ && use_e19_wmma_kv) {
    struct { int32_t T_d, m_dim, k_bytes; } kva{T, 576, 4096 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_wmma_t32_bm16_bf16", 576 / 16, 1, 1,
                   kvr, 3, &kva, sizeof(kva));
  } else if (T >= 64 && has_bf16_wmma_v2_ && use_bf16_v2_kv) {
    struct { int32_t T_d, M, K; } wargs{T, 576, 4096};
    ctx_->dispatch(mod_bf16_wmma_v2_, "bf16_wmma_gemm_bm256_bf16", (576 + 255) / 256,
                   static_cast<uint32_t>((T + 63) / 64), 1, kvr, 3, &wargs, sizeof(wargs));
  } else if (T >= 32 && has_bf16_wmma_) {
    struct { int32_t T_d, M, K; } wargs{T, 576, 4096};
    ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", (576 + 63) / 64,
                   static_cast<uint32_t>((T + 127) / 128), 1, kvr, 3, &wargs, sizeof(wargs));
  } else if (T >= 2 && has_bf16_mt_) {
    struct { int32_t T_d, m_dim, k_bytes; } kva{T, 576, 4096 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 576 / 8, static_cast<uint32_t>((T + 7) / 8), 1,
                   kvr, 3, &kva, sizeof(kva));
  } else {
    struct { int32_t m_dim, k_bytes; } kva{576, 4096 * 2};
    ctx_->dispatch(mod_attn_moe_, "bf16_gemv_bf16", 576 / 8, static_cast<uint32_t>(T), 1,
                   kvr, 3, &kva, sizeof(kva));
  }
  // 2) o_gate = gate_proj(q_c) [T, 16384], q = q_b(q_c) [T, 64, 256]
  run_htr_k5_linear(dsa.o_gate, scratch_.q_c, scratch_.o_gate, T, false);
  run_htr_k5_linear(dsa.q_b, scratch_.q_c, scratch_.q_full, T, false);
  // 3) Forward GPT-J RoPE on Q[..., 192:256] and K_pe (kv_c[..., 512:576])
  struct { int32_t tok_s, head_s, roff, sm; } qra{64 * 256 * 2, 256 * 2, 192 * 2, 0};
  hrx_buffer_ref_t qr[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_dsa().ref()};
  ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 64, static_cast<uint32_t>(T), 1, qr, 3, &qra, sizeof(qra));
  struct { int32_t tok_s, head_s, roff, sm; } kra{576 * 2, 576 * 2, 512 * 2, 0};
  hrx_buffer_ref_t kr[3] = {scratch_.kv_c.ref(), scratch_.positions.ref(), kv_.rope_dsa().ref()};
  ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 1, static_cast<uint32_t>(T), 1, kr, 3, &kra, sizeof(kra));
  // 4) Split Q -> q_nope [T*64, 192] + q_pe [T*64, 64]; absorb W_UK -> q_abs_np [T*64, 512]; concat -> q_abs_f16 [T*64, 576]
  hrx_buffer_ref_t sr[3] = {scratch_.q_full.ref(), scratch_.dsa_q_nope.ref(), scratch_.dsa_q_pe.ref()};
  ctx_->dispatch(mod_attn_helpers_, "dsa_split_q_bf16", static_cast<uint32_t>(T * 64), 1, 1, sr, 3);
  hrx_buffer_ref_t dm_r[3] = {scratch_.dsa_q_nope.ref(), dsa.w_uk_bf16.ref(), scratch_.attn_out.ref()};
  if (T >= 16 && has_bf16_wmma_) {
    struct { int32_t T_d, H, M, K; } wargs{T, 64, 512, 192};
    ctx_->dispatch(mod_bf16_wmma_, "dsa_batched_bf16_wmma", (512 + 63) / 64,
                   static_cast<uint32_t>((T + 127) / 128), 64, dm_r, 3, &wargs, sizeof(wargs));
  } else if (T >= 2 && has_bf16_mt_) {
    struct { int32_t T_d, H, M, Kb; } dm_a{T, 64, 512, 192 * 2};
    ctx_->dispatch(mod_bf16_mt_, "dsa_batched_bf16_gemm_t8", 512 / 8, 64, static_cast<uint32_t>((T + 7) / 8),
                   dm_r, 3, &dm_a, sizeof(dm_a));
  } else {
    struct { int32_t H, M, Kb; } dm_a{64, 512, 192 * 2};
    ctx_->dispatch(mod_misc_, "dsa_batched_bf16_gemv", 512 / 8, 64, static_cast<uint32_t>(T),
                   dm_r, 3, &dm_a, sizeof(dm_a));
  }
  hrx_buffer_ref_t cr[3] = {scratch_.attn_out.ref(), scratch_.dsa_q_pe.ref(), scratch_.dsa_q_abs_f16.ref()};
  ctx_->dispatch(mod_attn_helpers_, "dsa_concat_q_abs_f16", static_cast<uint32_t>(T * 64), 1, 1, cr, 3);
}

void Ernie55Engine::run_dsa_post_proj(int layer_idx, const HrxBuffer& attn_abs_bf16,
                                      const HrxBuffer& out_bf16, int T, bool fb_ogate) {
  const auto& dsa = weights_.layers[layer_idx].dsa;
  static const bool want_sp_pp = (std::getenv("HTR_SUBPROF") && std::atoi(std::getenv("HTR_SUBPROF")) != 0);
  static int first_pp_l = -1;
  if (first_pp_l < 0) first_pp_l = layer_idx;
  const bool sp_pp = (want_sp_pp && layer_idx == first_pp_l && T == 4096);
  double p_wuv=0, p_vha=0, p_og=0, p_op=0;
  auto pp_t0 = std::chrono::steady_clock::now();
  if (sp_pp) { ctx_->sync(); pp_t0 = std::chrono::steady_clock::now(); }
  auto pp_mark = [&](double& dst) {
    if (!sp_pp) return;
    ctx_->sync();
    auto now = std::chrono::steady_clock::now();
    dst = std::chrono::duration<double, std::milli>(now - pp_t0).count();
    pp_t0 = now;
  };
  // 1) Absorb W_UV: attn_abs [T, 64, 512] -> attn_out [T, 64, 256]
  hrx_buffer_ref_t dm_r[3] = {attn_abs_bf16.ref(), dsa.w_uv_bf16.ref(), scratch_.attn_out.ref()};
  static const bool use_bf16_v2_wuv = (!std::getenv("HTR_BF16_V2") || std::atoi(std::getenv("HTR_BF16_V2")) != 0);
  if (T >= 64 && has_bf16_wmma_v2_ && use_bf16_v2_wuv) {
    struct { int32_t T_d, H, M, K; } wargs{T, 64, 256, 512};
    ctx_->dispatch(mod_bf16_wmma_v2_, "dsa_batched_bf16_wmma_bm256", (256 + 255) / 256,
                   static_cast<uint32_t>((T + 63) / 64), 64, dm_r, 3, &wargs, sizeof(wargs));
  } else if (T >= 16 && has_bf16_wmma_) {
    struct { int32_t T_d, H, M, K; } wargs{T, 64, 256, 512};
    ctx_->dispatch(mod_bf16_wmma_, "dsa_batched_bf16_wmma", (256 + 63) / 64,
                   static_cast<uint32_t>((T + 127) / 128), 64, dm_r, 3, &wargs, sizeof(wargs));
  } else if (T >= 2 && has_bf16_mt_) {
    struct { int32_t T_d, H, M, Kb; } dm_a{T, 64, 256, 512 * 2};
    ctx_->dispatch(mod_bf16_mt_, "dsa_batched_bf16_gemm_t8", 256 / 8, 64, static_cast<uint32_t>((T + 7) / 8),
                   dm_r, 3, &dm_a, sizeof(dm_a));
  } else {
    struct { int32_t H, M, Kb; } dm_a{64, 256, 512 * 2};
    ctx_->dispatch(mod_misc_, "dsa_batched_bf16_gemv", 256 / 8, 64, static_cast<uint32_t>(T),
                   dm_r, 3, &dm_a, sizeof(dm_a));
  }
  pp_mark(p_wuv);
  // 2) VHA post-mix: [64, 64] @ [T, 64, 256] -> vha_out [T, 64, 256]
  int32_t d_bytes = 256 * 2;
  hrx_buffer_ref_t vrefs[3] = {dsa.vha_m_bf16.ref(), scratch_.attn_out.ref(), scratch_.vha_out.ref()};
  if (has_vha_wmma_) {
    struct { int32_t T_d, db; } va{T, d_bytes};
    ctx_->dispatch(mod_vha_wmma_, "vha_mix_wmma_bf16", 256 / 64, static_cast<uint32_t>((T + 3) / 4), 1,
                   vrefs, 3, &va, sizeof(va));
  } else {
    ctx_->dispatch(mod_attn_moe_, "vha_mix_bf16", 256 / 64, 8, static_cast<uint32_t>(T),
                   vrefs, 3, &d_bytes, 4);
  }
  pp_mark(p_vha);
  // 3) sigmoid(o_gate) * vha_out -> o_proj [4096, 16384] -> out_bf16
  static const bool use_p12 = (!std::getenv("HTR_P12") || std::atoi(std::getenv("HTR_P12")) != 0);
  static const bool use_fb_dsa_fused_i8 = (!std::getenv("HTR_FB_FUSED_I8") || std::atoi(std::getenv("HTR_FB_FUSED_I8")) != 0);
  if (fb_ogate && fullbox_attn_) {
    if (use_fb_dsa_fused_i8 && has_p16_iu8_ && cfg_.repack_b128 && T >= 128 &&
        (!std::getenv("HTR_P16_IU8") || std::atoi(std::getenv("HTR_P16_IU8")) != 0)) {
      fullbox_attn_->finish_dsa_sigmul_ogate_fwht_i8(
          layer_idx, scratch_.vha_out, dsa.o_proj.su,
          scratch_.xt_f16, scratch_.xt_ascale, scratch_.xt_abias, T);
      pp_mark(p_og);
      run_htr_k5_linear(dsa.o_proj, scratch_.vha_out, out_bf16, T, false, 0, 0, true, true);
      pp_mark(p_op);
      if (sp_pp) {
        std::printf("  [SUBPROF DSA_POST L%d] wuv=%.2f vha=%.2f og_f=%.2f oproj=%.2f\n",
                    layer_idx, p_wuv, p_vha, p_og, p_op);
        std::fflush(stdout);
      }
    } else {
      fullbox_attn_->finish_dsa_sigmul_ogate(layer_idx, scratch_.vha_out, T);
      run_htr_k5_linear(dsa.o_proj, scratch_.vha_out, out_bf16, T, false);
    }
  } else if (has_p16_iu8_ && (!std::getenv("HTR_P16_IU8") || std::atoi(std::getenv("HTR_P16_IU8")) != 0) &&
             cfg_.repack_b128 && T >= 128) {
    hrx_buffer_ref_t sfr[6] = {scratch_.o_gate.ref(), scratch_.vha_out.ref(), dsa.o_proj.su.ref(),
                               scratch_.xt_f16.ref(), scratch_.xt_ascale.ref(), scratch_.xt_abias.ref()};
    ctx_->dispatch(mod_p16_iu8_, "sigmoid_mul_fwht128_su_bf16_to_i8_k16384",
                   1, static_cast<uint32_t>(T), 1, sfr, 6);
    run_htr_k5_linear(dsa.o_proj, scratch_.vha_out, out_bf16, T, false, 0, 0, true, true);
  } else if (has_p12_ && use_p12) {
    struct { int32_t T_d, N; } sfa{T, 16384};
    hrx_buffer_ref_t sfr[4] = {scratch_.o_gate.ref(), scratch_.vha_out.ref(), dsa.o_proj.su.ref(), scratch_.xt_f16.ref()};
    ctx_->dispatch(mod_p12_, "sigmoid_mul_fwht128_su_bf16_to_f16_w4",
                   16384 / 512, static_cast<uint32_t>((T + 3) / 4), 1, sfr, 4, &sfa, sizeof(sfa));
    run_htr_k5_linear(dsa.o_proj, scratch_.vha_out, out_bf16, T, false, 0, 0, true);
  } else {
    hrx_buffer_ref_t srefs[3] = {scratch_.o_gate.ref(), scratch_.vha_out.ref(), scratch_.vha_out.ref()};
    ctx_->dispatch(mod_glue_, "sigmoid_mul_bf16", static_cast<uint32_t>((T * 16384) / 2048), 1, 1, srefs, 3);
    run_htr_k5_linear(dsa.o_proj, scratch_.vha_out, out_bf16, T, false);
  }
}


void Ernie55Engine::run_hca_full(int layer_idx, int seq_id, const HrxBuffer& x_bf16,
                                 const HrxBuffer& out_bf16, int T, int start_pos, bool defer_c128) {
  const bool force_dec = (photon_mode_ == 2 || photon_mode_ == 3 || photon_mode_ == 4);
  run_hca_layer(weights_.layers[layer_idx].hca, kv_.hca_layers[layer_idx], seq_id,
                x_bf16, out_bf16, T, start_pos, force_dec, hca_layer_ord_[layer_idx], defer_c128, layer_idx);
}

void Ernie55Engine::run_hca_layer(const HcaAttnWeights& hca, const HcaLayerKv& lkv, int seq_id,
                                  const HrxBuffer& x_bf16, const HrxBuffer& out_bf16,
                                  int T, int start_pos, bool force_decode_path, int hca_idx,
                                  bool defer_c128, int fullbox_layer) {
  const size_t swa_seq_bytes = size_t(kv_.swa_cap) * 584ULL;
  const size_t cmp_seq_bytes = size_t(kv_.max_comp) * 584ULL;
  hrx_buffer_ref_t swa_ref{lkv.swa_kv.handle(), size_t(seq_id) * swa_seq_bytes, swa_seq_bytes};
  hrx_buffer_ref_t cmp_ref{lkv.comp_kv.handle(), size_t(seq_id) * cmp_seq_bytes, cmp_seq_bytes};

  const bool use_dag = (ctx_->capturing_graph() && T <= 64);
  static const bool use_p17_hca = (!std::getenv("HTR_P17_HCA") || std::atoi(std::getenv("HTR_P17_HCA")) != 0);
  const int32_t n_cmp_est = (start_pos + T) >> 7;
  const size_t p17_kv_bytes = size_t(kv_.swa_cap + 1) * 1024ULL + size_t(n_cmp_est + 1) * 1024ULL;
  const bool will_p17_hca = (has_hca_p17_ && use_p17_hca && has_hca_f16_p13_ &&
                             !use_dag && !force_decode_path && T >= 64 &&
                             p17_kv_bytes <= scratch_.vha_out.size());
  uint32_t eps_u32 = f32_bits(1e-6f);
  int32_t do_rope = 1;

  static const bool want_subprof_hca = (std::getenv("HTR_SUBPROF") && std::atoi(std::getenv("HTR_SUBPROF")) != 0);
  const bool sp_hca = (want_subprof_hca && T == 4096 && fullbox_layer == 1);
  double h_t0 = 0, h_cmp_l = 0, h_qd = 0, h_kv = 0, h_qup = 0, h_og_l = 0, h_kvi = 0, h_attn = 0, h_post = 0;
  auto h_mark = [&](double& acc) {
    if (!sp_hca) return;
    ctx_->sync();
    double now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    acc = now - h_t0;
    h_t0 = now;
  };
  if (sp_hca) {
    ctx_->sync();
    h_t0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  static const bool use_e19_fwht_hca = (!std::getenv("HTR_E19_FWHT") || std::atoi(std::getenv("HTR_E19_FWHT")) != 0);
  if (use_dag) {
    const bool hca_dag_c128 = (hca_idx >= 0 && has_c128_idx_ && defer_c128 && T <= Ernie55Scratchpad::C128_MAX_SAVE_T);
    const bool did_hca_dag_su = (use_e19_fwht_hca && has_bf16_mt_ && T <= 32);
    if (did_hca_dag_su) {
      if (hca_dag_c128) run_fwht128_su3(x_bf16, hca.q_down.su, hca.kv_proj.su, hca.comp_wkv.su, 0, 1, 2, T, hca.q_down.N_in);
      else              run_fwht128_su2(x_bf16, hca.q_down.su, hca.kv_proj.su, 0, 1, T, hca.q_down.N_in);
    }
    ctx_->graph_fork_begin();
    run_htr_k5_linear(hca.q_down, x_bf16, scratch_.q_c, T, false, 0, 0, did_hca_dag_su);
    run_rmsnorm(scratch_.q_c, hca.q_norm, scratch_.q_c, T, Ernie55Config::HCA_Q_LORA_RANK);
    if (did_hca_dag_su) run_fwht128_su2(scratch_.q_c, hca.o_gate.su, hca.q_up.su, 0, 3, T, hca.o_gate.N_in);
    ctx_->graph_fork_begin();
    run_htr_k5_linear(hca.o_gate, scratch_.q_c, scratch_.o_gate, T, false, 0, 0, did_hca_dag_su);
    ctx_->graph_fork_branch();
    run_htr_k5_linear(hca.q_up, scratch_.q_c, scratch_.q_full, T, false, 0, 3, did_hca_dag_su);
  {
    static const bool use_p9_qnr = (!std::getenv("HTR_P9") || std::atoi(std::getenv("HTR_P9")) != 0);
    if (use_p9_qnr) {
      struct { uint32_t eps; int32_t sm; } qnr_a{eps_u32, 0};
      hrx_buffer_ref_t qnr_r[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref()};
      ctx_->dispatch(mod_attn_helpers_, "q_rmsnorm_rope_gptj64_bf16_512", 64, static_cast<uint32_t>(T), 1,
                     qnr_r, 3, &qnr_a, sizeof(qnr_a));
    } else {
      hrx_buffer_ref_t qn_ref[1] = {scratch_.q_full.ref()};
      ctx_->dispatch(mod_attn_helpers_, "rmsnorm_noweight_bf16_512", static_cast<uint32_t>(T * 64), 1, 1,
                     qn_ref, 1, &eps_u32, 4);
      struct { int32_t tok_s, head_s, roff, sm; } q_rargs{64 * 512 * 2, 512 * 2, 448 * 2, 0};
      hrx_buffer_ref_t qr_refs[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref()};
      ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 64, static_cast<uint32_t>(T), 1,
                     qr_refs, 3, &q_rargs, sizeof(q_rargs));
    }
  }
    ctx_->graph_fork_join();
    ctx_->graph_fork_branch();
    run_htr_k5_linear(hca.kv_proj, x_bf16, scratch_.kv_c, T, false, 0, 1, did_hca_dag_su);
    run_rmsnorm(scratch_.kv_c, hca.kv_norm, scratch_.kv_c, T, Ernie55Config::HCA_KV_LORA_RANK);
    hrx_buffer_ref_t irefs[5] = {scratch_.kv_c.ref(), scratch_.swa_slots.ref(), scratch_.positions.ref(),
                                 kv_.rope_hca_cs.ref(), swa_ref};
    ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0", static_cast<uint32_t>(T), 1, 1,
                   irefs, 5, &do_rope, 4);
    if (hca_dag_c128) {
      ctx_->graph_fork_branch();
      const size_t layer_save_bytes = size_t(Ernie55Scratchpad::C128_MAX_SAVE_T) * 512ULL * 2ULL;
      hrx_buffer_ref_t kv_sv{scratch_.c128_kv_save.handle(),   size_t(hca_idx) * layer_save_bytes, size_t(T) * 512ULL * 2ULL};
      hrx_buffer_ref_t gt_sv{scratch_.c128_gate_save.handle(), size_t(hca_idx) * layer_save_bytes, size_t(T) * 512ULL * 2ULL};
      run_htr_k5_linear_ref(hca.comp_wkv, x_bf16.ref(), kv_sv, T, false, 0, 2, did_hca_dag_su);
      run_htr_k5_linear_ref(hca.comp_wgate, x_bf16.ref(), gt_sv, T, false, 0, 2);
    }
    ctx_->graph_fork_join();
  } else {
  static const int cfg_fb_hca_pre_min_t = []() {
    const char* ev = std::getenv("HTR_FB_MIN_T");
    return ev ? std::max(128, std::atoi(ev)) : 128;
  }();
  const bool use_fb_hca = (fullbox_layer >= 0 && fullbox_attn_ && fullbox_attn_->has_hca(fullbox_layer) &&
                           T >= cfg_fb_hca_pre_min_t && cfg_.repack_b128 && has_vha_wmma_ && !force_decode_path &&
                           !ctx_->capturing_graph());
  const bool fb_do_comp = (use_fb_hca && hca_idx >= 0 && has_c128_idx_ && !defer_c128);
  if (use_fb_hca && fullbox_attn_->is_lite() && !fullbox_attn_->has_qup()) {
    // Lite Full-Box: NPU runs comp behind GPU q_down+kv_proj+q_up(P16), then NPU runs o_gate behind hca_prefill+P18 woa_8g!
    if (fb_do_comp) fullbox_attn_->launch_hca_comp(fullbox_layer, x_bf16, T);
    h_mark(h_cmp_l);
    run_htr_k5_linear(hca.q_down, x_bf16, scratch_.q_c, T, false);
    run_rmsnorm(scratch_.q_c, hca.q_norm, scratch_.q_c, T, Ernie55Config::HCA_Q_LORA_RANK);
    h_mark(h_qd);
    run_htr_k5_linear(hca.kv_proj, x_bf16, scratch_.kv_c, T, false);
    run_rmsnorm(scratch_.kv_c, hca.kv_norm, scratch_.kv_c, T, Ernie55Config::HCA_KV_LORA_RANK);
    h_mark(h_kv);
    run_htr_k5_linear(hca.q_up, scratch_.q_c, scratch_.q_full, T, false);
    h_mark(h_qup);
    ctx_->flush();
    fullbox_attn_->finish_hca_comp_and_launch_ogate_lite(
        fullbox_layer, scratch_.q_c, scratch_.comp_kv_in, scratch_.comp_gate_in, T, fb_do_comp);
    h_mark(h_og_l);
  } else if (use_fb_hca) {
    // 1a) Launch 100% NPU comp_wkv+comp_wgate asynchronously behind q_down+kv_proj+q_up!
    if (fb_do_comp) fullbox_attn_->launch_hca_comp(fullbox_layer, x_bf16, T);
    run_htr_k5_linear(hca.q_down, x_bf16, scratch_.q_c, T, false);
    run_rmsnorm(scratch_.q_c, hca.q_norm, scratch_.q_c, T, Ernie55Config::HCA_Q_LORA_RANK);

    static const int cfg_qup_npu = []() {
      const char* ev = std::getenv("HTR_FB_QUP_NPU");
      return ev ? std::max(0, std::min(2048, (std::atoi(ev) / 512) * 512)) : 1536;
    }();
    int T_qup_npu = (T >= 1024) ? std::min(cfg_qup_npu, ((T - 512) / 512) * 512) : 0;
    // Pack q_c ONCE -> launches q_up[0..T_qup_npu) on NPU (and caches d_lhs_1024_ for o_gate!)
    fullbox_attn_->launch_hca_qup_npu(fullbox_layer, scratch_.q_c, T, T_qup_npu);

    // Concurrently on GPU: kv_proj + kv_norm + q_up[T_qup_npu..T)
    run_htr_k5_linear(hca.kv_proj, x_bf16, scratch_.kv_c, T, false);
    run_rmsnorm(scratch_.kv_c, hca.kv_norm, scratch_.kv_c, T, Ernie55Config::HCA_KV_LORA_RANK);
    if (T_qup_npu > 0) {
      int T_gpu = T - T_qup_npu;
      hrx_buffer_ref_t x_gpu{scratch_.q_c.handle(), size_t(T_qup_npu) * 1024ULL * 2ULL,
                             size_t(T_gpu) * 1024ULL * 2ULL};
      hrx_buffer_ref_t o_gpu{scratch_.q_full.handle(), size_t(T_qup_npu) * 32768ULL * 2ULL,
                             size_t(T_gpu) * 32768ULL * 2ULL};
      run_htr_k5_linear_ref(hca.q_up, x_gpu, o_gpu, T_gpu, false);
    } else {
      run_htr_k5_linear(hca.q_up, scratch_.q_c, scratch_.q_full, T, false);
    }
    ctx_->flush();  // Submit GPU kv_proj + q_up immediately so GPU & NPU run in parallel!
    // Join comp + q_up_npu via HW semaphore, immediately launch 100% NPU o_gate behind FlashAttn+VHA!
    fullbox_attn_->finish_hca_qup_and_comp_launch_ogate(
        fullbox_layer, scratch_.q_full, scratch_.comp_kv_in, scratch_.comp_gate_in, T, T_qup_npu, fb_do_comp);
  } else {
  // 1) Pre-projections: q_c, kv_c, o_gate, q_full + per-head Q-RMSNorm + forward GPT-J RoPE on Q
  const bool did_hca_su = (use_e19_fwht_hca && has_bf16_mt_ && T <= 32);
  if (did_hca_su) {
    if (hca_idx >= 0 && has_c128_idx_)
      run_fwht128_su4(x_bf16, hca.q_down.su, hca.kv_proj.su, hca.comp_wkv.su, hca.comp_wgate.su, 0, 1, 2, 3, T, hca.q_down.N_in);
    else
      run_fwht128_su2(x_bf16, hca.q_down.su, hca.kv_proj.su, 0, 1, T, hca.q_down.N_in);
    run_htr_k5_linear(hca.q_down, x_bf16, scratch_.q_c, T, false, 0, 0, true);
    run_rmsnorm(scratch_.q_c, hca.q_norm, scratch_.q_c, T, Ernie55Config::HCA_Q_LORA_RANK);
    run_htr_k5_linear(hca.kv_proj, x_bf16, scratch_.kv_c, T, false, 0, 1, true);
    run_rmsnorm(scratch_.kv_c, hca.kv_norm, scratch_.kv_c, T, Ernie55Config::HCA_KV_LORA_RANK);
    run_fwht128_su2(scratch_.q_c, hca.o_gate.su, hca.q_up.su, 0, 1, T, hca.o_gate.N_in);
    run_htr_k5_linear(hca.o_gate, scratch_.q_c, scratch_.o_gate, T, false, 0, 0, true);
    run_htr_k5_linear(hca.q_up, scratch_.q_c, scratch_.q_full, T, false, 0, 1, true);
  } else {
    run_htr_k5_linear(hca.q_down, x_bf16, scratch_.q_c, T, false);
    run_rmsnorm(scratch_.q_c, hca.q_norm, scratch_.q_c, T, Ernie55Config::HCA_Q_LORA_RANK);
    run_htr_k5_linear(hca.kv_proj, x_bf16, scratch_.kv_c, T, false);
    run_rmsnorm(scratch_.kv_c, hca.kv_norm, scratch_.kv_c, T, Ernie55Config::HCA_KV_LORA_RANK);
    run_htr_k5_linear(hca.o_gate, scratch_.q_c, scratch_.o_gate, T, false);
    run_htr_k5_linear(hca.q_up, scratch_.q_c, scratch_.q_full, T, false);
  }
  }

  if (!will_p17_hca) {
    static const bool use_p9_qnr = (!std::getenv("HTR_P9") || std::atoi(std::getenv("HTR_P9")) != 0);
    if (use_p9_qnr) {
      struct { uint32_t eps; int32_t sm; } qnr_a{eps_u32, 0};
      hrx_buffer_ref_t qnr_r[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref()};
      ctx_->dispatch(mod_attn_helpers_, "q_rmsnorm_rope_gptj64_bf16_512", 64, static_cast<uint32_t>(T), 1,
                     qnr_r, 3, &qnr_a, sizeof(qnr_a));
    } else {
      hrx_buffer_ref_t qn_ref[1] = {scratch_.q_full.ref()};
      ctx_->dispatch(mod_attn_helpers_, "rmsnorm_noweight_bf16_512", static_cast<uint32_t>(T * 64), 1, 1,
                     qn_ref, 1, &eps_u32, 4);
      struct { int32_t tok_s, head_s, roff, sm; } q_rargs{64 * 512 * 2, 512 * 2, 448 * 2, 0};
      hrx_buffer_ref_t qr_refs[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref()};
      ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 64, static_cast<uint32_t>(T), 1,
                     qr_refs, 3, &q_rargs, sizeof(q_rargs));
    }
  }

  // 2) Insert KV into 584 B/slot fp8_ds_mla SWA cache (fuses forward GPT-J RoPE with do_rope=1!)
  hrx_buffer_ref_t irefs[5] = {scratch_.kv_c.ref(), scratch_.swa_slots.ref(), scratch_.positions.ref(),
                               kv_.rope_hca_cs.ref(), swa_ref};
  ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0", static_cast<uint32_t>(T), 1, 1,
                 irefs, 5, &do_rope, 4);

  // 2b) HCA c128 Gated-Softmax Compressor (target HCA layers only; SWA-only draft passes hca_idx == -1)
  if (hca_idx >= 0 && has_c128_idx_ && (photon_mode_ == 3 || photon_mode_ == 4)) {
    // Stage 2c PHOTON-DSA island refresh: leave c128 comp_kv & accumulators untouched!
  } else if (hca_idx >= 0 && has_c128_idx_ && photon_mode_ == 2) {
    const int deep_slot = ErniePhotonAdapter::deep_hca_slot_for_s1(fullbox_layer, photon_s1_layers_);
    const int BC = 128 / std::max(1, photon_c_);
    if (deep_slot >= 0 && (T % BC) == 0 && T >= BC) {
      const int num_chunks = T / BC;
      run_htr_k5_linear(hca.comp_wkv, x_bf16, scratch_.comp_kv_in, T, false);
      run_htr_k5_linear(hca.comp_wgate, x_bf16, scratch_.comp_gate_in, T, false);
      ctx_->sync();
      std::vector<uint16_t> h_kv(size_t(T) * 512ULL), h_gt(size_t(T) * 512ULL);
      std::vector<float> h_ape(128ULL * 512ULL);
      std::vector<uint16_t> h_nrm(512ULL);
      ctx_->copy_d2h(scratch_.comp_kv_in, 0, h_kv.data(), h_kv.size() * 2ULL);
      ctx_->copy_d2h(scratch_.comp_gate_in, 0, h_gt.data(), h_gt.size() * 2ULL);
      ctx_->copy_d2h(hca.comp_ape, 0, h_ape.data(), h_ape.size() * 4ULL);
      ctx_->copy_d2h(hca.comp_norm, 0, h_nrm.data(), h_nrm.size() * 2ULL);
      std::vector<uint16_t> coarse_out(size_t(num_chunks) * 512ULL);
      ErniePhotonAdapter::hca_c128_coarse_pool(h_kv.data(), h_gt.data(), h_ape.data(), h_nrm.data(),
                                               num_chunks, photon_c_, coarse_out.data());
      if (photon_tdoc_) {
        const size_t blk_off = static_cast<size_t>(photon_chunk_tok_off_ / 128) * 512ULL;
        std::memcpy(photon_tdoc_->hca_coarse[static_cast<size_t>(deep_slot)].data() + blk_off,
                    coarse_out.data(), coarse_out.size() * 2ULL);
      }
      if ((!photon_tdoc_ || photon_rollout_write_) && photon_ && photon_->loaded() && photon_hblk_) {
        std::vector<uint16_t> adapted(size_t(num_chunks) * 512ULL);
        photon_->apply_hca_c128_adapter(deep_slot, coarse_out.data(), photon_hblk_, num_chunks, adapted.data());
        ctx_->copy_h2d(adapted.data(), scratch_.comp_out, 0, adapted.size() * 2ULL);
        hrx_buffer_ref_t cirefs[5] = {scratch_.comp_out.ref(), scratch_.comp_prefill_slots.ref(),
                                      scratch_.comp_prefill_slots.ref(), kv_.rope_comp_cs.ref(), cmp_ref};
        ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0",
                       static_cast<uint32_t>(num_chunks), 1, 1, cirefs, 5, &do_rope, 4);
      }
    }
  } else if (hca_idx >= 0 && has_c128_idx_) {
    const size_t st_seq_bytes = 512ULL * 4ULL;
    hrx_buffer_ref_t num_ref{lkv.comp_accum.handle(), size_t(seq_id) * st_seq_bytes, st_seq_bytes};
    hrx_buffer_ref_t den_ref{lkv.comp_gate.handle(),  size_t(seq_id) * st_seq_bytes, st_seq_bytes};
    hrx_buffer_ref_t max_ref{lkv.comp_max.handle(),   size_t(seq_id) * st_seq_bytes, st_seq_bytes};
    const bool did_c128_pre = (!use_fb_hca && use_e19_fwht_hca && has_bf16_mt_ && T <= 32);
    if (defer_c128 && T <= Ernie55Scratchpad::C128_MAX_SAVE_T) {
      const size_t layer_save_bytes = size_t(Ernie55Scratchpad::C128_MAX_SAVE_T) * 512ULL * 2ULL;
      hrx_buffer_ref_t kv_sv{scratch_.c128_kv_save.handle(),   size_t(hca_idx) * layer_save_bytes, size_t(T) * 512ULL * 2ULL};
      hrx_buffer_ref_t gt_sv{scratch_.c128_gate_save.handle(), size_t(hca_idx) * layer_save_bytes, size_t(T) * 512ULL * 2ULL};
      run_htr_k5_linear_ref(hca.comp_wkv, x_bf16.ref(), kv_sv, T, false, 0, did_c128_pre ? 2 : 0, did_c128_pre);
      run_htr_k5_linear_ref(hca.comp_wgate, x_bf16.ref(), gt_sv, T, false, 0, did_c128_pre ? 3 : 0, did_c128_pre);
    } else {
      if (!fb_do_comp) {
        run_htr_k5_linear(hca.comp_wkv, x_bf16, scratch_.comp_kv_in, T, false, 0, did_c128_pre ? 2 : 0, did_c128_pre);
        run_htr_k5_linear(hca.comp_wgate, x_bf16, scratch_.comp_gate_in, T, false, 0, did_c128_pre ? 3 : 0, did_c128_pre);
      }
      if (!force_decode_path && (start_pos & 127) == 0 && T >= 128) {
        const int num_chunks = T / 128;
        const int full_T = num_chunks * 128;
        const int rem_T = T - full_T;
        hrx_buffer_ref_t cprefs[5] = {scratch_.comp_kv_in.ref(), scratch_.comp_gate_in.ref(),
                                      hca.comp_ape.ref(), hca.comp_norm.ref(), scratch_.comp_out.ref()};
        ctx_->dispatch(mod_c128_idx_, "hca_c128_compress_prefill_bf16",
                       static_cast<uint32_t>(num_chunks), 1, 1, cprefs, 5, &eps_u32, 4);
        if (photon_mode_ == 1 && photon_tdoc_) {
          const int deep_slot = ErniePhotonAdapter::deep_hca_slot_for_s1(fullbox_layer, photon_s1_layers_);
          if (deep_slot >= 0) {
            ctx_->sync();
            const size_t blk_off = static_cast<size_t>(photon_chunk_tok_off_ / 128) * 512ULL;
            ctx_->copy_d2h(scratch_.comp_out, 0,
                           photon_tdoc_->hca_teacher[static_cast<size_t>(deep_slot)].data() + blk_off,
                           static_cast<size_t>(num_chunks) * 512ULL * 2ULL);
          }
        }
        hrx_buffer_ref_t cirefs[5] = {scratch_.comp_out.ref(), scratch_.comp_prefill_slots.ref(),
                                      scratch_.comp_prefill_slots.ref(), kv_.rope_comp_cs.ref(), cmp_ref};
        ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0",
                       static_cast<uint32_t>(num_chunks), 1, 1, cirefs, 5, &do_rope, 4);
        if (rem_T > 0) {
          hrx_buffer_ref_t rkv{scratch_.comp_kv_in.handle(), size_t(full_T) * 512ULL * 2ULL, size_t(rem_T) * 512ULL * 2ULL};
          hrx_buffer_ref_t rgt{scratch_.comp_gate_in.handle(), size_t(full_T) * 512ULL * 2ULL, size_t(rem_T) * 512ULL * 2ULL};
          struct { int32_t t_len, sp; uint32_t eps; } cdargs{rem_T, start_pos + full_T, eps_u32};
          hrx_buffer_ref_t cdrefs[9] = {rkv, rgt, hca.comp_ape.ref(), hca.comp_norm.ref(),
                                        num_ref, den_ref, max_ref, scratch_.comp_out.ref(), scratch_.comp_emit_slots.ref()};
          ctx_->dispatch(mod_c128_idx_, "hca_c128_compress_decode_step_bf16", 1, 1, 1, cdrefs, 9, &cdargs, sizeof(cdargs));
        }
      } else {
        struct { int32_t t_len, sp; uint32_t eps; } cdargs{T, start_pos, eps_u32};
        hrx_buffer_ref_t cdrefs[9] = {scratch_.comp_kv_in.ref(), scratch_.comp_gate_in.ref(),
                                      hca.comp_ape.ref(), hca.comp_norm.ref(),
                                      num_ref, den_ref, max_ref, scratch_.comp_out.ref(), scratch_.comp_emit_slots.ref()};
        ctx_->dispatch(mod_c128_idx_, "hca_c128_compress_decode_step_bf16", 1, 1, 1, cdrefs, 9, &cdargs, sizeof(cdargs));
        hrx_buffer_ref_t cirefs[5] = {scratch_.comp_out.ref(), scratch_.comp_emit_slots.ref(),
                                      scratch_.comp_emit_slots.ref(), kv_.rope_comp_cs.ref(), cmp_ref};
        ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0", static_cast<uint32_t>(T), 1, 1, cirefs, 5, &do_rope, 4);
      }
    }
  }

  }  // end if (!use_dag)

  h_mark(h_kvi);
  // 3) HCA Core Attention + attn_sink + fused Inverse GPT-J RoPE -> attn_out [T, 64, 512]
  const uint32_t hca_scale_u32 = f32_bits(1.0f / 22.627416997969522f);  // 1/sqrt(512)
  const int32_t swa_mask = kv_.swa_cap - 1;  // 255
  if (T >= 16 && !force_decode_path && !ctx_->capturing_graph()) {
    struct { int32_t T_dim, pos_start, swa_mask; uint32_t scale_u32; int32_t do_inv_rope; } pargs{
        T, start_pos, swa_mask, hca_scale_u32, 1};
    static const bool use_p13_hca = (!std::getenv("HTR_P13") || std::atoi(std::getenv("HTR_P13")) != 0);
    const int32_t k_lo = std::max(0, start_pos - 127);
    const int32_t n_swa = std::min(kv_.swa_cap, (start_pos + T) - k_lo);
    const int32_t n_cmp = (start_pos + T) >> 7;
    const size_t swa_bf16_bytes = size_t(kv_.swa_cap + 1) * 1024ULL;
    const size_t cmp_bf16_bytes = size_t(n_cmp + 1) * 1024ULL;
    if (has_hca_f16_p13_ && use_p13_hca && T >= 64 &&
        (swa_bf16_bytes + cmp_bf16_bytes) <= scratch_.vha_out.size()) {
      hrx_buffer_ref_t swa_bf16{scratch_.vha_out.handle(), 0ULL, swa_bf16_bytes};
      hrx_buffer_ref_t cmp_bf16{scratch_.vha_out.handle(), swa_bf16_bytes, cmp_bf16_bytes};
      struct { int32_t k_lo, n_slots, mask, sent; } dq_swa{k_lo, n_swa, swa_mask, kv_.swa_cap};
      struct { int32_t k_lo, n_slots, mask, sent; } dq_cmp{0, n_cmp, 0x7FFFFFFF, n_cmp};
      hrx_buffer_ref_t dq_sr[2] = {swa_ref, swa_bf16};
      hrx_buffer_ref_t dq_cr[2] = {cmp_ref, cmp_bf16};
      ctx_->dispatch(mod_hca_f16_p13_, "hca_kv_dequant_fp8_to_bf16",
                     static_cast<uint32_t>((n_swa + 1 + 3) / 4), 1, 1, dq_sr, 2, &dq_swa, sizeof(dq_swa));
      ctx_->dispatch(mod_hca_f16_p13_, "hca_kv_dequant_fp8_to_bf16",
                     static_cast<uint32_t>((n_cmp + 1 + 3) / 4), 1, 1, dq_cr, 2, &dq_cmp, sizeof(dq_cmp));
      hrx_buffer_ref_t prefs[7] = {scratch_.q_full.ref(), swa_bf16, cmp_bf16, hca.attn_sink.ref(),
                                   scratch_.positions.ref(), kv_.rope_hca_cs.ref(), scratch_.attn_out.ref()};
      if (will_p17_hca) {
        static const bool use_p31_hca = (!std::getenv("HTR_P31_HCA") || std::atoi(std::getenv("HTR_P31_HCA")) != 0);
        struct { int32_t T_dim, pos_start, swa_mask; uint32_t scale_u32; int32_t do_inv_rope, do_qnorm_rope; } p17a{
            T, start_pos, swa_mask, hca_scale_u32, 1, 1};
        if (has_hca_v24_ && use_e24_hca_ && use_p31_hca) {
          ctx_->dispatch(mod_hca_v24_, "hca_prefill_v24_c2_bf16", static_cast<uint32_t>(T), 1, 1,
                         prefs, 7, &p17a, sizeof(p17a));
        } else if (has_hca_p31_ && use_p31_hca) {
          ctx_->dispatch(mod_hca_p31_, "hca_prefill_64h_1t_bk32_bf16", static_cast<uint32_t>(T), 1, 1,
                         prefs, 7, &p17a, sizeof(p17a));
        } else {
          ctx_->dispatch(mod_hca_p17_, "hca_prefill_64h_1t_bf16", static_cast<uint32_t>(T), 1, 1,
                         prefs, 7, &p17a, sizeof(p17a));
        }
      } else {
        ctx_->dispatch(mod_hca_f16_p13_, "hca_prefill_bf16_wmma_4h_bf16", static_cast<uint32_t>((T + 15) / 16), 16, 1,
                       prefs, 7, &pargs, sizeof(pargs));
      }
    } else {
      hrx_buffer_ref_t prefs[7] = {scratch_.q_full.ref(), swa_ref, cmp_ref, hca.attn_sink.ref(),
                                   scratch_.positions.ref(), kv_.rope_hca_cs.ref(), scratch_.attn_out.ref()};
      ctx_->dispatch(mod_hca_prod_, "hca_prefill_wmma_4h_bf16", static_cast<uint32_t>((T + 15) / 16), 16, 1,
                     prefs, 7, &pargs, sizeof(pargs));
    }
  } else {
    static const bool use_e21_hca = (!std::getenv("HTR_E21_HCA_S1") || std::atoi(std::getenv("HTR_E21_HCA_S1")) != 0);
    if (has_hca_s1_v21_ && use_e21_hca && ((T >= 12 && T <= 64) || photon_mode_ == 2 || photon_mode_ == 3 || photon_mode_ == 4)) {
      struct { int32_t swa_mask; uint32_t scale_u32; int32_t do_inv_rope; } s1a{swa_mask, hca_scale_u32, 1};
      hrx_buffer_ref_t s1refs[10] = {scratch_.q_full.ref(), swa_ref, cmp_ref,
                                     scratch_.swa_beg.ref(), scratch_.swa_len.ref(), scratch_.comp_len.ref(),
                                     hca.attn_sink.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref(),
                                     scratch_.attn_out.ref()};
      ctx_->dispatch(mod_hca_s1_v21_, "hca_decode_fp8_s1_bf16", static_cast<uint32_t>(T), 4, 1,
                     s1refs, 10, &s1a, sizeof(s1a));
    } else {
      const int32_t S_SHIFT = (T == 1) ? 3 : ((has_hca_s1_v21_ && use_e21_hca && T >= 6) ? 1 : 2);
      const int32_t S_VAL = 1 << S_SHIFT;
      struct { int32_t swa_mask, s_shift; uint32_t scale_u32; } dargs{swa_mask, S_SHIFT, hca_scale_u32};
      hrx_buffer_ref_t drefs[9] = {scratch_.q_full.ref(), swa_ref, cmp_ref,
                                   scratch_.swa_beg.ref(), scratch_.swa_len.ref(), scratch_.comp_len.ref(),
                                   scratch_.attn_part_o.ref(), scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref()};
      if (has_hca_s1_v21_ && use_e21_hca) {
        ctx_->dispatch(mod_hca_s1_v21_, "hca_decode_fp8_partial_v21", static_cast<uint32_t>(T), 4, S_VAL,
                       drefs, 9, &dargs, sizeof(dargs));
      } else {
        ctx_->dispatch(mod_hca_prod_, "hca_decode_fp8_partial", static_cast<uint32_t>(T), 4, S_VAL,
                       drefs, 9, &dargs, sizeof(dargs));
      }
      struct { int32_t S, do_inv_rope; } rargs{S_VAL, 1};
      hrx_buffer_ref_t rrefs[7] = {scratch_.attn_part_o.ref(), scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref(),
                                   hca.attn_sink.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref(),
                                   scratch_.attn_out.ref()};
      ctx_->dispatch(mod_hca_prod_, "hca_decode_split_reduce_bf16", static_cast<uint32_t>(T), 64, 1,
                     rrefs, 7, &rargs, sizeof(rargs));
    }
  }

  h_mark(h_attn);
  // 4) Post-projections: VHA -> 8-group wo_a -> sigmoid(o_gate) * wo_a -> wo_b
  run_hca_post_proj_w(hca, scratch_.attn_out, out_bf16, T, force_decode_path ? -1 : fullbox_layer);
  h_mark(h_post);
  if (sp_hca) {
    double tot = h_cmp_l + h_qd + h_kv + h_qup + h_og_l + h_kvi + h_attn + h_post;
    std::printf("[SUBPROF HCA L1 T=4096 pos=%d] tot=%.2fms (x37=%.0fms) | cmp_l=%.2f qd=%.2f kv=%.2f qup=%.2f og_l=%.2f kvi+c128=%.2f attn=%.2f post=%.2f\n",
                start_pos, tot, tot*37.0, h_cmp_l, h_qd, h_kv, h_qup, h_og_l, h_kvi, h_attn, h_post);
    std::fflush(stdout);
  }
}

void Ernie55Engine::commit_c128_tokens(int seq_id, int start_pos, int tok_off, int count) {
  if (!has_c128_idx_ || count <= 0) return;
  const uint32_t eps_u32 = f32_bits(1e-6f);
  const int32_t do_rope = 1;
  const size_t st_seq_bytes = 512ULL * 4ULL;
  const size_t cmp_seq_bytes = size_t(kv_.max_comp) * 584ULL;
  const size_t layer_save_bytes = size_t(Ernie55Scratchpad::C128_MAX_SAVE_T) * 512ULL * 2ULL;
  const size_t tok_bytes = 512ULL * 2ULL;
  for (int hca_idx = 0; hca_idx < static_cast<int>(hca_layer_ids_.size()); ++hca_idx) {
    const int l = hca_layer_ids_[hca_idx];
    if (l >= static_cast<int>(weights_.layers.size())) break;
    const auto& hca = weights_.layers[l].hca;
    const auto& lkv = kv_.hca_layers[l];
    hrx_buffer_ref_t kv_sv{scratch_.c128_kv_save.handle(),
                           size_t(hca_idx) * layer_save_bytes + size_t(tok_off) * tok_bytes,
                           size_t(count) * tok_bytes};
    hrx_buffer_ref_t gt_sv{scratch_.c128_gate_save.handle(),
                           size_t(hca_idx) * layer_save_bytes + size_t(tok_off) * tok_bytes,
                           size_t(count) * tok_bytes};
    hrx_buffer_ref_t num_ref{lkv.comp_accum.handle(), size_t(seq_id) * st_seq_bytes, st_seq_bytes};
    hrx_buffer_ref_t den_ref{lkv.comp_gate.handle(),  size_t(seq_id) * st_seq_bytes, st_seq_bytes};
    hrx_buffer_ref_t max_ref{lkv.comp_max.handle(),   size_t(seq_id) * st_seq_bytes, st_seq_bytes};
    hrx_buffer_ref_t cmp_ref{lkv.comp_kv.handle(),    size_t(seq_id) * cmp_seq_bytes, cmp_seq_bytes};
    struct { int32_t t_len, sp; uint32_t eps; } cdargs{count, start_pos, eps_u32};
    hrx_buffer_ref_t cdrefs[9] = {kv_sv, gt_sv, hca.comp_ape.ref(), hca.comp_norm.ref(),
                                  num_ref, den_ref, max_ref, scratch_.comp_out.ref(), scratch_.comp_emit_slots.ref()};
    ctx_->dispatch(mod_c128_idx_, "hca_c128_compress_decode_step_bf16", 1, 1, 1, cdrefs, 9, &cdargs, sizeof(cdargs));
    hrx_buffer_ref_t cirefs[5] = {scratch_.comp_out.ref(), scratch_.comp_emit_slots.ref(),
                                  scratch_.comp_emit_slots.ref(), kv_.rope_comp_cs.ref(), cmp_ref};
    ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0", static_cast<uint32_t>(count), 1, 1, cirefs, 5, &do_rope, 4);
  }
}

void Ernie55Engine::compact_tree_branch_kv(int seq_id, int start_pos,
                                           const std::vector<int>& winning_nodes) {
  const int n = static_cast<int>(winning_nodes.size());
  if (n <= 1) return;
  bool any_move = false;
  for (int k = 1; k < n; ++k) {
    if (winning_nodes[static_cast<size_t>(k)] != k) { any_move = true; break; }
  }
  if (!any_move) return;

  const int swa_mask = kv_.swa_cap - 1;
  const size_t swa_seq_bytes = size_t(kv_.swa_cap) * 584ULL;
  const size_t kv_seq_bytes  = size_t(kv_.max_seq_len) * 352ULL;
  const size_t ix_seq_bytes  = size_t(kv_.max_seq_len) * 132ULL;
  const size_t layer_save_bytes = size_t(Ernie55Scratchpad::C128_MAX_SAVE_T) * 512ULL * 2ULL;
  const size_t tok_c128_bytes = 512ULL * 2ULL;
  const size_t aux_row_bytes = 3ULL * 4096ULL * 2ULL;
  const int nlayers = static_cast<int>(weights_.layers.size());

  // winning_nodes is strictly increasing (0 < src1 < src2 ...), so k <= src_idx -> forward copy is overwrite-safe!
  for (int k = 1; k < n; ++k) {
    const int src_idx = winning_nodes[static_cast<size_t>(k)];
    if (src_idx == k) continue;
    const size_t dst_swa_slot = static_cast<size_t>((start_pos + k) & swa_mask);
    const size_t src_swa_slot = static_cast<size_t>((start_pos + src_idx) & swa_mask);
    const size_t dst_dsa_slot = static_cast<size_t>(start_pos + k);
    const size_t src_dsa_slot = static_cast<size_t>(start_pos + src_idx);

    for (int l = 0; l < nlayers; ++l) {
      if (weights_.layers[static_cast<size_t>(l)].is_dsa) {
        const auto& dlkv = kv_.dsa_layers[static_cast<size_t>(l)];
        ctx_->copy_d2d(dlkv.kv_nvfp4, size_t(seq_id) * kv_seq_bytes + src_dsa_slot * 352ULL,
                       dlkv.kv_nvfp4, size_t(seq_id) * kv_seq_bytes + dst_dsa_slot * 352ULL, 352ULL);
        ctx_->copy_d2d(dlkv.idx_k_fp8, size_t(seq_id) * ix_seq_bytes + src_dsa_slot * 132ULL,
                       dlkv.idx_k_fp8, size_t(seq_id) * ix_seq_bytes + dst_dsa_slot * 132ULL, 132ULL);
      } else {
        const auto& hlkv = kv_.hca_layers[static_cast<size_t>(l)];
        ctx_->copy_d2d(hlkv.swa_kv, size_t(seq_id) * swa_seq_bytes + src_swa_slot * 584ULL,
                       hlkv.swa_kv, size_t(seq_id) * swa_seq_bytes + dst_swa_slot * 584ULL, 584ULL);
      }
    }
    if (has_c128_idx_) {
      for (int hca_idx = 0; hca_idx < static_cast<int>(hca_layer_ids_.size()); ++hca_idx) {
        if (hca_layer_ids_[static_cast<size_t>(hca_idx)] >= nlayers) break;
        const size_t base = size_t(hca_idx) * layer_save_bytes;
        ctx_->copy_d2d(scratch_.c128_kv_save,   base + size_t(src_idx) * tok_c128_bytes,
                       scratch_.c128_kv_save,   base + size_t(k) * tok_c128_bytes, tok_c128_bytes);
        ctx_->copy_d2d(scratch_.c128_gate_save, base + size_t(src_idx) * tok_c128_bytes,
                       scratch_.c128_gate_save, base + size_t(k) * tok_c128_bytes, tok_c128_bytes);
      }
    }
    if (draft_.loaded && has_dspark_ops_) {
      ctx_->copy_d2d(scratch_.dspark_aux_cat, size_t(src_idx) * aux_row_bytes,
                     scratch_.dspark_aux_cat, size_t(k) * aux_row_bytes, aux_row_bytes);
    }
  }
}

void Ernie55Engine::commit_c128_batch(const std::vector<BatchSeqSpec>& batch, const std::vector<int>& valid_lens) {
  if (!has_c128_idx_ || batch.empty()) return;
  if (batch.size() == 1) {
    if (valid_lens[0] > 0) {
      commit_c128_tokens(batch[0].seq_id, batch[0].start_pos, batch[0].tok_off, valid_lens[0]);
      ctx_->sync();
    }
    return;
  }
  const int B = static_cast<int>(batch.size());
  auto* b_seq = static_cast<int32_t*>(scratch_.c128_b_seq.host_ptr());
  auto* b_pos = static_cast<int32_t*>(scratch_.c128_b_pos.host_ptr());
  auto* b_off = static_cast<int32_t*>(scratch_.c128_b_off.host_ptr());
  auto* b_cnt = static_cast<int32_t*>(scratch_.c128_b_cnt.host_ptr());
  auto* t_seq = static_cast<int32_t*>(scratch_.c128_tok_seq.host_ptr());
  auto* e_sl  = static_cast<int32_t*>(scratch_.comp_emit_slots.host_ptr());
  int T_max = 0;
  bool any = false;
  for (int b = 0; b < B; ++b) {
    int end_t = batch[b].tok_off + valid_lens[b];
    if (end_t > T_max) T_max = end_t;
    if (valid_lens[b] > 0) any = true;
  }
  if (!any || T_max <= 0) return;
  for (int t = 0; t < T_max; ++t) { t_seq[t] = -1; e_sl[t] = -1; }
  for (int b = 0; b < B; ++b) {
    b_seq[b] = batch[b].seq_id;
    b_pos[b] = batch[b].start_pos;
    b_off[b] = batch[b].tok_off;
    b_cnt[b] = valid_lens[b];
    for (int t = 0; t < valid_lens[b]; ++t) t_seq[batch[b].tok_off + t] = batch[b].seq_id;
  }
  const uint32_t eps_u32 = f32_bits(1e-6f);
  const int32_t cmp_stride = static_cast<int32_t>(size_t(kv_.max_comp) * 584ULL);
  const size_t layer_save_bytes = size_t(Ernie55Scratchpad::C128_MAX_SAVE_T) * 512ULL * 2ULL;
  struct { int32_t do_rope, seq_stride; } ins_args{1, cmp_stride};
  for (int hca_idx = 0; hca_idx < static_cast<int>(hca_layer_ids_.size()); ++hca_idx) {
    const int l = hca_layer_ids_[hca_idx];
    if (l >= static_cast<int>(weights_.layers.size())) break;
    const auto& hca = weights_.layers[l].hca;
    const auto& lkv = kv_.hca_layers[l];
    hrx_buffer_ref_t kv_sv{scratch_.c128_kv_save.handle(), size_t(hca_idx) * layer_save_bytes, layer_save_bytes};
    hrx_buffer_ref_t gt_sv{scratch_.c128_gate_save.handle(), size_t(hca_idx) * layer_save_bytes, layer_save_bytes};
    hrx_buffer_ref_t cdrefs[13] = {
        kv_sv, gt_sv, hca.comp_ape.ref(), hca.comp_norm.ref(),
        lkv.comp_accum.ref(), lkv.comp_gate.ref(), lkv.comp_max.ref(),
        scratch_.comp_out.ref(), scratch_.comp_emit_slots.ref(),
        scratch_.c128_b_seq.ref(), scratch_.c128_b_pos.ref(),
        scratch_.c128_b_off.ref(), scratch_.c128_b_cnt.ref()};
    ctx_->dispatch(mod_c128_idx_, "hca_c128_compress_decode_step_batch",
                   static_cast<uint32_t>(B), 1, 1, cdrefs, 13, &eps_u32, 4);
    hrx_buffer_ref_t cirefs[6] = {
        scratch_.comp_out.ref(), scratch_.comp_emit_slots.ref(),
        scratch_.comp_emit_slots.ref(), kv_.rope_comp_cs.ref(),
        lkv.comp_kv.ref(), scratch_.c128_tok_seq.ref()};
    ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0_batch",
                   static_cast<uint32_t>(T_max), 1, 1, cirefs, 6, &ins_args, sizeof(ins_args));
  }
}

void Ernie55Engine::run_dsa_full(int layer_idx, int seq_id, const HrxBuffer& x_bf16,
                                 const HrxBuffer& out_bf16, int T, int start_pos, int idx_stride,
                                 bool use_indexer, int idx_max_keys) {
  (void)start_pos;
  const auto& dsa = weights_.layers[layer_idx].dsa;
  const auto& lkv = kv_.dsa_layers[layer_idx];
  const size_t kv_seq_bytes = size_t(kv_.max_seq_len) * 352ULL;
  hrx_buffer_ref_t kv_ref{lkv.kv_nvfp4.handle(), size_t(seq_id) * kv_seq_bytes, kv_seq_bytes};

  const bool use_dag = (ctx_->capturing_graph() && T <= 64);
  if (use_dag) ctx_->graph_fork_begin();

  static const int cfg_fb_dsa_min_t = []() {
    const char* ev = std::getenv("HTR_FB_MIN_T");
    return ev ? std::max(128, std::atoi(ev)) : 128;
  }();
  const bool use_fb_dsa = (fullbox_attn_ && fullbox_attn_->has_dsa(layer_idx) &&
                           T >= cfg_fb_dsa_min_t && cfg_.repack_b128 && !use_dag && !ctx_->capturing_graph());
  static const bool want_subprof_dsa = (std::getenv("HTR_SUBPROF") && std::atoi(std::getenv("HTR_SUBPROF")) != 0);
  static int first_dsa_l = -1;
  if (first_dsa_l < 0) first_dsa_l = layer_idx;
  const bool sp_dsa = (want_subprof_dsa && layer_idx == first_dsa_l && T == 4096);
  double d_qa=0, d_qb=0, d_wuk=0, d_kv=0, d_idxk=0, d_idxsc=0, d_attn=0, d_post=0;
  auto d_t0 = std::chrono::steady_clock::now();
  if (sp_dsa) { ctx_->sync(); d_t0 = std::chrono::steady_clock::now(); }
  auto d_mark = [&](double& dst) {
    if (!sp_dsa) return;
    ctx_->sync();
    auto now = std::chrono::steady_clock::now();
    dst = std::chrono::duration<double, std::milli>(now - d_t0).count();
    d_t0 = now;
  };
  // Branch 0: q_a(xt=0) -> norm -> (o_gate(xt=0) || q_b(xt=3) -> RoPE -> split -> W_UK -> concat)
  run_htr_k5_linear(dsa.q_a, x_bf16, scratch_.q_c, T, false, 0, 0);
  run_rmsnorm(scratch_.q_c, dsa.q_a_norm, scratch_.q_c, T, 1024);
  d_mark(d_qa);
  if (use_fb_dsa && fullbox_attn_->is_lite() && !fullbox_attn_->has_qup()) {
    fullbox_attn_->launch_dsa_ogate_lite(layer_idx, scratch_.q_c, T);
    run_htr_k5_linear(dsa.q_b, scratch_.q_c, scratch_.q_full, T, false, 0, 0);
  } else if (use_fb_dsa) {
    static const int cfg_qb_npu = []() {
      const char* ev = std::getenv("HTR_FB_QB_NPU");
      return ev ? std::max(0, std::min(2048, (std::atoi(ev) / 512) * 512)) : 1536;
    }();
    int T_qb_npu = (T >= 1024) ? std::min(cfg_qb_npu, ((T - 512) / 512) * 512) : 0;
    fullbox_attn_->launch_dsa_qb_npu(layer_idx, scratch_.q_c, T, T_qb_npu);
    if (T_qb_npu > 0) {
      int T_gpu = T - T_qb_npu;
      hrx_buffer_ref_t x_gpu{scratch_.q_c.handle(), size_t(T_qb_npu) * 1024ULL * 2ULL,
                             size_t(T_gpu) * 1024ULL * 2ULL};
      hrx_buffer_ref_t o_gpu{scratch_.q_full.handle(), size_t(T_qb_npu) * 16384ULL * 2ULL,
                             size_t(T_gpu) * 16384ULL * 2ULL};
      run_htr_k5_linear_ref(dsa.q_b, x_gpu, o_gpu, T_gpu, false);
    } else {
      run_htr_k5_linear(dsa.q_b, scratch_.q_c, scratch_.q_full, T, false, 0, 0);
    }
    ctx_->flush();  // Submit GPU DSA q_b immediately so GPU & NPU q_b run in parallel!
    fullbox_attn_->finish_dsa_qb_launch_ogate(layer_idx, scratch_.q_full, T, T_qb_npu);
  } else {
    static const bool use_e19_fwht_dsa = (!std::getenv("HTR_E19_FWHT") || std::atoi(std::getenv("HTR_E19_FWHT")) != 0);
    const bool did_dsa_su2 = (use_e19_fwht_dsa && has_bf16_mt_ && T <= 32);
    const int qb_slot = (did_dsa_su2 || use_dag) ? 3 : 0;
    if (did_dsa_su2) run_fwht128_su2(scratch_.q_c, dsa.o_gate.su, dsa.q_b.su, 0, qb_slot, T, dsa.o_gate.N_in);
    if (use_dag) ctx_->graph_fork_begin();
    run_htr_k5_linear(dsa.o_gate, scratch_.q_c, scratch_.o_gate, T, false, 0, 0, did_dsa_su2);
    if (use_dag) ctx_->graph_fork_branch();
    run_htr_k5_linear(dsa.q_b, scratch_.q_c, scratch_.q_full, T, false, 0, qb_slot, did_dsa_su2);
  }
  d_mark(d_qb);
  static const bool use_p19_dsa = (!std::getenv("HTR_P19_DSA") || std::atoi(std::getenv("HTR_P19_DSA")) != 0);
  if (T >= 16 && has_p19_dsa_ && use_p19_dsa) {
    // Bundle P19: Fused Q_nope @ W_UK -> dsa_q_abs_f16[0..511] + Q_pe RoPE -> dsa_q_abs_f16[512..575] (0-ULP, -5 GiB DRAM!)
    hrx_buffer_ref_t dm_r[3] = {scratch_.q_full.ref(), dsa.w_uk_bf16.ref(), scratch_.dsa_q_abs_f16.ref()};
    static const bool use_bf16_v2_wuk = (!std::getenv("HTR_BF16_V2") || std::atoi(std::getenv("HTR_BF16_V2")) != 0);
    struct { int32_t T_d, H, M, K; } wargs{T, 64, 512, 192};
    if (T >= 64 && has_bf16_wmma_v2_ && use_bf16_v2_wuk) {
      ctx_->dispatch(mod_bf16_wmma_v2_, "dsa_batched_bf16_wmma_qabs_bm256_bf16", (512 + 255) / 256,
                     static_cast<uint32_t>((T + 63) / 64), 64, dm_r, 3, &wargs, sizeof(wargs));
    } else {
      ctx_->dispatch(mod_p19_dsa_, "dsa_batched_bf16_wmma_qabs_bf16", (512 + 63) / 64,
                     static_cast<uint32_t>((T + 127) / 128), 64, dm_r, 3, &wargs, sizeof(wargs));
    }
    hrx_buffer_ref_t pr[4] = {scratch_.q_full.ref(), scratch_.positions.ref(),
                              kv_.rope_dsa().ref(), scratch_.dsa_q_abs_f16.ref()};
    ctx_->dispatch(mod_p19_dsa_, "dsa_qpe_rope_to_qabs_bf16", 1, static_cast<uint32_t>(T), 1, pr, 4);
  } else {
    struct { int32_t tok_s, head_s, roff, sm; } qra{64 * 256 * 2, 256 * 2, 192 * 2, 0};
    hrx_buffer_ref_t qr[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_dsa().ref()};
    ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 64, static_cast<uint32_t>(T), 1, qr, 3, &qra, sizeof(qra));

    hrx_buffer_ref_t sr[3] = {scratch_.q_full.ref(), scratch_.dsa_q_nope.ref(), scratch_.dsa_q_pe.ref()};
    ctx_->dispatch(mod_attn_helpers_, "dsa_split_q_bf16", static_cast<uint32_t>(T * 64), 1, 1, sr, 3);
    hrx_buffer_ref_t dm_r[3] = {scratch_.dsa_q_nope.ref(), dsa.w_uk_bf16.ref(), scratch_.attn_out.ref()};
    if (T >= 32 && has_bf16_wmma_) {
      struct { int32_t T_d, H, M, K; } wargs{T, 64, 512, 192};
      ctx_->dispatch(mod_bf16_wmma_, "dsa_batched_bf16_wmma", (512 + 63) / 64,
                     static_cast<uint32_t>((T + 127) / 128), 64, dm_r, 3, &wargs, sizeof(wargs));
    } else if (T >= 2 && has_bf16_mt_) {
      struct { int32_t T_d, H, M, Kb; } dm_a{T, 64, 512, 192 * 2};
      ctx_->dispatch(mod_bf16_mt_, "dsa_batched_bf16_gemm_t8", 512 / 8, 64, static_cast<uint32_t>((T + 7) / 8),
                     dm_r, 3, &dm_a, sizeof(dm_a));
    } else {
      struct { int32_t H, M, Kb; } dm_a{64, 512, 192 * 2};
      ctx_->dispatch(mod_misc_, "dsa_batched_bf16_gemv", 512 / 8, 64, static_cast<uint32_t>(T),
                     dm_r, 3, &dm_a, sizeof(dm_a));
    }
    hrx_buffer_ref_t cr[3] = {scratch_.attn_out.ref(), scratch_.dsa_q_pe.ref(), scratch_.dsa_q_abs_f16.ref()};
    ctx_->dispatch(mod_attn_helpers_, "dsa_concat_q_abs_bf16", static_cast<uint32_t>(T * 64), 1, 1, cr, 3);
  }
  if (use_dag) ctx_->graph_fork_join();

  // Branch 1: kv_a_mqa -> split_kv -> (rmsnorm || rope) -> dsa_kv_insert_nvfp4
  d_mark(d_wuk);
  if (use_dag) ctx_->graph_fork_branch();
  hrx_buffer_ref_t kvr[3] = {x_bf16.ref(), dsa.kv_a_mqa.ref(), scratch_.kv_c.ref()};
  static const bool use_bf16_v2_kv = (!std::getenv("HTR_BF16_V2") || std::atoi(std::getenv("HTR_BF16_V2")) != 0);
  static const bool use_e19_wmma_kv = (!std::getenv("HTR_E19_WMMA") || std::atoi(std::getenv("HTR_E19_WMMA")) != 0);
  if (T <= 32 && has_bf16_mt_ && use_e19_wmma_kv) {
    struct { int32_t T_d, m_dim, k_bytes; } kva{T, 576, 4096 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_wmma_t32_bm16_bf16", 576 / 16, 1, 1,
                   kvr, 3, &kva, sizeof(kva));
  } else if (T >= 64 && has_bf16_wmma_v2_ && use_bf16_v2_kv) {
    struct { int32_t T_d, M, K; } wargs{T, 576, 4096};
    ctx_->dispatch(mod_bf16_wmma_v2_, "bf16_wmma_gemm_bm256_bf16", (576 + 255) / 256,
                   static_cast<uint32_t>((T + 63) / 64), 1, kvr, 3, &wargs, sizeof(wargs));
  } else if (T >= 32 && has_bf16_wmma_) {
    struct { int32_t T_d, M, K; } wargs{T, 576, 4096};
    ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", (576 + 63) / 64,
                   static_cast<uint32_t>((T + 127) / 128), 1, kvr, 3, &wargs, sizeof(wargs));
  } else if (T >= 2 && has_bf16_mt_) {
    struct { int32_t T_d, m_dim, k_bytes; } kva{T, 576, 4096 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 576 / 8, static_cast<uint32_t>((T + 7) / 8), 1,
                   kvr, 3, &kva, sizeof(kva));
  } else {
    struct { int32_t m_dim, k_bytes; } kva{576, 4096 * 2};
    ctx_->dispatch(mod_attn_moe_, "bf16_gemv_bf16", 576 / 8, static_cast<uint32_t>(T), 1,
                   kvr, 3, &kva, sizeof(kva));
  }

  hrx_buffer_ref_t skv[3] = {scratch_.kv_c.ref(), scratch_.dsa_kv_norm.ref(), scratch_.dsa_k_pe.ref()};
  ctx_->dispatch(mod_attn_helpers_, "dsa_split_kv_bf16", static_cast<uint32_t>(T), 1, 1, skv, 3);
  if (use_dag) ctx_->graph_fork_begin();
  run_rmsnorm(scratch_.dsa_kv_norm, dsa.kv_a_norm, scratch_.dsa_kv_norm, T, 512);
  std::vector<uint16_t> photon_dsa_coarse704;
  if (photon_mode_ == 1 && photon_tdoc_) {
    const int d_slot = ErniePhotonAdapter::dsa_slot_for_s1(layer_idx, photon_s1_layers_);
    if (d_slot >= 0) {
      ctx_->sync();
      std::vector<uint16_t> h_ckv(size_t(T) * 512ULL), h_kpe(size_t(T) * 64ULL);
      ctx_->copy_d2h(scratch_.dsa_kv_norm, 0, h_ckv.data(), h_ckv.size() * 2ULL);
      ctx_->copy_d2h(scratch_.dsa_k_pe, 0, h_kpe.data(), h_kpe.size() * 2ULL);
      uint16_t* dst = photon_tdoc_->dsa_teacher[static_cast<size_t>(d_slot)].data() + static_cast<size_t>(photon_chunk_tok_off_) * ERNIE_PHOTON_DSA_OUT;
      for (int i = 0; i < T; ++i) {
        std::memcpy(dst + size_t(i) * 704ULL,       h_ckv.data() + size_t(i) * 512ULL, 512ULL * 2ULL);
        std::memcpy(dst + size_t(i) * 704ULL + 512, h_kpe.data() + size_t(i) * 64ULL,  64ULL * 2ULL);
      }
    }
  } else if (photon_mode_ == 2) {
    ctx_->sync();
    photon_dsa_coarse704.resize(size_t(T) * 704ULL);
    std::vector<uint16_t> h_ckv(size_t(T) * 512ULL), h_kpe(size_t(T) * 64ULL);
    ctx_->copy_d2h(scratch_.dsa_kv_norm, 0, h_ckv.data(), h_ckv.size() * 2ULL);
    ctx_->copy_d2h(scratch_.dsa_k_pe, 0, h_kpe.data(), h_kpe.size() * 2ULL);
    for (int i = 0; i < T; ++i) {
      std::memcpy(photon_dsa_coarse704.data() + size_t(i) * 704ULL,       h_ckv.data() + size_t(i) * 512ULL, 512ULL * 2ULL);
      std::memcpy(photon_dsa_coarse704.data() + size_t(i) * 704ULL + 512, h_kpe.data() + size_t(i) * 64ULL,  64ULL * 2ULL);
    }
  }
  if (photon_mode_ != 2 && photon_mode_ != 4 && !(photon_mode_ == 3 && layer_idx < photon_s1_layers_)) {
    if (use_dag) ctx_->graph_fork_branch();
    struct { int32_t tok_s, head_s, roff, sm; } kra{64 * 2, 64 * 2, 0, 0};
    hrx_buffer_ref_t kr[3] = {scratch_.dsa_k_pe.ref(), scratch_.positions.ref(), kv_.rope_dsa().ref()};
    ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 1, static_cast<uint32_t>(T), 1, kr, 3, &kra, sizeof(kra));
    if (use_dag) ctx_->graph_fork_join();

    struct { int32_t kvc_sb, kpe_sb; } iargs{512 * 2, 64 * 2};
    hrx_buffer_ref_t irefs[4] = {scratch_.dsa_kv_norm.ref(), scratch_.dsa_k_pe.ref(),
                                 scratch_.dsa_slots.ref(), kv_ref};
    ctx_->dispatch(mod_dsa_prod_, "dsa_kv_insert_nvfp4", static_cast<uint32_t>(T), 1, 1,
                   irefs, 4, &iargs, sizeof(iargs));
    if (use_dag) ctx_->graph_fork_join();
  }

  d_mark(d_kv);
  // 2b) DSA FlashIndexer: ALWAYS populate idx_k_fp8 [cap, 132]; score + topk2048 when > 2048!
  if (has_c128_idx_) {
    const size_t ix_seq_bytes = size_t(kv_.max_seq_len) * 132ULL;
    hrx_buffer_ref_t ix_ref{lkv.idx_k_fp8.handle(), size_t(seq_id) * ix_seq_bytes, ix_seq_bytes};
    hrx_buffer_ref_t wkr[3] = {x_bf16.ref(), dsa.idx_wk.ref(), scratch_.idx_k.ref()};
  if (T >= 32 && has_bf16_wmma_) {
    struct { int32_t T_d, M, K; } wargs{T, 128, 4096};
    ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", (128 + 63) / 64,
                   static_cast<uint32_t>((T + 127) / 128), 1, wkr, 3, &wargs, sizeof(wargs));
  } else if (T >= 2 && has_bf16_mt_) {
      struct { int32_t T_d, m_dim, k_bytes; } wka{T, 128, 4096 * 2};
      ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 128 / 8, static_cast<uint32_t>((T + 7) / 8), 1,
                     wkr, 3, &wka, sizeof(wka));
    } else {
      struct { int32_t m_dim, k_bytes; } wka{128, 4096 * 2};
      ctx_->dispatch(mod_attn_moe_, "bf16_gemv_bf16", 128 / 8, static_cast<uint32_t>(T), 1,
                     wkr, 3, &wka, sizeof(wka));
    }
    uint32_t eps_u32 = f32_bits(1e-6f);
    if (photon_mode_ == 1 && photon_tdoc_) {
      const int d_slot = ErniePhotonAdapter::dsa_slot_for_s1(layer_idx, photon_s1_layers_);
      if (d_slot >= 0) {
        ctx_->sync();
        std::vector<uint16_t> h_ik(size_t(T) * 128ULL);
        ctx_->copy_d2h(scratch_.idx_k, 0, h_ik.data(), h_ik.size() * 2ULL);
        uint16_t* dst = photon_tdoc_->dsa_teacher[static_cast<size_t>(d_slot)].data() + static_cast<size_t>(photon_chunk_tok_off_) * ERNIE_PHOTON_DSA_OUT;
        for (int i = 0; i < T; ++i) {
          std::memcpy(dst + size_t(i) * 704ULL + 576, h_ik.data() + size_t(i) * 128ULL, 128ULL * 2ULL);
        }
      }
    }
    if (photon_mode_ == 2) {
      const int d_slot = ErniePhotonAdapter::dsa_slot_for_s1(layer_idx, photon_s1_layers_);
      if (d_slot >= 0) {
        ctx_->sync();
        std::vector<uint16_t> h_ik(size_t(T) * 128ULL);
        ctx_->copy_d2h(scratch_.idx_k, 0, h_ik.data(), h_ik.size() * 2ULL);
        for (int i = 0; i < T; ++i) {
          std::memcpy(photon_dsa_coarse704.data() + size_t(i) * 704ULL + 576,
                      h_ik.data() + size_t(i) * 128ULL, 128ULL * 2ULL);
        }
        if (photon_tdoc_) {
          const size_t c_off = static_cast<size_t>(photon_chunk_tok_off_ / std::max(1, photon_c_)) * ERNIE_PHOTON_DSA_OUT;
          std::memcpy(photon_tdoc_->dsa_coarse[static_cast<size_t>(d_slot)].data() + c_off,
                      photon_dsa_coarse704.data(), photon_dsa_coarse704.size() * 2ULL);
        }
        if ((!photon_tdoc_ || photon_rollout_write_) && photon_ && photon_->loaded() && photon_hl2_sc_) {
          auto t_sk0 = std::chrono::steady_clock::now();
          auto* pos_p = static_cast<int32_t*>(scratch_.positions.host_ptr());
          auto* dsl_p = static_cast<int32_t*>(scratch_.dsa_slots.host_ptr());
          std::vector<int32_t> saved_pos(pos_p, pos_p + T);
          std::vector<int32_t> saved_dsl(dsl_p, dsl_p + T);
          const int TILE = std::min(2048, cfg_.max_batch_tokens);
          std::vector<uint16_t> h_in(size_t(TILE) * ERNIE_PHOTON_DSA_IN);
          std::vector<uint16_t> h_mid(size_t(TILE) * ERNIE_PHOTON_DSA_HID);
          std::vector<uint16_t> h_raw(size_t(TILE) * ERNIE_PHOTON_DSA_OUT);
          std::vector<uint16_t> h_ckv(size_t(TILE) * 512ULL);
          std::vector<uint16_t> h_kpe(size_t(TILE) * 64ULL);
          std::vector<uint16_t> h_idx(size_t(TILE) * 128ULL);
          const auto& Lsk = photon_->dsa(d_slot);
          const int chunk_n_mid = T * photon_c_;
          for (int off = 0; off < chunk_n_mid; off += TILE) {
            const int nr = std::min(TILE, chunk_n_mid - off);
            photon_->prep_dsa_skip_in_v4(d_slot, photon_hl2_sc_, photon_dsa_coarse704.data(),
                                         photon_sc_toks_, off, nr, h_in.data());
            ctx_->copy_h2d(h_in.data(), photon_skip_in_, 0, size_t(nr) * ERNIE_PHOTON_DSA_IN * 2ULL);
            {
              hrx_buffer_ref_t g1[3] = {photon_skip_in_.ref(), Lsk.w1_bf16.ref(), photon_skip_mid_.ref()};
              struct { int32_t T_d, M, K; } wa1{nr, ERNIE_PHOTON_DSA_HID, ERNIE_PHOTON_DSA_IN};
              ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16",
                             (ERNIE_PHOTON_DSA_HID + 63) / 64, static_cast<uint32_t>((nr + 127) / 128), 1,
                             g1, 3, &wa1, sizeof(wa1));
              ctx_->sync();
            }
            ctx_->copy_d2h(photon_skip_mid_, 0, h_mid.data(), size_t(nr) * ERNIE_PHOTON_DSA_HID * 2ULL);
            photon_->apply_dsa_b1_silu(d_slot, h_mid.data(), nr);
            ctx_->copy_h2d(h_mid.data(), photon_skip_mid_, 0, size_t(nr) * ERNIE_PHOTON_DSA_HID * 2ULL);
            {
              hrx_buffer_ref_t g2[3] = {photon_skip_mid_.ref(), Lsk.w2_bf16.ref(), photon_skip_out_.ref()};
              struct { int32_t T_d, M, K; } wa2{nr, ERNIE_PHOTON_DSA_OUT, ERNIE_PHOTON_DSA_HID};
              ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16",
                             (ERNIE_PHOTON_DSA_OUT + 63) / 64, static_cast<uint32_t>((nr + 127) / 128), 1,
                             g2, 3, &wa2, sizeof(wa2));
              ctx_->sync();
            }
            ctx_->copy_d2h(photon_skip_out_, 0, h_raw.data(), size_t(nr) * ERNIE_PHOTON_DSA_OUT * 2ULL);
            photon_->finish_dsa_skip_out(d_slot, h_raw.data(), photon_dsa_coarse704.data(), off, nr,
                                         h_ckv.data(), h_kpe.data(), h_idx.data());
            ctx_->copy_h2d(h_ckv.data(), scratch_.dsa_kv_norm, 0, size_t(nr) * 512ULL * 2ULL);
            ctx_->copy_h2d(h_kpe.data(), scratch_.dsa_k_pe,    0, size_t(nr) * 64ULL * 2ULL);
            ctx_->copy_h2d(h_idx.data(), scratch_.idx_k,       0, size_t(nr) * 128ULL * 2ULL);
            for (int i = 0; i < nr; ++i) {
              const int p_abs = photon_comp_start_ + photon_chunk_tok_off_ + off + i;
              pos_p[i] = p_abs;
              dsl_p[i] = p_abs;
            }
            struct { int32_t tok_s, head_s, roff, sm; } kra{64 * 2, 64 * 2, 0, 0};
            hrx_buffer_ref_t kr[3] = {scratch_.dsa_k_pe.ref(), scratch_.positions.ref(), kv_.rope_dsa().ref()};
            ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 1, static_cast<uint32_t>(nr), 1, kr, 3, &kra, sizeof(kra));
            struct { int32_t kvc_sb, kpe_sb; } iargs{512 * 2, 64 * 2};
            hrx_buffer_ref_t irefs[4] = {scratch_.dsa_kv_norm.ref(), scratch_.dsa_k_pe.ref(),
                                         scratch_.dsa_slots.ref(), kv_ref};
            ctx_->dispatch(mod_dsa_prod_, "dsa_kv_insert_nvfp4", static_cast<uint32_t>(nr), 1, 1,
                           irefs, 4, &iargs, sizeof(iargs));
            hrx_buffer_ref_t ikr[7] = {scratch_.idx_k.ref(), dsa.idx_k_norm_w.ref(), dsa.idx_k_norm_b.ref(),
                                       scratch_.positions.ref(), kv_.rope_dsa().ref(), scratch_.dsa_slots.ref(), ix_ref};
            ctx_->dispatch(mod_c128_idx_, "dsa_idx_k_norm_rope_fwht_quant_insert",
                           static_cast<uint32_t>(nr), 1, 1, ikr, 7, &eps_u32, 4);
            ctx_->sync();
          }
          std::memcpy(pos_p, saved_pos.data(), size_t(T) * 4ULL);
          std::memcpy(dsl_p, saved_dsl.data(), size_t(T) * 4ULL);
          photon_->last_telemetry.ms_skipkv +=
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sk0).count();
        }
      }
    } else if (photon_mode_ != 4 && !(photon_mode_ == 3 && layer_idx < photon_s1_layers_)) {
      hrx_buffer_ref_t ikr[7] = {scratch_.idx_k.ref(), dsa.idx_k_norm_w.ref(), dsa.idx_k_norm_b.ref(),
                                 scratch_.positions.ref(), kv_.rope_dsa().ref(), scratch_.dsa_slots.ref(), ix_ref};
      ctx_->dispatch(mod_c128_idx_, "dsa_idx_k_norm_rope_fwht_quant_insert",
                     static_cast<uint32_t>(T), 1, 1, ikr, 7, &eps_u32, 4);
    }

    d_mark(d_idxk);
    static const bool use_dsa_skip2k = (!std::getenv("HTR_DSA_IDX_SKIP2K") || std::atoi(std::getenv("HTR_DSA_IDX_SKIP2K")) != 0);
    const int t_idx_skip = (use_dsa_skip2k && photon_mode_ != 2 && photon_mode_ != 3 && photon_mode_ != 4 && T >= 128 && !ctx_->capturing_graph() && start_pos < 2048)
        ? std::min(T, 2048 - start_pos) : 0;
    const int T_idx = T - t_idx_skip;
    if (use_indexer && idx_max_keys > 2048 && T_idx > 0) {
      double di_wqb=0, di_qrf=0, di_top8=0, di_sc=0, di_tk=0;
      auto di_t0 = std::chrono::steady_clock::now();
      auto di_mark = [&](double& acc) {
        if (!sp_dsa) return;
        ctx_->sync();
        auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - di_t0).count();
        di_t0 = now;
      };
      if (sp_dsa) { ctx_->sync(); di_t0 = std::chrono::steady_clock::now(); }
      constexpr uint32_t WSCALE_U32 = 0x3C3504F3U;  // 128^-0.5 * 64^-0.5
      const size_t sk = static_cast<size_t>(t_idx_skip);
      hrx_buffer_ref_t qc_idx = t_idx_skip ? hrx_buffer_ref_t{scratch_.q_c.handle(), sk * 1024ULL * 2ULL, size_t(T_idx) * 1024ULL * 2ULL} : scratch_.q_c.ref();
      hrx_buffer_ref_t xb_idx = t_idx_skip ? hrx_buffer_ref_t{x_bf16.handle(), sk * 4096ULL * 2ULL, size_t(T_idx) * 4096ULL * 2ULL} : x_bf16.ref();
      hrx_buffer_ref_t iq_idx = t_idx_skip ? hrx_buffer_ref_t{scratch_.idx_q.handle(), sk * 64ULL * 128ULL * 2ULL, size_t(T_idx) * 64ULL * 128ULL * 2ULL} : scratch_.idx_q.ref();
      hrx_buffer_ref_t iw_idx = t_idx_skip ? hrx_buffer_ref_t{scratch_.idx_w.handle(), sk * 64ULL * 2ULL, size_t(T_idx) * 64ULL * 2ULL} : scratch_.idx_w.ref();
      hrx_buffer_ref_t fg_idx = t_idx_skip ? hrx_buffer_ref_t{scratch_.idx_fi_gates.handle(), sk * 64ULL * 2ULL, size_t(T_idx) * 64ULL * 2ULL} : scratch_.idx_fi_gates.ref();
      hrx_buffer_ref_t hi_idx = t_idx_skip ? hrx_buffer_ref_t{scratch_.idx_head_ids.handle(), sk * 8ULL * 4ULL, size_t(T_idx) * 8ULL * 4ULL} : scratch_.idx_head_ids.ref();
      hrx_buffer_ref_t ws_idx = t_idx_skip ? hrx_buffer_ref_t{scratch_.idx_w_sel.handle(), sk * 8ULL * 4ULL, size_t(T_idx) * 8ULL * 4ULL} : scratch_.idx_w_sel.ref();
      hrx_buffer_ref_t ps_idx = t_idx_skip ? hrx_buffer_ref_t{scratch_.positions.handle(), sk * 4ULL, size_t(T_idx) * 4ULL} : scratch_.positions.ref();
      hrx_buffer_ref_t iqr[3] = {qc_idx, dsa.idx_wq_b.ref(), iq_idx};
  static const bool use_e19_wmma_iq1 = (!std::getenv("HTR_E19_WMMA") || std::atoi(std::getenv("HTR_E19_WMMA")) != 0);
  if (T_idx <= 32 && has_bf16_mt_ && use_e19_wmma_iq1) {
    struct { int32_t T_d, m_dim, k_bytes; } iqa{T_idx, 8192, 1024 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_wmma_t32_bm16_bf16", 8192 / 16, 1, 1,
                   iqr, 3, &iqa, sizeof(iqa));
  } else if (T_idx >= 32 && has_bf16_wmma_) {
    struct { int32_t T_d, M, K; } wargs{T_idx, 8192, 1024};
    ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", (8192 + 63) / 64,
                   static_cast<uint32_t>((T_idx + 127) / 128), 1, iqr, 3, &wargs, sizeof(wargs));
  } else if (T_idx >= 2 && has_bf16_mt_) {
        struct { int32_t T_d, m_dim, k_bytes; } iqa{T_idx, 8192, 1024 * 2};
        ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 8192 / 8, static_cast<uint32_t>((T_idx + 7) / 8), 1,
                       iqr, 3, &iqa, sizeof(iqa));
      } else {
        struct { int32_t m_dim, k_bytes; } iqa{8192, 1024 * 2};
        ctx_->dispatch(mod_attn_moe_, "bf16_gemv_bf16", 8192 / 8, static_cast<uint32_t>(T_idx), 1,
                       iqr, 3, &iqa, sizeof(iqa));
      }
      di_mark(di_wqb);
      hrx_buffer_ref_t qfr[4] = {iq_idx, ps_idx, kv_.rope_dsa().ref(), iq_idx};
      ctx_->dispatch(mod_c128_idx_, "dsa_idx_q_rope_fwht_bf16", 64, static_cast<uint32_t>(T_idx), 1, qfr, 4);
      di_mark(di_qrf);

      hrx_buffer_ref_t iwr[3] = {xb_idx, dsa.idx_weights_proj.ref(), iw_idx};
  if (T_idx >= 32 && has_bf16_wmma_) {
    struct { int32_t T_d, M, K; } wargs{T_idx, 64, 4096};
    ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", (64 + 63) / 64,
                   static_cast<uint32_t>((T_idx + 127) / 128), 1, iwr, 3, &wargs, sizeof(wargs));
  } else if (T_idx >= 2 && has_bf16_mt_) {
        struct { int32_t T_d, m_dim, k_bytes; } iwa{T_idx, 64, 4096 * 2};
        ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 64 / 8, static_cast<uint32_t>((T_idx + 7) / 8), 1,
                       iwr, 3, &iwa, sizeof(iwa));
      } else {
        struct { int32_t m_dim, k_bytes; } iwa{64, 4096 * 2};
        ctx_->dispatch(mod_attn_moe_, "bf16_gemv_bf16", 64 / 8, static_cast<uint32_t>(T_idx), 1,
                       iwr, 3, &iwa, sizeof(iwa));
      }

      const int n_tiles = (idx_max_keys + 15) / 16;
      const bool use_top8 = (!ctx_->capturing_graph() && T_idx >= 16 && dsa.fi_gate_bf16.handle() != nullptr && dsa.fi_bias_bf16.handle() != nullptr);
      if (use_top8) {
        hrx_buffer_ref_t fgr[3] = {xb_idx, dsa.fi_gate_bf16.ref(), fg_idx};
        if (T_idx >= 32 && has_bf16_wmma_) {
          struct { int32_t T_d, M, K; } wargs{T_idx, 64, 4096};
          ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", 1, static_cast<uint32_t>((T_idx + 127) / 128), 1,
                         fgr, 3, &wargs, sizeof(wargs));
        } else {
          struct { int32_t T_d, m_dim, k_bytes; } fga{T_idx, 64, 4096 * 2};
          ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 64 / 8, static_cast<uint32_t>((T_idx + 7) / 8), 1,
                         fgr, 3, &fga, sizeof(fga));
        }
        uint32_t ws_arg = WSCALE_U32;
        hrx_buffer_ref_t fsr[5] = {fg_idx, dsa.fi_bias_bf16.ref(), iw_idx, hi_idx, ws_idx};
        ctx_->dispatch(mod_c128_idx_, "dsa_flashindexer_select_top8_heads",
                       static_cast<uint32_t>(T_idx), 1, 1, fsr, 5, &ws_arg, 4);
      }
      // Bundle P13B: pre-dequant idx_k FP8 -> BF16 + f32 scales ONCE into scratch_.vha_out (0 extra RAM, 0-ULP!)
      static const bool use_p13_idx = (!std::getenv("HTR_P13") || std::atoi(std::getenv("HTR_P13")) != 0);
      const size_t kbf16_bytes = size_t(idx_max_keys + 1) * 256ULL;
      const size_t ksc_bytes = size_t(idx_max_keys + 1) * 4ULL;
      const bool do_p13_idx = has_dsa_idx_p13_ && use_p13_idx && use_top8 && T >= 64 &&
                              (kbf16_bytes + ksc_bytes) <= scratch_.vha_out.size();
      hrx_buffer_ref_t idx_k_bf16{scratch_.vha_out.handle(), 0ULL, kbf16_bytes};
      hrx_buffer_ref_t idx_k_sc{scratch_.vha_out.handle(), kbf16_bytes, ksc_bytes};
      if (do_p13_idx) {
        int32_t mk_arg = idx_max_keys;
        hrx_buffer_ref_t dqr[3] = {ix_ref, idx_k_bf16, idx_k_sc};
        ctx_->dispatch(mod_dsa_idx_p13_, "dsa_idx_k_dequant_fp8_to_bf16",
                       static_cast<uint32_t>((idx_max_keys + 1 + 15) / 16), 1, 1, dqr, 3, &mk_arg, 4);
      }
      di_mark(di_top8);
      // Sub-tile score + topk2048: Bundle P27 uses MALL-hot 40-CU-aligned tile=160 for mk>8192 (keeps scores <21 MB in 32 MB MALL!)
      static const bool use_p35_idx = (!std::getenv("HTR_P35_DSA_IDX") || std::atoi(std::getenv("HTR_P35_DSA_IDX")) != 0);
      static const bool use_p27_idx = (!std::getenv("HTR_P27_IDX") || std::atoi(std::getenv("HTR_P27_IDX")) != 0);
      const int sc_str35 = (idx_max_keys + 31) & ~31;
      const int p35_tile = (idx_max_keys > 16384) ? 320 : Ernie55Scratchpad::IDX_SCORE_TILE;
      const bool do_p35_idx = (do_p13_idx && has_p35_idx_ && use_p35_idx &&
                               size_t(std::min(T, p35_tile)) * size_t(sc_str35) * 2ULL <= scratch_.idx_scores.size());
      const bool do_p27_idx = (!do_p35_idx && do_p13_idx && has_p27_idx_ && use_p27_idx);
      int score_tile = do_p35_idx ? p35_tile
                                  : ((do_p27_idx && idx_max_keys > 8192) ? 160 : Ernie55Scratchpad::IDX_SCORE_TILE);
      if (!do_p35_idx) {  // f32 score tiles must fit the (right-sized) scratch buffer
        const size_t fit = scratch_.idx_scores.size() / (size_t(std::max(idx_max_keys, 1)) * 4ULL);
        score_tile = static_cast<int>(std::max<size_t>(1, std::min<size_t>(score_tile, fit)));
      }
      for (int t0 = t_idx_skip; t0 < T; t0 += score_tile) {
        const int tb = std::min(score_tile, T - t0);
        const size_t toff = static_cast<size_t>(t0);
        hrx_buffer_ref_t q_sl{scratch_.idx_q.handle(), toff * 64ULL * 128ULL * 2ULL, size_t(tb) * 64ULL * 128ULL * 2ULL};
        hrx_buffer_ref_t w_sl{scratch_.idx_w.handle(), toff * 64ULL * 2ULL, size_t(tb) * 64ULL * 2ULL};
        hrx_buffer_ref_t hi_sl{scratch_.idx_head_ids.handle(), toff * 8ULL * 4ULL, size_t(tb) * 8ULL * 4ULL};
        hrx_buffer_ref_t ws_sl{scratch_.idx_w_sel.handle(), toff * 8ULL * 4ULL, size_t(tb) * 8ULL * 4ULL};
        hrx_buffer_ref_t kl_sl{scratch_.idx_key_lens.handle(), toff * 4ULL, size_t(tb) * 4ULL};
        hrx_buffer_ref_t pos_sl{scratch_.positions.handle(), toff * 4ULL, size_t(tb) * 4ULL};
        const bool use_l7_cap = (layer_idx == 7 && T <= 7 && photon_enabled() && photon_mode_ == 0);
        const HrxBuffer& di_buf = use_l7_cap ? scratch_.dsa_idx_l7  : scratch_.dsa_idx;
        const HrxBuffer& dl_buf = use_l7_cap ? scratch_.dsa_lens_l7 : scratch_.dsa_lens;
        hrx_buffer_ref_t idx_sl{di_buf.handle(), toff * size_t(idx_stride) * 4ULL, size_t(tb) * size_t(idx_stride) * 4ULL};
        hrx_buffer_ref_t len_sl{dl_buf.handle(), toff * 4ULL, size_t(tb) * 4ULL};
        if (use_top8) {
          if (do_p35_idx) {
            const int n_tiles32 = (idx_max_keys + 31) / 32;
            const int n_splits = std::min(n_tiles32, 32);
            const int tps = (n_tiles32 + n_splits - 1) / n_splits;
            struct { int32_t T_d, mk, tps_v, sc_s; } s35a{tb, idx_max_keys, tps, sc_str35};
            hrx_buffer_ref_t s8r[7] = {q_sl, idx_k_bf16, idx_k_sc, hi_sl, ws_sl, kl_sl, scratch_.idx_scores.ref()};
            ctx_->dispatch(mod_p35_idx_, "dsa_idx_score_bf16_top8_u16_p35",
                           static_cast<uint32_t>(n_splits), static_cast<uint32_t>((tb + 15) / 16), 1,
                           s8r, 7, &s35a, sizeof(s35a));
          } else if (do_p27_idx) {
            const int n_tiles32 = (idx_max_keys + 31) / 32;
            const int n_splits = std::min(n_tiles32, 32);
            const int tps = (n_tiles32 + n_splits - 1) / n_splits;
            struct { int32_t T_d, mk, tps_v; } s8a{tb, idx_max_keys, tps};
            hrx_buffer_ref_t s8r[7] = {q_sl, idx_k_bf16, idx_k_sc, hi_sl, ws_sl, kl_sl, scratch_.idx_scores.ref()};
            ctx_->dispatch(mod_p27_idx_, "dsa_idx_score_bf16_top8_v3",
                           static_cast<uint32_t>(n_splits), static_cast<uint32_t>((tb + 15) / 16), 1,
                           s8r, 7, &s8a, sizeof(s8a));
          } else if (do_p13_idx) {
            const int n_splits = std::min(n_tiles, 32);
            const int tps = (n_tiles + n_splits - 1) / n_splits;
            struct { int32_t T_d, mk, tps_v; } s8a{tb, idx_max_keys, tps};
            hrx_buffer_ref_t s8r[7] = {q_sl, idx_k_bf16, idx_k_sc, hi_sl, ws_sl, kl_sl, scratch_.idx_scores.ref()};
            ctx_->dispatch(mod_dsa_idx_p13_, "dsa_idx_score_bf16_top8",
                           static_cast<uint32_t>(n_splits), static_cast<uint32_t>((tb + 7) / 8), 1,
                           s8r, 7, &s8a, sizeof(s8a));
          } else {
            const int n_splits = std::min(n_tiles, 32);
            const int tps = (n_tiles + n_splits - 1) / n_splits;
            struct { int32_t T_d, mk, tps_v; } s8a{tb, idx_max_keys, tps};
            hrx_buffer_ref_t s8r[6] = {q_sl, ix_ref, hi_sl, ws_sl, kl_sl, scratch_.idx_scores.ref()};
            ctx_->dispatch(mod_c128_idx_, "dsa_idx_score_fp8_top8",
                           static_cast<uint32_t>(n_splits), static_cast<uint32_t>((tb + 7) / 8), 1,
                           s8r, 6, &s8a, sizeof(s8a));
          }
        } else {
          const int n_splits = std::min(n_tiles, 64);
          const int tps = (n_tiles + n_splits - 1) / n_splits;
          struct { int32_t mk, tps_v; uint32_t ws; } s64a{idx_max_keys, tps, WSCALE_U32};
          hrx_buffer_ref_t s64r[5] = {q_sl, ix_ref, w_sl, kl_sl, scratch_.idx_scores.ref()};
          ctx_->dispatch(mod_c128_idx_, "dsa_idx_score_fp8",
                         static_cast<uint32_t>(n_splits), static_cast<uint32_t>(tb), 1,
                         s64r, 5, &s64a, sizeof(s64a));
        }
        if (T >= 128 && !ctx_->capturing_graph() && ((!do_p27_idx && !do_p35_idx) || sp_dsa)) ctx_->flush();
        di_mark(di_sc);
        std::vector<int32_t> probe_saved_pos;
        if (photon_mode_ == 4) {
          ctx_->sync();
          auto* pos_ptr = static_cast<int32_t*>(scratch_.positions.host_ptr()) + toff;
          probe_saved_pos.assign(pos_ptr, pos_ptr + tb);
          const int32_t capped_pos = std::max(0, photon_max_k_end_ - 1);
          for (int i = 0; i < tb; ++i) pos_ptr[i] = capped_pos;
        }
        struct { int32_t sc_s, out_s, topk, swa; } tka{do_p35_idx ? sc_str35 : idx_max_keys, idx_stride, 2048, 128};
        hrx_buffer_ref_t tkr[4] = {scratch_.idx_scores.ref(), pos_sl, idx_sl, len_sl};
        static const bool use_p12_tk = (!std::getenv("HTR_P12") || std::atoi(std::getenv("HTR_P12")) != 0);
        static const bool use_p22_tk = (!std::getenv("HTR_P22_TOPK") || std::atoi(std::getenv("HTR_P22_TOPK")) != 0);
        if (do_p35_idx) {
          ctx_->dispatch(mod_p35_idx_, "dsa_idx_topk2048_u16_p35",
                         static_cast<uint32_t>(tb), 1, 1, tkr, 4, &tka, sizeof(tka));
        } else if (has_p22_topk_ && use_p22_tk) {
          ctx_->dispatch(mod_p22_topk_, "dsa_idx_topk2048_select_v3",
                         static_cast<uint32_t>(tb), 1, 1, tkr, 4, &tka, sizeof(tka));
        } else if (has_p12_ && use_p12_tk) {
          ctx_->dispatch(mod_p12_, "dsa_idx_topk2048_select_v2",
                         static_cast<uint32_t>(tb), 1, 1, tkr, 4, &tka, sizeof(tka));
        } else {
          ctx_->dispatch(mod_c128_idx_, "dsa_idx_topk2048_select",
                         static_cast<uint32_t>(tb), 1, 1, tkr, 4, &tka, sizeof(tka));
        }
        if (photon_mode_ == 4) {
          ctx_->sync();
          auto* pos_ptr = static_cast<int32_t*>(scratch_.positions.host_ptr()) + toff;
          std::memcpy(pos_ptr, probe_saved_pos.data(), static_cast<size_t>(tb) * 4ULL);
        }
        di_mark(di_tk);
      }
      if (photon_mode_ == 4 && photon_probe_fg_scores_ && photon_probe_bg_scores_) {
        const auto* d_idx = static_cast<const int32_t*>(scratch_.dsa_idx.host_ptr());
        const auto* d_len = static_cast<const int32_t*>(scratch_.dsa_lens.host_ptr());
        const int cs = photon_probe_comp_start_;
        const int nm = photon_probe_n_mid_;
        const int bg0 = std::max(0, std::min(T, photon_probe_bg_start_));
        const int q0 = std::max(bg0, std::min(T, photon_probe_focus_off_));
        auto& fg_s = *photon_probe_fg_scores_;
        auto& bg_s = *photon_probe_bg_scores_;
        for (int q = bg0; q < q0; ++q) {
          const int n_ret = std::min(2048, d_len[q]);
          const int32_t* row = d_idx + static_cast<size_t>(q) * static_cast<size_t>(idx_stride);
          photon_probe_bg_wsum_ += 1.0f;
          for (int j = 0; j < n_ret; ++j) {
            const int k = row[j];
            if (k >= cs && k < cs + nm) {
              bg_s[static_cast<size_t>(k - cs)] += 1.0f;
            }
          }
        }
        for (int q = q0; q < T; ++q) {
          const float w_q = (q >= T - 12) ? 2.5f : 1.0f;
          const int n_ret = std::min(2048, d_len[q]);
          const int32_t* row = d_idx + static_cast<size_t>(q) * static_cast<size_t>(idx_stride);
          photon_probe_fg_wsum_ += w_q;
          for (int j = 0; j < n_ret; ++j) {
            const int k = row[j];
            if (k >= cs && k < cs + nm) {
              fg_s[static_cast<size_t>(k - cs)] += w_q;
            }
          }
        }
        if (layer_idx == Ernie55Config::NUM_LAYERS - 1) return;
      }
      if (T <= 7 && has_p22_topk_) {
        const bool use_l7_cap = (layer_idx == 7 && T <= 7 && photon_enabled() && photon_mode_ == 0);
        const HrxBuffer& di_buf = use_l7_cap ? scratch_.dsa_idx_l7  : scratch_.dsa_idx;
        const HrxBuffer& dl_buf = use_l7_cap ? scratch_.dsa_lens_l7 : scratch_.dsa_lens;
        int32_t out_s_arg = idx_stride;
        hrx_buffer_ref_t ptr[5] = {scratch_.swa_len.ref(), scratch_.positions.ref(),
                                   scratch_.dsa_slots.ref(), di_buf.ref(), dl_buf.ref()};
        ctx_->dispatch(mod_p22_topk_, "dsa_idx_tree_patch",
                       static_cast<uint32_t>(T), 1, 1, ptr, 5, &out_s_arg, 4);
      }
      if (T >= 128 && !ctx_->capturing_graph()) ctx_->flush();
      if (sp_dsa) {
        std::printf("  [SUBPROF DSA_IDX L%d mk=%d] wqb=%.2f qrf=%.2f top8+dq=%.2f score=%.2f topk=%.2f\n",
                    layer_idx, idx_max_keys, di_wqb, di_qrf, di_top8, di_sc, di_tk);
        std::fflush(stdout);
      }
    }
  }

  d_mark(d_idxsc);
  // 3) DSA Core Sparse MLA Attention (nvfp4_ds_mla) -> dsa_attn_abs [T, 64, 512] BF16
  const uint32_t dsa_scale_u32 = f32_bits(1.0f / 16.0f);  // 1/sqrt(256)
  if (T >= 8) {
    static const bool use_p12_df16 = (!std::getenv("HTR_P12") || std::atoi(std::getenv("HTR_P12")) != 0);
    const int max_k = (photon_mode_ == 2 || photon_mode_ == 3 || photon_mode_ == 4) ? photon_max_k_end_ : (start_pos + T);
    const size_t f16_bytes = size_t(max_k + 1) * 1152ULL;
    if (has_dsa_f16_ && use_p12_df16 && T >= 64 && max_k <= 32768 && f16_bytes <= scratch_.attn_out.size()) {
      int32_t mk_arg = max_k;
      hrx_buffer_ref_t dqr[2] = {kv_ref, scratch_.attn_out.ref()};
      ctx_->dispatch(mod_dsa_f16_, "dsa_kv_dequant_nvfp4_to_f16",
                     static_cast<uint32_t>((max_k + 8) / 8), 1, 1, dqr, 2, &mk_arg, 4);
      struct { int32_t idx_s; uint32_t scale_u32; int32_t zslot; } fargs{idx_stride, dsa_scale_u32, max_k};
      hrx_buffer_ref_t frefs[6] = {scratch_.dsa_q_abs_f16.ref(), scratch_.attn_out.ref(), scratch_.dsa_idx.ref(),
                                   scratch_.dsa_lens.ref(), dsa.softmax_offset.ref(), scratch_.vha_out.ref()};
      static const bool use_p23_dsa = (!std::getenv("HTR_P23_DSA") || std::atoi(std::getenv("HTR_P23_DSA")) != 0);
      if (has_dsa_v24_ && use_e24_dsa_ && use_p23_dsa) {
        ctx_->dispatch(mod_dsa_v24_, "dsa_prefill_v24_c1a_bf16", static_cast<uint32_t>(T), 1, 1,
                       frefs, 6, &fargs, sizeof(fargs));
      } else if (has_p23_dsa_ && use_p23_dsa) {
        ctx_->dispatch(mod_p23_dsa_, "dsa_prefill_f16_bk32_wmma_bf16", static_cast<uint32_t>(T), 1, 1,
                       frefs, 6, &fargs, sizeof(fargs));
      } else {
        ctx_->dispatch(mod_dsa_f16_, "dsa_prefill_f16_wmma_bf16", static_cast<uint32_t>(T), 1, 1,
                       frefs, 6, &fargs, sizeof(fargs));
      }
    } else {
      struct { int32_t idx_s; uint32_t scale_u32; } pargs{idx_stride, dsa_scale_u32};
      hrx_buffer_ref_t prefs[6] = {scratch_.dsa_q_abs_f16.ref(), kv_ref, scratch_.dsa_idx.ref(),
                                   scratch_.dsa_lens.ref(), dsa.softmax_offset.ref(), scratch_.vha_out.ref()};
      ctx_->dispatch(mod_dsa_prod_, "dsa_prefill_nvfp4_wmma_bf16", static_cast<uint32_t>(T), 1, 1,
                     prefs, 6, &pargs, sizeof(pargs));
    }
  } else {
    constexpr int32_t S_SHIFT = 2;
    constexpr int32_t S_VAL = 1 << S_SHIFT;
    struct { int32_t idx_s, s_shift; uint32_t scale_u32; } dargs{idx_stride, S_SHIFT, dsa_scale_u32};
    const bool use_l7_cap = (layer_idx == 7 && T <= 7 && use_indexer && photon_enabled() && photon_mode_ == 0);
    const HrxBuffer& di_buf = use_l7_cap ? scratch_.dsa_idx_l7  : scratch_.dsa_idx;
    const HrxBuffer& dl_buf = use_l7_cap ? scratch_.dsa_lens_l7 : scratch_.dsa_lens;
    hrx_buffer_ref_t drefs[7] = {scratch_.dsa_q_abs_f16.ref(), kv_ref, di_buf.ref(),
                                 dl_buf.ref(), scratch_.attn_part_o.ref(),
                                 scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref()};
    ctx_->dispatch(mod_dsa_prod_, "dsa_decode_nvfp4_partial", static_cast<uint32_t>(T), 4, S_VAL,
                   drefs, 7, &dargs, sizeof(dargs));
    int32_t s_val = S_VAL;
    hrx_buffer_ref_t rrefs[5] = {scratch_.attn_part_o.ref(), scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref(),
                                 dsa.softmax_offset.ref(), scratch_.vha_out.ref()};
    ctx_->dispatch(mod_dsa_prod_, "dsa_decode_split_reduce_bf16", static_cast<uint32_t>(T), 64, 1,
                   rrefs, 5, &s_val, 4);
  }

  d_mark(d_attn);
  // 4) Post-projections: W_UV absorb -> VHA -> sigmoid(o_gate) * vha_out -> o_proj
  run_dsa_post_proj(layer_idx, scratch_.vha_out, out_bf16, T, use_fb_dsa);
  if (T >= 128 && !ctx_->capturing_graph()) ctx_->flush();
  d_mark(d_post);
  if (sp_dsa) {
    double tot = d_qa + d_qb + d_wuk + d_kv + d_idxk + d_idxsc + d_attn + d_post;
    std::printf("[SUBPROF DSA L%d T=4096 idx=%d mk=%d] tot=%.2fms (x6=%.0fms) | qa=%.2f qb=%.2f wuk=%.2f kv=%.2f idxk=%.2f idxsc=%.2f attn=%.2f post=%.2f\n",
                layer_idx, int(use_indexer), idx_max_keys, tot, tot*6.0, d_qa, d_qb, d_wuk, d_kv, d_idxk, d_idxsc, d_attn, d_post);
    std::fflush(stdout);
  }
}

void Ernie55Engine::run_lm_head_last_token(const HrxBuffer& res_in, int T) {
  // Slice last token [T-1] so prefill doesn't waste T x 201,216 LM-head compute!
  const size_t tok_bytes = 4ULL * 4096ULL * 2ULL;
  hrx_buffer_ref_t last_res{res_in.handle(), size_t(T - 1) * tok_bytes, tok_bytes};
  hrx_buffer_ref_t hc_refs[5] = {
      last_res, weights_.hc_head_fn_f32.ref(), weights_.hc_head_base_f32.ref(),
      weights_.hc_head_scale_f32.ref(), scratch_.sub_out.ref()};
  ctx_->dispatch(mod_mhc_prod_, "mhc_head_contract_f32", 1, 1, 1, hc_refs, 5);
  run_rmsnorm(scratch_.sub_out, weights_.final_norm, scratch_.final_h, 1, Ernie55Config::HIDDEN_SIZE);
  run_htr_k5_linear(weights_.lm_head, scratch_.final_h, scratch_.logits_bf16, 1, false);
  int32_t v_dim = Ernie55Config::VOCAB_SIZE;
  hrx_buffer_ref_t mrefs[4] = {scratch_.logits_bf16.ref(), weights_.multimax_ranges.ref(),
                               weights_.multimax_ts.ref(), scratch_.logits_f32.ref()};
  ctx_->dispatch(mod_misc_, "bf16_to_f32_multimax", Ernie55Config::VOCAB_SIZE / 512, 1, 1, mrefs, 4, &v_dim, 4);
  run_argmax_logits(1);
}

int32_t Ernie55Engine::forward_step(int seq_id, const std::vector<int32_t>& token_ids, int start_pos) {
  return forward_step_ex(seq_id, token_ids, start_pos, false, false, nullptr);
}

int32_t Ernie55Engine::forward_step_ex(int seq_id, const std::vector<int32_t>& token_ids, int start_pos,
                                       bool capture_aux, bool all_logits, std::vector<int32_t>* out_all_toks,
                                       const TreeVerifySpec* tree) {
  const int T_orig = static_cast<int>(token_ids.size());
  if (T_orig <= 0) return tok_.eos_id();
  if (!has_core_kernels()) {
    throw std::runtime_error("Missing core production .hsaco modules for 43L forward");
  }

  // Chunked prefill for long prompts (4K / 16K / 32K) keeping scratch_ tiny (~380 MiB)!
  if (T_orig > cfg_.max_batch_tokens && !all_logits) {
    const int chunk_sz = std::max(128, (cfg_.max_batch_tokens / 128) * 128);
    int off = 0;
    int32_t last_tok = tok_.eos_id();
    while (off < T_orig) {
      int rem = T_orig - off;
      int len = std::min(chunk_sz, rem);
      if (rem > chunk_sz && (rem - chunk_sz) < 128) {
        // Leave >= 128 tokens in the final chunk while keeping this chunk a multiple of 128
        // (e.g., rem=4097, chunk_sz=4096 -> len=3968 + final=129 instead of 4096 + 1!).
        len = ((rem - 128) / 128) * 128;
        if (len <= 0 || len > chunk_sz) len = chunk_sz;
      }
      const bool is_last = (off + len >= T_orig);
      std::vector<int32_t> slice(token_ids.begin() + off, token_ids.begin() + off + len);
      if (is_last) {
        last_tok = forward_step_ex(seq_id, slice, start_pos + off, capture_aux, false, out_all_toks);
        last_prefill_chunk_len_ = len;
      } else {
        const bool cap_first_anc = (capture_aux && (start_pos + off) == 0);
        forward_step_ex(seq_id, slice, start_pos + off, cap_first_anc, false, nullptr);
      }
      off += len;
    }
    return last_tok;
  }

  const int T = T_orig;
  if (!all_logits) last_prefill_chunk_len_ = T;

  auto* pos_p  = static_cast<int32_t*>(scratch_.positions.host_ptr());
  auto* sw_sl  = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
  auto* sw_beg = static_cast<int32_t*>(scratch_.swa_beg.host_ptr());
  auto* sw_len = static_cast<int32_t*>(scratch_.swa_len.host_ptr());
  auto* cp_len = static_cast<int32_t*>(scratch_.comp_len.host_ptr());
  auto* ds_sl  = static_cast<int32_t*>(scratch_.dsa_slots.host_ptr());
  auto* ds_len = static_cast<int32_t*>(scratch_.dsa_lens.host_ptr());
  auto* ds_idx = static_cast<int32_t*>(scratch_.dsa_idx.host_ptr());
  auto* ix_kl  = static_cast<int32_t*>(scratch_.idx_key_lens.host_ptr());
  auto* cp_psl = static_cast<int32_t*>(scratch_.comp_prefill_slots.host_ptr());

  const int swa_mask = kv_.swa_cap - 1;
  const int max_pos_end = start_pos + T;
  const bool use_t1_graph = (cfg_.use_decode_graph && T == 1 && seq_id == 0 && !capture_aux && !all_logits);
  const bool use_verify_graph = (cfg_.use_decode_graph && T >= 1 && T <= 48 && seq_id == 0 && capture_aux && all_logits);
  const bool use_indexer = (has_c128_idx_ && max_pos_end > 2048);
  const int idx_max_keys = use_indexer
      ? ((!use_t1_graph && !use_verify_graph && T >= 16)
             ? std::min(kv_.max_seq_len, ((max_pos_end + 15) / 16) * 16)
             : std::min(kv_.max_seq_len, ((max_pos_end + 4095) / 4096) * 4096))
      : 0;
  const bool defer_c128 = (use_t1_graph || use_verify_graph || (all_logits && T <= Ernie55Scratchpad::C128_MAX_SAVE_T));
  const int idx_stride = (use_t1_graph || use_verify_graph || use_indexer)
      ? Ernie55Scratchpad::DSA_IDX_STRIDE
      : std::min(2048, ((max_pos_end + 15) / 16) * 16);

  std::memcpy(scratch_.tok_ids.host_ptr(), token_ids.data(), size_t(T) * 4);
  if ((start_pos & 127) == 0 && T >= 128) {
    int c0 = start_pos >> 7;
    int nc = T / 128;
    for (int c = 0; c < nc; ++c) cp_psl[c] = c0 + c;
  }
  if (tree && static_cast<int>(tree->depths.size()) == T &&
      static_cast<int>(tree->masks.size()) == T && T <= 7 && (!use_indexer || has_p22_topk_)) {
    for (int i = 0; i < T; ++i) {
      const int d = tree->depths[static_cast<size_t>(i)];
      const int p_eff = start_pos + d;
      const uint16_t mask = tree->masks[static_cast<size_t>(i)];
      pos_p[i] = p_eff;
      sw_sl[i] = (start_pos + i) & swa_mask;
      const int win_beg = std::max(0, p_eff + 1 - Ernie55Config::HCA_SWA_WINDOW);
      const int past_len = start_pos - win_beg;
      int max_bit = 0;
      for (int j = 0; j < T; ++j) if ((mask >> j) & 1U) max_bit = j;
      const int tr_span = max_bit + 1;
      const int tot_len = past_len + tr_span;
      sw_beg[i] = win_beg & swa_mask;
      sw_len[i] = (tot_len & 0xFF) | ((tr_span & 0xFF) << 8) | (static_cast<int32_t>(mask) << 16);
      cp_len[i] = has_c128_idx_ ? (p_eff >> 7) : 0;
      ds_sl[i] = start_pos + i;
      ix_kl[i] = p_eff + 1;
      if (!use_indexer) {
        int32_t* row = ds_idx + size_t(i) * idx_stride;
        int j_out = 0;
        for (int k = 0; k < start_pos && j_out < idx_stride; ++k) row[j_out++] = k;
        for (int j = 0; j < T && j_out < idx_stride; ++j) {
          if ((mask >> j) & 1U) row[j_out++] = start_pos + j;
        }
        ds_len[i] = j_out;
        for (int j = j_out; j < idx_stride; ++j) row[j] = -1;
      }
    }
  } else {
  for (int i = 0; i < T; ++i) {
    int p = start_pos + i;
    pos_p[i] = p;
    sw_sl[i] = p & swa_mask;
    int slen = std::min(Ernie55Config::HCA_SWA_WINDOW, p + 1);
    sw_len[i] = slen;
    sw_beg[i] = (p + 1 - slen) & swa_mask;
    cp_len[i] = has_c128_idx_ ? (p >> 7) : 0;
    ds_sl[i] = p;
    ix_kl[i] = p + 1;
    if (!use_indexer || (p + 1 <= 2048)) {
      int dlen = std::min(idx_stride, p + 1);
      ds_len[i] = dlen;
      int32_t* row = ds_idx + size_t(i) * idx_stride;
      for (int j = 0; j < dlen; ++j) row[j] = j;
      for (int j = dlen; j < idx_stride; ++j) row[j] = -1;
    }
  }
  }

  auto emit_all_layers = [&]() {
    hrx_buffer_ref_t erefs[3] = {weights_.embed_tokens.ref(), scratch_.tok_ids.ref(), scratch_.x_bf16.ref()};
    int32_t hidden_i32_words = Ernie55Config::HIDDEN_SIZE / 2;
    ctx_->dispatch(mod_basic_, "embed_gather_bf16", static_cast<uint32_t>(T),
                   Ernie55Config::HIDDEN_SIZE / 512, 1, erefs, 3, &hidden_i32_words, 4);
    run_mhc_broadcast(T);

    const HrxBuffer* res_cur = &scratch_.res_a;
    const HrxBuffer* res_nxt = &scratch_.res_b;
    const int nlayers = static_cast<int>(weights_.layers.size());
    static const bool trace_pf = (std::getenv("HTR_TRACE_PREFILL") != nullptr);
    if (trace_pf && T >= 128) {
      std::fprintf(stderr, "[TRACE_PF] start_pos=%d T=%d idx=%d mk=%d cap_aux=%d\n",
                   start_pos, T, int(use_indexer), idx_max_keys, int(capture_aux));
    }
    for (int l = 0; l < nlayers; ++l) {
      if (trace_pf && T >= 128) {
        ctx_->sync();
        std::fprintf(stderr, "[TRACE_PF]  L%d (%s) start\n", l, weights_.layers[l].is_dsa ? "DSA" : "HCA");
      }
      const auto& L = weights_.layers[l];
      if (l == 0) {
        run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *res_cur, T);
      } else {
        run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_attn, L.input_norm, T);
        std::swap(res_cur, res_nxt);
      }
      // DSpark target_layer_ids = [40, 41, 42] (1-indexed -> mhc_post after layers 39, 40, 41!)
      // Right here, *res_cur IS mhc_post(l - 1) [T, 4, 4096]!
      if (capture_aux && has_dspark_ops_ && (l == 40 || l == 41 || l == 42)) {
        int32_t slot = l - 40;
        hrx_buffer_ref_t arefs[2] = {res_cur->ref(), scratch_.dspark_aux_cat.ref()};
        ctx_->dispatch(mod_dspark_ops_, "mhc_mean4_into_cat3_bf16", 8, static_cast<uint32_t>(T), 1,
                       arefs, 2, &slot, 4);
      }
      if (trace_pf && T >= 128) { ctx_->sync(); std::fprintf(stderr, "   L%d mhc_attn OK\n", l); }
      if (L.is_dsa) {
        run_dsa_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, T, start_pos, idx_stride, use_indexer, idx_max_keys);
      } else {
        run_hca_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, T, start_pos, defer_c128);
      }
      if (trace_pf && T >= 128) { ctx_->sync(); std::fprintf(stderr, "   L%d attn OK\n", l); }
      run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_ffn, L.post_attn_norm, T);
      std::swap(res_cur, res_nxt);
      if (trace_pf && T >= 128) { ctx_->sync(); std::fprintf(stderr, "   L%d mhc_ffn OK\n", l); }
      if (L.is_dense_mlp) {
        run_dense_mlp(l, scratch_.layer_in, scratch_.sub_out, T);
      } else {
        run_moe_block(l, scratch_.layer_in, scratch_.sub_out, T);
      }
      if (trace_pf && T >= 128) { ctx_->sync(); std::fprintf(stderr, "   L%d ffn OK\n", l); }
      if (photon_mode_ == 1 && photon_tdoc_ && l == photon_s1_layers_ - 1) {
        run_mhc_post_only(scratch_.sub_out, *res_cur, *res_nxt, T);
        ctx_->sync();
        const size_t h_off = static_cast<size_t>(photon_chunk_tok_off_) * 4ULL * ERNIE_PHOTON_H;
        ctx_->copy_d2h(*res_nxt, 0, photon_tdoc_->h_s1.data() + h_off,
                       static_cast<size_t>(T) * 4ULL * ERNIE_PHOTON_H * 2ULL);
      }
    }
    run_mhc_post_only(scratch_.sub_out, *res_cur, *res_nxt, T);
    if (all_logits) {
      run_lm_head_and_argmax(*res_nxt, T);
    } else {
      run_lm_head_last_token(*res_nxt, T);
    }
  };

  if (use_t1_graph) {
    if (!decode_graph_ready_ || decode_graph_idx_ != use_indexer || decode_graph_mk_ != idx_max_keys) {
      auto tg0 = std::chrono::steady_clock::now();
      decode_graph_t1_ = HrxGraph{};
      decode_graph_t1_.begin(ctx_->gpu());
      ctx_->set_capture_graph(&decode_graph_t1_);
      emit_all_layers();
      ctx_->set_capture_graph(nullptr);
      decode_graph_t1_.instantiate(ctx_->compute_queue());
      decode_graph_ready_ = true;
      decode_graph_idx_ = use_indexer;
      decode_graph_mk_ = idx_max_keys;
      double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
      std::printf("[HrxGraph] Instantiated full 43-layer T=1 decode graph (idx=%d mk=%d) in %.1f ms\n",
                  int(use_indexer), idx_max_keys, gms);
    }
    decode_graph_t1_.launch(ctx_->stream());
    ctx_->sync();
    if (defer_c128) {
      commit_c128_tokens(seq_id, start_pos, 0, 1);
      ctx_->sync();
    }
  } else if (use_verify_graph) {
    VerifyGraphKey vkey{T, use_indexer, idx_max_keys};
    HrxGraph* vg_hit = nullptr;
    for (size_t ci = 0; ci < verify_graph_cache_.size(); ++ci) {
      if (verify_graph_cache_[ci].key == vkey) {
        if (ci + 1 < verify_graph_cache_.size()) {
          auto ent = std::move(verify_graph_cache_[ci]);
          verify_graph_cache_.erase(verify_graph_cache_.begin() + ci);
          verify_graph_cache_.push_back(std::move(ent));
        }
        vg_hit = verify_graph_cache_.back().graph.get();
        break;
      }
    }
    if (!vg_hit) {
      auto tg0 = std::chrono::steady_clock::now();
      auto vg = std::make_unique<HrxGraph>();
      vg->begin(ctx_->gpu());
      ctx_->set_capture_graph(vg.get());
      emit_all_layers();
      ctx_->set_capture_graph(nullptr);
      vg->instantiate(ctx_->compute_queue());
      vg_hit = vg.get();
      if (verify_graph_cache_.size() >= MAX_CACHED_VERIFY_GRAPHS) {
        verify_graph_cache_.erase(verify_graph_cache_.begin());
      }
      verify_graph_cache_.push_back({vkey, std::move(vg)});
      double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
      std::printf("[HrxGraph] Instantiated full 43-layer T=%d DSpark verify graph (idx=%d mk=%d, cache=%zu) in %.1f ms\n",
                  T, int(use_indexer), idx_max_keys, verify_graph_cache_.size(), gms);
    }
    vg_hit->launch(ctx_->stream());
    ctx_->sync();
  } else {
    static const bool want_xray = (std::getenv("HTR_XRAY_PREFILL") && std::atoi(std::getenv("HTR_XRAY_PREFILL")) != 0);
    static const int want_xray_dec = std::getenv("HTR_XRAY_DECODE") ? std::atoi(std::getenv("HTR_XRAY_DECODE")) : 0;
    static int xray_dec_hits = 0;
    const bool do_xray_dec = (want_xray_dec > 0 && T == want_xray_dec && start_pos >= 64 && xray_dec_hits < 2);
    if (do_xray_dec) ++xray_dec_hits;
    const bool do_xray = (want_xray && T == 4096 && (start_pos == 0 || start_pos == 16384 || start_pos == 28672)) || do_xray_dec;
    if (do_xray) ctx_->xray_begin();
    emit_all_layers();
    if (do_xray) {
      char xtag[64];
      std::snprintf(xtag, sizeof(xtag), "T=%d pos=%d", T, start_pos);
      ctx_->xray_report(xtag);
    } else {
      ctx_->sync();
    }
    if (defer_c128 && !all_logits) {
      commit_c128_tokens(seq_id, start_pos, 0, T);
      ctx_->sync();
    }
  }
  if (T <= 7 && use_indexer && photon_mode_ == 0 && seq_id >= 0 &&
      seq_id < static_cast<int>(photon_live_dsa_active_.size()) &&
      photon_live_dsa_active_[static_cast<size_t>(seq_id)]) {
    record_photon_live_dsa_hits(seq_id, idx_stride);
  }

  if (capture_aux && start_pos == 0 && draft_.loaded && has_dspark_ops_ &&
      seq_id >= 0 && seq_id < static_cast<int>(draft_anchor_len_.size())) {
    static const int cfg_anc = []() {
      const char* ev = std::getenv("HTR_DSPARK_ANCHOR");
      if (!ev) return 32;
      int v = std::atoi(ev);
      return (v <= 0) ? 0 : std::min(32, (v == 1) ? 32 : v);
    }();
    if (cfg_anc > 0) {
      int n_anc = std::min({cfg_anc, T, kv_.max_comp});
      precompute_draft_anchor_kv(seq_id, n_anc);
      ctx_->sync();
    } else {
      draft_anchor_len_[seq_id] = 0;
    }
  }
  const auto* out_p = static_cast<const int32_t*>(scratch_.out_tok.host_ptr());
  if (out_all_toks) {
    out_all_toks->assign(out_p, out_p + (all_logits ? T : 1));
  }
  return out_p[0];
}

void Ernie55Engine::precompute_draft_context_kv(int seq_id, int start_pos, int num_ctx, int aux_src_offset) {
  if (num_ctx <= 0 || !draft_.loaded || !has_dspark_ops_) return;
  const int swa_mask = kv_.swa_cap - 1;
  auto* pos_p = static_cast<int32_t*>(scratch_.draft_ctx_pos.host_ptr());
  auto* sw_sl = static_cast<int32_t*>(scratch_.draft_ctx_slots.host_ptr());
  for (int i = 0; i < num_ctx; ++i) {
    int p = start_pos + i;
    pos_p[i] = p;
    sw_sl[i] = p & swa_mask;
  }

  // 1) main_x = rmsnorm(feature_proj(aux_cat[aux_src_offset ..]), feature_norm)
  const size_t aux_row_bytes = 3ULL * 4096ULL * 2ULL;
  hrx_buffer_ref_t aux_sl{scratch_.dspark_aux_cat.handle(),
                          size_t(aux_src_offset) * aux_row_bytes,
                          size_t(num_ctx) * aux_row_bytes};
  hrx_buffer_ref_t frefs[3] = {aux_sl, draft_.feature_proj.ref(), scratch_.dspark_main_x.ref()};
  static const bool use_e19_wmma_ds = (!std::getenv("HTR_E19_WMMA") || std::atoi(std::getenv("HTR_E19_WMMA")) != 0);
  if (num_ctx <= 32 && has_bf16_mt_ && use_e19_wmma_ds) {
    struct { int32_t T_d, m_dim, k_bytes; } fargs{num_ctx, 4096, 12288 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_wmma_t32_bm16_bf16", 4096 / 16, 1, 1,
                   frefs, 3, &fargs, sizeof(fargs));
  } else if (num_ctx >= 32 && has_bf16_wmma_) {
    struct { int32_t T_d, M, K; } wargs{num_ctx, 4096, 12288};
    ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", (4096 + 63) / 64,
                   static_cast<uint32_t>((num_ctx + 127) / 128), 1, frefs, 3, &wargs, sizeof(wargs));
  } else if (num_ctx >= 2 && has_bf16_mt_) {
    struct { int32_t T_d, m_dim, k_bytes; } fargs{num_ctx, 4096, 12288 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 4096 / 8, static_cast<uint32_t>((num_ctx + 7) / 8), 1,
                   frefs, 3, &fargs, sizeof(fargs));
  } else {
    struct { int32_t m_dim, k_bytes; } fargs{4096, 12288 * 2};
    ctx_->dispatch(mod_dspark_ops_, "bf16_gemv_nt_bf16", 4096 / 8, static_cast<uint32_t>(num_ctx), 1,
                   frefs, 3, &fargs, sizeof(fargs));
  }
  run_rmsnorm(scratch_.dspark_main_x, draft_.feature_norm, scratch_.dspark_main_x, num_ctx, 4096);

  // 2) For each of the 3 draft layers: linear_kv_proj(main_x) -> kv_norm -> FP8 SWA insert!
  const size_t swa_seq_bytes = size_t(kv_.swa_cap) * 584ULL;
  for (int d = 0; d < 3; ++d) {
    const auto& hca = draft_.layers[d].hca;
    run_htr_k5_linear(hca.kv_proj, scratch_.dspark_main_x, scratch_.kv_c, num_ctx, false);
    run_rmsnorm(scratch_.kv_c, hca.kv_norm, scratch_.kv_c, num_ctx, Ernie55Config::HCA_KV_LORA_RANK);
    hrx_buffer_ref_t swa_ref{kv_.draft_hca_layers[d].swa_kv.handle(),
                             size_t(seq_id) * swa_seq_bytes, swa_seq_bytes};
    int32_t do_rope = 1;
    hrx_buffer_ref_t irefs[5] = {scratch_.kv_c.ref(), scratch_.draft_ctx_slots.ref(),
                                 scratch_.draft_ctx_pos.ref(), kv_.rope_hca_cs.ref(), swa_ref};
    ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0", static_cast<uint32_t>(num_ctx), 1, 1,
                   irefs, 5, &do_rope, 4);
  }
}

void Ernie55Engine::precompute_draft_anchor_kv(int seq_id, int n_anc) {
  if (n_anc <= 0 || n_anc > 32 || !draft_.loaded || !has_dspark_ops_) return;
  const size_t aux_row_bytes = 3ULL * 4096ULL * 2ULL;
  hrx_buffer_ref_t aux_sl{scratch_.dspark_aux_cat.handle(), 0, size_t(n_anc) * aux_row_bytes};
  hrx_buffer_ref_t frefs[3] = {aux_sl, draft_.feature_proj.ref(), scratch_.dspark_main_x.ref()};
  static const bool use_e19_wmma_da = (!std::getenv("HTR_E19_WMMA") || std::atoi(std::getenv("HTR_E19_WMMA")) != 0);
  if (n_anc <= 32 && has_bf16_mt_ && use_e19_wmma_da) {
    struct { int32_t T_d, m_dim, k_bytes; } fargs{n_anc, 4096, 12288 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_wmma_t32_bm16_bf16", 4096 / 16, 1, 1,
                   frefs, 3, &fargs, sizeof(fargs));
  } else if (n_anc >= 32 && has_bf16_wmma_) {
    struct { int32_t T_d, M, K; } wargs{n_anc, 4096, 12288};
    ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", (4096 + 63) / 64,
                   static_cast<uint32_t>((n_anc + 127) / 128), 1, frefs, 3, &wargs, sizeof(wargs));
  } else if (n_anc >= 2 && has_bf16_mt_) {
    struct { int32_t T_d, m_dim, k_bytes; } fargs{n_anc, 4096, 12288 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 4096 / 8, static_cast<uint32_t>((n_anc + 7) / 8), 1,
                   frefs, 3, &fargs, sizeof(fargs));
  } else {
    struct { int32_t m_dim, k_bytes; } fargs{4096, 12288 * 2};
    ctx_->dispatch(mod_dspark_ops_, "bf16_gemv_nt_bf16", 4096 / 8, static_cast<uint32_t>(n_anc), 1,
                   frefs, 3, &fargs, sizeof(fargs));
  }
  run_rmsnorm(scratch_.dspark_main_x, draft_.feature_norm, scratch_.dspark_main_x, n_anc, 4096);
  for (int d = 0; d < 3; ++d) {
    const auto& hca = draft_.layers[d].hca;
    auto& dst_buf = kv_.draft_anchor_kvc[static_cast<size_t>(seq_id) * 3ULL + d];
    run_htr_k5_linear(hca.kv_proj, scratch_.dspark_main_x, scratch_.kv_c, n_anc, false);
    run_rmsnorm(scratch_.kv_c, hca.kv_norm, dst_buf, n_anc, Ernie55Config::HCA_KV_LORA_RANK);
  }
  draft_anchor_len_[seq_id] = n_anc;
}

void Ernie55Engine::refresh_draft_anchor_comp_kv(int seq_id, int cur_pos, int K, int n_anc, int batch_slot) {
  if (n_anc <= 0 || n_anc > 32) return;
  // Disjoint offset 128 + batch_slot*32 ints inside draft_ctx_{pos,slots} (512 ints allocated)
  // so B<=12 concurrent sequences NEVER race with async precompute_draft_context_kv ([0..127]) or each other!
  const size_t ANC_OFF_INTS = 128ULL + static_cast<size_t>(std::max(0, std::min(63, batch_slot))) * 32ULL;
  const size_t ANC_OFF_BYTES = ANC_OFF_INTS * 4ULL;
  auto* pos_p = static_cast<int32_t*>(scratch_.draft_ctx_pos.host_ptr()) + ANC_OFF_INTS;
  auto* cp_sl = static_cast<int32_t*>(scratch_.draft_ctx_slots.host_ptr()) + ANC_OFF_INTS;
  // Re-rotate anchors [0..n_anc-1] into [cur_pos + K - 128 .. cur_pos + K - 128 + n_anc - 1]
  // so relative distance Delta = pos_q - pos_eff stays strictly inside trained SWA-128 [1..127]!
  const int pos_base = cur_pos + K - Ernie55Config::HCA_SWA_WINDOW;
  for (int j = 0; j < n_anc; ++j) {
    cp_sl[j] = j;
    pos_p[j] = pos_base + j;
  }
  hrx_buffer_ref_t sl_ref{scratch_.draft_ctx_slots.handle(), ANC_OFF_BYTES, 32ULL * 4ULL};
  hrx_buffer_ref_t ps_ref{scratch_.draft_ctx_pos.handle(),   ANC_OFF_BYTES, 32ULL * 4ULL};
  const size_t cmp_seq_bytes = size_t(kv_.max_comp) * 584ULL;
  int32_t do_rope = 1;
  for (int d = 0; d < 3; ++d) {
    auto& src_buf = kv_.draft_anchor_kvc[static_cast<size_t>(seq_id) * 3ULL + d];
    hrx_buffer_ref_t cmp_ref{kv_.draft_hca_layers[d].comp_kv.handle(),
                             size_t(seq_id) * cmp_seq_bytes, cmp_seq_bytes};
    hrx_buffer_ref_t irefs[5] = {src_buf.ref(), sl_ref, ps_ref, kv_.rope_hca_cs.ref(), cmp_ref};
    ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0", static_cast<uint32_t>(n_anc), 1, 1,
                   irefs, 5, &do_rope, 4);
  }
}

void Ernie55Engine::run_dspark_draft(int seq_id, int32_t anchor_tok, int cur_pos, int K,
                                     std::vector<int32_t>& out_draft, bool allow_shortlist, bool run_markov_argmax) {
  constexpr int32_t NOISE_TOK = 1024;
  const int32_t V = (cfg_.dspark_shortlist && allow_shortlist) ? 65536 : Ernie55Config::VOCAB_SIZE;
  const int32_t GX = V / 256;
  const int swa_mask = kv_.swa_cap - 1;

  auto* tok_p  = static_cast<int32_t*>(scratch_.tok_ids.host_ptr());
  auto* dtok_p = static_cast<int32_t*>(scratch_.dspark_tok_buf.host_ptr());
  auto* pos_p  = static_cast<int32_t*>(scratch_.positions.host_ptr());
  auto* sw_sl  = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
  auto* sw_beg = static_cast<int32_t*>(scratch_.swa_beg.host_ptr());
  auto* sw_len = static_cast<int32_t*>(scratch_.swa_len.host_ptr());
  auto* cp_len = static_cast<int32_t*>(scratch_.comp_len.host_ptr());

  dtok_p[0] = anchor_tok;
  tok_p[0] = anchor_tok;
  for (int i = 1; i < K; ++i) tok_p[i] = NOISE_TOK;

  // Non-causal full-block SWA window + StreamingLLM re-RoPE comp_kv[0..n_anc-1] anchor pin past SWA-128!
  int slen = std::min(Ernie55Config::HCA_SWA_WINDOW, cur_pos + K);
  int sbeg = (cur_pos + K - slen) & swa_mask;
  int n_anc = 0;
  if (cur_pos + K > Ernie55Config::HCA_SWA_WINDOW &&
      seq_id >= 0 && seq_id < static_cast<int>(draft_anchor_len_.size()) &&
      draft_anchor_len_[seq_id] > 0) {
    n_anc = draft_anchor_len_[seq_id];
    refresh_draft_anchor_comp_kv(seq_id, cur_pos, K, n_anc);
  }
  for (int i = 0; i < K; ++i) {
    pos_p[i] = cur_pos + i;
    sw_sl[i] = (cur_pos + i) & swa_mask;
    sw_len[i] = slen;
    sw_beg[i] = sbeg;
    cp_len[i] = n_anc;
  }

  auto emit_draft = [&]() {
    hrx_buffer_ref_t erefs[3] = {weights_.embed_tokens.ref(), scratch_.tok_ids.ref(), scratch_.x_bf16.ref()};
    int32_t hidden_i32_words = Ernie55Config::HIDDEN_SIZE / 2;
    ctx_->dispatch(mod_basic_, "embed_gather_bf16", static_cast<uint32_t>(K),
                   Ernie55Config::HIDDEN_SIZE / 512, 1, erefs, 3, &hidden_i32_words, 4);
    run_mhc_broadcast(K);

    const HrxBuffer* res_cur = &scratch_.res_a;
    const HrxBuffer* res_nxt = &scratch_.res_b;
    for (int d = 0; d < 3; ++d) {
      const auto& L = draft_.layers[d];
      if (d == 0) {
        run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *res_cur, K);
      } else {
        run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_attn, L.input_norm, K);
        std::swap(res_cur, res_nxt);
      }
      run_hca_layer(L.hca, kv_.draft_hca_layers[d], seq_id, scratch_.layer_in, scratch_.sub_out, K, 0, true);
      run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_ffn, L.post_attn_norm, K);
      std::swap(res_cur, res_nxt);
      run_moe_layer(L.moe, scratch_.layer_in, scratch_.sub_out, K);
    }
    run_mhc_post_only(scratch_.sub_out, *res_cur, *res_nxt, K);
    run_mhc_head_contract_w(*res_nxt, draft_.hc_head_fn_f32, draft_.hc_head_base_f32,
                            draft_.hc_head_scale_f32, scratch_.sub_out, K);
    run_rmsnorm(scratch_.sub_out, draft_.final_norm, scratch_.final_h, K, Ernie55Config::HIDDEN_SIZE);
    // Shared target LM head -> raw BF16 base_logits [K, V] (65K shortlist or full 201K!)
    run_htr_k5_linear(weights_.lm_head, scratch_.final_h, scratch_.logits_bf16, K, false, V);

    // K sequential fused Markov steps (ZERO CPU-GPU syncs, 100% inside draft_graph_! Skipped in T>0 prob mode!)
    if (run_markov_argmax) for (int step = 0; step < K; ++step) {
      hrx_buffer_ref_t base_row{scratch_.logits_bf16.handle(), size_t(step) * V * 2ULL, size_t(V) * 2ULL};
      int32_t tok_slot = step;
      hrx_buffer_ref_t mrefs[9] = {
          scratch_.dspark_tok_buf.ref(), draft_.markov_w1_t.ref(),
          draft_.markov_w2_q4.ref(), draft_.markov_w2_sc.ref(),
          base_row, weights_.multimax_ranges.ref(), weights_.multimax_ts.ref(),
          scratch_.argmax_pv.ref(), scratch_.argmax_pi.ref()};
      static const bool use_p29_dspark_rt = (!std::getenv("HTR_DSPARK_P29") || std::atoi(std::getenv("HTR_DSPARK_P29")) != 0);
      if (has_p29_dspark_ && use_p29_dspark_rt) {
        ctx_->dispatch(mod_p29_dspark_, "dspark_markov_q4_multimax_argmax_s1_v2", GX, 1, 1,
                       mrefs, 9, &tok_slot, 4);
      } else {
        ctx_->dispatch(mod_dspark_ops_, "dspark_markov_q4_multimax_argmax_s1", GX, 1, 1,
                       mrefs, 9, &tok_slot, 4);
      }
      int32_t gx = GX;
      hrx_buffer_ref_t out_slot{scratch_.dspark_tok_buf.handle(), size_t(step + 1) * 4ULL, 4ULL};
      hrx_buffer_ref_t s2[3] = {scratch_.argmax_pv.ref(), scratch_.argmax_pi.ref(), out_slot};
      ctx_->dispatch(mod_misc_, "argmax_f32_stage2", 1, 1, 1, s2, 3, &gx, 4);
    }
  };

  if (cfg_.use_decode_graph && seq_id >= 0) {
    HrxGraph* g_hit = nullptr;
    for (size_t ci = 0; ci < draft_graph_cache_.size(); ++ci) {
      const auto& e = draft_graph_cache_[ci];
      if (e.seq_id == seq_id && e.K == K && e.V == V && e.argmax == run_markov_argmax) {
        if (ci + 1 < draft_graph_cache_.size()) {
          DraftGraphSlot ent = std::move(draft_graph_cache_[ci]);
          draft_graph_cache_.erase(draft_graph_cache_.begin() + static_cast<ptrdiff_t>(ci));
          draft_graph_cache_.push_back(std::move(ent));
        }
        g_hit = &draft_graph_cache_.back().graph;
        break;
      }
    }
    if (!g_hit) {
      auto tg0 = std::chrono::steady_clock::now();
      DraftGraphSlot slot;
      slot.graph.begin(ctx_->gpu());
      ctx_->set_capture_graph(&slot.graph);
      emit_draft();
      ctx_->set_capture_graph(nullptr);
      slot.graph.instantiate(ctx_->compute_queue());
      slot.seq_id = seq_id;
      slot.K = K;
      slot.V = V;
      slot.argmax = run_markov_argmax;
      if (draft_graph_cache_.size() >= MAX_DRAFT_GRAPHS) {
        draft_graph_cache_.erase(draft_graph_cache_.begin());
      }
      draft_graph_cache_.push_back(std::move(slot));
      g_hit = &draft_graph_cache_.back().graph;
      double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
      std::printf("[HrxGraph] Instantiated 3-layer DSpark s=%d K=%d V=%d am=%d (cache=%zu) in %.1f ms\n",
                  seq_id, K, V, int(run_markov_argmax), draft_graph_cache_.size(), gms);
    }
    g_hit->launch(ctx_->stream());
    ctx_->sync();
  } else {
    emit_draft();
    ctx_->sync();
  }

  out_draft.resize(K);
  for (int i = 0; i < K; ++i) out_draft[i] = dtok_p[i + 1];
}

void Ernie55Engine::copy_target_logits_f32(int T, std::vector<float>& out_logits, int vocab_v) const {
  const size_t n = static_cast<size_t>(T) * static_cast<size_t>(vocab_v);
  out_logits.resize(n);
  ctx_->copy_d2h(scratch_.logits_f32, 0, out_logits.data(), n * sizeof(float));
}

void Ernie55Engine::copy_target_logits_f32_row(int row, std::vector<float>& out_row, int vocab_v) const {
  out_row.resize(static_cast<size_t>(vocab_v));
  const size_t byte_off = static_cast<size_t>(row) * static_cast<size_t>(vocab_v) * sizeof(float);
  ctx_->copy_d2h(scratch_.logits_f32, byte_off, out_row.data(), static_cast<size_t>(vocab_v) * sizeof(float));
}

bool Ernie55Engine::gpu_sparse_filter_enabled() const {
  static const bool env_on = (!std::getenv("HTR_GPU_SPARSE_FILTER") || std::atoi(std::getenv("HTR_GPU_SPARSE_FILTER")) != 0);
  if (!has_sparse_filter_) return false;
  return (sf_override_ >= 0) ? (sf_override_ != 0) : env_on;
}

void Ernie55Engine::print_and_reset_sf_stats(const char* tag) const {
  uint64_t tot = sf_hits_ + sf_ovfs_;
  std::printf("  [SF-STATS %s] hits=%llu ovfs=%llu (hit_rate=%.1f%%, avg_cands=%.1f)\n",
              tag, (unsigned long long)sf_hits_, (unsigned long long)sf_ovfs_,
              tot ? 100.0 * double(sf_hits_) / double(tot) : 0.0,
              sf_hits_ ? double(sf_cand_sum_) / double(sf_hits_) : 0.0);
  sf_hits_ = sf_ovfs_ = sf_cand_sum_ = 0;
}

bool Ernie55Engine::run_gpu_sparse_filter(int T, int V, const float* deltas, double* out_gpu_ms) const {
  if (!gpu_sparse_filter_enabled() || T <= 0 || T > scratch_.sf_max_t) return false;
  auto t0 = out_gpu_ms ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  std::memcpy(scratch_.sf_delta.host_ptr(), deltas, static_cast<size_t>(T) * sizeof(float));
  struct { int32_t v_dim, cap; } sargs{V, SF_CAP};
  hrx_buffer_ref_t srefs[4] = {
      scratch_.logits_f32.ref(), scratch_.sf_delta.ref(),
      scratch_.sf_meta.ref(), scratch_.sf_cands.ref()};
  ctx_->dispatch(mod_sparse_filter_, "gpu_sparse_filter_logits_f32",
                 static_cast<uint32_t>(T), 1, 1, srefs, 4, &sargs, sizeof(sargs));
  ctx_->sync();
  if (out_gpu_ms) {
    *out_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return true;
}

bool Ernie55Engine::run_dspark_draft_step_filtered_gpu(const std::vector<int32_t>& prev_toks,
                                                       int step, int K, int B, int V,
                                                       const float* deltas,
                                                       std::vector<float>& fallback_logits_f32,
                                                       double* out_gpu_ms,
                                                       double* out_d2h_ms) {
  if (!gpu_sparse_filter_enabled() || B <= 0 || B > scratch_.sf_max_t) {
    run_dspark_draft_step_logits_gpu(prev_toks, step, K, B, fallback_logits_f32, out_gpu_ms, out_d2h_ms, V);
    return false;
  }
  const int GX = V / 256;
  const bool prof = (out_gpu_ms != nullptr);
  auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto* dtok_p = static_cast<int32_t*>(scratch_.dspark_tok_buf.host_ptr());
  for (int b = 0; b < B; ++b) dtok_p[b * 16 + step] = prev_toks[b];
  std::memcpy(scratch_.sf_delta.host_ptr(), deltas, static_cast<size_t>(B) * sizeof(float));
  hrx_buffer_ref_t mrefs[8] = {
      scratch_.dspark_tok_buf.ref(), draft_.markov_w1_t.ref(),
      draft_.markov_w2_q4.ref(), draft_.markov_w2_sc.ref(),
      scratch_.logits_bf16.ref(), weights_.multimax_ranges.ref(), weights_.multimax_ts.ref(),
      scratch_.logits_f32.ref()};
  static const bool use_p29_dspark_rt = (!std::getenv("HTR_DSPARK_P29") || std::atoi(std::getenv("HTR_DSPARK_P29")) != 0);
  if (has_p29_dspark_ && use_p29_dspark_rt && B >= 2 && B <= 8) {
    struct { int32_t tok_base, tok_stride, row_base_b, row_stride_b, out_stride_b, b_dim; } mbargs{
        step, 16, step * V * 2, K * V * 2, V * 4, B};
    ctx_->dispatch(mod_p29_dspark_, "dspark_markov_q4_multimax_logits_f32_mb",
                   static_cast<uint32_t>(GX), 1, 1, mrefs, 8, &mbargs, sizeof(mbargs));
  } else {
    struct { int32_t tok_base, tok_stride, row_base_b, row_stride_b, out_stride_b; } margs{
        step, 16, step * V * 2, K * V * 2, V * 4};
    ctx_->dispatch(mod_dspark_ops_, "dspark_markov_q4_multimax_logits_f32_batch",
                   static_cast<uint32_t>(GX), static_cast<uint32_t>(B), 1, mrefs, 8, &margs, sizeof(margs));
  }
  struct { int32_t v_dim, cap; } sargs{V, SF_CAP};
  hrx_buffer_ref_t srefs[4] = {
      scratch_.logits_f32.ref(), scratch_.sf_delta.ref(),
      scratch_.sf_meta.ref(), scratch_.sf_cands.ref()};
  ctx_->dispatch(mod_sparse_filter_, "gpu_sparse_filter_logits_f32",
                 static_cast<uint32_t>(B), 1, 1, srefs, 4, &sargs, sizeof(sargs));
  ctx_->sync();
  if (out_gpu_ms) {
    *out_gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  return true;
}

float Ernie55Engine::resolve_filtered_probs_row(int row, int V, const SamplingParams& sp,
                                                bool gpu_filtered, const float* fallback_all_logits,
                                                SparseProbs& out_probs, SamplerScratch& scratch,
                                                std::vector<float>& row_fallback_buf) const {
  if (gpu_filtered && can_gpu_sparse_filter(sp, V)) {
    const auto* meta_p = static_cast<const uint32_t*>(scratch_.sf_meta.host_ptr());
    float max_logit = 0.0f;
    std::memcpy(&max_logit, &meta_p[row * 2 + 0], 4);
    const uint32_t raw_cnt = meta_p[row * 2 + 1];
    if (raw_cnt > 0 && raw_cnt <= static_cast<uint32_t>(SF_CAP)) {
      ++sf_hits_; sf_cand_sum_ += raw_cnt;
      const auto* cands_p = static_cast<const SparseLogitCand*>(scratch_.sf_cands.host_ptr())
                            + static_cast<size_t>(row) * static_cast<size_t>(SF_CAP);
      return compute_filtered_probs_from_cands(cands_p, static_cast<int>(raw_cnt), max_logit,
                                               V, sp, out_probs, scratch);
    }
    ++sf_ovfs_;
    // Overflow (>SF_CAP) or non-sparse config: exact per-row D2H fallback
    copy_target_logits_f32_row(row, row_fallback_buf, V);
    return compute_filtered_probs_sparse(row_fallback_buf.data(), V, sp, out_probs, scratch);
  }
  if (gpu_filtered) {
    copy_target_logits_f32_row(row, row_fallback_buf, V);
    return compute_filtered_probs_sparse(row_fallback_buf.data(), V, sp, out_probs, scratch);
  }
  return compute_filtered_probs_sparse(fallback_all_logits + static_cast<size_t>(row) * static_cast<size_t>(V),
                                       V, sp, out_probs, scratch);
}

int32_t Ernie55Engine::resolve_argmax_row(int row, int V, bool gpu_filtered,
                                          const float* fallback_all_logits,
                                          std::vector<float>& row_fallback_buf) const {
  if (gpu_filtered) {
    const auto* meta_p = static_cast<const uint32_t*>(scratch_.sf_meta.host_ptr());
    const uint32_t raw_cnt = meta_p[row * 2 + 1];
    if (raw_cnt > 0 && raw_cnt <= static_cast<uint32_t>(SF_CAP)) {
      const auto* cands_p = static_cast<const SparseLogitCand*>(scratch_.sf_cands.host_ptr())
                            + static_cast<size_t>(row) * static_cast<size_t>(SF_CAP);
      int32_t best_id = cands_p[0].id;
      float best_v = cands_p[0].logit;
      for (uint32_t k = 1; k < raw_cnt; ++k) {
        if (cands_p[k].logit > best_v || (cands_p[k].logit == best_v && cands_p[k].id < best_id)) {
          best_v = cands_p[k].logit;
          best_id = cands_p[k].id;
        }
      }
      return best_id;
    }
    copy_target_logits_f32_row(row, row_fallback_buf, V);
    const float* r = row_fallback_buf.data();
    int32_t best_id = 0; float best_v = r[0];
    for (int v = 1; v < V; ++v) if (r[v] > best_v) { best_v = r[v]; best_id = v; }
    return best_id;
  }
  const float* r = fallback_all_logits + static_cast<size_t>(row) * static_cast<size_t>(V);
  int32_t best_id = 0; float best_v = r[0];
  for (int v = 1; v < V; ++v) if (r[v] > best_v) { best_v = r[v]; best_id = v; }
  return best_id;
}

void Ernie55Engine::copy_draft_base_logits_bf16(int T, std::vector<uint16_t>& out_logits) const {
  const size_t n = static_cast<size_t>(T) * Ernie55Config::VOCAB_SIZE;
  out_logits.resize(n);
  ctx_->copy_d2h(scratch_.logits_bf16, 0, out_logits.data(), n * sizeof(uint16_t));
}

void Ernie55Engine::compute_dspark_confidence_head(int B, int K, const int32_t* prev_toks,
                                                   std::vector<float>& out_conf) const {
  const int BK = B * K;
  out_conf.assign(static_cast<size_t>(BK), 1.0f);
  if (BK <= 0 || draft_.conf_head_w.size() != Ernie55Config::HIDDEN_SIZE + 256) return;
  constexpr int H = Ernie55Config::HIDDEN_SIZE;
  constexpr int R = 256;
  std::vector<uint16_t> h_bf16(static_cast<size_t>(BK) * H);
  ctx_->copy_d2h(scratch_.final_h, 0, h_bf16.data(), h_bf16.size() * sizeof(uint16_t));
  const uint16_t* mw1 = static_cast<const uint16_t*>(draft_.markov_w1_t.host_ptr());
  const float* wh = draft_.conf_head_w.data();
  const float* wm = wh + H;
  auto bf16_to_f32_fast = [](uint16_t u) -> float {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  for (int idx = 0; idx < BK; ++idx) {
    const uint16_t* hr = h_bf16.data() + static_cast<size_t>(idx) * H;
    int32_t pt = prev_toks[idx];
    if (pt < 0 || pt >= Ernie55Config::VOCAB_SIZE) pt = 0;
    const uint16_t* mr = mw1 + static_cast<size_t>(pt) * R;
    float acc = 0.0f;
    for (int j = 0; j < H; ++j) acc += wh[j] * bf16_to_f32_fast(hr[j]);
    for (int j = 0; j < R; ++j) acc += wm[j] * bf16_to_f32_fast(mr[j]);
    out_conf[idx] = 1.0f / (1.0f + std::exp(-acc));
  }
}

void Ernie55Engine::run_dspark_draft_step_logits_gpu(const std::vector<int32_t>& prev_toks,
                                                     int step, int K, int B,
                                                     std::vector<float>& out_logits_f32,
                                                     double* out_gpu_ms,
                                                     double* out_d2h_ms,
                                                     int vocab_v) {
  const int V = vocab_v;
  const int GX = V / 256;
  const bool prof = (out_gpu_ms != nullptr || out_d2h_ms != nullptr);
  auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  auto* dtok_p = static_cast<int32_t*>(scratch_.dspark_tok_buf.host_ptr());
  for (int b = 0; b < B; ++b) {
    dtok_p[b * 16 + step] = prev_toks[b];
  }
  hrx_buffer_ref_t mrefs[8] = {
      scratch_.dspark_tok_buf.ref(), draft_.markov_w1_t.ref(),
      draft_.markov_w2_q4.ref(), draft_.markov_w2_sc.ref(),
      scratch_.logits_bf16.ref(), weights_.multimax_ranges.ref(), weights_.multimax_ts.ref(),
      scratch_.logits_f32.ref()};
  static const bool use_p29_dspark_rt = (!std::getenv("HTR_DSPARK_P29") || std::atoi(std::getenv("HTR_DSPARK_P29")) != 0);
  if (has_p29_dspark_ && use_p29_dspark_rt && B >= 2 && B <= 8) {
    struct { int32_t tok_base, tok_stride, row_base_b, row_stride_b, out_stride_b, b_dim; } mbargs{
        step, 16, step * V * 2, K * V * 2, V * 4, B};
    ctx_->dispatch(mod_p29_dspark_, "dspark_markov_q4_multimax_logits_f32_mb",
                   static_cast<uint32_t>(GX), 1, 1,
                   mrefs, 8, &mbargs, sizeof(mbargs));
  } else {
    struct { int32_t tok_base, tok_stride, row_base_b, row_stride_b, out_stride_b; } margs{
        step, 16, step * V * 2, K * V * 2, V * 4};
    ctx_->dispatch(mod_dspark_ops_, "dspark_markov_q4_multimax_logits_f32_batch",
                   static_cast<uint32_t>(GX), static_cast<uint32_t>(B), 1,
                   mrefs, 8, &margs, sizeof(margs));
  }
  ctx_->sync();
  auto t1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  copy_target_logits_f32(B, out_logits_f32, V);
  if (prof) {
    auto t2 = std::chrono::steady_clock::now();
    if (out_gpu_ms) *out_gpu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_d2h_ms) *out_d2h_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
  }
}

void Ernie55Engine::run_dspark_draft_prob_sparse(int seq_id, int32_t anchor_tok, int cur_pos, int K,
                                                 const SamplingParams& sp, SamplerRng& rng,
                                                 std::vector<int32_t>& out_draft,
                                                 std::vector<SparseProbs>& out_probs,
                                                 int& out_k_eff,
                                                 bool allow_shortlist) {
  static const bool use_prob_sl = (!std::getenv("HTR_DSPARK_PROB_SHORTLIST") || std::atoi(std::getenv("HTR_DSPARK_PROB_SHORTLIST")) != 0);
  const bool do_sl = (cfg_.dspark_shortlist && use_prob_sl && allow_shortlist && anchor_tok < 65536);
  std::vector<int32_t> greedy_dummy;
  run_dspark_draft(seq_id, anchor_tok, cur_pos, K, greedy_dummy, /*allow_shortlist=*/do_sl, /*run_markov_argmax=*/false);

  const int V = do_sl ? 65536 : Ernie55Config::VOCAB_SIZE;
  out_draft.clear();
  if (static_cast<int>(out_probs.size()) < K) out_probs.resize(static_cast<size_t>(K));

  std::vector<int32_t> prev_vec(1, anchor_tok);
  float d1 = can_gpu_sparse_filter(sp, V) ? (18.1f * sp.temperature) : -1.0f;
  std::vector<float> row_fb;
  int used = 0;
  for (int i = 0; i < K; ++i) {
    bool gfilt = run_dspark_draft_step_filtered_gpu(prev_vec, i, K, 1, V, &d1, draft_step_logits_);
    (void)resolve_filtered_probs_row(0, V, sp, gfilt, draft_step_logits_.data(),
                                     out_probs[static_cast<size_t>(i)], sampler_scratch_, row_fb);
    int32_t tok = sample_from_sparse_probs(out_probs[static_cast<size_t>(i)], rng);
    float tok_conf = out_probs[static_cast<size_t>(i)].prob_of(tok);
    out_draft.push_back(tok);
    ++used;
    prev_vec[0] = tok;
    if (sp.conf_trunc_thresh > 0.0f && (i + 1) < K && tok_conf < sp.conf_trunc_thresh) {
      break;
    }
  }
  out_k_eff = used;
}

void Ernie55Engine::run_dspark_draft_prob(int seq_id, int32_t anchor_tok, int cur_pos, int K,
                                          const SamplingParams& sp, SamplerRng& rng,
                                          std::vector<int32_t>& out_draft,
                                          std::vector<std::vector<float>>& out_probs,
                                          int& out_k_eff) {
  // 1) Run the 3-layer DSpark backbone (+ full V=201,216 LM head -> scratch_.logits_bf16 [K, V]) via draft_graph_!
  std::vector<int32_t> greedy_dummy;
  run_dspark_draft(seq_id, anchor_tok, cur_pos, K, greedy_dummy, /*allow_shortlist=*/false, /*run_markov_argmax=*/false);

  // 2) Run MALL-resident GPU Markov+MultiMax logits_f32 kernel (~0.18 ms/step) + fast O(V) CPU filtered sampling!
  constexpr int V = Ernie55Config::VOCAB_SIZE;
  out_draft.clear();
  out_probs.clear();
  out_draft.reserve(K);
  out_probs.reserve(K);

  std::vector<float> step_logits;
  std::vector<int32_t> prev_vec(1, anchor_tok);
  for (int i = 0; i < K; ++i) {
    run_dspark_draft_step_logits_gpu(prev_vec, i, K, 1, step_logits);
    std::vector<float> q_probs;
    (void)compute_filtered_probs(step_logits.data(), V, sp, q_probs);
    int32_t tok = sample_from_probs(q_probs.data(), V, rng);
    float tok_conf = q_probs[tok];
    out_draft.push_back(tok);
    out_probs.push_back(std::move(q_probs));
    prev_vec[0] = tok;
    // Optional confidence-based verify tail truncation (keeps >=1 draft token, drops low-confidence tail!)
    if (sp.conf_trunc_thresh > 0.0f && (i + 1) < K && tok_conf < sp.conf_trunc_thresh) {
      break;
    }
  }
  out_k_eff = static_cast<int>(out_draft.size());
}

void Ernie55Engine::profile_decode_t1(int seq_id, int32_t token_id, int pos) {
  auto* pos_p  = static_cast<int32_t*>(scratch_.positions.host_ptr());
  auto* sw_sl  = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
  auto* sw_beg = static_cast<int32_t*>(scratch_.swa_beg.host_ptr());
  auto* sw_len = static_cast<int32_t*>(scratch_.swa_len.host_ptr());
  auto* cp_len = static_cast<int32_t*>(scratch_.comp_len.host_ptr());
  auto* ds_sl  = static_cast<int32_t*>(scratch_.dsa_slots.host_ptr());
  auto* ds_len = static_cast<int32_t*>(scratch_.dsa_lens.host_ptr());
  auto* ds_idx = static_cast<int32_t*>(scratch_.dsa_idx.host_ptr());
  const int swa_mask = kv_.swa_cap - 1;
  pos_p[0] = pos;
  sw_sl[0] = pos & swa_mask;
  sw_len[0] = std::min(Ernie55Config::HCA_SWA_WINDOW, pos + 1);
  sw_beg[0] = (pos + 1 - sw_len[0]) & swa_mask;
  cp_len[0] = 0;
  ds_sl[0] = pos;
  ds_len[0] = std::min(2048, pos + 1);
  for (int j = 0; j < ds_len[0]; ++j) ds_idx[j] = j;
  for (int j = ds_len[0]; j < 2048; ++j) ds_idx[j] = -1;

  auto time_ms = [&](auto&& fn) -> double {
    ctx_->sync();
    auto t0 = std::chrono::steady_clock::now();
    fn();
    ctx_->sync();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  double t_emb = time_ms([&]() { run_embed(&token_id, 1); run_mhc_broadcast(1); });
  double t_mhc = 0, t_hca = 0, t_dsa = 0, t_mlp = 0, t_moe = 0;
  const HrxBuffer* res_cur = &scratch_.res_a;
  const HrxBuffer* res_nxt = &scratch_.res_b;
  const int nlayers = static_cast<int>(weights_.layers.size());
  for (int l = 0; l < nlayers; ++l) {
    const auto& L = weights_.layers[l];
    t_mhc += time_ms([&]() {
      if (l == 0) run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *res_cur, 1);
      else { run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_attn, L.input_norm, 1); std::swap(res_cur, res_nxt); }
    });
    if (L.is_dsa) t_dsa += time_ms([&]() { run_dsa_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, 1, pos, 2048); });
    else          t_hca += time_ms([&]() { run_hca_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, 1, pos); });
    t_mhc += time_ms([&]() {
      run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_ffn, L.post_attn_norm, 1);
      std::swap(res_cur, res_nxt);
    });
    if (L.is_dense_mlp) t_mlp += time_ms([&]() { run_dense_mlp(l, scratch_.layer_in, scratch_.sub_out, 1); });
    else                t_moe += time_ms([&]() { run_moe_block(l, scratch_.layer_in, scratch_.sub_out, 1); });
  }
  double t_lm = time_ms([&]() {
    run_mhc_post_only(scratch_.sub_out, *res_cur, *res_nxt, 1);
    run_lm_head_last_token(*res_nxt, 1);
  });
  double tot = t_emb + t_mhc + t_hca + t_dsa + t_mlp + t_moe + t_lm;
  std::printf("[PROFILE T=1 (sync-per-op)] total=%.2f ms | emb=%.2f mhc=%.2f hca37=%.2f dsa6=%.2f mlp0=%.2f moe42=%.2f lm=%.2f\n",
              tot, t_emb, t_mhc, t_hca, t_dsa, t_mlp, t_moe, t_lm);
}


void Ernie55Engine::profile_t(int T, int start_pos) {
  auto* tok_p  = static_cast<int32_t*>(scratch_.tok_ids.host_ptr());
  auto* pos_p  = static_cast<int32_t*>(scratch_.positions.host_ptr());
  auto* sw_sl  = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
  auto* sw_beg = static_cast<int32_t*>(scratch_.swa_beg.host_ptr());
  auto* sw_len = static_cast<int32_t*>(scratch_.swa_len.host_ptr());
  auto* cp_len = static_cast<int32_t*>(scratch_.comp_len.host_ptr());
  auto* ds_sl  = static_cast<int32_t*>(scratch_.dsa_slots.host_ptr());
  auto* ds_len = static_cast<int32_t*>(scratch_.dsa_lens.host_ptr());
  auto* ds_idx = static_cast<int32_t*>(scratch_.dsa_idx.host_ptr());
  auto* ix_kl  = static_cast<int32_t*>(scratch_.idx_key_lens.host_ptr());
  auto* cp_psl = static_cast<int32_t*>(scratch_.comp_prefill_slots.host_ptr());
  const int swa_mask = kv_.swa_cap - 1;
  const int max_pos_end = start_pos + T;
  const bool use_idx = (has_c128_idx_ && max_pos_end > 2048);
  const int idx_mk = use_idx ? std::min(kv_.max_seq_len, ((max_pos_end + 15) / 16) * 16) : 0;
  const int idx_stride = Ernie55Scratchpad::DSA_IDX_STRIDE;
  if ((start_pos & 127) == 0 && T >= 128) {
    for (int c = 0; c < T / 128; ++c) cp_psl[c] = (start_pos >> 7) + c;
  }
  for (int i = 0; i < T; ++i) {
    int p = start_pos + i;
    tok_p[i] = 1000 + (i % 500);
    pos_p[i] = p;
    sw_sl[i] = p & swa_mask;
    int slen = std::min(Ernie55Config::HCA_SWA_WINDOW, p + 1);
    sw_len[i] = slen;
    sw_beg[i] = (p + 1 - slen) & swa_mask;
    cp_len[i] = has_c128_idx_ ? (p >> 7) : 0;
    ds_sl[i] = p;
    ix_kl[i] = p + 1;
    if (!use_idx) {
      int dlen = std::min(idx_stride, p + 1);
      ds_len[i] = dlen;
      int32_t* row = ds_idx + size_t(i) * idx_stride;
      for (int j = 0; j < dlen; ++j) row[j] = j;
      for (int j = dlen; j < idx_stride; ++j) row[j] = -1;
    }
  }
  auto time_ms = [&](auto&& fn) -> double {
    ctx_->sync();
    auto t0 = std::chrono::steady_clock::now();
    fn();
    ctx_->sync();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  double t_emb = time_ms([&]() {
    hrx_buffer_ref_t erefs[3] = {weights_.embed_tokens.ref(), scratch_.tok_ids.ref(), scratch_.x_bf16.ref()};
    int32_t hw = Ernie55Config::HIDDEN_SIZE / 2;
    ctx_->dispatch(mod_basic_, "embed_gather_bf16", static_cast<uint32_t>(T),
                   Ernie55Config::HIDDEN_SIZE / 512, 1, erefs, 3, &hw, 4);
    run_mhc_broadcast(T);
  });
  double t_mhc = 0, t_hca = 0, t_dsa = 0, t_mlp = 0, t_moe = 0;
  const HrxBuffer* res_cur = &scratch_.res_a;
  const HrxBuffer* res_nxt = &scratch_.res_b;
  const int nlayers = static_cast<int>(weights_.layers.size());
  for (int l = 0; l < nlayers; ++l) {
    const auto& L = weights_.layers[l];
    t_mhc += time_ms([&]() {
      if (l == 0) run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *res_cur, T);
      else { run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_attn, L.input_norm, T); std::swap(res_cur, res_nxt); }
    });
    if (L.is_dsa) t_dsa += time_ms([&]() { run_dsa_full(l, 0, scratch_.layer_in, scratch_.sub_out, T, start_pos, idx_stride, use_idx, idx_mk); });
    else          t_hca += time_ms([&]() { run_hca_full(l, 0, scratch_.layer_in, scratch_.sub_out, T, start_pos, false); });
    t_mhc += time_ms([&]() {
      run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_ffn, L.post_attn_norm, T);
      std::swap(res_cur, res_nxt);
    });
    if (L.is_dense_mlp) t_mlp += time_ms([&]() { run_dense_mlp(l, scratch_.layer_in, scratch_.sub_out, T); });
    else                t_moe += time_ms([&]() { run_moe_block(l, scratch_.layer_in, scratch_.sub_out, T); });
  }
  double t_lm = time_ms([&]() {
    run_mhc_post_only(scratch_.sub_out, *res_cur, *res_nxt, T);
    run_lm_head_last_token(*res_nxt, T);
  });
  double tot = t_emb + t_mhc + t_hca + t_dsa + t_mlp + t_moe + t_lm;
  std::printf("[PROFILE T=%d pos=%d] total=%.1f ms (%.1f tok/s) | emb=%.1f mhc=%.1f hca37=%.1f dsa6=%.1f mlp0=%.1f moe42=%.1f lm=%.1f\n",
              T, start_pos, tot, double(T) / (tot / 1000.0), t_emb, t_mhc, t_hca, t_dsa, t_mlp, t_moe, t_lm);
  std::fflush(stdout);
}


void Ernie55Engine::profile_layer1_subops(int T) {
  auto time_ms = [&](auto&& fn) -> double {
    ctx_->sync();
    auto t0 = std::chrono::steady_clock::now();
    fn();
    ctx_->sync();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  const int l = 1;  // HCA + MoE
  const auto& L = weights_.layers[l];
  const auto& hca = L.hca;
  const auto& lkv = kv_.hca_layers[l];
  const auto& moe = L.moe;
  const size_t swa_seq_bytes = size_t(kv_.swa_cap) * 584ULL;
  const size_t cmp_seq_bytes = size_t(kv_.max_comp) * 584ULL;
  hrx_buffer_ref_t swa_ref{lkv.swa_kv.handle(), 0, swa_seq_bytes};
  hrx_buffer_ref_t cmp_ref{lkv.comp_kv.handle(), 0, cmp_seq_bytes};
  uint32_t eps_u32 = f32_bits(1e-6f);
  int32_t do_rope = 1;

  // HCA sub-ops
  double t_hpre = time_ms([&]() {
    run_htr_k5_linear(hca.q_down, scratch_.layer_in, scratch_.q_c, T, false);
    run_rmsnorm(scratch_.q_c, hca.q_norm, scratch_.q_c, T, 1024);
    run_htr_k5_linear(hca.kv_proj, scratch_.layer_in, scratch_.kv_c, T, false);
    run_rmsnorm(scratch_.kv_c, hca.kv_norm, scratch_.kv_c, T, 512);
    run_htr_k5_linear(hca.o_gate, scratch_.q_c, scratch_.o_gate, T, false);
    run_htr_k5_linear(hca.q_up, scratch_.q_c, scratch_.q_full, T, false);
  });
  double t_hnorm_rope = time_ms([&]() {
    hrx_buffer_ref_t qn_ref[1] = {scratch_.q_full.ref()};
    ctx_->dispatch(mod_attn_helpers_, "rmsnorm_noweight_bf16_512", static_cast<uint32_t>(T * 64), 1, 1, qn_ref, 1, &eps_u32, 4);
    struct { int32_t tok_s, head_s, roff, sm; } q_rargs{64 * 512 * 2, 512 * 2, 448 * 2, 0};
    hrx_buffer_ref_t qr_refs[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref()};
    ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 64, static_cast<uint32_t>(T), 1, qr_refs, 3, &q_rargs, sizeof(q_rargs));
    hrx_buffer_ref_t irefs[5] = {scratch_.kv_c.ref(), scratch_.swa_slots.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref(), swa_ref};
    ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0", static_cast<uint32_t>(T), 1, 1, irefs, 5, &do_rope, 4);
  });
  double t_hc128 = time_ms([&]() {
    run_htr_k5_linear(hca.comp_wkv, scratch_.layer_in, scratch_.comp_kv_in, T, false);
    run_htr_k5_linear(hca.comp_wgate, scratch_.layer_in, scratch_.comp_gate_in, T, false);
    if (T >= 128) {
      int nc = T / 128;
      hrx_buffer_ref_t cprefs[5] = {scratch_.comp_kv_in.ref(), scratch_.comp_gate_in.ref(), hca.comp_ape.ref(), hca.comp_norm.ref(), scratch_.comp_out.ref()};
      ctx_->dispatch(mod_c128_idx_, "hca_c128_compress_prefill_bf16", static_cast<uint32_t>(nc), 1, 1, cprefs, 5, &eps_u32, 4);
    }
  });
  double t_hattn = time_ms([&]() {
    const uint32_t hca_scale_u32 = f32_bits(1.0f / 22.627416997969522f);
    const int32_t swa_mask = kv_.swa_cap - 1;
    if (T >= 48) {
      struct { int32_t T_dim, pos_start, swa_mask; uint32_t scale_u32; int32_t do_inv_rope; } pargs{T, 0, swa_mask, hca_scale_u32, 1};
      hrx_buffer_ref_t prefs[7] = {scratch_.q_full.ref(), swa_ref, cmp_ref, hca.attn_sink.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref(), scratch_.attn_out.ref()};
      ctx_->dispatch(mod_hca_prod_, "hca_prefill_wmma_4h_bf16", static_cast<uint32_t>((T + 15) / 16), 16, 1, prefs, 7, &pargs, sizeof(pargs));
    } else {
      struct { int32_t swa_mask, s_shift; uint32_t scale_u32; } dargs{swa_mask, 2, hca_scale_u32};
      hrx_buffer_ref_t drefs[9] = {scratch_.q_full.ref(), swa_ref, cmp_ref, scratch_.swa_beg.ref(), scratch_.swa_len.ref(), scratch_.comp_len.ref(), scratch_.attn_part_o.ref(), scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref()};
      ctx_->dispatch(mod_hca_prod_, "hca_decode_fp8_partial", static_cast<uint32_t>(T), 4, 4, drefs, 9, &dargs, sizeof(dargs));
      struct { int32_t S, do_inv_rope; } rargs{4, 1};
      hrx_buffer_ref_t rrefs[7] = {scratch_.attn_part_o.ref(), scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref(), hca.attn_sink.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref(), scratch_.attn_out.ref()};
      ctx_->dispatch(mod_hca_prod_, "hca_decode_split_reduce_bf16", static_cast<uint32_t>(T), 64, 1, rrefs, 7, &rargs, sizeof(rargs));
    }
  });
  double t_hvha = time_ms([&]() {
    int32_t d_bytes = 512 * 2;
    hrx_buffer_ref_t vrefs[3] = {hca.vha_m_bf16.ref(), scratch_.attn_out.ref(), scratch_.vha_out.ref()};
    if (has_vha_wmma_) {
      struct { int32_t T_d, db; } va{T, d_bytes};
      ctx_->dispatch(mod_vha_wmma_, "vha_mix_wmma_bf16", 512 / 64, static_cast<uint32_t>((T + 3) / 4), 1, vrefs, 3, &va, sizeof(va));
    } else {
      ctx_->dispatch(mod_attn_moe_, "vha_mix_bf16", 512 / 64, 8, static_cast<uint32_t>(T), vrefs, 3, &d_bytes, 4);
    }
  });
  double t_hwoa = time_ms([&]() {
    struct { int32_t G, N; } f8a{8, 4096};
    hrx_buffer_ref_t f8r[3] = {scratch_.vha_out.ref(), hca.woa_su.ref(), scratch_.attn_out.ref()};
    ctx_->dispatch(mod_k5_prod_, "htr_fwht128_su_8g_bf16_to_f16", 4096 / 128, 8, static_cast<uint32_t>(T), f8r, 3, &f8a, sizeof(f8a));
    if (T >= 2 && T <= 16) {
      struct { int32_t T_d, G, M, N, add; } m8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t m8r[5] = {hca.woa_qw.ref(), scratch_.attn_out.ref(), hca.woa_scales.ref(), hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_mt_w32soa4_bf16", 8, 8, static_cast<uint32_t>((T + 7) / 8), m8r, 5, &m8a, sizeof(m8a));
    } else if (T >= 65) {
      struct { int32_t T_d, G, M, K, add; } w8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t w8r[5] = {scratch_.attn_out.ref(), hca.woa_qw.ref(), hca.woa_scales.ref(), hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_wmma_t128_w32soa4_bf16", 8, static_cast<uint32_t>((T + 127) / 128), 8, w8r, 5, &w8a, sizeof(w8a));
    } else {
      struct { int32_t T_d, G, M, K, add; } w8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t w8r[5] = {scratch_.attn_out.ref(), hca.woa_qw.ref(), hca.woa_scales.ref(), hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_wmma_w32soa4_bf16", 8, static_cast<uint32_t>((T + 63) / 64), 8, w8r, 5, &w8a, sizeof(w8a));
    }
  });
  double t_hwob = time_ms([&]() {
    hrx_buffer_ref_t srefs[3] = {scratch_.o_gate.ref(), scratch_.wo_a.ref(), scratch_.wo_a.ref()};
    ctx_->dispatch(mod_glue_, "sigmoid_mul_bf16", static_cast<uint32_t>((T * 8192) / 2048), 1, 1, srefs, 3);
    run_htr_k5_linear(hca.wo_b, scratch_.wo_a, scratch_.sub_out, T, false);
  });

  // MoE sub-ops
  double t_mrt = time_ms([&]() { run_router_w(moe, scratch_.layer_in, T); });
  double t_mfc1 = time_ms([&]() { run_htr_k5_linear(moe.fc1_latent, scratch_.layer_in, scratch_.moe_lat, T, false); });
  double t_msh_fc2 = time_ms([&]() {
    run_htr_k5_linear(moe.sh_w1, scratch_.layer_in, scratch_.moe_sh_g, T, false);
    run_htr_k5_linear(moe.sh_w3, scratch_.layer_in, scratch_.moe_sh_u, T, false);
    run_situ_and_mul(scratch_.moe_sh_g, scratch_.moe_sh_u, scratch_.moe_sh_act, T * 2048);
    run_htr_k5_linear(moe.sh_w2, scratch_.moe_sh_act, scratch_.sub_out, T, false);
    run_htr_k5_linear(moe.fc2_latent, scratch_.moe_normed, scratch_.sub_out, T, true);
  });
  double t_mfull = time_ms([&]() { run_moe_block(l, scratch_.layer_in, scratch_.sub_out, T); });
  double t_mrouted = t_mfull - t_mrt - t_mfc1 - t_msh_fc2;
  if (T >= 128) {
    // Micro-breakdown of ROUTED at T=2048: CPU bucket vs 3x fwht vs 3x wmma vs situ+combine!
    run_router_w(moe, scratch_.layer_in, T);
    run_htr_k5_linear(moe.fc1_latent, scratch_.layer_in, scratch_.moe_lat, T, false);
    ctx_->sync();
    auto tp0 = std::chrono::steady_clock::now();
    const int nslots = T * 10;
    const auto* eids = static_cast<const int32_t*>(scratch_.topk_ids.host_ptr());
    static std::vector<int32_t> buckets[512];
    for (int e = 0; e < 512; ++e) buckets[e].clear();
    for (int s = 0; s < nslots; ++s) { int e = eids[s]; if (e >= 0 && e < 512) buckets[e].push_back(s); }
    auto* grp_e = static_cast<int32_t*>(scratch_.moe_grp_e.host_ptr());
    auto* grp_off = static_cast<int32_t*>(scratch_.moe_grp_off.host_ptr());
    auto* grp_cnt = static_cast<int32_t*>(scratch_.moe_grp_cnt.host_ptr());
    auto* sorted = static_cast<int32_t*>(scratch_.moe_sorted.host_ptr());
    int G = 0, cur_off = 0, n_le16 = 0, n_le32 = 0;
    for (int e = 0; e < 512; ++e) {
      for (size_t i = 0; i < buckets[e].size(); i += 64) {
        int cnt = static_cast<int>(std::min<size_t>(64, buckets[e].size() - i));
        grp_e[G] = e; grp_off[G] = cur_off; grp_cnt[G] = cnt;
        if (cnt <= 16) ++n_le16;
        if (cnt <= 32) ++n_le32;
        for (int c = 0; c < cnt; ++c) sorted[cur_off + c] = buckets[e][i + c];
        cur_off += cnt; ++G;
      }
    }
    double t_plan = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    double t_fwht = time_ms([&]() {
      struct { int32_t N, topk, ips; } pa{2048, 10, 0};
      hrx_buffer_ref_t pr[4] = {scratch_.moe_lat.ref(), scratch_.topk_ids.ref(), moe.w1_su.ref(), scratch_.q_full.ref()};
      ctx_->dispatch(mod_moe_prod_, "htr_moe_fwht128_su_bf16_to_f16", 16, static_cast<uint32_t>(T), 10, pr, 4, &pa, sizeof(pa));
    });
    double t_wmma = time_ms([&]() {
      struct { int32_t M, K; } wa{2048, 2048};
      hrx_buffer_ref_t wr[9] = {scratch_.q_full.ref(), moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
                                scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
                                scratch_.moe_sorted.ref(), scratch_.attn_out.ref()};
      ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_wmma_w32soa4_bf16", 16, static_cast<uint32_t>(G), 1, wr, 9, &wa, sizeof(wa));
    });
    double t_situ = time_ms([&]() { run_situ_and_mul(scratch_.attn_out, scratch_.vha_out, scratch_.attn_out, T * 10 * 2048); });
    double t_cmb = time_ms([&]() {
      struct { int32_t H, topk, add_out; } ca{2048, 10, 0};
      hrx_buffer_ref_t rc[3] = {scratch_.vha_out.ref(), scratch_.topk_w.ref(), scratch_.moe_red.ref()};
      ctx_->dispatch(mod_moe_prod_, "moe_combine_topk_bf16", 16, static_cast<uint32_t>(T), 1, rc, 3, &ca, sizeof(ca));
    });
    std::printf("  [ROUTED-XRAY T=%d] G=%d (le16=%d le32=%d) | plan=%.2f 3xfwht=%.2f (1x=%.2f) 3xwmma=%.2f (1x=%.2f) situ=%.2f cmb=%.2f\n",
                T, G, n_le16, n_le32, t_plan, 3*t_fwht, t_fwht, 3*t_wmma, t_wmma, t_situ, t_cmb);
  }
  std::printf("[SUBOP T=%4d] HCA(1L=%.2f -> 37L=%.0f): pre=%.2f nr_ins=%.2f c128=%.2f attn=%.2f VHA=%.2f woa=%.2f wob=%.2f | MoE(1L=%.2f -> 42L=%.0f): rt=%.2f fc1=%.2f ROUTED=%.2f sh+fc2=%.2f\n",
              T, t_hpre+t_hnorm_rope+t_hc128+t_hattn+t_hvha+t_hwoa+t_hwob,
              37.0*(t_hpre+t_hnorm_rope+t_hc128+t_hattn+t_hvha+t_hwoa+t_hwob),
              t_hpre, t_hnorm_rope, t_hc128, t_hattn, t_hvha, t_hwoa, t_hwob,
              t_mfull, 42.0*t_mfull, t_mrt, t_mfc1, t_mrouted, t_msh_fc2);
  std::fflush(stdout);
}



void Ernie55Engine::profile_dsa_and_moe_hist(int T, int pos) {
  auto time_ms = [&](auto&& fn) -> double {
    ctx_->sync();
    auto t0 = std::chrono::steady_clock::now();
    fn();
    ctx_->sync();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  // 1) Profile L1 wo_a breakdown: fwht8g vs woa_8g_wmma_bn256 vs wo_b
  {
    const auto& hca = weights_.layers[1].hca;
    double t_fwht8 = time_ms([&]() {
      struct { int32_t G, N; } f8a{8, 4096};
      hrx_buffer_ref_t f8r[3] = {scratch_.vha_out.ref(), hca.woa_su.ref(), scratch_.attn_out.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_fwht128_su_8g_bf16_to_f16", 4096 / 128, 8, static_cast<uint32_t>(T),
                     f8r, 3, &f8a, sizeof(f8a));
    });
    double t_woa_bn256 = time_ms([&]() {
      struct { int32_t T_d, G, M, K, add; } w8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t w8r[5] = {scratch_.attn_out.ref(), hca.woa_qw.ref(), hca.woa_scales.ref(),
                                 hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_wmma_bn256_t128_w32soa4_bf16", 1024 / 256,
                     static_cast<uint32_t>((T + 127) / 128), 8, w8r, 5, &w8a, sizeof(w8a));
    });
    double t_woa_t128 = time_ms([&]() {
      struct { int32_t T_d, G, M, K, add; } w8a{T, 8, 1024, 4096, 0};
      hrx_buffer_ref_t w8r[5] = {scratch_.attn_out.ref(), hca.woa_qw.ref(), hca.woa_scales.ref(),
                                 hca.woa_sv.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_k5_prod_, "htr_k5_woa_8g_wmma_t128_w32soa4_bf16", 1024 / 128,
                     static_cast<uint32_t>((T + 127) / 128), 8, w8r, 5, &w8a, sizeof(w8a));
    });
    double t_sig = time_ms([&]() {
      hrx_buffer_ref_t srefs[3] = {scratch_.o_gate.ref(), scratch_.wo_a.ref(), scratch_.wo_a.ref()};
      ctx_->dispatch(mod_glue_, "sigmoid_mul_bf16", static_cast<uint32_t>((T * 8192) / 2048), 1, 1, srefs, 3);
    });
    double t_wob = time_ms([&]() {
      run_htr_k5_linear(hca.wo_b, scratch_.wo_a, scratch_.sub_out, T, false);
    });
    std::printf("[WOA-XRAY T=%d] fwht8g=%.2fms woa_bn256=%.2fms (woa_t128=%.2fms) sig=%.2fms wob=%.2fms | 37L_woa=%.0fms vs 37L_wob=%.0fms\n",
                T, t_fwht8, t_woa_bn256, t_woa_t128, t_sig, t_wob, 37.0*(t_fwht8+t_woa_bn256), 37.0*t_wob);
  }

  // 2) MoE 512-expert token-count histogram on real activations (L1..L6)
  if (pos == 0) {
    // Run real embedding + L0..L6 to get real router histograms
    std::vector<int32_t> toks(T);
    for (int i = 0; i < T; ++i) toks[i] = 1000 + (i * 37) % 30000;
    std::memcpy(scratch_.tok_ids.host_ptr(), toks.data(), size_t(T) * 4ULL);
    auto* pos_p = static_cast<int32_t*>(scratch_.positions.host_ptr());
    auto* swa_p = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
    auto* dsa_p = static_cast<int32_t*>(scratch_.dsa_slots.host_ptr());
    for (int i = 0; i < T; ++i) {
      pos_p[i] = i;
      swa_p[i] = i & (kv_.swa_cap - 1);
      dsa_p[i] = i;
    }
    {
      hrx_buffer_ref_t erefs[3] = {weights_.embed_tokens.ref(), scratch_.tok_ids.ref(), scratch_.x_bf16.ref()};
      int32_t hidden_i32_words = Ernie55Config::HIDDEN_SIZE / 2;
      ctx_->dispatch(mod_basic_, "embed_gather_bf16", static_cast<uint32_t>(T),
                     Ernie55Config::HIDDEN_SIZE / 512, 1, erefs, 3, &hidden_i32_words, 4);
      run_mhc_broadcast(T);
    }
    const HrxBuffer* cur_res = &scratch_.res_a;
    const HrxBuffer* nxt_res = &scratch_.res_b;
    for (int l = 0; l < std::min<int>(7, weights_.layers.size()); ++l) {
      const auto& L = weights_.layers[l];
      if (l == 0) {
        run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *cur_res, T);
      } else {
        run_mhc_fused_post_pre(scratch_.sub_out, *cur_res, *nxt_res, L.hc_attn, L.input_norm, T);
        std::swap(cur_res, nxt_res);
      }
      run_hca_full(l, 0, scratch_.layer_in, scratch_.sub_out, T, 0, false);
      run_mhc_fused_post_pre(scratch_.sub_out, *cur_res, *nxt_res, L.hc_ffn, L.post_attn_norm, T);
      std::swap(cur_res, nxt_res);
      if (l == 0) {
        run_dense_mlp(l, scratch_.layer_in, scratch_.sub_out, T);
      } else {
        run_router_w(L.moe, scratch_.layer_in, T);
        ctx_->sync();
        const auto* eids = static_cast<const int32_t*>(scratch_.topk_ids.host_ptr());
        std::vector<int> cnts(512, 0);
        for (int s = 0; s < T * 10; ++s) {
          int e = eids[s];
          if (e >= 0 && e < 512) cnts[e]++;
        }
        std::vector<int> sc = cnts;
        std::sort(sc.begin(), sc.end(), std::greater<int>());
        int ge256 = 0, ge192 = 0, ge128 = 0, ge96 = 0, ge64 = 0, tok_ge128 = 0, tok_top32 = 0, tok_top64 = 0;
        for (int i = 0; i < 512; ++i) {
          if (sc[i] >= 256) ge256++;
          if (sc[i] >= 192) ge192++;
          if (sc[i] >= 128) { ge128++; tok_ge128 += sc[i]; }
          if (sc[i] >= 96) ge96++;
          if (sc[i] >= 64) ge64++;
          if (i < 32) tok_top32 += sc[i];
          if (i < 64) tok_top64 += sc[i];
        }
        std::printf("[MOE-HIST L%d T=%d] max=%d p16=%d p32=%d p64=%d med=%d | >=256:%d >=192:%d >=128:%d (%.1f%% toks) >=96:%d >=64:%d | top32=%.1f%% top64=%.1f%%\n",
                    l, T, sc[0], sc[15], sc[31], sc[63], sc[255],
                    ge256, ge192, ge128, 100.0 * tok_ge128 / (T * 10.0), ge96, ge64,
                    100.0 * tok_top32 / (T * 10.0), 100.0 * tok_top64 / (T * 10.0));
        run_moe_block(l, scratch_.layer_in, scratch_.sub_out, T);
      }
    }
    run_mhc_fused_post_pre(scratch_.sub_out, *cur_res, *nxt_res, weights_.layers[7].hc_attn, weights_.layers[7].input_norm, T);
  }

  // 3) Profile L7 DSA sub-ops at T, pos!
  if (weights_.layers.size() > 7) {
    const int l = 7;
    const auto& dsa = weights_.layers[l].dsa;
    const auto& lkv = kv_.dsa_layers[l];
    const size_t kv_seq_bytes = size_t(kv_.max_seq_len) * 352ULL;
    hrx_buffer_ref_t kv_ref{lkv.kv_nvfp4.handle(), 0, kv_seq_bytes};
    const size_t ix_seq_bytes = size_t(kv_.max_seq_len) * 132ULL;
    hrx_buffer_ref_t ix_ref{lkv.idx_k_fp8.handle(), 0, ix_seq_bytes};
    const int idx_stride = 2048;
    const int idx_max_keys = pos + T;
    auto* pos_p = static_cast<int32_t*>(scratch_.positions.host_ptr());
    auto* dsa_p = static_cast<int32_t*>(scratch_.dsa_slots.host_ptr());
    auto* kl_p  = static_cast<int32_t*>(scratch_.idx_key_lens.host_ptr());
    auto* dl_p  = static_cast<int32_t*>(scratch_.dsa_lens.host_ptr());
    auto* di_p  = static_cast<int32_t*>(scratch_.dsa_idx.host_ptr());
    for (int i = 0; i < T; ++i) {
      int p = pos + i;
      pos_p[i] = p;
      dsa_p[i] = p;
      kl_p[i]  = p + 1;
      int len = std::min(p + 1, 2048);
      dl_p[i] = len;
      for (int j = 0; j < len; ++j) di_p[size_t(i) * idx_stride + j] = (p + 1 <= 2048) ? j : (p + 1 - 2048 + j);
    }
    uint32_t eps_u32 = f32_bits(1e-6f);
    constexpr uint32_t WSCALE_U32 = 0x3C3504F3U;
    double t_q_pre = time_ms([&]() {
      run_htr_k5_linear(dsa.q_a, scratch_.layer_in, scratch_.q_c, T, false);
      run_rmsnorm(scratch_.q_c, dsa.q_a_norm, scratch_.q_c, T, 1024);
      run_htr_k5_linear(dsa.o_gate, scratch_.q_c, scratch_.o_gate, T, false);
      run_htr_k5_linear(dsa.q_b, scratch_.q_c, scratch_.q_full, T, false);
      struct { int32_t tok_s, head_s, roff, sm; } qra{64 * 256 * 2, 256 * 2, 192 * 2, 0};
      hrx_buffer_ref_t qr[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_dsa().ref()};
      ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 64, static_cast<uint32_t>(T), 1, qr, 3, &qra, sizeof(qra));
      hrx_buffer_ref_t sr[3] = {scratch_.q_full.ref(), scratch_.dsa_q_nope.ref(), scratch_.dsa_q_pe.ref()};
      ctx_->dispatch(mod_attn_helpers_, "dsa_split_q_bf16", static_cast<uint32_t>(T * 64), 1, 1, sr, 3);
    });
    double t_wuk = time_ms([&]() {
      hrx_buffer_ref_t dm_r[3] = {scratch_.dsa_q_nope.ref(), dsa.w_uk_bf16.ref(), scratch_.attn_out.ref()};
      struct { int32_t T_d, H, M, K; } wargs{T, 64, 512, 192};
      ctx_->dispatch(mod_bf16_wmma_, "dsa_batched_bf16_wmma", 512 / 64, static_cast<uint32_t>((T + 127) / 128), 64, dm_r, 3, &wargs, sizeof(wargs));
      hrx_buffer_ref_t cr[3] = {scratch_.attn_out.ref(), scratch_.dsa_q_pe.ref(), scratch_.dsa_q_abs_f16.ref()};
      ctx_->dispatch(mod_attn_helpers_, "dsa_concat_q_abs_bf16", static_cast<uint32_t>(T * 64), 1, 1, cr, 3);
    });
    double t_kv_ins = time_ms([&]() {
      hrx_buffer_ref_t kvr[3] = {scratch_.layer_in.ref(), dsa.kv_a_mqa.ref(), scratch_.kv_c.ref()};
      struct { int32_t T_d, M, K; } wargs{T, 576, 4096};
      ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", (576 + 63) / 64, static_cast<uint32_t>((T + 127) / 128), 1, kvr, 3, &wargs, sizeof(wargs));
      hrx_buffer_ref_t skv[3] = {scratch_.kv_c.ref(), scratch_.dsa_kv_norm.ref(), scratch_.dsa_k_pe.ref()};
      ctx_->dispatch(mod_attn_helpers_, "dsa_split_kv_bf16", static_cast<uint32_t>(T), 1, 1, skv, 3);
      run_rmsnorm(scratch_.dsa_kv_norm, dsa.kv_a_norm, scratch_.dsa_kv_norm, T, 512);
      struct { int32_t tok_s, head_s, roff, sm; } kra{64 * 2, 64 * 2, 0, 0};
      hrx_buffer_ref_t kr[3] = {scratch_.dsa_k_pe.ref(), scratch_.positions.ref(), kv_.rope_dsa().ref()};
      ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 1, static_cast<uint32_t>(T), 1, kr, 3, &kra, sizeof(kra));
      struct { int32_t kvc_sb, kpe_sb; } iargs{512 * 2, 64 * 2};
      hrx_buffer_ref_t irefs[4] = {scratch_.dsa_kv_norm.ref(), scratch_.dsa_k_pe.ref(), scratch_.dsa_slots.ref(), kv_ref};
      ctx_->dispatch(mod_dsa_prod_, "dsa_kv_insert_nvfp4", static_cast<uint32_t>(T), 1, 1, irefs, 4, &iargs, sizeof(iargs));
    });
    double t_idx_k = time_ms([&]() {
      hrx_buffer_ref_t wkr[3] = {scratch_.layer_in.ref(), dsa.idx_wk.ref(), scratch_.idx_k.ref()};
      struct { int32_t T_d, M, K; } wargs{T, 128, 4096};
      ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", 2, static_cast<uint32_t>((T + 127) / 128), 1, wkr, 3, &wargs, sizeof(wargs));
      hrx_buffer_ref_t ikr[7] = {scratch_.idx_k.ref(), dsa.idx_k_norm_w.ref(), dsa.idx_k_norm_b.ref(),
                                 scratch_.positions.ref(), kv_.rope_dsa().ref(), scratch_.dsa_slots.ref(), ix_ref};
      ctx_->dispatch(mod_c128_idx_, "dsa_idx_k_norm_rope_fwht_quant_insert", static_cast<uint32_t>(T), 1, 1, ikr, 7, &eps_u32, 4);
    });
    double t_idx_qw = time_ms([&]() {
      hrx_buffer_ref_t iqr[3] = {scratch_.q_c.ref(), dsa.idx_wq_b.ref(), scratch_.idx_q.ref()};
      struct { int32_t T_d, M, K; } wargs{T, 8192, 1024};
      ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", 8192 / 64, static_cast<uint32_t>((T + 127) / 128), 1, iqr, 3, &wargs, sizeof(wargs));
      hrx_buffer_ref_t qfr[4] = {scratch_.idx_q.ref(), scratch_.positions.ref(), kv_.rope_dsa().ref(), scratch_.idx_q.ref()};
      ctx_->dispatch(mod_c128_idx_, "dsa_idx_q_rope_fwht_bf16", 64, static_cast<uint32_t>(T), 1, qfr, 4);
      hrx_buffer_ref_t iwr[3] = {scratch_.layer_in.ref(), dsa.idx_weights_proj.ref(), scratch_.idx_w.ref()};
      struct { int32_t T_d, M, K; } wa2{T, 64, 4096};
      ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", 1, static_cast<uint32_t>((T + 127) / 128), 1, iwr, 3, &wa2, sizeof(wa2));
      hrx_buffer_ref_t fgr[3] = {scratch_.layer_in.ref(), dsa.fi_gate_bf16.ref(), scratch_.idx_fi_gates.ref()};
      ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", 1, static_cast<uint32_t>((T + 127) / 128), 1, fgr, 3, &wa2, sizeof(wa2));
      uint32_t ws_arg = WSCALE_U32;
      hrx_buffer_ref_t fsr[5] = {scratch_.idx_fi_gates.ref(), dsa.fi_bias_bf16.ref(), scratch_.idx_w.ref(),
                                 scratch_.idx_head_ids.ref(), scratch_.idx_w_sel.ref()};
      ctx_->dispatch(mod_c128_idx_, "dsa_flashindexer_select_top8_heads", static_cast<uint32_t>(T), 1, 1, fsr, 5, &ws_arg, 4);
    });
    const int n_tiles = (idx_max_keys + 15) / 16;
    const int n_splits = std::min(n_tiles, 32);
    const int tps = (n_tiles + n_splits - 1) / n_splits;
    double t_idx_score = 0.0, t_idx_topk = 0.0;
    for (int t0 = 0; t0 < T; t0 += Ernie55Scratchpad::IDX_SCORE_TILE) {
      const int tb = std::min(Ernie55Scratchpad::IDX_SCORE_TILE, T - t0);
      const size_t toff = static_cast<size_t>(t0);
      hrx_buffer_ref_t q_sl{scratch_.idx_q.handle(), toff * 64ULL * 128ULL * 2ULL, size_t(tb) * 64ULL * 128ULL * 2ULL};
      hrx_buffer_ref_t hi_sl{scratch_.idx_head_ids.handle(), toff * 8ULL * 4ULL, size_t(tb) * 8ULL * 4ULL};
      hrx_buffer_ref_t ws_sl{scratch_.idx_w_sel.handle(), toff * 8ULL * 4ULL, size_t(tb) * 8ULL * 4ULL};
      hrx_buffer_ref_t kl_sl{scratch_.idx_key_lens.handle(), toff * 4ULL, size_t(tb) * 4ULL};
      hrx_buffer_ref_t pos_sl{scratch_.positions.handle(), toff * 4ULL, size_t(tb) * 4ULL};
      hrx_buffer_ref_t idx_sl{scratch_.dsa_idx.handle(), toff * size_t(idx_stride) * 4ULL, size_t(tb) * size_t(idx_stride) * 4ULL};
      hrx_buffer_ref_t len_sl{scratch_.dsa_lens.handle(), toff * 4ULL, size_t(tb) * 4ULL};
      t_idx_score += time_ms([&]() {
        struct { int32_t T_d, mk, tps_v; } s8a{tb, idx_max_keys, tps};
        hrx_buffer_ref_t s8r[6] = {q_sl, ix_ref, hi_sl, ws_sl, kl_sl, scratch_.idx_scores.ref()};
        ctx_->dispatch(mod_c128_idx_, "dsa_idx_score_fp8_top8", static_cast<uint32_t>(n_splits),
                       static_cast<uint32_t>((tb + 7) / 8), 1, s8r, 6, &s8a, sizeof(s8a));
      });
      t_idx_topk += time_ms([&]() {
        struct { int32_t sc_s, out_s, topk, swa; } tka{idx_max_keys, idx_stride, 2048, 128};
        hrx_buffer_ref_t tkr[4] = {scratch_.idx_scores.ref(), pos_sl, idx_sl, len_sl};
        static const bool use_p12_tkb = (!std::getenv("HTR_P12") || std::atoi(std::getenv("HTR_P12")) != 0);
      if (has_p12_ && use_p12_tkb) {
        ctx_->dispatch(mod_p12_, "dsa_idx_topk2048_select_v2", static_cast<uint32_t>(tb), 1, 1, tkr, 4, &tka, sizeof(tka));
      } else {
        ctx_->dispatch(mod_c128_idx_, "dsa_idx_topk2048_select", static_cast<uint32_t>(tb), 1, 1, tkr, 4, &tka, sizeof(tka));
      }
      });
    }
    const uint32_t dsa_scale_u32 = f32_bits(1.0f / 16.0f);
    double t_dsa_attn = time_ms([&]() {
      struct { int32_t idx_s; uint32_t scale_u32; } pargs{idx_stride, dsa_scale_u32};
      hrx_buffer_ref_t prefs[6] = {scratch_.dsa_q_abs_f16.ref(), kv_ref, scratch_.dsa_idx.ref(),
                                   scratch_.dsa_lens.ref(), dsa.softmax_offset.ref(), scratch_.vha_out.ref()};
      ctx_->dispatch(mod_dsa_prod_, "dsa_prefill_nvfp4_wmma_bf16", static_cast<uint32_t>(T), 1, 1, prefs, 6, &pargs, sizeof(pargs));
    });
    double t_wuv = time_ms([&]() {
      hrx_buffer_ref_t dm_r[3] = {scratch_.vha_out.ref(), dsa.w_uv_bf16.ref(), scratch_.attn_out.ref()};
      struct { int32_t T_d, H, M, K; } wargs{T, 64, 256, 512};
      ctx_->dispatch(mod_bf16_wmma_, "dsa_batched_bf16_wmma", 256 / 64, static_cast<uint32_t>((T + 127) / 128), 64, dm_r, 3, &wargs, sizeof(wargs));
    });
    double t_vha = time_ms([&]() {
      int32_t d_bytes = 256 * 2;
      hrx_buffer_ref_t vrefs[3] = {dsa.vha_m_bf16.ref(), scratch_.attn_out.ref(), scratch_.vha_out.ref()};
      struct { int32_t T_d, db; } va{T, d_bytes};
      ctx_->dispatch(mod_vha_wmma_, "vha_mix_wmma_bf16", 256 / 64, static_cast<uint32_t>((T + 3) / 4), 1, vrefs, 3, &va, sizeof(va));
    });
    double t_oproj = time_ms([&]() {
      hrx_buffer_ref_t srefs[3] = {scratch_.o_gate.ref(), scratch_.vha_out.ref(), scratch_.vha_out.ref()};
      ctx_->dispatch(mod_glue_, "sigmoid_mul_bf16", static_cast<uint32_t>((T * 16384) / 2048), 1, 1, srefs, 3);
      run_htr_k5_linear(dsa.o_proj, scratch_.vha_out, scratch_.sub_out, T, false);
    });
    double tot = t_q_pre + t_wuk + t_kv_ins + t_idx_k + t_idx_qw + t_idx_score + t_idx_topk + t_dsa_attn + t_wuv + t_vha + t_oproj;
    std::printf("[DSA-XRAY T=%d pos=%d] tot=%.2fms (6L=%.0fms) | q_pre=%.2f wuk=%.2f kv_ins=%.2f idx_k=%.2f idx_qw=%.2f idx_sc=%.2f idx_tk=%.2f | ATTN=%.2f (6L=%.0fms) | wuv=%.2f vha=%.2f oproj=%.2f\n",
                T, pos, tot, 6.0*tot, t_q_pre, t_wuk, t_kv_ins, t_idx_k, t_idx_qw, t_idx_score, t_idx_topk,
                t_dsa_attn, 6.0*t_dsa_attn, t_wuv, t_vha, t_oproj);
    std::fflush(stdout);
  }
}


void Ernie55Engine::test_fullbox_routed_l1_parity() {
  const int T = 4096;
  const int l = 1;
  const auto& L = weights_.layers[l];
  const auto& moe = L.moe;
  // Populate realistic layer_in via L0 + L1 HCA
  std::vector<int32_t> toks(T);
  for (int i = 0; i < T; ++i) toks[i] = 1000 + (i * 37) % 30000;
  std::memcpy(scratch_.tok_ids.host_ptr(), toks.data(), size_t(T) * 4ULL);
  auto* pos_p = static_cast<int32_t*>(scratch_.positions.host_ptr());
  auto* swa_p = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
  for (int i = 0; i < T; ++i) { pos_p[i] = i; swa_p[i] = i & (kv_.swa_cap - 1); }
  {
    hrx_buffer_ref_t erefs[3] = {weights_.embed_tokens.ref(), scratch_.tok_ids.ref(), scratch_.x_bf16.ref()};
    int32_t hw = Ernie55Config::HIDDEN_SIZE / 2;
    ctx_->dispatch(mod_basic_, "embed_gather_bf16", static_cast<uint32_t>(T), Ernie55Config::HIDDEN_SIZE / 512, 1, erefs, 3, &hw, 4);
    run_mhc_broadcast(T);
    run_mhc_proj_and_pre(weights_.layers[0].hc_attn, weights_.layers[0].input_norm, scratch_.res_a, T);
    run_hca_full(0, 0, scratch_.layer_in, scratch_.sub_out, T, 0, false);
    run_mhc_fused_post_pre(scratch_.sub_out, scratch_.res_a, scratch_.res_b, weights_.layers[0].hc_ffn, weights_.layers[0].post_attn_norm, T);
    run_dense_mlp(0, scratch_.layer_in, scratch_.sub_out, T);
    run_mhc_fused_post_pre(scratch_.sub_out, scratch_.res_b, scratch_.res_a, L.hc_attn, L.input_norm, T);
    run_hca_full(1, 0, scratch_.layer_in, scratch_.sub_out, T, 0, false);
    run_mhc_fused_post_pre(scratch_.sub_out, scratch_.res_a, scratch_.res_b, L.hc_ffn, L.post_attn_norm, T);
  }
  run_router_w(moe, scratch_.layer_in, T);
  run_htr_k5_linear(moe.fc1_latent, scratch_.layer_in, scratch_.moe_lat, T, false, 0, 0);
  struct { int32_t N, topk, ips; } pargs{2048, 10, 0};
  hrx_buffer_ref_t pr[4] = {scratch_.moe_lat.ref(), scratch_.topk_ids.ref(), moe.w1_su.ref(), scratch_.q_full.ref()};
  ctx_->dispatch(mod_moe_prod_, "htr_moe_fwht128_su_bf16_to_f16", 2048 / 128, static_cast<uint32_t>(T), 10, pr, 4, &pargs, sizeof(pargs));
  ctx_->sync();

  // Pick top 2 hot experts with >= 256 tokens (4 chunks total = 1024 slots)
  const auto* eids = static_cast<const int32_t*>(scratch_.topk_ids.host_ptr());
  std::vector<int32_t> buckets[512];
  for (int s = 0; s < T * 10; ++s) if (eids[s] >= 0 && eids[s] < 512) buckets[eids[s]].push_back(s);
  std::vector<int> ceids;
  std::vector<int32_t> cslots;
  for (int e = 0; e < 512 && ceids.size() < 4; ++e) {
    for (size_t off = 0; off + 256 <= buckets[e].size() && ceids.size() < 4; off += 256) {
      ceids.push_back(e);
      cslots.insert(cslots.end(), buckets[e].begin() + off, buckets[e].begin() + off + 256);
    }
  }
  // 1) Reference GPU output on those exact 4 chunks (8 groups of 128)
  auto* grp_e = static_cast<int32_t*>(scratch_.moe_grp_e.host_ptr());
  auto* grp_off = static_cast<int32_t*>(scratch_.moe_grp_off.host_ptr());
  auto* grp_cnt = static_cast<int32_t*>(scratch_.moe_grp_cnt.host_ptr());
  auto* sorted = static_cast<int32_t*>(scratch_.moe_sorted.host_ptr());
  int G = 0;
  for (size_t c = 0; c < ceids.size(); ++c) {
    for (int h = 0; h < 2; ++h) {
      grp_e[G] = ceids[c]; grp_off[G] = G * 128; grp_cnt[G] = 128;
      for (int i = 0; i < 128; ++i) sorted[G * 128 + i] = cslots[c * 256 + h * 128 + i];
      ++G;
    }
  }
  struct { int32_t M, K; } wargs{2048, 2048};
  hrx_buffer_ref_t wr13[13] = {
      scratch_.q_full.ref(), moe.w1_qw.ref(), moe.w1_sc.ref(), moe.w1_sv.ref(),
      moe.w3_qw.ref(), moe.w3_sc.ref(), moe.w3_sv.ref(), moe.w2_su.ref(),
      scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
      scratch_.moe_sorted.ref(), scratch_.attn_out.ref()};
  ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_w1w3_situ_fwht_t128_w32soa4_bf16", 16, static_cast<uint32_t>(G), 1, wr13, 13, &wargs, sizeof(wargs));
  hrx_buffer_ref_t wr2[9] = {
      scratch_.attn_out.ref(), moe.w2_qw.ref(), moe.w2_sc.ref(), moe.w2_sv.ref(),
      scratch_.moe_grp_e.ref(), scratch_.moe_grp_off.ref(), scratch_.moe_grp_cnt.ref(),
      scratch_.moe_sorted.ref(), scratch_.vha_out.ref()};
  ctx_->dispatch(mod_moe_prod_, "htr_k3_moe_prefill_wmma_bn256_t128_w32soa4_bf16", 8, static_cast<uint32_t>(G), 1, wr2, 9, &wargs, sizeof(wargs));
  ctx_->sync();

  std::vector<uint16_t> ref_rows(cslots.size() * 2048ULL);
  for (size_t i = 0; i < cslots.size(); ++i) {
    ctx_->copy_d2h(scratch_.vha_out, size_t(cslots[i]) * 2048ULL * 2ULL, ref_rows.data() + i * 2048ULL, 2048ULL * 2ULL);
  }

  // 2) FullBox Phase 2B NPU output on the exact same 4 chunks!
  { std::vector<uint16_t> z(2048, 0); for (int32_t s : cslots) ctx_->copy_h2d(z.data(), scratch_.vha_out, size_t(s)*4096ULL, 4096ULL); }
  fullbox_routed_->stage_gpu_async(moe, scratch_.q_full, ceids, cslots);
  ctx_->sync();
  fullbox_routed_->launch_npu_async({});
  fullbox_routed_->wait_and_scatter(scratch_.vha_out);
  ctx_->sync();

  std::vector<uint16_t> got_rows(cslots.size() * 2048ULL);
  for (size_t i = 0; i < cslots.size(); ++i) {
    ctx_->copy_d2h(scratch_.vha_out, size_t(cslots[i]) * 2048ULL * 2ULL, got_rows.data() + i * 2048ULL, 2048ULL * 2ULL);
  }

  double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
  for (size_t i = 0; i < ref_rows.size(); ++i) {
    uint32_t rb = uint32_t(ref_rows[i]) << 16, gb = uint32_t(got_rows[i]) << 16;
    float rf, gf; std::memcpy(&rf, &rb, 4); std::memcpy(&gf, &gb, 4);
    dot += double(rf) * double(gf);
    na += double(rf) * double(rf);
    nb += double(gf) * double(gf);
    double e = std::fabs(double(rf) - double(gf));
    if (e > max_err) max_err = e;
  }
  double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
  std::printf("[FB-ROUTED-L1 PARITY] chunks=%zu (experts: %d,%d,%d,%d) cos_sim=%.6f max_err=%.4f rms_ref=%.4f rms_got=%.4f | npu_ms=%.2f\n",
              ceids.size(), ceids[0], ceids[1], ceids[2], ceids[3], cos_sim, max_err,
              std::sqrt(na / ref_rows.size()), std::sqrt(nb / got_rows.size()),
              fullbox_routed_->total_npu_ms());

  // 3) Measure full Layer-1 MoE time: GPU-only (fullbox_layer=-1) vs FullBox Phase 1 (CHUNKS=0) vs Phase 2B (CHUNKS=16)!
  auto bench_l1 = [&](int fb_l, const char* label) {
    for (int i = 0; i < 2; ++i) { run_moe_layer(moe, scratch_.layer_in, scratch_.sub_out, T, fb_l); ctx_->sync(); }
    fullbox_routed_->reset_stats();
    fullbox_sh_->reset_stats();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 4; ++i) { run_moe_layer(moe, scratch_.layer_in, scratch_.sub_out, T, fb_l); ctx_->sync(); }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 4.0;
    std::printf("[FB-ROUTED-L1 BENCH %-12s] 1L=%.2f ms (42L=%.0f ms) | sh_npu=%.2f sh_wait=%.2f | rt_npu=%.2f rt_wait=%.2f (chunks=%.0f)\n",
                label, ms, 42.0 * ms,
                fullbox_sh_->total_calls() ? fullbox_sh_->total_npu_ms() / fullbox_sh_->total_calls() : 0.0,
                fullbox_sh_->total_calls() ? fullbox_sh_->total_wait_ms() / fullbox_sh_->total_calls() : 0.0,
                fullbox_routed_->total_calls() ? fullbox_routed_->total_npu_ms() / fullbox_routed_->total_calls() : 0.0,
                fullbox_routed_->total_calls() ? fullbox_routed_->total_wait_ms() / fullbox_routed_->total_calls() : 0.0,
                fullbox_routed_->total_calls() ? double(fullbox_routed_->total_chunks()) / fullbox_routed_->total_calls() : 0.0);
  };
  bench_l1(-1, "GPU-only");
  bench_l1(1,  "FullBox-P2B");
}

bool Ernie55Engine::prefill_prompt_chunk(PrefillCursor& cur, const std::vector<int32_t>& prompt_ids) {
  const int N = static_cast<int>(prompt_ids.size());
  if (!cur.started) {
    cur.started = true;
    cur.done = false;
    cur.start_pos = 0;
    cur.off = 0;
    cur.chunk_sz = std::max(128, (cfg_.max_batch_tokens / 128) * 128);
    bool restored_is_photon = false;
    if (prefix_cache_.enabled() && N > 128) {
      int p_hit = prefix_cache_.lookup_longest(prompt_ids, kv_.max_seq_len);
      if (p_hit > 0 && !(photon_enabled() && p_hit < 8192 && (N - p_hit) >= cfg_.photon_min_len)) {
        ctx_->sync();
        int restored_anc = 0;
        if (prefix_cache_.restore(*ctx_, prompt_ids, p_hit, kv_, cur.seq_id, &restored_anc, &restored_is_photon)) {
          cur.start_pos = p_hit;
          if (cur.seq_id >= 0 && cur.seq_id < static_cast<int>(draft_anchor_len_.size())) {
            draft_anchor_len_[cur.seq_id] = restored_anc;
          }
        }
      }
    }
    cur.p_save = (prefix_cache_.enabled() && N >= 256) ? (((N - 1) / 128) * 128) : 0;
    cur.tail_after_save = N - cur.p_save;
    cur.is_photon = restored_is_photon;
    if (cur.start_pos > 0 && restored_is_photon && photon_enabled()) {
      refresh_photon_islands_on_prefix_hit(cur.seq_id, prompt_ids, cur.start_pos);
    } else if (cur.start_pos == 0 && photon_enabled() && N >= cfg_.photon_min_len &&
               ((N - 512 - 1536) / 128) * 128 >= 1024) {
      cur.first_tok = prefill_photon(cur.seq_id, prompt_ids, cur.use_dspark);
      cur.is_photon = true;
      cur.done = true;
      return true;
    }
  }

  const int T_orig = N - cur.start_pos;
  const int rem = T_orig - cur.off;
  int len = std::min(cur.chunk_sz, rem);
  if (rem > cur.chunk_sz && (rem - cur.chunk_sz) < 128) {
    len = ((rem - 128) / 128) * 128;
    if (len <= 0 || len > cur.chunk_sz) len = cur.chunk_sz;
  }
  const bool is_last = (cur.off + len >= T_orig);
  std::vector<int32_t> slice(prompt_ids.begin() + cur.start_pos + cur.off,
                             prompt_ids.begin() + cur.start_pos + cur.off + len);
  if (!is_last) {
    const bool cap_first_anc = (cur.use_dspark && (cur.start_pos + cur.off) == 0);
    forward_step_ex(cur.seq_id, slice, cur.start_pos + cur.off, cap_first_anc, /*all_logits=*/false, nullptr);
    ctx_->sync();
    cur.off += len;
    return false;
  }

  cur.first_tok = forward_step_ex(cur.seq_id, slice, cur.start_pos + cur.off,
                                  /*capture_aux=*/cur.use_dspark, /*all_logits=*/false, nullptr);
  last_prefill_chunk_len_ = len;
  int draft_ctx_filled = 0;
  bool gpu_synced = false;
  if (cur.use_dspark) {
    const int cur_anc = (cur.seq_id >= 0 && cur.seq_id < static_cast<int>(draft_anchor_len_.size()))
                            ? draft_anchor_len_[cur.seq_id] : 0;
    const bool save_admissible =
        (cur.p_save > cur.start_pos && cur.tail_after_save <= 128 &&
         prefix_cache_.estimate_entry(kv_, cur.p_save, cur_anc).eligible);
    const bool want_save_ctx = (save_admissible &&
                                last_prefill_chunk_len_ >= Ernie55Config::HCA_SWA_WINDOW + cur.tail_after_save);
    const int target_ctx = want_save_ctx ? (Ernie55Config::HCA_SWA_WINDOW + cur.tail_after_save)
                                         : Ernie55Config::HCA_SWA_WINDOW;
    int n_ctx = std::min({T_orig, last_prefill_chunk_len_, target_ctx, 256});
    int off_ctx = N - n_ctx;
    int aux_off = last_prefill_chunk_len_ - n_ctx;
    precompute_draft_context_kv(cur.seq_id, off_ctx, n_ctx, aux_off);
    draft_ctx_filled = n_ctx;
    ctx_->sync();
    gpu_synced = true;
  }
  if (prefix_cache_.enabled() && cur.p_save > cur.start_pos &&
      cur.tail_after_save <= (kv_.swa_cap - Ernie55Config::HCA_SWA_WINDOW) &&
      (!cur.use_dspark || draft_ctx_filled >= Ernie55Config::HCA_SWA_WINDOW + cur.tail_after_save)) {
    const int cur_anc = (cur.use_dspark && cur.seq_id >= 0 && cur.seq_id < static_cast<int>(draft_anchor_len_.size()))
                            ? draft_anchor_len_[cur.seq_id] : 0;
    if (prefix_cache_.estimate_entry(kv_, cur.p_save, cur_anc).eligible) {
      if (!gpu_synced) ctx_->sync();
      prefix_cache_.save(*ctx_, prompt_ids, cur.p_save, kv_, cur.seq_id, cur_anc, cur.is_photon);
    }
  }
  cur.done = true;
  return true;
}

int32_t Ernie55Engine::prefill_prompt(int seq_id, const std::vector<int32_t>& prompt_ids,
                                      bool use_dspark, int* out_prefix_hit) {
  PrefillCursor cur;
  cur.seq_id = seq_id;
  cur.use_dspark = use_dspark;
  while (!prefill_prompt_chunk(cur, prompt_ids)) {}
  if (out_prefix_hit) *out_prefix_hit = cur.start_pos;
  int32_t first_tok = cur.first_tok;
  if (fullbox_sh_ && fullbox_sh_->total_calls() > 0) {
    double nc = double(fullbox_sh_->total_calls());
    std::printf("[FullBox SharedExpert] calls=%d npu_total=%.1f ms (%.1f ms/L: xq=%.1f w13=%.1f situ=%.1f w2=%.1f ydq=%.1f) | gpu_wait=%.1f ms (%.2f ms/L)\n",
                fullbox_sh_->total_calls(), fullbox_sh_->total_npu_ms(), fullbox_sh_->total_npu_ms() / nc,
                fullbox_sh_->total_xq_ms() / nc, fullbox_sh_->total_npu13_ms() / nc,
                fullbox_sh_->total_situ_ms() / nc, fullbox_sh_->total_npu2_ms() / nc,
                fullbox_sh_->total_ydq_ms() / nc,
                fullbox_sh_->total_wait_ms(), fullbox_sh_->total_wait_ms() / nc);
    fullbox_sh_->reset_stats();
  }
  if (fullbox_routed_ && fullbox_routed_->total_calls() > 0) {
    int nc = fullbox_routed_->total_calls();
    std::printf("[FullBox RoutedMoE] calls=%d chunks=%d (%.1f/L) npu=%.1f ms (%.2f ms/L) wait=%.1f ms (%.2f ms/L)\n",
                nc, fullbox_routed_->total_chunks(), double(fullbox_routed_->total_chunks()) / nc,
                fullbox_routed_->total_npu_ms(), fullbox_routed_->total_npu_ms() / nc,
                fullbox_routed_->total_wait_ms(), fullbox_routed_->total_wait_ms() / nc);
    fullbox_routed_->reset_stats();
  }
  return first_tok;
}

GenerationStats Ernie55Engine::generate(const GenerationRequest& req, const TokenEmitFn& emit) {
  GenerationStats st;
  st.prompt_tokens = static_cast<int>(req.prompt_ids.size());
  const bool use_dspark = dspark_enabled() && (req.max_tokens > 1);
  const int K = cfg_.dspark_k;

  SamplingParams sp;
  sp.temperature = req.temperature;
  sp.top_p = req.top_p;
  sp.top_k = req.top_k;
  sp.seed = req.seed;
  sp.conf_trunc_thresh = req.conf_trunc_thresh;
  if (sp.conf_trunc_thresh <= 0.0f) {
    if (const char* ev = std::getenv("HTR_DSPARK_CONF_TRUNC")) sp.conf_trunc_thresh = std::atof(ev);
  }
  const bool prob_mode = (sp.temperature > 0.0f);
  SamplerRng rng(sp.seed);
  constexpr int V = Ernie55Config::VOCAB_SIZE;

  auto t0 = std::chrono::steady_clock::now();
  int32_t next_tok = prefill_prompt(0, req.prompt_ids, use_dspark);
  if (prob_mode || !req.first_token_ban.empty()) {
    SparseProbs pr;
    copy_target_logits_f32(1, draft_step_logits_);
    for (int32_t b : req.first_token_ban) {
      if (b >= 0 && b < V) draft_step_logits_[static_cast<size_t>(b)] = -std::numeric_limits<float>::infinity();
    }
    if (prob_mode) {
      compute_filtered_probs_sparse(draft_step_logits_.data(), V, sp, pr, sampler_scratch_);
      next_tok = sample_from_sparse_probs(pr, rng);
    } else {
      next_tok = static_cast<int32_t>(std::max_element(draft_step_logits_.begin(), draft_step_logits_.begin() + V) - draft_step_logits_.begin());
    }
  }
  auto t1 = std::chrono::steady_clock::now();
  st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  if (!use_dspark) {
    int pos = st.prompt_tokens;
    std::vector<float> lg;
    SparseProbs pr;
    for (int step = 0; step < req.max_tokens; ++step) {
      if (next_tok == tok_.eos_id() || next_tok == tok_.im_end_id()) {
        st.finish_reason = "stop";
        break;
      }
      if (!emit(next_tok)) {
        st.finish_reason = "abort";
        break;
      }
      ++st.completion_tokens;
      if (step + 1 >= req.max_tokens) {
        st.finish_reason = "length";
        break;
      }
      if (pos >= kv_.max_seq_len) {  // context exhausted: stop instead of writing past the KV bound
        st.finish_reason = "length";
        break;
      }
      next_tok = forward_step(0, {next_tok}, pos++);
      if (prob_mode) {
        copy_target_logits_f32(1, lg);
        compute_filtered_probs_sparse(lg.data(), V, sp, pr, sampler_scratch_);
        next_tok = sample_from_sparse_probs(pr, rng);
      }
    }
    auto t2 = std::chrono::steady_clock::now();
    st.decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return st;
  }

  // DSpark 3-layer K=2 speculative decode loop (100% bit-exact greedy equivalence!)
  auto emit_one = [&](int32_t tok_id) -> bool {
    if (tok_id == tok_.eos_id() || tok_id == tok_.im_end_id()) {
      st.finish_reason = "stop";
      return false;
    }
    if (!emit(tok_id)) {
      st.finish_reason = "abort";
      return false;
    }
    ++st.completion_tokens;
    if (st.completion_tokens >= req.max_tokens) {
      st.finish_reason = "length";
      return false;
    }
    return true;
  };

  if (!emit_one(next_tok)) {
    auto t2 = std::chrono::steady_clock::now();
    st.decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return st;
  }

  int cur_pos = st.prompt_tokens;
  int total_steps = 0;
  int total_accepted = 0;
  double draft_ms = 0.0, verify_ms = 0.0, ctx_ms = 0.0;
  std::vector<int32_t> draft_toks;
  std::vector<int32_t> verify_in(K + 1);
  std::vector<int32_t> target_pred;

  int hi_cooldown = 0;
  {
    const int n_chk = std::min(32, static_cast<int>(req.prompt_ids.size()));
    for (int i = static_cast<int>(req.prompt_ids.size()) - n_chk; i < static_cast<int>(req.prompt_ids.size()); ++i) {
      if (req.prompt_ids[i] >= 65536) { hi_cooldown = 32; break; }
    }
    if (next_tok >= 65536) hi_cooldown = 32;
  }
  bool allow_sl = (hi_cooldown == 0);
  float conf_head_tau = 0.35f;
  if (const char* ev = std::getenv("HTR_DSPARK_CONF_HEAD_TAU")) conf_head_tau = std::atof(ev);
  int conf_min_k = 0;
  if (const char* ev = std::getenv("HTR_DSPARK_CONF_MIN_K")) conf_min_k = std::max(0, std::atoi(ev));
  static const bool debug_steps = (std::getenv("HTR_DEBUG_STEPS") != nullptr);
  std::vector<SparseProbs> draft_probs;
  SparseProbs p_target;
  std::vector<float> tgt_logits_f32, head_confs;
  std::vector<int32_t> prev_toks_ch;
  int total_k_eff = 0;
  const bool use_dual_sam = (!std::getenv("HTR_DUAL_SAM") || std::atoi(std::getenv("HTR_DUAL_SAM")) != 0);
  const int sam_min_match = std::getenv("HTR_DUAL_SAM_MIN") ? std::max(4, std::atoi(std::getenv("HTR_DUAL_SAM_MIN"))) : 4;
  static thread_local SuffixDraftMatcher sam;
  int sam_cooldown = 0, sam_steps = 0, sam_acc = 0;
  if (use_dual_sam) {
    sam.reset();
    sam.push_many(req.prompt_ids.data(), req.prompt_ids.size());
    sam.push(next_tok);
  }
  while (st.completion_tokens < req.max_tokens) {
    if (cur_pos >= kv_.max_seq_len) {  // context exhausted: stop instead of writing past the KV bound
      st.finish_reason = "length";
      break;
    }
    auto td0 = std::chrono::steady_clock::now();
    const int gen_room = std::max(0, std::min(kv_.max_seq_len - 1 - cur_pos,
                                              req.max_tokens - st.completion_tokens - 1));
    const int k_cap = std::min(K, gen_room);
    int k_eff = k_cap;
    bool used_sam = false;
    if (k_cap >= 2 && use_dual_sam && sam_cooldown == 0) {
      int n_sam = sam.propose(k_cap, sam_min_match, draft_toks);
      if (n_sam >= 2) {
        k_eff = n_sam;
        used_sam = true;
        ++sam_steps;
      }
    }
    if (!used_sam && k_cap > 0) {
      if (prob_mode) {
        run_dspark_draft_prob_sparse(0, next_tok, cur_pos, k_cap, sp, rng, draft_toks, draft_probs, k_eff, allow_sl);
      } else {
        run_dspark_draft(0, next_tok, cur_pos, k_cap, draft_toks, allow_sl);
      }
      if (conf_head_tau > 0.0f && has_dspark_conf_head() && k_eff > conf_min_k) {
        prev_toks_ch.resize(static_cast<size_t>(K));
        prev_toks_ch[0] = next_tok;
        for (int i = 1; i < K; ++i) prev_toks_ch[i] = (i - 1 < k_eff) ? draft_toks[i - 1] : 0;
        compute_dspark_confidence_head(1, K, prev_toks_ch.data(), head_confs);
        int cut = k_eff;
        for (int i = conf_min_k; i < k_eff; ++i) {
          if (head_confs[i] < conf_head_tau) { cut = i; break; }
        }
        k_eff = cut;
      }
    }
    total_k_eff += k_eff;
    auto td1 = std::chrono::steady_clock::now();
    draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

    verify_in.resize(static_cast<size_t>(k_eff + 1));
    verify_in[0] = next_tok;
    for (int i = 0; i < k_eff; ++i) verify_in[i + 1] = draft_toks[i];
    forward_step_ex(0, verify_in, cur_pos, /*capture_aux=*/true, /*all_logits=*/true, &target_pred);
    auto td2 = std::chrono::steady_clock::now();
    verify_ms += std::chrono::duration<double, std::milli>(td2 - td1).count();

    int n_acc = 0;
    int32_t bonus_tok = 0;
    if (!prob_mode) {
      while (n_acc < k_eff && target_pred[n_acc] == draft_toks[n_acc]) ++n_acc;
      bonus_tok = target_pred[n_acc];
    } else {
      // Exact Leviathan/Chen probabilistic rejection sampling (TVD = 0.000000!)
      copy_target_logits_f32(k_eff + 1, tgt_logits_f32);
      bool rejected = false;
      for (int i = 0; i < k_eff; ++i) {
        compute_filtered_probs_sparse(tgt_logits_f32.data() + static_cast<size_t>(i) * V, V, sp, p_target, sampler_scratch_);
        int32_t x = draft_toks[i];
        float px = p_target.prob_of(x);
        if (used_sam) {
          if (rng.next_f32() < px) {
            ++n_acc;
          } else {
            bonus_tok = sample_excluding_sparse_probs(p_target, x, rng);
            rejected = true;
            break;
          }
        } else {
          float qx = draft_probs[i].prob_of(x);
          float acc_p = (qx > 0.0f) ? std::min(1.0f, px / qx) : 0.0f;
          if (rng.next_f32() < acc_p) {
            ++n_acc;
          } else {
            bonus_tok = sample_residual_sparse_probs(p_target, draft_probs[i], rng);
            rejected = true;
            break;
          }
        }
      }
      if (!rejected) {
        compute_filtered_probs_sparse(tgt_logits_f32.data() + static_cast<size_t>(k_eff) * V, V, sp, p_target, sampler_scratch_);
        bonus_tok = sample_from_sparse_probs(p_target, rng);
      }
    }
    total_accepted += n_acc;
    if (debug_steps && total_steps < 12 && !prob_mode) std::printf("  [step %d pos=%d] acc=%d/%d (d0=%d vs t0=%d)\n", total_steps, cur_pos, n_acc, k_eff, k_eff > 0 ? draft_toks[0] : -1, target_pred[0]);
    ++total_steps;

    if (use_dual_sam) {
      for (int i = 0; i < n_acc; ++i) sam.push(draft_toks[i]);
      sam.push(bonus_tok);
      if (used_sam) {
        sam_acc += n_acc;
        if (n_acc < 2) sam_cooldown = 2;
      } else if (sam_cooldown > 0) {
        --sam_cooldown;
      }
    }
    bool cont = true;
    for (int i = 0; i < n_acc; ++i) {
      if (!emit_one(draft_toks[i])) { cont = false; break; }
    }
    if (cont) {
      cont = emit_one(bonus_tok);
    }
    if (!cont) break;

    // Commit newly accepted target positions [cur_pos .. cur_pos + n_acc] to HCA c128 + draft context KV!
    auto tc0 = std::chrono::steady_clock::now();
    commit_c128_tokens(0, cur_pos, 0, n_acc + 1);
    precompute_draft_context_kv(0, cur_pos, n_acc + 1, 0);
    // Disjoint draft_ctx_{pos,slots} buffers + same in-order stream -> zero CPU-GPU stall before draft_graph!
    auto tc1 = std::chrono::steady_clock::now();
    ctx_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

    if (bonus_tok >= 65536) hi_cooldown = 32;
    else if (hi_cooldown > 0) hi_cooldown = std::max(0, hi_cooldown - (n_acc + 1));
    allow_sl = (hi_cooldown == 0);
    cur_pos += (n_acc + 1);
    next_tok = bonus_tok;
  }

  auto t2 = std::chrono::steady_clock::now();
  st.decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  if (total_steps > 0) {
    if (sam_steps > 0) std::printf("[DualSAM] steps=%d/%d mean_accept=%.2f\n", sam_steps, total_steps, double(sam_acc) / sam_steps);
    if (prob_mode) std::printf("[DSpark PROB T=%.2f p=%.2f tau=%.2f K=%d avg_keff=%.2f] steps=%d mean_accept=%.2f (+1=%.2f tok/step) | draft=%.2f ms/st verify=%.2f ms/st ctx=%.2f ms/st\n", sp.temperature, sp.top_p, sp.conf_trunc_thresh, K, double(total_k_eff) / total_steps, total_steps, double(total_accepted) / total_steps, 1.0 + double(total_accepted) / total_steps, draft_ms / total_steps, verify_ms / total_steps, ctx_ms / total_steps); else std::printf("[DSpark K=%d] steps=%d mean_accept=%.2f (+1=%.2f tok/step) | draft=%.2f ms/st verify=%.2f ms/st ctx=%.2f ms/st\n",
                K, total_steps, double(total_accepted) / total_steps,
                1.0 + double(total_accepted) / total_steps,
                draft_ms / total_steps, verify_ms / total_steps, ctx_ms / total_steps);
  }
  return st;
}


void Ernie55Engine::run_hca_layer_batch(const HcaAttnWeights& hca, const HcaLayerKv& lkv,
                                        const std::vector<BatchSeqSpec>& batch,
                                        const HrxBuffer& x_bf16, const HrxBuffer& out_bf16, int T_total,
                                        int hca_idx) {
  // 1) Batched pre-projections across ALL T_total tokens!
  (void)batch;
  const int32_t swa_seq_stride = kv_.swa_cap * 584;
  const int32_t cmp_seq_stride = kv_.max_comp * 584;
  const uint32_t hca_scale_u32 = f32_bits(1.0f / 22.627416997969522f);
  const int32_t swa_mask = kv_.swa_cap - 1;
  static const bool use_e21_hca_b = (!std::getenv("HTR_E21_HCA_S1") || std::atoi(std::getenv("HTR_E21_HCA_S1")) != 0);
  const int32_t S_SHIFT = (has_hca_s1_v21_ && use_e21_hca_b && T_total >= 6) ? 1 : 2;
  const int32_t S_VAL = 1 << S_SHIFT;
  uint32_t eps_u32 = f32_bits(1e-6f);
  const bool use_dag = (ctx_->capturing_graph() && T_total <= 64);

  static const bool use_e19_fwht_hb = (!std::getenv("HTR_E19_FWHT") || std::atoi(std::getenv("HTR_E19_FWHT")) != 0);
  const bool hb_c128 = (hca_idx >= 0 && has_c128_idx_ && T_total <= Ernie55Scratchpad::C128_MAX_SAVE_T);
  const bool did_hb_su = (use_e19_fwht_hb && has_bf16_mt_ && T_total <= 32);
  const bool did_hb_su4 = (did_hb_su && hb_c128 && !use_dag);
  if (did_hb_su) {
    if (did_hb_su4)   run_fwht128_su4(x_bf16, hca.q_down.su, hca.kv_proj.su, hca.comp_wkv.su, hca.comp_wgate.su, 0, 1, 2, 3, T_total, hca.q_down.N_in);
    else if (hb_c128) run_fwht128_su3(x_bf16, hca.q_down.su, hca.kv_proj.su, hca.comp_wkv.su, 0, 1, 2, T_total, hca.q_down.N_in);
    else              run_fwht128_su2(x_bf16, hca.q_down.su, hca.kv_proj.su, 0, 1, T_total, hca.q_down.N_in);
  }
  if (use_dag) ctx_->graph_fork_begin();
  run_htr_k5_linear(hca.q_down, x_bf16, scratch_.q_c, T_total, false, 0, 0, did_hb_su);
  run_rmsnorm(scratch_.q_c, hca.q_norm, scratch_.q_c, T_total, Ernie55Config::HCA_Q_LORA_RANK);
  const bool did_hb_qsu2 = (did_hb_su && !did_hb_su4);
  if (did_hb_qsu2) run_fwht128_su2(scratch_.q_c, hca.o_gate.su, hca.q_up.su, 0, 3, T_total, hca.o_gate.N_in);
  if (use_dag) ctx_->graph_fork_begin();
  run_htr_k5_linear(hca.o_gate, scratch_.q_c, scratch_.o_gate, T_total, false, 0, 0, did_hb_qsu2);
  if (use_dag) ctx_->graph_fork_branch();
  run_htr_k5_linear(hca.q_up, scratch_.q_c, scratch_.q_full, T_total, false, 0, (use_dag || did_hb_qsu2) ? 3 : 0, did_hb_qsu2);
  {
    static const bool use_p9_qnr = (!std::getenv("HTR_P9") || std::atoi(std::getenv("HTR_P9")) != 0);
    if (use_p9_qnr) {
      struct { uint32_t eps; int32_t sm; } qnr_a{eps_u32, 0};
      hrx_buffer_ref_t qnr_r[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref()};
      ctx_->dispatch(mod_attn_helpers_, "q_rmsnorm_rope_gptj64_bf16_512", 64, static_cast<uint32_t>(T_total), 1,
                     qnr_r, 3, &qnr_a, sizeof(qnr_a));
    } else {
      hrx_buffer_ref_t qn_ref[1] = {scratch_.q_full.ref()};
      ctx_->dispatch(mod_attn_helpers_, "rmsnorm_noweight_bf16_512", static_cast<uint32_t>(T_total * 64), 1, 1,
                     qn_ref, 1, &eps_u32, 4);
      struct { int32_t tok_s, head_s, roff, sm; } q_rargs{64 * 512 * 2, 512 * 2, 448 * 2, 0};
      hrx_buffer_ref_t qr_refs[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref()};
      ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 64, static_cast<uint32_t>(T_total), 1,
                     qr_refs, 3, &q_rargs, sizeof(q_rargs));
    }
  }
  if (use_dag) ctx_->graph_fork_join();

  if (use_dag) ctx_->graph_fork_branch();
  run_htr_k5_linear(hca.kv_proj, x_bf16, scratch_.kv_c, T_total, false, 0, (use_dag || did_hb_su) ? 1 : 0, did_hb_su);
  run_rmsnorm(scratch_.kv_c, hca.kv_norm, scratch_.kv_c, T_total, Ernie55Config::HCA_KV_LORA_RANK);
  struct { int32_t do_rope, seq_stride; } biargs{1, swa_seq_stride};
  hrx_buffer_ref_t birefs[6] = {scratch_.kv_c.ref(), scratch_.swa_slots.ref(), scratch_.positions.ref(),
                                kv_.rope_hca_cs.ref(), lkv.swa_kv.ref(), scratch_.seq_ids.ref()};
  ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0_batch", static_cast<uint32_t>(T_total), 1, 1,
                 birefs, 6, &biargs, sizeof(biargs));
  if (hb_c128) {
    if (use_dag) ctx_->graph_fork_branch();
    const size_t layer_save_bytes = size_t(Ernie55Scratchpad::C128_MAX_SAVE_T) * 512ULL * 2ULL;
    hrx_buffer_ref_t kv_sv{scratch_.c128_kv_save.handle(),   size_t(hca_idx) * layer_save_bytes, size_t(T_total) * 512ULL * 2ULL};
    hrx_buffer_ref_t gt_sv{scratch_.c128_gate_save.handle(), size_t(hca_idx) * layer_save_bytes, size_t(T_total) * 512ULL * 2ULL};
    run_htr_k5_linear_ref(hca.comp_wkv, x_bf16.ref(), kv_sv, T_total, false, 0, (use_dag || did_hb_su) ? 2 : 0, did_hb_su);
    run_htr_k5_linear_ref(hca.comp_wgate, x_bf16.ref(), gt_sv, T_total, false, 0, did_hb_su4 ? 3 : (use_dag ? 2 : 0), did_hb_su4);
  }
  if (use_dag) ctx_->graph_fork_join();

  static const int hca_s1_max_t = (std::getenv("HTR_E23_HCA_S1_MAX_T") && std::atoi(std::getenv("HTR_E23_HCA_S1_MAX_T")) > 0)
      ? std::atoi(std::getenv("HTR_E23_HCA_S1_MAX_T")) : 64;
  if (has_hca_s1_v21_ && use_e21_hca_b && T_total >= 12 && T_total <= hca_s1_max_t) {
    struct { int32_t swa_mask; uint32_t scale_u32; int32_t swa_stride, cmp_stride, do_inv_rope; } s1a{
        swa_mask, hca_scale_u32, swa_seq_stride, cmp_seq_stride, 1};
    hrx_buffer_ref_t s1refs[11] = {scratch_.q_full.ref(), lkv.swa_kv.ref(), lkv.comp_kv.ref(),
                                   scratch_.swa_beg.ref(), scratch_.swa_len.ref(), scratch_.comp_len.ref(),
                                   scratch_.seq_ids.ref(), hca.attn_sink.ref(), scratch_.positions.ref(),
                                   kv_.rope_hca_cs.ref(), scratch_.attn_out.ref()};
    ctx_->dispatch(mod_hca_s1_v21_, "hca_decode_fp8_s1_batch_bf16", static_cast<uint32_t>(T_total), 4, 1,
                   s1refs, 11, &s1a, sizeof(s1a));
  } else {
    struct { int32_t swa_mask, s_shift; uint32_t scale_u32; int32_t swa_stride, cmp_stride; } bdargs{
        swa_mask, S_SHIFT, hca_scale_u32, swa_seq_stride, cmp_seq_stride};
    hrx_buffer_ref_t bdrefs[10] = {scratch_.q_full.ref(), lkv.swa_kv.ref(), lkv.comp_kv.ref(),
                                   scratch_.swa_beg.ref(), scratch_.swa_len.ref(), scratch_.comp_len.ref(),
                                   scratch_.seq_ids.ref(), scratch_.attn_part_o.ref(),
                                   scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref()};
    if (has_hca_s1_v21_ && use_e21_hca_b) {
      ctx_->dispatch(mod_hca_s1_v21_, "hca_decode_fp8_partial_v21_batch", static_cast<uint32_t>(T_total), 4, S_VAL,
                     bdrefs, 10, &bdargs, sizeof(bdargs));
    } else {
      ctx_->dispatch(mod_hca_prod_, "hca_decode_fp8_partial_batch", static_cast<uint32_t>(T_total), 4, S_VAL,
                     bdrefs, 10, &bdargs, sizeof(bdargs));
    }

    struct { int32_t S, do_inv_rope; } rargs{S_VAL, 1};
    hrx_buffer_ref_t rrefs[7] = {scratch_.attn_part_o.ref(), scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref(),
                                 hca.attn_sink.ref(), scratch_.positions.ref(), kv_.rope_hca_cs.ref(),
                                 scratch_.attn_out.ref()};
    ctx_->dispatch(mod_hca_prod_, "hca_decode_split_reduce_bf16", static_cast<uint32_t>(T_total), 64, 1,
                   rrefs, 7, &rargs, sizeof(rargs));
  }

  // 3) Batched post-projections (VHA + 8-group wo_a + sigmoid_mul + wo_b) across ALL T_total tokens!
  run_hca_post_proj_w(hca, scratch_.attn_out, out_bf16, T_total);
}

void Ernie55Engine::run_dsa_full_batch(int layer_idx, const std::vector<BatchSeqSpec>& batch,
                                       const HrxBuffer& x_bf16, const HrxBuffer& out_bf16,
                                       int T_total, int idx_stride, bool use_indexer, int idx_max_keys) {
  // Exact 100% batched DSA across ALL sequences! dsa_slots & dsa_idx already carry seq_id * max_seq_len offset!
  const auto& dsa = weights_.layers[layer_idx].dsa;
  const auto& lkv = kv_.dsa_layers[layer_idx];
  hrx_buffer_ref_t kv_ref = lkv.kv_nvfp4.ref();

  const bool use_dag = (ctx_->capturing_graph() && T_total <= 64);
  if (use_dag) ctx_->graph_fork_begin();
  // Branch 0: Q path (q_a -> norm -> [o_gate || q_b -> rope -> split_q -> w_uk -> concat_q_abs])
  run_htr_k5_linear(dsa.q_a, x_bf16, scratch_.q_c, T_total, false, 0, 0);
  run_rmsnorm(scratch_.q_c, dsa.q_a_norm, scratch_.q_c, T_total, 1024);
  static const bool use_e19_fwht_db = (!std::getenv("HTR_E19_FWHT") || std::atoi(std::getenv("HTR_E19_FWHT")) != 0);
  const bool did_db_su2 = (use_e19_fwht_db && has_bf16_mt_ && T_total <= 32);
  if (did_db_su2) run_fwht128_su2(scratch_.q_c, dsa.o_gate.su, dsa.q_b.su, 1, 2, T_total, dsa.o_gate.N_in);
  if (use_dag) ctx_->graph_fork_begin();
  run_htr_k5_linear(dsa.o_gate, scratch_.q_c, scratch_.o_gate, T_total, false, 0, 1, did_db_su2);
  if (use_dag) ctx_->graph_fork_branch();
  run_htr_k5_linear(dsa.q_b, scratch_.q_c, scratch_.q_full, T_total, false, 0, 2, did_db_su2);
  struct { int32_t tok_s, head_s, roff, sm; } qra{64 * 256 * 2, 256 * 2, 192 * 2, 0};
  hrx_buffer_ref_t qr[3] = {scratch_.q_full.ref(), scratch_.positions.ref(), kv_.rope_dsa().ref()};
  ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 64, static_cast<uint32_t>(T_total), 1, qr, 3, &qra, sizeof(qra));
  hrx_buffer_ref_t sr[3] = {scratch_.q_full.ref(), scratch_.dsa_q_nope.ref(), scratch_.dsa_q_pe.ref()};
  ctx_->dispatch(mod_attn_helpers_, "dsa_split_q_bf16", static_cast<uint32_t>(T_total * 64), 1, 1, sr, 3);
  hrx_buffer_ref_t dm_r[3] = {scratch_.dsa_q_nope.ref(), dsa.w_uk_bf16.ref(), scratch_.attn_out.ref()};
  if (T_total >= 16 && has_bf16_wmma_) {
    struct { int32_t T_d, H, M, K; } wargs{T_total, 64, 512, 192};
    ctx_->dispatch(mod_bf16_wmma_, "dsa_batched_bf16_wmma", (512 + 63) / 64,
                   static_cast<uint32_t>((T_total + 127) / 128), 64, dm_r, 3, &wargs, sizeof(wargs));
  } else if (T_total >= 2 && has_bf16_mt_) {
    struct { int32_t T_d, H, M, Kb; } dm_a{T_total, 64, 512, 192 * 2};
    ctx_->dispatch(mod_bf16_mt_, "dsa_batched_bf16_gemm_t8", 512 / 8, 64, static_cast<uint32_t>((T_total + 7) / 8),
                   dm_r, 3, &dm_a, sizeof(dm_a));
  } else {
    struct { int32_t H, M, Kb; } dm_a{64, 512, 192 * 2};
    ctx_->dispatch(mod_misc_, "dsa_batched_bf16_gemv", 512 / 8, 64, static_cast<uint32_t>(T_total),
                   dm_r, 3, &dm_a, sizeof(dm_a));
  }
  hrx_buffer_ref_t cr[3] = {scratch_.attn_out.ref(), scratch_.dsa_q_pe.ref(), scratch_.dsa_q_abs_f16.ref()};
  ctx_->dispatch(mod_attn_helpers_, "dsa_concat_q_abs_bf16", static_cast<uint32_t>(T_total * 64), 1, 1, cr, 3);
  if (use_dag) ctx_->graph_fork_join();

  // Branch 1: KV insert path (BF16 GEMM, disjoint buffers)
  if (use_dag) ctx_->graph_fork_branch();
  hrx_buffer_ref_t kvr[3] = {x_bf16.ref(), dsa.kv_a_mqa.ref(), scratch_.kv_c.ref()};
  static const bool use_e19_wmma_kvb = (!std::getenv("HTR_E19_WMMA") || std::atoi(std::getenv("HTR_E19_WMMA")) != 0);
  if (T_total <= 32 && has_bf16_mt_ && use_e19_wmma_kvb) {
    struct { int32_t T_d, m_dim, k_bytes; } kva{T_total, 576, 4096 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_wmma_t32_bm16_bf16", 576 / 16, 1, 1,
                   kvr, 3, &kva, sizeof(kva));
  } else if (T_total >= 32 && has_bf16_wmma_) {
    struct { int32_t T_d, M, K; } wargs{T_total, 576, 4096};
    ctx_->dispatch(mod_bf16_wmma_, "bf16_wmma_gemm_bf16", (576 + 63) / 64,
                   static_cast<uint32_t>((T_total + 127) / 128), 1, kvr, 3, &wargs, sizeof(wargs));
  } else if (T_total >= 2 && has_bf16_mt_) {
    struct { int32_t T_d, m_dim, k_bytes; } kva{T_total, 576, 4096 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 576 / 8, static_cast<uint32_t>((T_total + 7) / 8), 1,
                   kvr, 3, &kva, sizeof(kva));
  } else {
    struct { int32_t m_dim, k_bytes; } kva{576, 4096 * 2};
    ctx_->dispatch(mod_attn_moe_, "bf16_gemv_bf16", 576 / 8, static_cast<uint32_t>(T_total), 1,
                   kvr, 3, &kva, sizeof(kva));
  }
  hrx_buffer_ref_t skv[3] = {scratch_.kv_c.ref(), scratch_.dsa_kv_norm.ref(), scratch_.dsa_k_pe.ref()};
  ctx_->dispatch(mod_attn_helpers_, "dsa_split_kv_bf16", static_cast<uint32_t>(T_total), 1, 1, skv, 3);
  run_rmsnorm(scratch_.dsa_kv_norm, dsa.kv_a_norm, scratch_.dsa_kv_norm, T_total, 512);
  struct { int32_t tok_s, head_s, roff, sm; } kra{64 * 2, 64 * 2, 0, 0};
  hrx_buffer_ref_t kr[3] = {scratch_.dsa_k_pe.ref(), scratch_.positions.ref(), kv_.rope_dsa().ref()};
  ctx_->dispatch(mod_attn_moe_, "rope_gptj64_bf16", 1, static_cast<uint32_t>(T_total), 1, kr, 3, &kra, sizeof(kra));
  struct { int32_t kvc_sb, kpe_sb; } iargs{512 * 2, 64 * 2};
  hrx_buffer_ref_t irefs[4] = {scratch_.dsa_kv_norm.ref(), scratch_.dsa_k_pe.ref(),
                               scratch_.dsa_slots.ref(), kv_ref};
  ctx_->dispatch(mod_dsa_prod_, "dsa_kv_insert_nvfp4", static_cast<uint32_t>(T_total), 1, 1,
                 irefs, 4, &iargs, sizeof(iargs));

  // Branch 2: idx_k_fp8 insert path (disjoint buffers)
  if (has_c128_idx_) {
    if (use_dag) ctx_->graph_fork_branch();
    hrx_buffer_ref_t wkr[3] = {x_bf16.ref(), dsa.idx_wk.ref(), scratch_.idx_k.ref()};
    if (T_total >= 2 && has_bf16_mt_) {
      struct { int32_t T_d, m_dim, k_bytes; } wka{T_total, 128, 4096 * 2};
      ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 128 / 8, static_cast<uint32_t>((T_total + 7) / 8), 1,
                     wkr, 3, &wka, sizeof(wka));
    } else {
      struct { int32_t m_dim, k_bytes; } wka{128, 4096 * 2};
      ctx_->dispatch(mod_attn_moe_, "bf16_gemv_bf16", 128 / 8, static_cast<uint32_t>(T_total), 1,
                     wkr, 3, &wka, sizeof(wka));
    }
    uint32_t eps_u32 = f32_bits(1e-6f);
    hrx_buffer_ref_t ikr[7] = {scratch_.idx_k.ref(), dsa.idx_k_norm_w.ref(), dsa.idx_k_norm_b.ref(),
                               scratch_.positions.ref(), kv_.rope_dsa().ref(), scratch_.dsa_slots.ref(),
                               lkv.idx_k_fp8.ref()};
    ctx_->dispatch(mod_c128_idx_, "dsa_idx_k_norm_rope_fwht_quant_insert",
                   static_cast<uint32_t>(T_total), 1, 1, ikr, 7, &eps_u32, 4);
  }
  if (use_dag) ctx_->graph_fork_join();

  const uint32_t dsa_scale_u32 = f32_bits(1.0f / 16.0f);
  if (use_indexer && has_c128_idx_ && idx_max_keys > 2048) {
    constexpr uint32_t WSCALE_U32 = 0x3C3504F3U;
    static const bool use_e19_wmma_iq = (!std::getenv("HTR_E19_WMMA") || std::atoi(std::getenv("HTR_E19_WMMA")) != 0);
    hrx_buffer_ref_t iqr[3] = {scratch_.q_c.ref(), dsa.idx_wq_b.ref(), scratch_.idx_q.ref()};
    struct { int32_t T_d, m_dim, k_bytes; } iqa{T_total, 8192, 1024 * 2};
    if (T_total <= 32 && use_e19_wmma_iq) {
      ctx_->dispatch(mod_bf16_mt_, "bf16_wmma_t32_bm16_bf16", 8192 / 16, 1, 1,
                     iqr, 3, &iqa, sizeof(iqa));
    } else {
      ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 8192 / 8, static_cast<uint32_t>((T_total + 7) / 8), 1,
                     iqr, 3, &iqa, sizeof(iqa));
    }
    hrx_buffer_ref_t qfr[4] = {scratch_.idx_q.ref(), scratch_.positions.ref(),
                               kv_.rope_dsa().ref(), scratch_.idx_q.ref()};
    ctx_->dispatch(mod_c128_idx_, "dsa_idx_q_rope_fwht_bf16", 64, static_cast<uint32_t>(T_total), 1, qfr, 4);
    hrx_buffer_ref_t iwr[3] = {x_bf16.ref(), dsa.idx_weights_proj.ref(), scratch_.idx_w.ref()};
    struct { int32_t T_d, m_dim, k_bytes; } iwa{T_total, 64, 4096 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 64 / 8, static_cast<uint32_t>((T_total + 7) / 8), 1,
                   iwr, 3, &iwa, sizeof(iwa));

    const size_t kv_seq_bytes = size_t(kv_.max_seq_len) * 352ULL;
    const size_t ix_seq_bytes = size_t(kv_.max_seq_len) * 132ULL;
    const int n_tiles = (idx_max_keys + 15) / 16;
    const int n_splits = std::min(n_tiles, 64);
    const int tps = (n_tiles + n_splits - 1) / n_splits;
    constexpr int32_t S_SHIFT = 2;
    constexpr int32_t S_VAL = 1 << S_SHIFT;
    for (const auto& sp : batch) {
      const int tb = sp.t_len;
      const size_t toff = static_cast<size_t>(sp.tok_off);
      hrx_buffer_ref_t ix_ref{lkv.idx_k_fp8.handle(), size_t(sp.seq_id) * ix_seq_bytes, ix_seq_bytes};
      hrx_buffer_ref_t kv_sref{lkv.kv_nvfp4.handle(), size_t(sp.seq_id) * kv_seq_bytes, kv_seq_bytes};
      hrx_buffer_ref_t q_ix{scratch_.idx_q.handle(), toff * 64ULL * 128ULL * 2ULL, size_t(tb) * 64ULL * 128ULL * 2ULL};
      hrx_buffer_ref_t w_ix{scratch_.idx_w.handle(), toff * 64ULL * 2ULL, size_t(tb) * 64ULL * 2ULL};
      hrx_buffer_ref_t kl_sl{scratch_.idx_key_lens.handle(), toff * 4ULL, size_t(tb) * 4ULL};
      hrx_buffer_ref_t pos_sl{scratch_.positions.handle(), toff * 4ULL, size_t(tb) * 4ULL};
      hrx_buffer_ref_t idx_sl{scratch_.dsa_idx.handle(), toff * size_t(idx_stride) * 4ULL, size_t(tb) * size_t(idx_stride) * 4ULL};
      hrx_buffer_ref_t len_sl{scratch_.dsa_lens.handle(), toff * 4ULL, size_t(tb) * 4ULL};
      hrx_buffer_ref_t q_sl{scratch_.dsa_q_abs_f16.handle(), toff * 64ULL * 576ULL * 2ULL, size_t(tb) * 64ULL * 576ULL * 2ULL};
      hrx_buffer_ref_t o_sl{scratch_.vha_out.handle(), toff * 64ULL * 512ULL * 2ULL, size_t(tb) * 64ULL * 512ULL * 2ULL};
      struct { int32_t mk, tps_v; uint32_t ws; } s64a{idx_max_keys, tps, WSCALE_U32};
      hrx_buffer_ref_t s64r[5] = {q_ix, ix_ref, w_ix, kl_sl, scratch_.idx_scores.ref()};
      ctx_->dispatch(mod_c128_idx_, "dsa_idx_score_fp8", static_cast<uint32_t>(n_splits), static_cast<uint32_t>(tb), 1,
                     s64r, 5, &s64a, sizeof(s64a));
      struct { int32_t sc_s, out_s, topk, swa; } tka{idx_max_keys, idx_stride, 2048, 128};
      hrx_buffer_ref_t tkr[4] = {scratch_.idx_scores.ref(), pos_sl, idx_sl, len_sl};
      ctx_->dispatch(mod_c128_idx_, "dsa_idx_topk2048_select", static_cast<uint32_t>(tb), 1, 1, tkr, 4, &tka, sizeof(tka));
      struct { int32_t idx_s, s_shift; uint32_t scale_u32; } dargs{idx_stride, S_SHIFT, dsa_scale_u32};
      hrx_buffer_ref_t drefs[7] = {q_sl, kv_sref, idx_sl, len_sl,
                                   scratch_.attn_part_o.ref(), scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref()};
      ctx_->dispatch(mod_dsa_prod_, "dsa_decode_nvfp4_partial", static_cast<uint32_t>(tb), 4, S_VAL,
                     drefs, 7, &dargs, sizeof(dargs));
      int32_t s_val = S_VAL;
      hrx_buffer_ref_t rrefs[5] = {scratch_.attn_part_o.ref(), scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref(),
                                   dsa.softmax_offset.ref(), o_sl};
      ctx_->dispatch(mod_dsa_prod_, "dsa_decode_split_reduce_bf16", static_cast<uint32_t>(tb), 64, 1,
                     rrefs, 5, &s_val, 4);
    }
  } else if (T_total >= 8) {
    struct { int32_t idx_s; uint32_t scale_u32; } pargs{idx_stride, dsa_scale_u32};
    hrx_buffer_ref_t prefs[6] = {scratch_.dsa_q_abs_f16.ref(), kv_ref, scratch_.dsa_idx.ref(),
                                 scratch_.dsa_lens.ref(), dsa.softmax_offset.ref(), scratch_.vha_out.ref()};
    ctx_->dispatch(mod_dsa_prod_, "dsa_prefill_nvfp4_wmma_bf16", static_cast<uint32_t>(T_total), 1, 1,
                   prefs, 6, &pargs, sizeof(pargs));
  } else {
    constexpr int32_t S_SHIFT = 2;
    constexpr int32_t S_VAL = 1 << S_SHIFT;
    struct { int32_t idx_s, s_shift; uint32_t scale_u32; } dargs{idx_stride, S_SHIFT, dsa_scale_u32};
    hrx_buffer_ref_t drefs[7] = {scratch_.dsa_q_abs_f16.ref(), kv_ref, scratch_.dsa_idx.ref(),
                                 scratch_.dsa_lens.ref(), scratch_.attn_part_o.ref(),
                                 scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref()};
    ctx_->dispatch(mod_dsa_prod_, "dsa_decode_nvfp4_partial", static_cast<uint32_t>(T_total), 4, S_VAL,
                   drefs, 7, &dargs, sizeof(dargs));
    int32_t s_val = S_VAL;
    hrx_buffer_ref_t rrefs[5] = {scratch_.attn_part_o.ref(), scratch_.attn_part_m.ref(), scratch_.attn_part_l.ref(),
                                 dsa.softmax_offset.ref(), scratch_.vha_out.ref()};
    ctx_->dispatch(mod_dsa_prod_, "dsa_decode_split_reduce_bf16", static_cast<uint32_t>(T_total), 64, 1,
                   rrefs, 5, &s_val, 4);
  }
  run_dsa_post_proj(layer_idx, scratch_.vha_out, out_bf16, T_total);
}

void Ernie55Engine::forward_batch_step(std::vector<BatchSeqSpec>& batch, bool capture_aux,
                                       bool all_logits, std::vector<int32_t>& out_toks) {
  int T_total = 0;
  int max_pos_end = 0;
  for (auto& sp : batch) {
    sp.tok_off = T_total;
    sp.t_len = static_cast<int>(sp.tokens.size());
    T_total += sp.t_len;
    max_pos_end = std::max(max_pos_end, sp.start_pos + sp.t_len);
  }
  if (T_total <= 0) { out_toks.clear(); return; }

  auto* tok_p  = static_cast<int32_t*>(scratch_.tok_ids.host_ptr());
  auto* pos_p  = static_cast<int32_t*>(scratch_.positions.host_ptr());
  auto* sw_sl  = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
  auto* sw_beg = static_cast<int32_t*>(scratch_.swa_beg.host_ptr());
  auto* sw_len = static_cast<int32_t*>(scratch_.swa_len.host_ptr());
  auto* cp_len = static_cast<int32_t*>(scratch_.comp_len.host_ptr());
  auto* ds_sl  = static_cast<int32_t*>(scratch_.dsa_slots.host_ptr());
  auto* ds_len = static_cast<int32_t*>(scratch_.dsa_lens.host_ptr());
  auto* ds_idx = static_cast<int32_t*>(scratch_.dsa_idx.host_ptr());

  auto* ix_kl = static_cast<int32_t*>(scratch_.idx_key_lens.host_ptr());
  auto* sid_p = static_cast<int32_t*>(scratch_.seq_ids.host_ptr());
  const int swa_mask = kv_.swa_cap - 1;
  const bool use_indexer = (has_c128_idx_ && max_pos_end > 2048);
  const int idx_max_keys = use_indexer ? std::min(kv_.max_seq_len, ((max_pos_end + 4095) / 4096) * 4096) : 0;
  const int idx_stride = Ernie55Scratchpad::DSA_IDX_STRIDE;

  for (const auto& sp : batch) {
    const int dsa_base = sp.seq_id * kv_.max_seq_len;
    for (int i = 0; i < sp.t_len; ++i) {
      int t = sp.tok_off + i;
      int p = sp.start_pos + i;
      tok_p[t] = sp.tokens[i];
      pos_p[t] = p;
      sid_p[t] = sp.seq_id;
      sw_sl[t] = p & swa_mask;
      int slen = std::min(Ernie55Config::HCA_SWA_WINDOW, p + 1);
      sw_len[t] = slen;
      sw_beg[t] = (p + 1 - slen) & swa_mask;
      cp_len[t] = has_c128_idx_ ? (p >> 7) : 0;
      ds_sl[t] = dsa_base + p;
      ix_kl[t] = p + 1;
      if (!use_indexer) {
        int dlen = std::min(idx_stride, p + 1);
        ds_len[t] = dlen;
        int32_t* row = ds_idx + size_t(t) * idx_stride;
        for (int j = 0; j < dlen; ++j) row[j] = dsa_base + j;
        for (int j = dlen; j < idx_stride; ++j) row[j] = -1;
      }
    }
  }

  auto emit_batch_layers = [&]() {
    hrx_buffer_ref_t erefs[3] = {weights_.embed_tokens.ref(), scratch_.tok_ids.ref(), scratch_.x_bf16.ref()};
    int32_t hidden_i32_words = Ernie55Config::HIDDEN_SIZE / 2;
    ctx_->dispatch(mod_basic_, "embed_gather_bf16", static_cast<uint32_t>(T_total),
                   Ernie55Config::HIDDEN_SIZE / 512, 1, erefs, 3, &hidden_i32_words, 4);
    run_mhc_broadcast(T_total);

    const HrxBuffer* res_cur = &scratch_.res_a;
    const HrxBuffer* res_nxt = &scratch_.res_b;
    const int nlayers = static_cast<int>(weights_.layers.size());
    for (int l = 0; l < nlayers; ++l) {
      const auto& L = weights_.layers[l];
      if (l == 0) {
        run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *res_cur, T_total);
      } else {
        run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_attn, L.input_norm, T_total);
        std::swap(res_cur, res_nxt);
      }
      if (capture_aux && has_dspark_ops_ && (l == 40 || l == 41 || l == 42)) {
        int32_t slot = l - 40;
        hrx_buffer_ref_t arefs[2] = {res_cur->ref(), scratch_.dspark_aux_cat.ref()};
        ctx_->dispatch(mod_dspark_ops_, "mhc_mean4_into_cat3_bf16", 8, static_cast<uint32_t>(T_total), 1,
                       arefs, 2, &slot, 4);
      }
      if (L.is_dsa) {
        run_dsa_full_batch(l, batch, scratch_.layer_in, scratch_.sub_out, T_total, idx_stride, use_indexer, idx_max_keys);
      } else {
        run_hca_layer_batch(L.hca, kv_.hca_layers[l], batch, scratch_.layer_in, scratch_.sub_out, T_total, hca_layer_ord_[l]);
      }
      run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_ffn, L.post_attn_norm, T_total);
      std::swap(res_cur, res_nxt);
      if (L.is_dense_mlp) {
        run_dense_mlp(l, scratch_.layer_in, scratch_.sub_out, T_total);
      } else {
        run_moe_block(l, scratch_.layer_in, scratch_.sub_out, T_total);
      }
    }
    run_mhc_post_only(scratch_.sub_out, *res_cur, *res_nxt, T_total);
    (void)all_logits;
    run_lm_head_and_argmax(*res_nxt, T_total);
  };

  if (cfg_.use_decode_graph && T_total <= 50) {
    BatchGraphKey key;
    key.T_total = T_total;
    key.capture_aux = capture_aux;
    key.all_logits = all_logits;
    key.use_indexer = use_indexer;
    key.idx_max_keys = idx_max_keys;
    if (use_indexer) {
      key.B = static_cast<int>(batch.size());
      key.seq_ids.reserve(batch.size());
      key.t_lens.reserve(batch.size());
      for (const auto& sp : batch) {
        key.seq_ids.push_back(sp.seq_id);
        key.t_lens.push_back(sp.t_len);
      }
    }
    HrxGraph* g_hit = nullptr;
    for (size_t ci = 0; ci < batch_verify_cache_.size(); ++ci) {
      if (batch_verify_cache_[ci].key == key) {
        if (ci + 1 < batch_verify_cache_.size()) {
          auto ent = std::move(batch_verify_cache_[ci]);
          batch_verify_cache_.erase(batch_verify_cache_.begin() + ci);
          batch_verify_cache_.push_back(std::move(ent));
        }
        g_hit = batch_verify_cache_.back().graph.get();
        ++batch_verify_hits_;
        break;
      }
    }
    if (!g_hit) {
      auto tg0 = std::chrono::steady_clock::now();
      auto g = std::make_unique<HrxGraph>();
      g->begin(ctx_->gpu());
      ctx_->set_capture_graph(g.get());
      emit_batch_layers();
      ctx_->set_capture_graph(nullptr);
      g->instantiate(ctx_->compute_queue());
      g_hit = g.get();
      ++batch_verify_misses_;
      if (batch_verify_cache_.size() >= max_batch_graphs_) {
        batch_verify_cache_.erase(batch_verify_cache_.begin());
        ++batch_verify_evicts_;
      }
      batch_verify_cache_.push_back({std::move(key), std::move(g)});
      double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
      std::printf("[HrxGraph] Instantiated 43L batch graph (B=%d T=%d idx=%d, cache=%zu) in %.1f ms\n",
                  int(batch.size()), T_total, int(use_indexer), batch_verify_cache_.size(), gms);
    }
    g_hit->launch(ctx_->stream());
    ctx_->sync();
  } else {
    emit_batch_layers();
    ctx_->sync();
  }

  const auto* out_p = static_cast<const int32_t*>(scratch_.out_tok.host_ptr());
  out_toks.assign(out_p, out_p + T_total);
}

void Ernie55Engine::precompute_draft_context_kv_batch(const std::vector<BatchSeqSpec>& batch,
                                                      const std::vector<int>& valid_lens) {
  if (!draft_.loaded || !has_dspark_ops_ || batch.empty()) return;
  int T_total = 0;
  for (const auto& sp : batch) T_total += sp.t_len;
  if (T_total <= 0) return;

  const int swa_mask = kv_.swa_cap - 1;
  auto* pos_p = static_cast<int32_t*>(scratch_.draft_ctx_pos.host_ptr());
  auto* sw_sl = static_cast<int32_t*>(scratch_.draft_ctx_slots.host_ptr());
  auto* sid_p = static_cast<int32_t*>(scratch_.draft_ctx_seq.host_ptr());
  for (size_t b = 0; b < batch.size(); ++b) {
    const auto& sp = batch[b];
    const int vlen = valid_lens[b];
    for (int i = 0; i < sp.t_len; ++i) {
      int t = sp.tok_off + i;
      int p = sp.start_pos + i;
      pos_p[t] = p;
      sw_sl[t] = (i < vlen) ? (p & swa_mask) : -1;  // <0 skipped by hca_kv_insert_fp8_ue8m0_batch!
      sid_p[t] = sp.seq_id;
    }
  }

  // Batched feature_proj + feature_norm across ALL T_total tokens!
  hrx_buffer_ref_t frefs[3] = {scratch_.dspark_aux_cat.ref(), draft_.feature_proj.ref(), scratch_.dspark_main_x.ref()};
  if (T_total >= 2 && has_bf16_mt_) {
    struct { int32_t T_d, m_dim, k_bytes; } fargs{T_total, 4096, 12288 * 2};
    ctx_->dispatch(mod_bf16_mt_, "bf16_gemm_t8_bf16", 4096 / 8, static_cast<uint32_t>((T_total + 7) / 8), 1,
                   frefs, 3, &fargs, sizeof(fargs));
  } else {
    struct { int32_t m_dim, k_bytes; } fargs{4096, 12288 * 2};
    ctx_->dispatch(mod_dspark_ops_, "bf16_gemv_nt_bf16", 4096 / 8, static_cast<uint32_t>(T_total), 1,
                   frefs, 3, &fargs, sizeof(fargs));
  }
  run_rmsnorm(scratch_.dspark_main_x, draft_.feature_norm, scratch_.dspark_main_x, T_total, 4096);

  const int32_t swa_seq_stride = kv_.swa_cap * 584;
  for (int d = 0; d < 3; ++d) {
    const auto& hca = draft_.layers[d].hca;
    run_htr_k5_linear(hca.kv_proj, scratch_.dspark_main_x, scratch_.kv_c, T_total, false);
    run_rmsnorm(scratch_.kv_c, hca.kv_norm, scratch_.kv_c, T_total, Ernie55Config::HCA_KV_LORA_RANK);
    struct { int32_t do_rope, seq_stride; } biargs{1, swa_seq_stride};
    hrx_buffer_ref_t birefs[6] = {scratch_.kv_c.ref(), scratch_.draft_ctx_slots.ref(), scratch_.draft_ctx_pos.ref(),
                                  kv_.rope_hca_cs.ref(), kv_.draft_hca_layers[d].swa_kv.ref(), scratch_.draft_ctx_seq.ref()};
    ctx_->dispatch(mod_hca_prod_, "hca_kv_insert_fp8_ue8m0_batch", static_cast<uint32_t>(T_total), 1, 1,
                   birefs, 6, &biargs, sizeof(biargs));
  }
}

void Ernie55Engine::run_dspark_draft_batch(const std::vector<int>& seq_ids,
                                           const std::vector<int32_t>& anchor_toks,
                                           const std::vector<int>& cur_pos, int K,
                                           std::vector<std::vector<int32_t>>& out_drafts,
                                           bool allow_shortlist, bool run_markov_argmax) {
  const int B = static_cast<int>(seq_ids.size());
  const int T_draft = B * K;
  constexpr int32_t NOISE_TOK = 1024;
  bool any_hi = !allow_shortlist;
  for (int32_t a : anchor_toks) if (a >= 65536) any_hi = true;
  const int32_t V = (cfg_.dspark_shortlist && !any_hi) ? 65536 : Ernie55Config::VOCAB_SIZE;
  const int32_t GX = V / 256;
  const int swa_mask = kv_.swa_cap - 1;

  auto* tok_p  = static_cast<int32_t*>(scratch_.tok_ids.host_ptr());
  auto* dtok_p = static_cast<int32_t*>(scratch_.dspark_tok_buf.host_ptr());
  auto* pos_p  = static_cast<int32_t*>(scratch_.positions.host_ptr());
  auto* sw_sl  = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
  auto* sw_beg = static_cast<int32_t*>(scratch_.swa_beg.host_ptr());
  auto* sw_len = static_cast<int32_t*>(scratch_.swa_len.host_ptr());
  auto* cp_len = static_cast<int32_t*>(scratch_.comp_len.host_ptr());
  auto* sid_p  = static_cast<int32_t*>(scratch_.seq_ids.host_ptr());

  std::vector<BatchSeqSpec> batch(B);
  for (int b = 0; b < B; ++b) {
    batch[b].seq_id = seq_ids[b];
    batch[b].start_pos = cur_pos[b];
    batch[b].tok_off = b * K;
    batch[b].t_len = K;
    dtok_p[b * 16 + 0] = anchor_toks[b];
    tok_p[b * K + 0] = anchor_toks[b];
    for (int i = 1; i < K; ++i) tok_p[b * K + i] = NOISE_TOK;
    int slen = std::min(Ernie55Config::HCA_SWA_WINDOW, cur_pos[b] + K);
    int sbeg = (cur_pos[b] + K - slen) & swa_mask;
    int n_anc = 0;
    if (cur_pos[b] + K > Ernie55Config::HCA_SWA_WINDOW &&
        seq_ids[b] >= 0 && seq_ids[b] < static_cast<int>(draft_anchor_len_.size()) &&
        draft_anchor_len_[seq_ids[b]] > 0) {
      n_anc = draft_anchor_len_[seq_ids[b]];
      refresh_draft_anchor_comp_kv(seq_ids[b], cur_pos[b], K, n_anc, b);
    }
    for (int i = 0; i < K; ++i) {
      int t = b * K + i;
      pos_p[t] = cur_pos[b] + i;
      sw_sl[t] = (cur_pos[b] + i) & swa_mask;
      sw_len[t] = slen;
      sw_beg[t] = sbeg;
      cp_len[t] = n_anc;
      sid_p[t] = seq_ids[b];
    }
  }

  auto emit_batch_draft = [&]() {
    hrx_buffer_ref_t erefs[3] = {weights_.embed_tokens.ref(), scratch_.tok_ids.ref(), scratch_.x_bf16.ref()};
    int32_t hidden_i32_words = Ernie55Config::HIDDEN_SIZE / 2;
    ctx_->dispatch(mod_basic_, "embed_gather_bf16", static_cast<uint32_t>(T_draft),
                   Ernie55Config::HIDDEN_SIZE / 512, 1, erefs, 3, &hidden_i32_words, 4);
    run_mhc_broadcast(T_draft);

    const HrxBuffer* res_cur = &scratch_.res_a;
    const HrxBuffer* res_nxt = &scratch_.res_b;
    for (int d = 0; d < 3; ++d) {
      const auto& L = draft_.layers[d];
      if (d == 0) {
        run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *res_cur, T_draft);
      } else {
        run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_attn, L.input_norm, T_draft);
        std::swap(res_cur, res_nxt);
      }
      run_hca_layer_batch(L.hca, kv_.draft_hca_layers[d], batch, scratch_.layer_in, scratch_.sub_out, T_draft, -1);
      run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_ffn, L.post_attn_norm, T_draft);
      std::swap(res_cur, res_nxt);
      run_moe_layer(L.moe, scratch_.layer_in, scratch_.sub_out, T_draft);
    }
    run_mhc_post_only(scratch_.sub_out, *res_cur, *res_nxt, T_draft);
    run_mhc_head_contract_w(*res_nxt, draft_.hc_head_fn_f32, draft_.hc_head_base_f32,
                            draft_.hc_head_scale_f32, scratch_.sub_out, T_draft);
    run_rmsnorm(scratch_.sub_out, draft_.final_norm, scratch_.final_h, T_draft, Ernie55Config::HIDDEN_SIZE);
    run_htr_k5_linear(weights_.lm_head, scratch_.final_h, scratch_.logits_bf16, T_draft, false, V);

    if (run_markov_argmax) for (int step = 0; step < K; ++step) {
      hrx_buffer_ref_t mrefs[9] = {
          scratch_.dspark_tok_buf.ref(), draft_.markov_w1_t.ref(),
          draft_.markov_w2_q4.ref(), draft_.markov_w2_sc.ref(),
          scratch_.logits_bf16.ref(), weights_.multimax_ranges.ref(), weights_.multimax_ts.ref(),
          scratch_.argmax_pv.ref(), scratch_.argmax_pi.ref()};
      if (has_p29_dspark_ && B >= 2 && B <= 8) {
        // Bundle P29: Multi-Batch Weight-Sharing Markov Q4 (1x weight read across all B seqs, 1.16-1.37x faster!)
        struct { int32_t tok_base, tok_stride, row_base_b, row_stride_b, gx_dim, b_dim; } mbargs{
            step, 16, step * V * 2, K * V * 2, GX, B};
        ctx_->dispatch(mod_p29_dspark_, "dspark_markov_q4_multimax_argmax_s1_mb",
                       static_cast<uint32_t>(GX), 1, 1, mrefs, 9, &mbargs, sizeof(mbargs));
      } else {
        struct { int32_t tok_base, tok_stride, row_base_b, row_stride_b, gx_dim; } margs{
            step, 16, step * V * 2, K * V * 2, GX};
        ctx_->dispatch(mod_dspark_ops_, "dspark_markov_q4_multimax_argmax_s1_batch",
                       static_cast<uint32_t>(GX), static_cast<uint32_t>(B), 1,
                       mrefs, 9, &margs, sizeof(margs));
      }
      struct { int32_t gx_dim, out_base, out_stride; } s2args{GX, step + 1, 16};
      hrx_buffer_ref_t s2[3] = {scratch_.argmax_pv.ref(), scratch_.argmax_pi.ref(),
                                scratch_.dspark_tok_buf.ref()};
      ctx_->dispatch(mod_dspark_ops_, "dspark_argmax_stage2_batch",
                     static_cast<uint32_t>(B), 1, 1, s2, 3, &s2args, sizeof(s2args));
    }
  };

  if (cfg_.use_decode_graph && T_draft <= 50) {
    BatchGraphKey key;
    key.B = B;
    key.T_total = T_draft;
    key.vocab_v = run_markov_argmax ? V : -V;
    HrxGraph* g_hit = nullptr;
    for (size_t ci = 0; ci < batch_draft_cache_.size(); ++ci) {
      if (batch_draft_cache_[ci].key == key) {
        if (ci + 1 < batch_draft_cache_.size()) {
          auto ent = std::move(batch_draft_cache_[ci]);
          batch_draft_cache_.erase(batch_draft_cache_.begin() + ci);
          batch_draft_cache_.push_back(std::move(ent));
        }
        g_hit = batch_draft_cache_.back().graph.get();
        ++batch_draft_hits_;
        break;
      }
    }
    if (!g_hit) {
      auto tg0 = std::chrono::steady_clock::now();
      auto g = std::make_unique<HrxGraph>();
      g->begin(ctx_->gpu());
      ctx_->set_capture_graph(g.get());
      emit_batch_draft();
      ctx_->set_capture_graph(nullptr);
      g->instantiate(ctx_->compute_queue());
      g_hit = g.get();
      ++batch_draft_misses_;
      if (batch_draft_cache_.size() >= max_batch_graphs_) {
        batch_draft_cache_.erase(batch_draft_cache_.begin());
        ++batch_draft_evicts_;
      }
      batch_draft_cache_.push_back({std::move(key), std::move(g)});
      double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
      std::printf("[HrxGraph] Instantiated 3L batch draft graph (B=%d K=%d, cache=%zu) in %.1f ms\n",
                  B, K, batch_draft_cache_.size(), gms);
    }
    g_hit->launch(ctx_->stream());
    ctx_->sync();
  } else {
    emit_batch_draft();
    ctx_->sync();
  }

  out_drafts.resize(B);
  for (int b = 0; b < B; ++b) {
    out_drafts[b].resize(K);
    for (int i = 0; i < K; ++i) out_drafts[b][i] = dtok_p[b * 16 + i + 1];
  }
}

void Ernie55Engine::print_and_reset_graph_stats(const char* tag) {
  std::printf("  [%s-GRAPH] verify: hits=%llu misses=%llu evicts=%llu live=%zu/%zu | draft: hits=%llu misses=%llu evicts=%llu live=%zu/%zu\n",
              tag ? tag : "E4",
              static_cast<unsigned long long>(batch_verify_hits_),
              static_cast<unsigned long long>(batch_verify_misses_),
              static_cast<unsigned long long>(batch_verify_evicts_),
              batch_verify_cache_.size(), max_batch_graphs_,
              static_cast<unsigned long long>(batch_draft_hits_),
              static_cast<unsigned long long>(batch_draft_misses_),
              static_cast<unsigned long long>(batch_draft_evicts_),
              batch_draft_cache_.size(), max_batch_graphs_);
  batch_verify_hits_ = batch_verify_misses_ = batch_verify_evicts_ = 0;
  batch_draft_hits_ = batch_draft_misses_ = batch_draft_evicts_ = 0;
}


void Ernie55Engine::run_photon_stage1_chunk(int seq_id, const std::vector<int32_t>& prompt_ids,
                                            int start_pos, int T, int stage1_layers, uint16_t* out_h_s1_chunk) {
  if (T <= 0) return;
  const int swa_mask = kv_.swa_cap - 1;
  const int max_pos_end = start_pos + T;
  const bool use_indexer = (has_c128_idx_ && max_pos_end > 2048);
  const int idx_max_keys = use_indexer ? std::min(kv_.max_seq_len, ((max_pos_end + 15) / 16) * 16) : 0;
  const int idx_stride = use_indexer
      ? Ernie55Scratchpad::DSA_IDX_STRIDE
      : std::min(2048, ((max_pos_end + 15) / 16) * 16);

  auto* pos_p  = static_cast<int32_t*>(scratch_.positions.host_ptr());
  auto* sw_sl  = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
  auto* sw_beg = static_cast<int32_t*>(scratch_.swa_beg.host_ptr());
  auto* sw_len = static_cast<int32_t*>(scratch_.swa_len.host_ptr());
  auto* cp_len = static_cast<int32_t*>(scratch_.comp_len.host_ptr());
  auto* cp_psl = static_cast<int32_t*>(scratch_.comp_prefill_slots.host_ptr());
  auto* ds_sl  = static_cast<int32_t*>(scratch_.dsa_slots.host_ptr());
  auto* ds_len = static_cast<int32_t*>(scratch_.dsa_lens.host_ptr());
  auto* ds_idx = static_cast<int32_t*>(scratch_.dsa_idx.host_ptr());
  auto* ix_kl  = static_cast<int32_t*>(scratch_.idx_key_lens.host_ptr());

  std::memcpy(scratch_.tok_ids.host_ptr(), prompt_ids.data() + start_pos, size_t(T) * 4ULL);
  int c0 = start_pos >> 7;
  for (int c = 0; c < T / 128; ++c) cp_psl[c] = c0 + c;
  for (int i = 0; i < T; ++i) {
    int p = start_pos + i;
    pos_p[i] = p;
    sw_sl[i] = p & swa_mask;
    int slen = std::min(Ernie55Config::HCA_SWA_WINDOW, p + 1);
    sw_len[i] = slen;
    sw_beg[i] = (p + 1 - slen) & swa_mask;
    cp_len[i] = has_c128_idx_ ? (p >> 7) : 0;
    ds_sl[i] = p;
    ix_kl[i] = p + 1;
    if (stage1_layers > 7 && (!use_indexer || (p + 1 <= 2048))) {
      int dlen = std::min(idx_stride, p + 1);
      ds_len[i] = dlen;
      int32_t* row = ds_idx + size_t(i) * idx_stride;
      for (int j = 0; j < dlen; ++j) row[j] = j;
      for (int j = dlen; j < idx_stride; ++j) row[j] = -1;
    }
  }

  hrx_buffer_ref_t erefs[3] = {weights_.embed_tokens.ref(), scratch_.tok_ids.ref(), scratch_.x_bf16.ref()};
  int32_t hidden_i32_words = Ernie55Config::HIDDEN_SIZE / 2;
  ctx_->dispatch(mod_basic_, "embed_gather_bf16", static_cast<uint32_t>(T),
                 Ernie55Config::HIDDEN_SIZE / 512, 1, erefs, 3, &hidden_i32_words, 4);
  run_mhc_broadcast(T);

  const HrxBuffer* res_cur = &scratch_.res_a;
  const HrxBuffer* res_nxt = &scratch_.res_b;
  for (int l = 0; l < stage1_layers; ++l) {
    const auto& L = weights_.layers[static_cast<size_t>(l)];
    if (l == 0) {
      run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *res_cur, T);
    } else {
      run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_attn, L.input_norm, T);
      std::swap(res_cur, res_nxt);
    }
    if (L.is_dsa) {
      run_dsa_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, T, start_pos, idx_stride, use_indexer, idx_max_keys);
    } else {
      run_hca_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, T, start_pos, false);
    }
    run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_ffn, L.post_attn_norm, T);
    std::swap(res_cur, res_nxt);
    if (L.is_dense_mlp) {
      run_dense_mlp(l, scratch_.layer_in, scratch_.sub_out, T);
    } else {
      run_moe_block(l, scratch_.layer_in, scratch_.sub_out, T);
    }
  }
  run_mhc_post_only(scratch_.sub_out, *res_cur, *res_nxt, T);
  ctx_->sync();
  ctx_->copy_d2h(*res_nxt, 0, out_h_s1_chunk,
                 static_cast<size_t>(T) * 4ULL * ERNIE_PHOTON_H * 2ULL);
}

void Ernie55Engine::run_photon_deep_from_res(int seq_id, const uint16_t* h_s1_in, int T, int start_layer,
                                             const std::vector<int32_t>& positions,
                                             const std::vector<int32_t>& dsa_slots,
                                             int max_k_end, int mode,
                                             const std::vector<int32_t>* island_local_idx,
                                             int swa_slot_base) {
  if (T <= 0) return;
  const int swa_mask = kv_.swa_cap - 1;
  const bool use_indexer = (has_c128_idx_ && max_k_end > 2048);
  const int idx_max_keys = use_indexer
      ? std::min(kv_.max_seq_len, ((max_k_end + 15) / 16) * 16) : 0;
  const int idx_stride = use_indexer
      ? Ernie55Scratchpad::DSA_IDX_STRIDE
      : std::min(2048, ((max_k_end + 15) / 16) * 16);

  auto* pos_p  = static_cast<int32_t*>(scratch_.positions.host_ptr());
  auto* sw_sl  = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
  auto* sw_beg = static_cast<int32_t*>(scratch_.swa_beg.host_ptr());
  auto* sw_len = static_cast<int32_t*>(scratch_.swa_len.host_ptr());
  auto* cp_len = static_cast<int32_t*>(scratch_.comp_len.host_ptr());
  auto* ds_sl  = static_cast<int32_t*>(scratch_.dsa_slots.host_ptr());
  auto* ds_len = static_cast<int32_t*>(scratch_.dsa_lens.host_ptr());
  auto* ds_idx = static_cast<int32_t*>(scratch_.dsa_idx.host_ptr());
  auto* ix_kl  = static_cast<int32_t*>(scratch_.idx_key_lens.host_ptr());
  auto* cp_psl = static_cast<int32_t*>(scratch_.comp_prefill_slots.host_ptr());

  const int BC = 128 / std::max(1, photon_c_);
  if (mode == 2) {
    int c0 = (photon_comp_start_ + photon_chunk_tok_off_) >> 7;
    for (int c = 0; c < T / BC; ++c) cp_psl[c] = c0 + c;
  }
  for (int i = 0; i < T; ++i) {
    int p = positions[static_cast<size_t>(i)];
    pos_p[i] = p;
    if (mode == 2) {
      sw_sl[i] = i & swa_mask;
      int slen = std::min(BC, i + 1);
      sw_len[i] = slen;
      sw_beg[i] = (i + 1 - slen) & swa_mask;
    } else {
      sw_sl[i] = (swa_slot_base + i) & swa_mask;
      const int loc = island_local_idx ? (*island_local_idx)[static_cast<size_t>(i)] : i;
      int slen = std::min(Ernie55Config::HCA_SWA_WINDOW, loc + 1);
      sw_len[i] = slen;
      sw_beg[i] = (swa_slot_base + i + 1 - slen) & swa_mask;
    }
    cp_len[i] = has_c128_idx_ ? (p >> 7) : 0;
    ds_sl[i] = dsa_slots[static_cast<size_t>(i)];
    ix_kl[i] = p + 1;
    if (!use_indexer || (p + 1 <= 2048)) {
      int dlen = std::min(idx_stride, p + 1);
      ds_len[i] = dlen;
      int32_t* row = ds_idx + size_t(i) * idx_stride;
      for (int j = 0; j < dlen; ++j) row[j] = j;
      for (int j = dlen; j < idx_stride; ++j) row[j] = -1;
    }
  }

  ctx_->copy_h2d(h_s1_in, scratch_.res_a, 0, static_cast<size_t>(T) * 4ULL * ERNIE_PHOTON_H * 2ULL);
  const HrxBuffer* res_cur = &scratch_.res_a;
  const HrxBuffer* res_nxt = &scratch_.res_b;
  const int nlayers = static_cast<int>(weights_.layers.size());
  const int start_pos = positions[0];

  int prev_mode = photon_mode_;
  photon_mode_ = mode;
  photon_max_k_end_ = max_k_end;
  for (int l = start_layer; l < nlayers; ++l) {
    const auto& L = weights_.layers[static_cast<size_t>(l)];
    if (l == start_layer) {
      run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *res_cur, T);
    } else {
      run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_attn, L.input_norm, T);
      std::swap(res_cur, res_nxt);
    }
    if (L.is_dsa) {
      run_dsa_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, T, start_pos, idx_stride, use_indexer, idx_max_keys);
    } else {
      run_hca_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, T, start_pos, false);
    }
    run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_ffn, L.post_attn_norm, T);
    std::swap(res_cur, res_nxt);
    run_moe_block(l, scratch_.layer_in, scratch_.sub_out, T);
  }
  ctx_->sync();
  photon_mode_ = prev_mode;
}

std::vector<float> Ernie55Engine::run_photon_indexer_probe(
    int seq_id, const std::vector<int32_t>& prompt_ids,
    int comp_start, int n_mid, int swa_slot_base,
    const std::vector<int32_t>* hop2_think_toks, int hop2_cur_pos) {
  constexpr int TILE = 32;
  const int n_tiles = n_mid / TILE;
  if (n_tiles <= 0 || !has_c128_idx_) return {};
  const int kv_end = comp_start + n_mid;
  if (kv_end <= 2048) return {};
  const int max_probe = std::min({256, cfg_.max_batch_tokens, std::max(128, kv_.swa_cap - 128)});
  const bool is_hop2 = (hop2_think_toks != nullptr && !hop2_think_toks->empty());

  std::vector<int32_t> probe_toks;
  int probe_start = 0;
  int q_focus_off = 0;
  int bg_start = 0;
  if (is_hop2) {
    const int n_th = static_cast<int>(hop2_think_toks->size());
    const int plen = std::min(max_probe, n_th);
    probe_toks.assign(hop2_think_toks->end() - plen, hop2_think_toks->end());
    probe_start = std::max(kv_end, hop2_cur_pos - plen);
    // All <think> tokens are foreground (no bg within <think>; uses saved Hop-1 bg_tok_rate_!)
    bg_start = 0;
    q_focus_off = 0;
  } else {
    const int N = static_cast<int>(prompt_ids.size());
    const int plen = std::min(max_probe, std::max(1, N - comp_start));
    probe_start = N - plen;
    probe_toks.assign(prompt_ids.begin() + probe_start, prompt_ids.end());
    int q_end = N;
    for (int k = 1; k <= std::min(24, plen); ++k) {
      if (prompt_ids[static_cast<size_t>(N - k)] == 8) {
        q_end = N - k;
        break;
      }
    }
    const int q_focus_abs = std::max(probe_start + plen / 2, q_end - 64);
    q_focus_off = std::min(q_focus_abs - probe_start, std::max(0, plen - 24));
    bg_start = std::min(32, q_focus_off);
  }
  const int probe_len = static_cast<int>(probe_toks.size());
  if (probe_len <= 0) return {};

  const int swa_mask = kv_.swa_cap - 1;
  const int idx_max_keys = std::min(kv_.max_seq_len, ((kv_end + 15) / 16) * 16);
  const int idx_stride = Ernie55Scratchpad::DSA_IDX_STRIDE;

  auto* tok_p  = static_cast<int32_t*>(scratch_.tok_ids.host_ptr());
  auto* pos_p  = static_cast<int32_t*>(scratch_.positions.host_ptr());
  auto* sw_sl  = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
  auto* sw_beg = static_cast<int32_t*>(scratch_.swa_beg.host_ptr());
  auto* sw_len = static_cast<int32_t*>(scratch_.swa_len.host_ptr());
  auto* cp_len = static_cast<int32_t*>(scratch_.comp_len.host_ptr());
  auto* ds_sl  = static_cast<int32_t*>(scratch_.dsa_slots.host_ptr());
  auto* ix_kl  = static_cast<int32_t*>(scratch_.idx_key_lens.host_ptr());
  for (int i = 0; i < probe_len; ++i) {
    tok_p[i] = probe_toks[static_cast<size_t>(i)];
    pos_p[i] = probe_start + i;
    sw_sl[i] = (swa_slot_base + i) & swa_mask;
    const int slen = std::min(Ernie55Config::HCA_SWA_WINDOW, i + 1);
    sw_len[i] = slen;
    sw_beg[i] = (swa_slot_base + i + 1 - slen) & swa_mask;
    cp_len[i] = kv_end >> 7;
    ds_sl[i]  = kv_end - 1;
    ix_kl[i]  = kv_end;
  }

  hrx_buffer_ref_t erefs[3] = {weights_.embed_tokens.ref(), scratch_.tok_ids.ref(), scratch_.x_bf16.ref()};
  int32_t hidden_i32_words = Ernie55Config::HIDDEN_SIZE / 2;
  ctx_->dispatch(mod_basic_, "embed_gather_bf16", static_cast<uint32_t>(probe_len),
                 Ernie55Config::HIDDEN_SIZE / 512, 1, erefs, 3, &hidden_i32_words, 4);
  run_mhc_broadcast(probe_len);

  std::vector<float> fg_scores(static_cast<size_t>(n_mid), 0.0f);
  std::vector<float> bg_scores(static_cast<size_t>(n_mid), 0.0f);
  const int prev_mode = photon_mode_;
  photon_mode_ = 4;
  photon_max_k_end_ = kv_end;
  photon_probe_fg_scores_ = &fg_scores;
  photon_probe_bg_scores_ = &bg_scores;
  photon_probe_fg_wsum_ = 0.0f;
  photon_probe_bg_wsum_ = 0.0f;
  photon_probe_bg_start_ = bg_start;
  photon_probe_focus_off_ = q_focus_off;
  photon_probe_comp_start_ = comp_start;
  photon_probe_n_mid_ = n_mid;

  const HrxBuffer* res_cur = &scratch_.res_a;
  const HrxBuffer* res_nxt = &scratch_.res_b;
  for (int l = 0; l < static_cast<int>(weights_.layers.size()); ++l) {
    const auto& L = weights_.layers[static_cast<size_t>(l)];
    if (l == 0) {
      run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *res_cur, probe_len);
    } else {
      run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_attn, L.input_norm, probe_len);
      std::swap(res_cur, res_nxt);
    }
    if (L.is_dsa) {
      run_dsa_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, probe_len, probe_start,
                   idx_stride, /*use_indexer=*/true, idx_max_keys);
      if (l == Ernie55Config::NUM_LAYERS - 1) break;
    } else {
      run_hca_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, probe_len, probe_start, false);
    }
    run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_ffn, L.post_attn_norm, probe_len);
    std::swap(res_cur, res_nxt);
    if (L.is_dense_mlp) {
      run_dense_mlp(l, scratch_.layer_in, scratch_.sub_out, probe_len);
    } else {
      run_moe_block(l, scratch_.layer_in, scratch_.sub_out, probe_len);
    }
  }
  ctx_->sync();
  const float inv_fg = (photon_probe_fg_wsum_ > 0.0f) ? (1.0f / photon_probe_fg_wsum_) : 0.0f;
  const float inv_bg = (photon_probe_bg_wsum_ > 0.0f) ? (1.0f / photon_probe_bg_wsum_) : 0.0f;
  photon_probe_fg_scores_ = nullptr;
  photon_probe_bg_scores_ = nullptr;
  photon_mode_ = prev_mode;

  // Save/load query-independent corpus background rate per seq_id
  if (static_cast<int>(photon_bg_tok_rate_.size()) <= seq_id) {
    photon_bg_tok_rate_.resize(static_cast<size_t>(seq_id + 1));
  }
  if (!is_hop2) {
    auto& bgr = photon_bg_tok_rate_[static_cast<size_t>(seq_id)];
    bgr.resize(static_cast<size_t>(n_mid));
    for (int k = 0; k < n_mid; ++k) bgr[static_cast<size_t>(k)] = bg_scores[static_cast<size_t>(k)] * inv_bg;
  }
  const auto& saved_bg = photon_bg_tok_rate_[static_cast<size_t>(seq_id)];
  const bool use_saved_bg = (is_hop2 && static_cast<int>(saved_bg.size()) == n_mid);

  float bg_alpha = 0.90f;
  if (const char* ba = std::getenv("HTR_PHOTON_PROBE_BG_ALPHA")) {
    bg_alpha = std::max(0.0f, std::min(1.5f, static_cast<float>(std::atof(ba))));
  }
  std::vector<float> tile_scores(static_cast<size_t>(n_tiles), 0.0f);
  for (int t = 0; t < n_tiles; ++t) {
    float acc = 0.0f;
    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(TILE);
    for (int j = 0; j < TILE; ++j) {
      const float r_fg = fg_scores[base + static_cast<size_t>(j)] * inv_fg;
      const float r_bg = use_saved_bg ? saved_bg[base + static_cast<size_t>(j)]
                                      : (bg_scores[base + static_cast<size_t>(j)] * inv_bg);
      const float lift = r_fg - bg_alpha * r_bg;
      if (lift > 0.0f) acc += std::sqrt(lift * 100.0f);
    }
    tile_scores[static_cast<size_t>(t)] = acc;
  }
  return tile_scores;
}

void Ernie55Engine::gather_photon_island_hs1(
    int seq_id, const std::vector<int32_t>& prompt_ids, int S1, int swa_slot_base,
    const std::vector<ErniePhotonIsland>& islands, const std::vector<size_t>& isl_off,
    int total_sel_toks, std::vector<uint16_t>& island_hs1) {
  island_hs1.resize(static_cast<size_t>(total_sel_toks) * 4ULL * ERNIE_PHOTON_H);
  const int swa_mask = kv_.swa_cap - 1;
  const int max_st1_batch = std::min(cfg_.max_batch_tokens, std::max(512, kv_.swa_cap - 256));
  size_t k_idx = 0;
  std::vector<uint16_t> st1_buf;
  while (k_idx < islands.size()) {
    std::vector<int32_t> b_toks, b_pos, b_loc;
    struct CopySpan { size_t dst_tok; int batch_off; int len; };
    std::vector<CopySpan> spans;
    int b_max_k = 0;
    while (k_idx < islands.size()) {
      const auto& isl = islands[k_idx];
      const int ctx_start = std::max(0, isl.start - Ernie55Config::HCA_SWA_WINDOW);
      const int seg_len = (isl.start + isl.len) - ctx_start;
      if (!b_toks.empty() && static_cast<int>(b_toks.size()) + seg_len > max_st1_batch) break;
      const int boff = static_cast<int>(b_toks.size());
      const int isl_in_seg = isl.start - ctx_start;
      spans.push_back({isl_off[k_idx], boff + isl_in_seg, isl.len});
      for (int j = 0; j < seg_len; ++j) {
        const int p = ctx_start + j;
        b_toks.push_back(prompt_ids[static_cast<size_t>(p)]);
        b_pos.push_back(p);
        b_loc.push_back(j);
      }
      b_max_k = std::max(b_max_k, isl.start + isl.len);
      ++k_idx;
    }
    const int T = static_cast<int>(b_toks.size());
    if (T <= 0) continue;
    const bool use_indexer = (has_c128_idx_ && b_max_k > 2048);
    const int idx_max_keys = use_indexer ? std::min(kv_.max_seq_len, ((b_max_k + 15) / 16) * 16) : 0;
    const int idx_stride = use_indexer ? Ernie55Scratchpad::DSA_IDX_STRIDE : std::min(2048, ((b_max_k + 15) / 16) * 16);

    auto* tok_p  = static_cast<int32_t*>(scratch_.tok_ids.host_ptr());
    auto* pos_p  = static_cast<int32_t*>(scratch_.positions.host_ptr());
    auto* sw_sl  = static_cast<int32_t*>(scratch_.swa_slots.host_ptr());
    auto* sw_beg = static_cast<int32_t*>(scratch_.swa_beg.host_ptr());
    auto* sw_len = static_cast<int32_t*>(scratch_.swa_len.host_ptr());
    auto* cp_len = static_cast<int32_t*>(scratch_.comp_len.host_ptr());
    auto* ds_sl  = static_cast<int32_t*>(scratch_.dsa_slots.host_ptr());
    auto* ds_len = static_cast<int32_t*>(scratch_.dsa_lens.host_ptr());
    auto* ds_idx = static_cast<int32_t*>(scratch_.dsa_idx.host_ptr());
    auto* ix_kl  = static_cast<int32_t*>(scratch_.idx_key_lens.host_ptr());
    std::memcpy(tok_p, b_toks.data(), size_t(T) * 4ULL);
    for (int i = 0; i < T; ++i) {
      const int p = b_pos[static_cast<size_t>(i)];
      pos_p[i] = p;
      sw_sl[i] = (swa_slot_base + i) & swa_mask;
      const int slen = std::min(Ernie55Config::HCA_SWA_WINDOW, b_loc[static_cast<size_t>(i)] + 1);
      sw_len[i] = slen;
      sw_beg[i] = (swa_slot_base + i + 1 - slen) & swa_mask;
      cp_len[i] = has_c128_idx_ ? (p >> 7) : 0;
      ds_sl[i] = p;
      ix_kl[i] = p + 1;
      if (S1 > 7 && (!use_indexer || (p + 1 <= 2048))) {
        int dlen = std::min(idx_stride, p + 1);
        ds_len[i] = dlen;
        int32_t* row = ds_idx + size_t(i) * idx_stride;
        for (int j = 0; j < dlen; ++j) row[j] = j;
        for (int j = dlen; j < idx_stride; ++j) row[j] = -1;
      }
    }
    hrx_buffer_ref_t erefs[3] = {weights_.embed_tokens.ref(), scratch_.tok_ids.ref(), scratch_.x_bf16.ref()};
    int32_t hidden_i32_words = Ernie55Config::HIDDEN_SIZE / 2;
    ctx_->dispatch(mod_basic_, "embed_gather_bf16", static_cast<uint32_t>(T),
                   Ernie55Config::HIDDEN_SIZE / 512, 1, erefs, 3, &hidden_i32_words, 4);
    run_mhc_broadcast(T);

    const HrxBuffer* res_cur = &scratch_.res_a;
    const HrxBuffer* res_nxt = &scratch_.res_b;
    const int prev_mode = photon_mode_;
    photon_mode_ = 3;
    photon_max_k_end_ = b_max_k;
    for (int l = 0; l < S1; ++l) {
      const auto& L = weights_.layers[static_cast<size_t>(l)];
      if (l == 0) {
        run_mhc_proj_and_pre(L.hc_attn, L.input_norm, *res_cur, T);
      } else {
        run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_attn, L.input_norm, T);
        std::swap(res_cur, res_nxt);
      }
      if (L.is_dsa) {
        run_dsa_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, T, b_pos[0], idx_stride, use_indexer, idx_max_keys);
      } else {
        run_hca_full(l, seq_id, scratch_.layer_in, scratch_.sub_out, T, b_pos[0], false);
      }
      run_mhc_fused_post_pre(scratch_.sub_out, *res_cur, *res_nxt, L.hc_ffn, L.post_attn_norm, T);
      std::swap(res_cur, res_nxt);
      if (L.is_dense_mlp) {
        run_dense_mlp(l, scratch_.layer_in, scratch_.sub_out, T);
      } else {
        run_moe_block(l, scratch_.layer_in, scratch_.sub_out, T);
      }
    }
    run_mhc_post_only(scratch_.sub_out, *res_cur, *res_nxt, T);
    ctx_->sync();
    photon_mode_ = prev_mode;

    st1_buf.resize(static_cast<size_t>(T) * 4ULL * ERNIE_PHOTON_H);
    ctx_->copy_d2h(*res_nxt, 0, st1_buf.data(), st1_buf.size() * 2ULL);
    for (const auto& sp : spans) {
      std::memcpy(island_hs1.data() + sp.dst_tok * 4ULL * ERNIE_PHOTON_H,
                  st1_buf.data() + static_cast<size_t>(sp.batch_off) * 4ULL * ERNIE_PHOTON_H,
                  static_cast<size_t>(sp.len) * 4ULL * ERNIE_PHOTON_H * 2ULL);
    }
  }
}

void Ernie55Engine::refresh_photon_islands_on_prefix_hit(int seq_id,
                                                         const std::vector<int32_t>& prompt_ids,
                                                         int prefix_len) {
  constexpr int N_FRONT = 512;
  constexpr int N_TAIL_MIN = 1536;
  const int N = static_cast<int>(prompt_ids.size());
  const int n_mid_prefix = ((prefix_len - N_FRONT - N_TAIL_MIN) / 128) * 128;
  if (!photon_enabled() || n_mid_prefix < 1024) return;
  const int dsa_budget = (cfg_.photon_hops <= 0) ? 0 : ErniePhotonAdapter::resolve_dsa_budget(cfg_.photon_dsa_budget, n_mid_prefix);
  if (dsa_budget <= 0) return;

  const int S1 = photon_->stage1_layers();
  photon_c_ = photon_->compress_factor();
  photon_s1_layers_ = S1;

  auto t0 = std::chrono::steady_clock::now();
  const bool use_probe = (!std::getenv("HTR_PHOTON_PROBE") || std::atoi(std::getenv("HTR_PHOTON_PROBE")) != 0);
  std::vector<float> neural_scores;
  if (use_probe) {
    neural_scores = run_photon_indexer_probe(seq_id, prompt_ids, N_FRONT, n_mid_prefix, prefix_len);
  }
  auto tp = std::chrono::steady_clock::now();

  if (static_cast<int>(photon_n_mid_by_seq_.size()) <= seq_id) {
    photon_n_mid_by_seq_.resize(static_cast<size_t>(seq_id + 1), 0);
    photon_refreshed_tiles_.resize(static_cast<size_t>(seq_id + 1));
  }
  photon_n_mid_by_seq_[static_cast<size_t>(seq_id)] = n_mid_prefix;
  photon_refreshed_tiles_[static_cast<size_t>(seq_id)].assign(static_cast<size_t>(n_mid_prefix / 32), 0);
  if (static_cast<int>(photon_live_dsa_hits_.size()) <= seq_id) {
    photon_live_dsa_hits_.resize(static_cast<size_t>(seq_id + 1));
    photon_live_dsa_steps_.resize(static_cast<size_t>(seq_id + 1), 0.0f);
    photon_live_dsa_active_.resize(static_cast<size_t>(seq_id + 1), 0);
  }
  photon_live_dsa_hits_[static_cast<size_t>(seq_id)].assign(static_cast<size_t>(n_mid_prefix), 0.0f);
  photon_live_dsa_steps_[static_cast<size_t>(seq_id)] = 0.0f;
  int sel_toks = 0;
  auto islands = ErniePhotonAdapter::select_dsa_islands(
      prompt_ids.data(), N, N_FRONT, n_mid_prefix, dsa_budget, 16, &sel_toks,
      neural_scores.empty() ? nullptr : neural_scores.data(),
      nullptr, 0, &photon_refreshed_tiles_[static_cast<size_t>(seq_id)]);
  if (islands.empty() || sel_toks <= 0) return;

  std::vector<size_t> isl_off(islands.size(), 0);
  {
    size_t acc = 0;
    for (size_t k = 0; k < islands.size(); ++k) {
      isl_off[k] = acc;
      acc += static_cast<size_t>(islands[k].len);
    }
  }
  std::vector<uint16_t> island_hs1;
  gather_photon_island_hs1(seq_id, prompt_ids, S1, prefix_len, islands, isl_off, sel_toks, island_hs1);
  auto t1 = std::chrono::steady_clock::now();

  int max_c2_batch = std::min(1024, cfg_.max_batch_tokens);
  if (const char* eb = std::getenv("HTR_PHOTON_C2_BATCH")) max_c2_batch = std::min(cfg_.max_batch_tokens, std::max(160, std::atoi(eb)));
  size_t idx_i = 0;
  while (idx_i < islands.size()) {
    std::vector<uint16_t> b_hs1;
    std::vector<int32_t> b_pos, b_dsl, b_loc;
    int b_max_k = 0;
    while (idx_i < islands.size()) {
      const auto& isl = islands[idx_i];
      if (!b_pos.empty() && static_cast<int>(b_pos.size()) + isl.len > max_c2_batch) break;
      const size_t prev_sz = b_hs1.size();
      const size_t add_el = static_cast<size_t>(isl.len) * 4ULL * ERNIE_PHOTON_H;
      b_hs1.resize(prev_sz + add_el);
      std::memcpy(b_hs1.data() + prev_sz,
                  island_hs1.data() + isl_off[idx_i] * 4ULL * ERNIE_PHOTON_H,
                  add_el * 2ULL);
      for (int j = 0; j < isl.len; ++j) {
        b_pos.push_back(isl.start + j);
        b_dsl.push_back(isl.start + j);
        b_loc.push_back(j);
      }
      b_max_k = std::max(b_max_k, isl.start + isl.len);
      ++idx_i;
    }
    if (!b_pos.empty()) {
      run_photon_deep_from_res(seq_id, b_hs1.data(), static_cast<int>(b_pos.size()), S1,
                               b_pos, b_dsl, b_max_k, /*mode=*/3, &b_loc, /*swa_slot_base=*/prefix_len);
    }
  }
  auto t2 = std::chrono::steady_clock::now();
  const double ms_pr = std::chrono::duration<double, std::milli>(tp - t0).count();
  const double ms_st1 = std::chrono::duration<double, std::milli>(t1 - tp).count();
  const double ms_st2c = std::chrono::duration<double, std::milli>(t2 - t1).count();
  std::printf("[ErniePhoton EFP3 C=%d S1=%d] Prefix-hit island refresh (prefix=%d, N=%d): %zu isl/%d tok in %.1f ms (probe=%.0f st1=%.0f st2c=%.0f)\n",
              photon_c_, S1, prefix_len, N, islands.size(), sel_toks, ms_pr + ms_st1 + ms_st2c, ms_pr, ms_st1, ms_st2c);
  std::fflush(stdout);
}

void Ernie55Engine::set_photon_live_dsa_active(int seq_id, bool active) {
  if (seq_id < 0) return;
  if (static_cast<int>(photon_live_dsa_active_.size()) <= seq_id) {
    photon_live_dsa_active_.resize(static_cast<size_t>(seq_id + 1), 0);
  }
  photon_live_dsa_active_[static_cast<size_t>(seq_id)] = active ? 1 : 0;
}

void Ernie55Engine::record_photon_live_dsa_hits(int seq_id, int idx_stride) {
  constexpr int N_FRONT = 512;
  if (seq_id < 0 || seq_id >= static_cast<int>(photon_live_dsa_hits_.size())) return;
  auto& hits = photon_live_dsa_hits_[static_cast<size_t>(seq_id)];
  const int n_mid = static_cast<int>(hits.size());
  if (n_mid < 1024) return;
  const auto* d_idx = static_cast<const int32_t*>(scratch_.dsa_idx.host_ptr());
  const auto* d_len = static_cast<const int32_t*>(scratch_.dsa_lens.host_ptr());
  if (!d_idx || !d_len) return;
  // Dual-Layer Live Demand-Paging: L7 (100% exact idx_k_fp8, w=1.5) + L42 (deep multi-hop, w=1.0)!
  const auto* d_idx7 = static_cast<const int32_t*>(scratch_.dsa_idx_l7.host_ptr());
  const auto* d_len7 = static_cast<const int32_t*>(scratch_.dsa_lens_l7.host_ptr());
  float w_step = 0.0f;
  const int n_ret42 = std::min(2048, d_len[0]);
  if (n_ret42 > 0) {
    for (int j = 0; j < n_ret42; ++j) {
      const int k = d_idx[j];
      if (k >= N_FRONT && k < N_FRONT + n_mid) hits[static_cast<size_t>(k - N_FRONT)] += 1.0f;
    }
    w_step += 1.0f;
  }
  if (d_idx7 && d_len7) {
    const int n_ret7 = std::min(2048, d_len7[0]);
    if (n_ret7 > 0) {
      for (int j = 0; j < n_ret7; ++j) {
        const int k = d_idx7[j];
        if (k >= N_FRONT && k < N_FRONT + n_mid) hits[static_cast<size_t>(k - N_FRONT)] += 1.5f;
      }
      w_step += 1.5f;
    }
  }
  photon_live_dsa_steps_[static_cast<size_t>(seq_id)] += w_step;
  (void)idx_stride;
}

void Ernie55Engine::refresh_photon_hop2_islands(int seq_id, const std::vector<int32_t>& prompt_ids,
                                                const std::vector<int32_t>& think_toks,
                                                int cur_pos, int budget_toks) {
  constexpr int N_FRONT = 512;
  constexpr int TILE = 32;
  if (!photon_enabled() || budget_toks <= 0 || think_toks.size() < 32) return;
  if (seq_id < 0 || seq_id >= static_cast<int>(photon_n_mid_by_seq_.size())) return;
  const int n_mid = photon_n_mid_by_seq_[static_cast<size_t>(seq_id)];
  const int n_tiles = n_mid / TILE;
  if (n_mid < 1024 || n_tiles <= 0) return;
  const int N = static_cast<int>(prompt_ids.size());
  if (N_FRONT + n_mid > N) return;

  ctx_->sync();
  const int S1 = photon_->stage1_layers();
  photon_c_ = photon_->compress_factor();
  photon_s1_layers_ = S1;

  auto t0 = std::chrono::steady_clock::now();
  std::vector<float> neural_scores;
  int live_steps = 0;
  const bool use_live_pf = (!std::getenv("HTR_PHOTON_LIVE_PF") || std::atoi(std::getenv("HTR_PHOTON_LIVE_PF")) != 0);
  if (use_live_pf && seq_id < static_cast<int>(photon_live_dsa_hits_.size()) &&
      static_cast<int>(photon_live_dsa_hits_[static_cast<size_t>(seq_id)].size()) == n_mid &&
      photon_live_dsa_steps_[static_cast<size_t>(seq_id)] >= 1.0f) {
    auto& hits = photon_live_dsa_hits_[static_cast<size_t>(seq_id)];
    const float steps = photon_live_dsa_steps_[static_cast<size_t>(seq_id)];
    live_steps = static_cast<int>(steps);
    const float inv_s = 1.0f / steps;
    const bool has_bg = (seq_id < static_cast<int>(photon_bg_tok_rate_.size()) &&
                         static_cast<int>(photon_bg_tok_rate_[static_cast<size_t>(seq_id)].size()) == n_mid);
    float bg_alpha = 0.85f;
    if (const char* ba = std::getenv("HTR_PHOTON_HOP2_BG_ALPHA")) {
      bg_alpha = std::max(0.0f, std::min(1.5f, static_cast<float>(std::atof(ba))));
    }
    neural_scores.assign(static_cast<size_t>(n_tiles), 0.0f);
    for (int t = 0; t < n_tiles; ++t) {
      float acc = 0.0f;
      const size_t base = static_cast<size_t>(t) * static_cast<size_t>(TILE);
      for (int j = 0; j < TILE; ++j) {
        const float r_fg = hits[base + static_cast<size_t>(j)] * inv_s;
        const float r_bg = has_bg ? photon_bg_tok_rate_[static_cast<size_t>(seq_id)][base + static_cast<size_t>(j)] : 0.0f;
        const float lift = r_fg - bg_alpha * r_bg;
        if (lift > 0.0f) acc += std::sqrt(lift * 100.0f);
      }
      neural_scores[static_cast<size_t>(t)] = acc;
    }
    std::fill(hits.begin(), hits.end(), 0.0f);
    photon_live_dsa_steps_[static_cast<size_t>(seq_id)] = 0.0f;
  } else {
    const bool use_probe = (!std::getenv("HTR_PHOTON_PROBE") || std::atoi(std::getenv("HTR_PHOTON_PROBE")) != 0);
    if (use_probe) {
      neural_scores = run_photon_indexer_probe(seq_id, prompt_ids, N_FRONT, n_mid, /*swa_slot_base=*/cur_pos,
                                               &think_toks, cur_pos);
    }
  }
  auto tp = std::chrono::steady_clock::now();

  float hop_lex_frac = 0.30f;
  if (const char* hlf = std::getenv("HTR_PHOTON_HOP2_LEX_FRAC")) {
    hop_lex_frac = std::max(0.0f, std::min(1.0f, static_cast<float>(std::atof(hlf))));
  }
  int sel_toks = 0;
  auto islands = ErniePhotonAdapter::select_dsa_islands(
      prompt_ids.data(), N, N_FRONT, n_mid, budget_toks, 16, &sel_toks,
      neural_scores.empty() ? nullptr : neural_scores.data(),
      think_toks.data(), static_cast<int>(think_toks.size()),
      &photon_refreshed_tiles_[static_cast<size_t>(seq_id)],
      hop_lex_frac);
  if (islands.empty() || sel_toks <= 0) return;

  std::vector<size_t> isl_off(islands.size(), 0);
  {
    size_t acc = 0;
    for (size_t k = 0; k < islands.size(); ++k) {
      isl_off[k] = acc;
      acc += static_cast<size_t>(islands[k].len);
    }
  }
  std::vector<uint16_t> island_hs1;
  gather_photon_island_hs1(seq_id, prompt_ids, S1, /*swa_slot_base=*/cur_pos, islands, isl_off, sel_toks, island_hs1);
  auto t1 = std::chrono::steady_clock::now();

  int max_c2_batch = std::min(1024, cfg_.max_batch_tokens);
  if (const char* eb = std::getenv("HTR_PHOTON_C2_BATCH")) {
    max_c2_batch = std::min(cfg_.max_batch_tokens, std::max(160, std::atoi(eb)));
  }
  size_t idx_i = 0;
  while (idx_i < islands.size()) {
    std::vector<uint16_t> b_hs1;
    std::vector<int32_t> b_pos, b_dsl, b_loc;
    int b_max_k = 0;
    while (idx_i < islands.size()) {
      const auto& isl = islands[idx_i];
      if (!b_pos.empty() && static_cast<int>(b_pos.size()) + isl.len > max_c2_batch) break;
      const size_t prev_sz = b_hs1.size();
      const size_t add_el = static_cast<size_t>(isl.len) * 4ULL * ERNIE_PHOTON_H;
      b_hs1.resize(prev_sz + add_el);
      std::memcpy(b_hs1.data() + prev_sz,
                  island_hs1.data() + isl_off[idx_i] * 4ULL * ERNIE_PHOTON_H,
                  add_el * 2ULL);
      for (int j = 0; j < isl.len; ++j) {
        b_pos.push_back(isl.start + j);
        b_dsl.push_back(isl.start + j);
        b_loc.push_back(j);
      }
      b_max_k = std::max(b_max_k, isl.start + isl.len);
      ++idx_i;
    }
    if (!b_pos.empty()) {
      run_photon_deep_from_res(seq_id, b_hs1.data(), static_cast<int>(b_pos.size()), S1,
                               b_pos, b_dsl, b_max_k, /*mode=*/3, &b_loc, /*swa_slot_base=*/cur_pos);
    }
  }
  ctx_->sync();
  auto t2 = std::chrono::steady_clock::now();
  const double ms_pr = std::chrono::duration<double, std::milli>(tp - t0).count();
  const double ms_st1 = std::chrono::duration<double, std::milli>(t1 - tp).count();
  const double ms_st2c = std::chrono::duration<double, std::milli>(t2 - t1).count();
  std::printf("[ErniePhoton EFP3 C=%d S1=%d] Demand-Paged Hop refresh (think=%zu, live_steps=%d, pos=%d, budget=%d): %zu new isl/%d tok in %.1f ms (pf=%.0f st1=%.0f st2c=%.0f)\n",
              photon_c_, S1, think_toks.size(), live_steps, cur_pos, budget_toks, islands.size(), sel_toks,
              ms_pr + ms_st1 + ms_st2c, ms_pr, ms_st1, ms_st2c);
  std::fflush(stdout);
}

bool Ernie55Engine::dump_photon_teacher_doc(const std::vector<int32_t>& prompt_ids, int n_front, int n_mid,
                                            int compress_factor, int stage1_layers, PhotonTeacherDoc& out) {
  if ((n_front & 127) != 0 || (n_mid & 127) != 0 || n_mid <= 0) return false;
  if (compress_factor != 2 && compress_factor != 4 && compress_factor != 8) return false;
  if (stage1_layers < 3 || stage1_layers >= Ernie55Config::NUM_LAYERS) return false;
  if (static_cast<int>(prompt_ids.size()) < n_front + n_mid) return false;

  int n_dsa = 0, n_hca = 0;
  for (int l = stage1_layers; l < Ernie55Config::NUM_LAYERS; ++l) {
    if (Ernie55Config::is_dsa_layer(l)) ++n_dsa; else ++n_hca;
  }
  out.n_front = n_front;
  out.n_mid = n_mid;
  out.compress_factor = compress_factor;
  out.stage1_layers = stage1_layers;
  out.num_dsa = n_dsa;
  out.num_hca = n_hca;
  out.h_s1.assign(static_cast<size_t>(n_mid) * 4ULL * ERNIE_PHOTON_H, 0);
  out.dsa_teacher.assign(static_cast<size_t>(n_dsa), std::vector<uint16_t>(static_cast<size_t>(n_mid) * ERNIE_PHOTON_DSA_OUT, 0));
  out.dsa_coarse.assign(static_cast<size_t>(n_dsa), std::vector<uint16_t>(static_cast<size_t>(n_mid / compress_factor) * ERNIE_PHOTON_DSA_OUT, 0));
  out.hca_teacher.assign(static_cast<size_t>(n_hca), std::vector<uint16_t>(static_cast<size_t>(n_mid / 128) * ERNIE_PHOTON_HCA_OUT, 0));
  out.hca_coarse.assign(static_cast<size_t>(n_hca), std::vector<uint16_t>(static_cast<size_t>(n_mid / 128) * ERNIE_PHOTON_HCA_OUT, 0));

  photon_mode_ = 0;
  photon_tdoc_ = nullptr;
  photon_hl2_sc_ = nullptr;
  photon_c_ = compress_factor;
  photon_s1_layers_ = stage1_layers;
  {
    std::vector<int32_t> front(prompt_ids.begin(), prompt_ids.begin() + n_front);
    forward_step_ex(0, front, 0, false, false, nullptr);
    ctx_->sync();
  }

  photon_tdoc_ = &out;
  photon_comp_start_ = n_front;
  photon_n_mid_ = n_mid;
  const int chunk_sz = std::max(128, (cfg_.max_batch_tokens / 128) * 128);
  for (int off = 0; off < n_mid; off += chunk_sz) {
    int len = std::min(chunk_sz, n_mid - off);
    photon_chunk_tok_off_ = off;
    photon_mode_ = 1;
    std::vector<int32_t> sl(prompt_ids.begin() + n_front + off, prompt_ids.begin() + n_front + off + len);
    forward_step_ex(0, sl, n_front + off, false, false, nullptr);
    ctx_->sync();
  }
  photon_mode_ = 0;

  const int BC = 128 / compress_factor;
  const int max_c_chunk = std::max(BC, (cfg_.max_batch_tokens / BC) * BC);
  const int sc_cap_toks = std::min(n_mid, max_c_chunk * compress_factor);

  if (photon_enabled() && photon_->compress_factor() == compress_factor &&
      photon_->stage1_layers() == stage1_layers) {
    // Round-2 DAgger Student-Rollout mode: replay Front + streaming Stage 1 + Stage 2a writing REAL student KV!
    photon_tdoc_ = nullptr;
    photon_mode_ = 0;
    {
      std::vector<int32_t> front(prompt_ids.begin(), prompt_ids.begin() + n_front);
      forward_step_ex(0, front, 0, false, false, nullptr);
      ctx_->sync();
    }
    std::vector<uint16_t> h_s1_sc(static_cast<size_t>(3 + sc_cap_toks) * 4ULL * ERNIE_PHOTON_H);
    std::vector<uint16_t> h_coarse(static_cast<size_t>(sc_cap_toks / compress_factor) * 4ULL * ERNIE_PHOTON_H);
    std::vector<float> h_blk(static_cast<size_t>(sc_cap_toks / 128) * ERNIE_PHOTON_H);
    photon_tdoc_ = &out;
    photon_rollout_write_ = true;

    for (int s_off = 0; s_off < n_mid; s_off += sc_cap_toks) {
      const int sc_len = std::min(sc_cap_toks, n_mid - s_off);
      const int tc = sc_len / compress_factor;
      for (int sub_off = 0; sub_off < sc_len; sub_off += chunk_sz) {
        const int sub_T = std::min(chunk_sz, sc_len - sub_off);
        const int sub_pos = n_front + s_off + sub_off;
        uint16_t* dst_sub = h_s1_sc.data() + static_cast<size_t>(3 + sub_off) * 4ULL * ERNIE_PHOTON_H;
        run_photon_stage1_chunk(0, prompt_ids, sub_pos, sub_T, stage1_layers, dst_sub);
        ErniePhotonAdapter::fast_rmspool_c(
            dst_sub, sub_T, compress_factor, photon_->collapse_w(),
            h_coarse.data() + static_cast<size_t>(sub_off / compress_factor) * 4ULL * ERNIE_PHOTON_H,
            h_blk.data() + static_cast<size_t>(sub_off / 128) * ERNIE_PHOTON_H);
      }
      if (s_off == 0) {
        const uint16_t* row0 = h_s1_sc.data() + 3ULL * 4ULL * ERNIE_PHOTON_H;
        for (int h = 0; h < 3; ++h) {
          std::memcpy(h_s1_sc.data() + static_cast<size_t>(h) * 4ULL * ERNIE_PHOTON_H,
                      row0, 4ULL * ERNIE_PHOTON_H * 2ULL);
        }
      }
      photon_chunk_tok_off_ = s_off;
      photon_sc_toks_ = sc_len;
      photon_hl2_sc_ = h_s1_sc.data();
      photon_hblk_ = h_blk.data();
      std::vector<int32_t> pos(static_cast<size_t>(tc)), dsl(static_cast<size_t>(tc));
      for (int m = 0; m < tc; ++m) {
        int p = n_front + s_off + m * compress_factor + (compress_factor / 2);
        pos[static_cast<size_t>(m)] = p;
        dsl[static_cast<size_t>(m)] = p;
      }
      int max_k_end = n_front + s_off + sc_len;
      run_photon_deep_from_res(0, h_coarse.data(), tc, stage1_layers, pos, dsl, max_k_end, /*mode=*/2);
      if (s_off + sc_len < n_mid && sc_len >= 3) {
        std::memcpy(h_s1_sc.data(),
                    h_s1_sc.data() + static_cast<size_t>(3 + sc_len - 3) * 4ULL * ERNIE_PHOTON_H,
                    3ULL * 4ULL * ERNIE_PHOTON_H * 2ULL);
      }
    }
    photon_rollout_write_ = false;
    photon_hl2_sc_ = nullptr;
    photon_hblk_ = nullptr;
    photon_sc_toks_ = 0;
  } else {
    const int n_coarse = n_mid / compress_factor;
    std::vector<uint16_t> h_coarse(static_cast<size_t>(n_coarse) * 4ULL * ERNIE_PHOTON_H);
    const float cw[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    ErniePhotonAdapter::fast_rmspool_c(out.h_s1.data(), n_mid, compress_factor, cw, h_coarse.data(), nullptr);

    for (int c_off = 0; c_off < n_coarse; c_off += max_c_chunk) {
      int tc = std::min(max_c_chunk, n_coarse - c_off);
      photon_chunk_tok_off_ = c_off * compress_factor;
      std::vector<int32_t> pos(static_cast<size_t>(tc)), dsl(static_cast<size_t>(tc));
      for (int m = 0; m < tc; ++m) {
        int p = n_front + (c_off + m) * compress_factor + (compress_factor / 2);
        pos[static_cast<size_t>(m)] = p;
        dsl[static_cast<size_t>(m)] = p;
      }
      int max_k_end = n_front + (c_off + tc) * compress_factor;
      run_photon_deep_from_res(0, h_coarse.data() + static_cast<size_t>(c_off) * 4ULL * ERNIE_PHOTON_H,
                               tc, stage1_layers, pos, dsl, max_k_end, /*mode=*/2);
    }
  }
  photon_tdoc_ = nullptr;
  photon_mode_ = 0;
  return true;
}

int32_t Ernie55Engine::prefill_photon(int seq_id, const std::vector<int32_t>& prompt_ids, bool use_dspark) {
  const int N = static_cast<int>(prompt_ids.size());
  constexpr int N_FRONT = 512;
  constexpr int N_TAIL_MIN = 1536;
  const int n_mid = ((N - N_FRONT - N_TAIL_MIN) / 128) * 128;
  if (!photon_enabled() || n_mid < 1024) {
    PrefillCursor cur;
    cur.seq_id = seq_id;
    cur.use_dspark = use_dspark;
    while (!prefill_prompt_chunk(cur, prompt_ids)) {}
    return cur.first_tok;
  }
  const int C = photon_->compress_factor();
  const int S1 = photon_->stage1_layers();
  photon_c_ = C;
  photon_s1_layers_ = S1;

  const int tail_start = N_FRONT + n_mid;
  const int n_tail = N - tail_start;
  auto& tel = photon_->last_telemetry;
  tel = ErniePhotonTelemetry{};
  tel.n_mid = n_mid;

  // 0) Exact 1x Front (0..511)
  auto t0 = std::chrono::steady_clock::now();
  {
    std::vector<int32_t> front(prompt_ids.begin(), prompt_ids.begin() + N_FRONT);
    forward_step_ex(seq_id, front, 0, /*capture_aux=*/use_dspark, false, nullptr);
    ctx_->sync();
  }
  auto t1 = std::chrono::steady_clock::now();
  tel.ms_front = std::chrono::duration<double, std::milli>(t1 - t0).count();

  const int dsa_budget = (cfg_.photon_hops <= 0) ? 0 : ErniePhotonAdapter::resolve_dsa_budget(cfg_.photon_dsa_budget, n_mid);
  std::vector<ErniePhotonIsland> islands;
  int sel_toks = 0;
  std::vector<uint16_t> island_hs1;
  std::vector<size_t> isl_off;

  // 1+2) O(1)-RAM Streaming Stage 1 (L0..S1-1 exact) + Pool (C) + Stage 2a (S1..L42 1/C + EFP3 Skip-KV)
  const int BC = 128 / C;
  const int chunk_sz = std::max(128, (cfg_.max_batch_tokens / 128) * 128);
  const int max_c_chunk = std::max(BC, (cfg_.max_batch_tokens / BC) * BC);
  const int sc_cap_toks = std::min(n_mid, max_c_chunk * C);
  const int sc_cap_coarse = sc_cap_toks / C;
  {
    std::vector<uint16_t> h_s1_sc(static_cast<size_t>(3 + sc_cap_toks) * 4ULL * ERNIE_PHOTON_H);
    std::vector<uint16_t> h_coarse(static_cast<size_t>(sc_cap_coarse) * 4ULL * ERNIE_PHOTON_H);
    std::vector<float> h_blk(static_cast<size_t>(sc_cap_toks / 128) * ERNIE_PHOTON_H);

    photon_tdoc_ = nullptr;
    photon_comp_start_ = N_FRONT;
    photon_n_mid_ = n_mid;

    for (int s_off = 0; s_off < n_mid; s_off += sc_cap_toks) {
      const int sc_len = std::min(sc_cap_toks, n_mid - s_off);
      const int tc = sc_len / C;

      for (int sub_off = 0; sub_off < sc_len; sub_off += chunk_sz) {
        const int sub_T = std::min(chunk_sz, sc_len - sub_off);
        const int sub_pos = N_FRONT + s_off + sub_off;
        uint16_t* dst_sub = h_s1_sc.data() + static_cast<size_t>(3 + sub_off) * 4ULL * ERNIE_PHOTON_H;
        auto ts0 = std::chrono::steady_clock::now();
        run_photon_stage1_chunk(seq_id, prompt_ids, sub_pos, sub_T, S1, dst_sub);
        auto ts1 = std::chrono::steady_clock::now();
        tel.ms_stage1 += std::chrono::duration<double, std::milli>(ts1 - ts0).count();


        auto tp0 = std::chrono::steady_clock::now();
        ErniePhotonAdapter::fast_rmspool_c(
            dst_sub, sub_T, C, photon_->collapse_w(),
            h_coarse.data() + static_cast<size_t>(sub_off / C) * 4ULL * ERNIE_PHOTON_H,
            h_blk.data() + static_cast<size_t>(sub_off / 128) * ERNIE_PHOTON_H);
        auto tp1 = std::chrono::steady_clock::now();
        tel.ms_pool += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
      }

      if (s_off == 0) {
        const uint16_t* row0 = h_s1_sc.data() + 3ULL * 4ULL * ERNIE_PHOTON_H;
        for (int h = 0; h < 3; ++h) {
          std::memcpy(h_s1_sc.data() + static_cast<size_t>(h) * 4ULL * ERNIE_PHOTON_H,
                      row0, 4ULL * ERNIE_PHOTON_H * 2ULL);
        }
      }

      auto t2a0 = std::chrono::steady_clock::now();
      photon_chunk_tok_off_ = s_off;
      photon_sc_toks_ = sc_len;
      photon_hl2_sc_ = h_s1_sc.data();
      photon_hblk_ = h_blk.data();
      std::vector<int32_t> pos(static_cast<size_t>(tc)), dsl(static_cast<size_t>(tc));
      for (int m = 0; m < tc; ++m) {
        int p = N_FRONT + s_off + m * C + (C / 2);
        pos[static_cast<size_t>(m)] = p;
        dsl[static_cast<size_t>(m)] = p;
      }
      int max_k_end = N_FRONT + s_off + sc_len;
      run_photon_deep_from_res(seq_id, h_coarse.data(), tc, S1, pos, dsl, max_k_end, /*mode=*/2);
      auto t2a1 = std::chrono::steady_clock::now();
      tel.ms_stage2 += std::chrono::duration<double, std::milli>(t2a1 - t2a0).count();

      if (s_off + sc_len < n_mid && sc_len >= 3) {
        std::memcpy(h_s1_sc.data(),
                    h_s1_sc.data() + static_cast<size_t>(3 + sc_len - 3) * 4ULL * ERNIE_PHOTON_H,
                    3ULL * 4ULL * ERNIE_PHOTON_H * 2ULL);
      }
    }
    photon_hl2_sc_ = nullptr;
    photon_hblk_ = nullptr;
    photon_sc_toks_ = 0;
  }

  // 2b) Neural FlashIndexer Query Probe + Hybrid Island Selection + Stage-1 Gather
  if (dsa_budget > 0) {
    auto tpr0 = std::chrono::steady_clock::now();
    const bool use_probe = (!std::getenv("HTR_PHOTON_PROBE") || std::atoi(std::getenv("HTR_PHOTON_PROBE")) != 0);
    std::vector<float> neural_scores;
    if (use_probe) {
      neural_scores = run_photon_indexer_probe(seq_id, prompt_ids, N_FRONT, n_mid, /*swa_slot_base=*/0);
    }
    if (static_cast<int>(photon_n_mid_by_seq_.size()) <= seq_id) {
      photon_n_mid_by_seq_.resize(static_cast<size_t>(seq_id + 1), 0);
      photon_refreshed_tiles_.resize(static_cast<size_t>(seq_id + 1));
    }
    photon_n_mid_by_seq_[static_cast<size_t>(seq_id)] = n_mid;
    photon_refreshed_tiles_[static_cast<size_t>(seq_id)].assign(static_cast<size_t>(n_mid / 32), 0);
    if (static_cast<int>(photon_live_dsa_hits_.size()) <= seq_id) {
      photon_live_dsa_hits_.resize(static_cast<size_t>(seq_id + 1));
      photon_live_dsa_steps_.resize(static_cast<size_t>(seq_id + 1), 0.0f);
      photon_live_dsa_active_.resize(static_cast<size_t>(seq_id + 1), 0);
    }
    photon_live_dsa_hits_[static_cast<size_t>(seq_id)].assign(static_cast<size_t>(n_mid), 0.0f);
    photon_live_dsa_steps_[static_cast<size_t>(seq_id)] = 0.0f;
    islands = ErniePhotonAdapter::select_dsa_islands(
        prompt_ids.data(), N, N_FRONT, n_mid, dsa_budget, 16, &sel_toks,
        neural_scores.empty() ? nullptr : neural_scores.data(),
        nullptr, 0, &photon_refreshed_tiles_[static_cast<size_t>(seq_id)]);
    tel.dsa_islands = static_cast<int>(islands.size());
    tel.dsa_toks = sel_toks;
    auto tpr1 = std::chrono::steady_clock::now();
    tel.ms_probe = std::chrono::duration<double, std::milli>(tpr1 - tpr0).count();
    if (sel_toks > 0) {
      isl_off.resize(islands.size(), 0);
      size_t acc = 0;
      for (size_t k = 0; k < islands.size(); ++k) {
        isl_off[k] = acc;
        acc += static_cast<size_t>(islands[k].len);
      }
      gather_photon_island_hs1(seq_id, prompt_ids, S1, /*swa_slot_base=*/0,
                               islands, isl_off, sel_toks, island_hs1);
    }
  }

  // Save clean base DSA KV under Q1's islands (for deep DSA layers l >= S1) so PrefixCache stays uncontaminated!
  struct IslandKvSlice {
    int dsa_layer;
    int start;
    int len;
    std::vector<uint8_t> base_kv;
    std::vector<uint8_t> base_idx;
    std::vector<uint8_t> q1_kv;
    std::vector<uint8_t> q1_idx;
  };
  std::vector<IslandKvSlice> saved_isl_kv;
  const bool want_clean_pcache = (prefix_cache_.enabled() && !island_hs1.empty());
  const size_t seq_kv_stride = static_cast<size_t>(kv_.max_seq_len) * 352ULL;
  const size_t seq_ix_stride = static_cast<size_t>(kv_.max_seq_len) * 132ULL;
  if (want_clean_pcache) {
    static constexpr int DSA_LAYERS[ERNIE_PHOTON_N_DSA_TOTAL] = {7, 14, 21, 28, 35, 42};
    saved_isl_kv.reserve(islands.size() * ERNIE_PHOTON_N_DSA_TOTAL);
    for (int dl : DSA_LAYERS) {
      if (dl < S1) continue;
      const auto& lkv = kv_.dsa_layers[static_cast<size_t>(dl)];
      for (const auto& isl : islands) {
        IslandKvSlice sl;
        sl.dsa_layer = dl;
        sl.start = isl.start;
        sl.len = isl.len;
        sl.base_kv.resize(static_cast<size_t>(isl.len) * 352ULL);
        sl.base_idx.resize(static_cast<size_t>(isl.len) * 132ULL);
        ctx_->copy_d2h(lkv.kv_nvfp4, static_cast<size_t>(seq_id) * seq_kv_stride + static_cast<size_t>(isl.start) * 352ULL,
                       sl.base_kv.data(), sl.base_kv.size());
        ctx_->copy_d2h(lkv.idx_k_fp8, static_cast<size_t>(seq_id) * seq_ix_stride + static_cast<size_t>(isl.start) * 132ULL,
                       sl.base_idx.data(), sl.base_idx.size());
        saved_isl_kv.push_back(std::move(sl));
      }
    }
  }

  // 2c) PHOTON-DSA exact-1x island refresh (packed up to 4096 tokens -> 1 GPU sweep!)
  auto t4 = std::chrono::steady_clock::now();
  if (!island_hs1.empty()) {
    int max_c2_batch = std::min(1024, cfg_.max_batch_tokens);
    if (const char* eb = std::getenv("HTR_PHOTON_C2_BATCH")) max_c2_batch = std::min(cfg_.max_batch_tokens, std::max(160, std::atoi(eb)));
    size_t idx_i = 0;
    while (idx_i < islands.size()) {
      std::vector<uint16_t> b_hs1;
      std::vector<int32_t> b_pos, b_dsl, b_loc;
      int b_max_k = 0;
      while (idx_i < islands.size()) {
        const auto& isl = islands[idx_i];
        if (!b_pos.empty() && static_cast<int>(b_pos.size()) + isl.len > max_c2_batch) break;
        const size_t prev_sz = b_hs1.size();
        const size_t add_el = static_cast<size_t>(isl.len) * 4ULL * ERNIE_PHOTON_H;
        b_hs1.resize(prev_sz + add_el);
        std::memcpy(b_hs1.data() + prev_sz,
                    island_hs1.data() + isl_off[idx_i] * 4ULL * ERNIE_PHOTON_H,
                    add_el * 2ULL);
        for (int j = 0; j < isl.len; ++j) {
          b_pos.push_back(isl.start + j);
          b_dsl.push_back(isl.start + j);
          b_loc.push_back(j);
        }
        b_max_k = std::max(b_max_k, isl.start + isl.len);
        ++idx_i;
      }
      if (!b_pos.empty()) {
        run_photon_deep_from_res(seq_id, b_hs1.data(), static_cast<int>(b_pos.size()), S1,
                                 b_pos, b_dsl, b_max_k, /*mode=*/3, &b_loc, /*swa_slot_base=*/0);
      }
    }
    island_hs1.clear();
    island_hs1.shrink_to_fit();
  }
  auto t5 = std::chrono::steady_clock::now();
  tel.ms_dsa = std::chrono::duration<double, std::milli>(t5 - t4).count();

  // 3) Exact 1x Tail + DSpark context + Clean-Base Dual-Checkpoint PrefixCache Save (is_photon=true)
  std::vector<int32_t> tail(prompt_ids.begin() + tail_start, prompt_ids.end());
  int32_t first_tok = forward_step_ex(seq_id, tail, tail_start, /*capture_aux=*/use_dspark, false, nullptr);
  last_prefill_chunk_len_ = n_tail;
  const int p_save_end = (prefix_cache_.enabled() && N >= 256) ? (((N - 1) / 128) * 128) : 0;
  const int p_save_q = (p_save_end >= tail_start + 384) ? (p_save_end - 256) : 0;
  int draft_ctx_filled = 0;
  if (use_dspark) {
    const int want_ctx = (p_save_q > 0) ? 512 : 256;
    const int n_ctx = std::min({n_tail, last_prefill_chunk_len_, want_ctx});
    const int off_ctx = N - n_ctx;
    const int aux_off = last_prefill_chunk_len_ - n_ctx;
    precompute_draft_context_kv(seq_id, off_ctx, n_ctx, aux_off);
    draft_ctx_filled = n_ctx;
  }
  ctx_->sync();

  if (prefix_cache_.enabled() && p_save_end > 0) {
    for (auto& sl : saved_isl_kv) {
      const auto& lkv = kv_.dsa_layers[static_cast<size_t>(sl.dsa_layer)];
      sl.q1_kv.resize(sl.base_kv.size());
      sl.q1_idx.resize(sl.base_idx.size());
      ctx_->copy_d2h(lkv.kv_nvfp4, static_cast<size_t>(seq_id) * seq_kv_stride + static_cast<size_t>(sl.start) * 352ULL,
                     sl.q1_kv.data(), sl.q1_kv.size());
      ctx_->copy_d2h(lkv.idx_k_fp8, static_cast<size_t>(seq_id) * seq_ix_stride + static_cast<size_t>(sl.start) * 132ULL,
                     sl.q1_idx.data(), sl.q1_idx.size());
      ctx_->copy_h2d(sl.base_kv.data(), lkv.kv_nvfp4, static_cast<size_t>(seq_id) * seq_kv_stride + static_cast<size_t>(sl.start) * 352ULL,
                     sl.base_kv.size());
      ctx_->copy_h2d(sl.base_idx.data(), lkv.idx_k_fp8, static_cast<size_t>(seq_id) * seq_ix_stride + static_cast<size_t>(sl.start) * 132ULL,
                     sl.base_idx.size());
    }

    const int cur_anc = (use_dspark && seq_id >= 0 && seq_id < static_cast<int>(draft_anchor_len_.size()))
                            ? draft_anchor_len_[seq_id] : 0;
    if (p_save_q > 0 && (!use_dspark || draft_ctx_filled >= Ernie55Config::HCA_SWA_WINDOW + (N - p_save_q))) {
      if (prefix_cache_.estimate_entry(kv_, p_save_q, cur_anc).eligible) {
        prefix_cache_.save(*ctx_, prompt_ids, p_save_q, kv_, seq_id, cur_anc, /*is_photon=*/true);
      }
    }
    if (!use_dspark || draft_ctx_filled >= Ernie55Config::HCA_SWA_WINDOW + (N - p_save_end)) {
      if (prefix_cache_.estimate_entry(kv_, p_save_end, cur_anc).eligible) {
        prefix_cache_.save(*ctx_, prompt_ids, p_save_end, kv_, seq_id, cur_anc, /*is_photon=*/true);
      }
    }

    for (const auto& sl : saved_isl_kv) {
      const auto& lkv = kv_.dsa_layers[static_cast<size_t>(sl.dsa_layer)];
      ctx_->copy_h2d(sl.q1_kv.data(), lkv.kv_nvfp4, static_cast<size_t>(seq_id) * seq_kv_stride + static_cast<size_t>(sl.start) * 352ULL,
                     sl.q1_kv.size());
      ctx_->copy_h2d(sl.q1_idx.data(), lkv.idx_k_fp8, static_cast<size_t>(seq_id) * seq_ix_stride + static_cast<size_t>(sl.start) * 132ULL,
                     sl.q1_idx.size());
    }
  }

  auto t6 = std::chrono::steady_clock::now();
  tel.ms_tail = std::chrono::duration<double, std::milli>(t6 - t5).count();
  const double tot_ms = std::chrono::duration<double, std::milli>(t6 - t0).count();
  std::printf("[ErniePhoton EFP3 C=%d S1=%d] N=%d (mid=%d, budget=%d) prefill=%.1f ms (%.0f tok/s) | front=%.0f st1=%.0f pool=%.0f st2=%.0f(skip=%.0f) probe=%.0f dsa=%.0f(%d/%d) tail=%.0f\n",
              C, S1, N, n_mid, dsa_budget, tot_ms, double(N) / (tot_ms / 1000.0),
              tel.ms_front, tel.ms_stage1, tel.ms_pool, tel.ms_stage2, tel.ms_skipkv,
              tel.ms_probe, tel.ms_dsa, tel.dsa_islands, tel.dsa_toks, tel.ms_tail);
  std::fflush(stdout);
  return first_tok;
}

}  // namespace htr
