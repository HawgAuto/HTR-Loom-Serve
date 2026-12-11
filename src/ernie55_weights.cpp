#include "ernie55_weights.hpp"
#include "ernie55_kv.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace htr {

namespace {

inline uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}


inline uint16_t f32_to_f16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  uint32_t rb = mant & 0x1FFFu;
  uint32_t m10 = mant >> 13;
  if (rb > 0x1000u || (rb == 0x1000u && (m10 & 1u))) {
    ++m10;
    if (m10 == 0x400u) { m10 = 0; ++exp; if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u); }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m10);
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

const TensorEntry* req_tensor_p(const ShardedSafetensors& st, const std::string& key) {
  const TensorEntry* e = st.find(key);
  if (!e) throw std::runtime_error("Missing required ERNIE-5.5 tensor: " + key);
  return e;
}

HrxBuffer load_raw_buf(const HrxContext& ctx, const ShardedSafetensors& st,
                       const std::string& key, uint64_t& bytes_acc) {
  const TensorEntry* e = req_tensor_p(st, key);
  auto buf = ctx.alloc_buffer(e->nbytes, true, false);
  st.read_tensor(*e, buf.host_ptr(), e->nbytes);
  bytes_acc += e->nbytes;
  return buf;
}

HtrLinearWeight load_htr_linear(const HrxContext& ctx, const ShardedSafetensors& st,
                                const std::string& prefix, int M_out, int N_in, int K,
                                uint64_t& bytes_acc, bool repack_b128 = false) {
  HtrLinearWeight w;
  w.M_out = M_out;
  w.N_in = N_in;
  w.K = K;
  if (repack_b128 && K == 5 && (N_in % 256) == 0) {
    const TensorEntry* e = req_tensor_p(st, prefix + ".htr_qweight");
    std::vector<uint32_t> tmp(e->nbytes / 4);
    st.read_tensor(*e, tmp.data(), e->nbytes);
    w.qweight = ctx.alloc_buffer(e->nbytes, true, false);
    repack_k5_to_w32soa_b128(tmp.data(), static_cast<uint32_t*>(w.qweight.host_ptr()), M_out / 16, N_in / 16);
    bytes_acc += e->nbytes;
  } else {
    w.qweight = load_raw_buf(ctx, st, prefix + ".htr_qweight", bytes_acc);
  }
  w.scales  = load_raw_buf(ctx, st, prefix + ".htr_scales", bytes_acc);
  w.su      = load_raw_buf(ctx, st, prefix + ".htr_su", bytes_acc);
  w.sv      = load_raw_buf(ctx, st, prefix + ".htr_sv", bytes_acc);
  return w;
}

MhcWeights load_mhc(const HrxContext& ctx, const ShardedSafetensors& st,
                    const std::string& prefix, uint64_t& bytes_acc) {
  MhcWeights m;
  // mapping_proj.weight is F32 [16384, 24] -> transpose to [24, 16384] & cast to BF16!
  const TensorEntry* e_fn = req_tensor_p(st, prefix + ".mapping_proj.weight");
  std::vector<float> tmp(16384ULL * 24ULL);
  st.read_tensor(*e_fn, tmp.data(), tmp.size() * sizeof(float));
  const size_t bf16_bytes = 24ULL * 16384ULL * sizeof(uint16_t);
  m.fn_bf16 = ctx.alloc_buffer(bf16_bytes, true, false);
  auto* dst = static_cast<uint16_t*>(m.fn_bf16.host_ptr());
  for (size_t c = 0; c < 16384; ++c) {
    const float* src_row = tmp.data() + c * 24;
    for (size_t r = 0; r < 24; ++r) {
      dst[r * 16384 + c] = f32_to_bf16_rne(src_row[r]);
    }
  }
  bytes_acc += bf16_bytes;

  m.base_f32 = load_raw_buf(ctx, st, prefix + ".bias", bytes_acc);
  m.scale_f32 = ctx.alloc_buffer(3 * sizeof(float), true, false);
  auto* sc = static_cast<float*>(m.scale_f32.host_ptr());
  st.read_tensor(*req_tensor_p(st, prefix + ".alpha_pre"), &sc[0], 4);
  st.read_tensor(*req_tensor_p(st, prefix + ".alpha_post"), &sc[1], 4);
  st.read_tensor(*req_tensor_p(st, prefix + ".alpha_res"), &sc[2], 4);
  bytes_acc += 3 * sizeof(float);
  return m;
}

HrxBuffer fold_vha_bf16(const HrxContext& ctx, const ShardedSafetensors& st,
                        const std::string& attn_prefix, uint64_t& bytes_acc) {
  // U, V are BF16 [64, 16]; m = I + V @ U^T -> BF16 [64, 64]
  std::vector<uint16_t> u_raw(64 * 16), v_raw(64 * 16);
  st.read_tensor(*req_tensor_p(st, attn_prefix + ".vha_postmix_U"), u_raw.data(), u_raw.size() * 2);
  st.read_tensor(*req_tensor_p(st, attn_prefix + ".vha_postmix_V"), v_raw.data(), v_raw.size() * 2);
  const size_t nbytes = 64 * 64 * sizeof(uint16_t);
  auto out = ctx.alloc_buffer(nbytes, true, false);
  auto* dst = static_cast<uint16_t*>(out.host_ptr());
  for (int i = 0; i < 64; ++i) {
    for (int j = 0; j < 64; ++j) {
      float acc = (i == j) ? 1.0f : 0.0f;
      for (int r = 0; r < 16; ++r) {
        acc += bf16_to_f32(v_raw[i * 16 + r]) * bf16_to_f32(u_raw[j * 16 + r]);
      }
      dst[i * 64 + j] = f32_to_bf16_rne(acc);
    }
  }
  bytes_acc += nbytes;
  return out;
}

}  // namespace

Ernie55Weights Ernie55Weights::load(const HrxContext& ctx,
                                    const std::string& model_dir,
                                    const Ernie55LoadOptions& opts) {
  auto t0 = std::chrono::steady_clock::now();
  auto st = ShardedSafetensors::open(model_dir);

  Ernie55Weights w;
  uint64_t bytes = 0;

  if (opts.load_embed) {
    w.embed_tokens = load_raw_buf(ctx, st, "model.embed_tokens.weight", bytes);
  }
  w.final_norm = load_raw_buf(ctx, st, "model.norm.weight", bytes);

  // hc_head_fn is F32 [16384, 4] -> transpose to [4, 16384] F32 (keep FP32!)
  {
    std::vector<float> tmp(16384ULL * 4ULL);
    st.read_tensor(*req_tensor_p(st, "model.mhc_contract.hc_head_fn"), tmp.data(), tmp.size() * 4);
    w.hc_head_fn_f32 = ctx.alloc_buffer(tmp.size() * 4, true, false);
    auto* dst = static_cast<float*>(w.hc_head_fn_f32.host_ptr());
    for (size_t c = 0; c < 16384; ++c) {
      for (size_t r = 0; r < 4; ++r) dst[r * 16384 + c] = tmp[c * 4 + r];
    }
    bytes += tmp.size() * 4;
  }
  w.hc_head_base_f32 = load_raw_buf(ctx, st, "model.mhc_contract.hc_head_base", bytes);
  w.hc_head_scale_f32 = load_raw_buf(ctx, st, "model.mhc_contract.hc_head_scale", bytes);

  if (opts.load_lm_head) {
    w.lm_head = load_htr_linear(ctx, st, "lm_head", Ernie55Config::VOCAB_SIZE,
                                Ernie55Config::HIDDEN_SIZE, 5, bytes, opts.repack_b128);
    w.multimax_ranges = ctx.alloc_buffer(4 * sizeof(float), true, false);
    w.multimax_ts = ctx.alloc_buffer(4 * sizeof(float), true, false);
    uint16_t mr[4], mt[4];
    st.read_tensor(*req_tensor_p(st, "model.lm_head.multimax_ranges"), mr, sizeof(mr));
    st.read_tensor(*req_tensor_p(st, "model.lm_head.multimax_ts"), mt, sizeof(mt));
    auto* rp = static_cast<float*>(w.multimax_ranges.host_ptr());
    auto* tp = static_cast<float*>(w.multimax_ts.host_ptr());
    for (int i = 0; i < 4; ++i) { rp[i] = bf16_to_f32(mr[i]); tp[i] = bf16_to_f32(mt[i]); }
    bytes += 32;
  }

  const int nlayers = std::min(opts.max_layers, Ernie55Config::NUM_LAYERS);
  w.layers.resize(nlayers);

  for (int l = 0; l < nlayers; ++l) {
    auto& L = w.layers[l];
    L.layer_idx = l;
    L.is_dsa = Ernie55Config::is_dsa_layer(l);
    L.is_dense_mlp = Ernie55Config::is_dense_mlp(l);
    const std::string pfx = "model.layers." + std::to_string(l);

    L.input_norm = load_raw_buf(ctx, st, pfx + ".input_layernorm.weight", bytes);
    L.post_attn_norm = load_raw_buf(ctx, st, pfx + ".post_attention_layernorm.weight", bytes);
    L.hc_attn = load_mhc(ctx, st, pfx + ".self_attention_hyper_connection", bytes);
    L.hc_ffn  = load_mhc(ctx, st, pfx + ".mlp_hyper_connection", bytes);

    const std::string ap = pfx + ".self_attn";
    if (!L.is_dsa) {
      L.hca.q_down  = load_htr_linear(ctx, st, ap + ".linear_q_down_proj", 1024, 4096, 5, bytes, opts.repack_b128);
      L.hca.kv_proj = load_htr_linear(ctx, st, ap + ".linear_kv_proj", 512, 4096, 5, bytes, opts.repack_b128);
      L.hca.q_up    = load_htr_linear(ctx, st, ap + ".linear_q_up_proj", 32768, 1024, 5, bytes, opts.repack_b128);
      L.hca.o_gate  = load_htr_linear(ctx, st, ap + ".gate_proj", 8192, 1024, 5, bytes, opts.repack_b128);
      L.hca.wo_b    = load_htr_linear(ctx, st, ap + ".o_proj", 4096, 8192, 5, bytes, opts.repack_b128);

      // Pack 8 wo_a groups contiguously
      const size_t qw_g = 64ULL * 256ULL * 40ULL * 4ULL;
      const size_t sc_g = 1024ULL * 2ULL;
      const size_t su_g = 512ULL;
      const size_t sv_g = 128ULL;
      L.hca.woa_qw     = ctx.alloc_buffer(8 * qw_g, true, false);
      L.hca.woa_scales = ctx.alloc_buffer(8 * sc_g, true, false);
      L.hca.woa_su     = ctx.alloc_buffer(8 * su_g, true, false);
      L.hca.woa_sv     = ctx.alloc_buffer(8 * sv_g, true, false);
      for (int g = 0; g < 8; ++g) {
        std::string gp = ap + ".linear_o_group_proj.g" + std::to_string(g);
        if (opts.repack_b128) {
          std::vector<uint32_t> tmp(qw_g / 4);
          st.read_tensor(*req_tensor_p(st, gp + ".htr_qweight"), tmp.data(), qw_g);
          repack_k5_to_w32soa_b128(tmp.data(),
              reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(L.hca.woa_qw.host_ptr()) + g * qw_g),
              64, 256);
        } else {
          st.read_tensor(*req_tensor_p(st, gp + ".htr_qweight"),
                         static_cast<uint8_t*>(L.hca.woa_qw.host_ptr()) + g * qw_g, qw_g);
        }
        st.read_tensor(*req_tensor_p(st, gp + ".htr_scales"),
                       static_cast<uint8_t*>(L.hca.woa_scales.host_ptr()) + g * sc_g, sc_g);
        st.read_tensor(*req_tensor_p(st, gp + ".htr_su"),
                       static_cast<uint8_t*>(L.hca.woa_su.host_ptr()) + g * su_g, su_g);
        st.read_tensor(*req_tensor_p(st, gp + ".htr_sv"),
                       static_cast<uint8_t*>(L.hca.woa_sv.host_ptr()) + g * sv_g, sv_g);
      }
      bytes += 8 * (qw_g + sc_g + su_g + sv_g);

      const std::string cp = ap + ".core_attention.compressor";
      L.hca.comp_wkv   = load_htr_linear(ctx, st, cp + ".linear_wkv", 512, 4096, 5, bytes, opts.repack_b128);
      L.hca.comp_wgate = load_htr_linear(ctx, st, cp + ".linear_wgate", 512, 4096, 5, bytes, opts.repack_b128);
      L.hca.comp_norm  = load_raw_buf(ctx, st, cp + ".norm.weight", bytes);
      L.hca.comp_ape   = load_raw_buf(ctx, st, cp + ".ape", bytes);
      L.hca.q_norm     = load_raw_buf(ctx, st, ap + ".q_layernorm.weight", bytes);
      L.hca.kv_norm    = load_raw_buf(ctx, st, ap + ".kv_layernorm.weight", bytes);
      L.hca.attn_sink  = load_raw_buf(ctx, st, ap + ".core_attention.attn_sink", bytes);
      L.hca.vha_m_bf16 = fold_vha_bf16(ctx, st, ap, bytes);
    } else {
      L.dsa.q_a      = load_htr_linear(ctx, st, ap + ".q_a_proj", 1024, 4096, 5, bytes, opts.repack_b128);
      L.dsa.q_b      = load_htr_linear(ctx, st, ap + ".q_b_proj", 16384, 1024, 5, bytes, opts.repack_b128);
      // Dequantize kv_b_proj [28672, 512] K=5 once at load time -> W_UK [64, 512, 192] & W_UV [64, 256, 512] BF16
      {
        constexpr int MT = 1792, NT = 32, K = 5;
        std::vector<uint32_t> qw(size_t(MT) * NT * 40);
        std::vector<uint16_t> sc(28672);
        std::vector<uint8_t> su(64), sv(3584);
        st.read_tensor(*req_tensor_p(st, ap + ".kv_b_proj.htr_qweight"), qw.data(), qw.size() * 4);
        st.read_tensor(*req_tensor_p(st, ap + ".kv_b_proj.htr_scales"), sc.data(), sc.size() * 2);
        st.read_tensor(*req_tensor_p(st, ap + ".kv_b_proj.htr_su"), su.data(), su.size());
        st.read_tensor(*req_tensor_p(st, ap + ".kv_b_proj.htr_sv"), sv.data(), sv.size());
        std::vector<float> wf(size_t(28672) * 512);
        dequant_htr_w1_to_f32(qw.data(), sc.data(), su.data(), sv.data(), MT, NT, K, wf.data());
        L.dsa.w_uk_bf16 = ctx.alloc_buffer(size_t(64) * 512 * 192 * 2, true, false);
        L.dsa.w_uv_bf16 = ctx.alloc_buffer(size_t(64) * 256 * 512 * 2, true, false);
        auto* uk = static_cast<uint16_t*>(L.dsa.w_uk_bf16.host_ptr());
        auto* uv = static_cast<uint16_t*>(L.dsa.w_uv_bf16.host_ptr());
        for (int h = 0; h < 64; ++h) {
          const float* hbase = wf.data() + size_t(h) * 448 * 512;
          for (int d = 0; d < 192; ++d)
            for (int r = 0; r < 512; ++r)
              uk[(size_t(h) * 512 + r) * 192 + d] = f32_to_bf16_rne(hbase[size_t(d) * 512 + r]);
          const float* vbase = hbase + size_t(192) * 512;
          for (size_t i = 0; i < 256ULL * 512ULL; ++i)
            uv[size_t(h) * 256 * 512 + i] = f32_to_bf16_rne(vbase[i]);
        }
        bytes += size_t(64) * (512 * 192 + 256 * 512) * 2;
      }
      L.dsa.o_gate   = load_htr_linear(ctx, st, ap + ".gate_proj", 16384, 1024, 5, bytes, opts.repack_b128);
      L.dsa.o_proj   = load_htr_linear(ctx, st, ap + ".o_proj", 4096, 16384, 5, bytes, opts.repack_b128);
      L.dsa.kv_a_mqa = load_raw_buf(ctx, st, ap + ".kv_a_proj_with_mqa.weight", bytes);
      L.dsa.q_a_norm = load_raw_buf(ctx, st, ap + ".q_a_layernorm.weight", bytes);
      L.dsa.kv_a_norm = load_raw_buf(ctx, st, ap + ".kv_a_layernorm.weight", bytes);
      // softmax_offset BF16 [64] -> F32 [64]
      {
        uint16_t raw[64];
        st.read_tensor(*req_tensor_p(st, ap + ".core_attention.softmax_offset"), raw, sizeof(raw));
        L.dsa.softmax_offset = ctx.alloc_buffer(64 * sizeof(float), true, false);
        auto* dst = static_cast<float*>(L.dsa.softmax_offset.host_ptr());
        for (int i = 0; i < 64; ++i) dst[i] = bf16_to_f32(raw[i]);
        bytes += 64 * sizeof(float);
      }
      L.dsa.vha_m_bf16 = fold_vha_bf16(ctx, st, ap, bytes);
      const std::string ip = ap + ".core_attention.indexer";
      L.dsa.idx_k_norm_w     = load_raw_buf(ctx, st, ip + ".k_norm.weight", bytes);
      L.dsa.idx_k_norm_b     = load_raw_buf(ctx, st, ip + ".k_norm.bias", bytes);
      L.dsa.idx_wk           = load_raw_buf(ctx, st, ip + ".wk.weight", bytes);
      L.dsa.idx_weights_proj = load_raw_buf(ctx, st, ip + ".weights_proj.weight", bytes);
      L.dsa.idx_wq_b         = load_raw_buf(ctx, st, ip + ".wq_b.weight", bytes);
    }

    if (L.is_dense_mlp) {
      const std::string mp = pfx + ".mlp";
      L.dense_mlp.gate_proj = load_htr_linear(ctx, st, mp + ".gate_proj", 14336, 4096, 5, bytes, opts.repack_b128);
      L.dense_mlp.up_proj   = load_htr_linear(ctx, st, mp + ".up_proj", 14336, 4096, 5, bytes, opts.repack_b128);
      L.dense_mlp.down_proj = load_htr_linear(ctx, st, mp + ".down_proj", 4096, 14336, 5, bytes, opts.repack_b128);
    } else {
      const std::string mp = pfx + ".block_sparse_moe";
      // Stack gate.weight + gate.weight_1 (2 x F32 [512, 4096]) -> BF16 [1024, 4096]
      {
        std::vector<float> tmp(512ULL * 4096ULL);
        L.moe.gate_bf16 = ctx.alloc_buffer(1024ULL * 4096ULL * 2ULL, true, false);
        auto* dst = static_cast<uint16_t*>(L.moe.gate_bf16.host_ptr());
        for (int half = 0; half < 2; ++half) {
          std::string gk = mp + (half == 0 ? ".gate.weight" : ".gate.weight_1");
          st.read_tensor(*req_tensor_p(st, gk), tmp.data(), tmp.size() * 4);
          uint16_t* out = dst + half * 512ULL * 4096ULL;
          for (size_t i = 0; i < tmp.size(); ++i) out[i] = f32_to_bf16_rne(tmp[i]);
        }
        bytes += 1024ULL * 4096ULL * 2ULL;
      }
      L.moe.e_bias_f32       = load_raw_buf(ctx, st, mp + ".e_score_correction_bias", bytes);
      L.moe.routed_scale_f32 = load_raw_buf(ctx, st, mp + ".gate.routed_scaling_factor_param", bytes);
      L.moe.fc1_latent       = load_htr_linear(ctx, st, mp + ".fc1_latent_proj", 2048, 4096, 5, bytes, opts.repack_b128);
      L.moe.latent_norm      = load_raw_buf(ctx, st, mp + ".latent_norm.weight", bytes);
      L.moe.fc2_latent       = load_htr_linear(ctx, st, mp + ".fc2_latent_proj", 4096, 2048, 5, bytes, opts.repack_b128);
      L.moe.sh_w1            = load_htr_linear(ctx, st, mp + ".shared_experts.w1", 2048, 4096, 5, bytes, opts.repack_b128);
      L.moe.sh_w3            = load_htr_linear(ctx, st, mp + ".shared_experts.w3", 2048, 4096, 5, bytes, opts.repack_b128);
      L.moe.sh_w2            = load_htr_linear(ctx, st, mp + ".shared_experts.w2", 4096, 2048, 5, bytes, opts.repack_b128);

      if (opts.load_experts) {
        constexpr int E = Ernie55Config::NUM_ROUTED_EXPERTS;
        const size_t qw_e = 128ULL * 128ULL * 24ULL * 4ULL;  // 1,572,864 B (1.5 MiB)
        const size_t sc_e = 2048ULL * 2ULL;
        const size_t su_e = 256ULL;
        L.moe.w1_qw = ctx.alloc_buffer(E * qw_e, true, false);
        L.moe.w3_qw = ctx.alloc_buffer(E * qw_e, true, false);
        L.moe.w2_qw = ctx.alloc_buffer(E * qw_e, true, false);
        L.moe.w1_sc = ctx.alloc_buffer(E * sc_e, true, false);
        L.moe.w3_sc = ctx.alloc_buffer(E * sc_e, true, false);
        L.moe.w2_sc = ctx.alloc_buffer(E * sc_e, true, false);
        L.moe.w1_su = ctx.alloc_buffer(E * su_e, true, false);
        L.moe.w3_su = ctx.alloc_buffer(E * su_e, true, false);
        L.moe.w2_su = ctx.alloc_buffer(E * su_e, true, false);
        L.moe.w1_sv = ctx.alloc_buffer(E * su_e, true, false);
        L.moe.w3_sv = ctx.alloc_buffer(E * su_e, true, false);
        L.moe.w2_sv = ctx.alloc_buffer(E * su_e, true, false);

        // Multi-threaded pread of 512 experts directly into contiguous GPU arenas
        std::atomic<int> next_e{0};
        const int nt = std::max(1, std::min(opts.io_threads, 16));
        std::vector<std::thread> workers;
        workers.reserve(nt);
        for (int ti = 0; ti < nt; ++ti) {
          workers.emplace_back([&]() {
            while (true) {
              int e = next_e.fetch_add(1);
              if (e >= E) break;
              const std::string ep = mp + ".experts." + std::to_string(e);
              auto rd = [&](const char* role, HrxBuffer& q, HrxBuffer& s, HrxBuffer& u, HrxBuffer& v) {
                std::string rp = ep + "." + role;
                if (opts.repack_b128) {
                  std::vector<uint32_t> tmp(qw_e / 4);
                  st.read_tensor(*req_tensor_p(st, rp + ".htr_qweight"), tmp.data(), qw_e);
                  repack_k3_to_w32soa_b128(tmp.data(),
                      reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q.host_ptr()) + e * qw_e),
                      1, 128, 128);
                } else {
                  st.read_tensor(*req_tensor_p(st, rp + ".htr_qweight"),
                                 static_cast<uint8_t*>(q.host_ptr()) + e * qw_e, qw_e);
                }
                st.read_tensor(*req_tensor_p(st, rp + ".htr_scales"),
                               static_cast<uint8_t*>(s.host_ptr()) + e * sc_e, sc_e);
                st.read_tensor(*req_tensor_p(st, rp + ".htr_su"),
                               static_cast<uint8_t*>(u.host_ptr()) + e * su_e, su_e);
                st.read_tensor(*req_tensor_p(st, rp + ".htr_sv"),
                               static_cast<uint8_t*>(v.host_ptr()) + e * su_e, su_e);
              };
              rd("w1", L.moe.w1_qw, L.moe.w1_sc, L.moe.w1_su, L.moe.w1_sv);
              rd("w3", L.moe.w3_qw, L.moe.w3_sc, L.moe.w3_su, L.moe.w3_sv);
              rd("w2", L.moe.w2_qw, L.moe.w2_sc, L.moe.w2_su, L.moe.w2_sv);
            }
          });
        }
        for (auto& th : workers) th.join();
        bytes += 3ULL * E * (qw_e + sc_e + 2 * su_e);
      }
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  // Load optional FlashIndexer top-8 prefill gate weights (3.1 MiB) for the 6 DSA layers!
  std::string fi_path = model_dir + "/flashindexer/flashindexer.safetensors";
  if (std::filesystem::exists(fi_path)) {
    auto fi_st = ShardedSafetensors::open(fi_path);
    int fi_loaded = 0;
    for (int l = 0; l < nlayers; ++l) {
      if (!w.layers[l].is_dsa) continue;
      std::string ip = "model.layers." + std::to_string(l) + ".self_attn.core_attention.indexer";
      if (fi_st.find(ip + ".linear_gate.weight") && fi_st.find(ip + ".flashindexer_bias")) {
        w.layers[l].dsa.fi_gate_bf16 = load_raw_buf(ctx, fi_st, ip + ".linear_gate.weight", bytes);
        w.layers[l].dsa.fi_bias_bf16 = load_raw_buf(ctx, fi_st, ip + ".flashindexer_bias", bytes);
        ++fi_loaded;
      }
    }
    if (fi_loaded > 0) {
      std::printf("[Ernie55Weights] Loaded FlashIndexer top-8 gate for %d DSA layers\n", fi_loaded);
    }
  }

  w.total_gpu_bytes = bytes;
  w.load_seconds = std::chrono::duration<double>(t1 - t0).count();
  std::printf("[Ernie55Weights] Loaded %d/%d layers (%.2f GiB GPU-visible) in %.2f s (%.2f GiB/s)\n",
              nlayers, Ernie55Config::NUM_LAYERS,
              static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0),
              w.load_seconds,
              (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) / std::max(1e-6, w.load_seconds));
  return w;
}


Ernie55DraftWeights Ernie55DraftWeights::load(const HrxContext& ctx,
                                              const std::string& draft_dir,
                                              const Ernie55LoadOptions& opts) {
  auto t0 = std::chrono::steady_clock::now();
  auto st = ShardedSafetensors::open(draft_dir);

  Ernie55DraftWeights dw;
  uint64_t bytes = 0;

  dw.feature_proj = load_raw_buf(ctx, st, "model.mtp.feature_projection.weight", bytes);
  dw.feature_norm = load_raw_buf(ctx, st, "model.mtp.feature_norm.weight", bytes);
  dw.final_norm   = load_raw_buf(ctx, st, "model.mtp.norm.weight", bytes);
  if (const auto* cm = st.find("model.mtp.confidence_head.projection.weight")) {
    constexpr size_t CDIM = Ernie55Config::HIDDEN_SIZE + 256;
    if (cm->nbytes == CDIM * 2) {
      std::vector<uint16_t> ctmp(CDIM);
      st.read_tensor(*cm, ctmp.data(), CDIM * 2);
      dw.conf_head_w.resize(CDIM);
      for (size_t i = 0; i < CDIM; ++i) dw.conf_head_w[i] = bf16_to_f32(ctmp[i]);
    }
  }

  // Transpose hc_head_fn F32 [16384, 4] -> [4, 16384]
  {
    std::vector<float> tmp(16384ULL * 4ULL);
    st.read_tensor(*req_tensor_p(st, "model.mtp.mhc_contract.hc_head_fn"), tmp.data(), tmp.size() * 4);
    dw.hc_head_fn_f32 = ctx.alloc_buffer(tmp.size() * 4, true, false);
    auto* dst = static_cast<float*>(dw.hc_head_fn_f32.host_ptr());
    for (size_t c = 0; c < 16384; ++c) {
      for (size_t r = 0; r < 4; ++r) dst[r * 16384 + c] = tmp[c * 4 + r];
    }
    bytes += tmp.size() * 4;
  }
  dw.hc_head_base_f32  = load_raw_buf(ctx, st, "model.mtp.mhc_contract.hc_head_base", bytes);
  dw.hc_head_scale_f32 = load_raw_buf(ctx, st, "model.mtp.mhc_contract.hc_head_scale", bytes);

  // Transpose markov_w1 BF16 [256, 201216] -> [201216, 256] for coalesced 512B token lookup!
  {
    constexpr size_t R = 256, V = Ernie55Config::VOCAB_SIZE;
    std::vector<uint16_t> tmp(R * V);
    st.read_tensor(*req_tensor_p(st, "model.mtp.markov_head.markov_w1.weight"), tmp.data(), tmp.size() * 2);
    dw.markov_w1_t = ctx.alloc_buffer(V * R * 2, true, false);
    auto* dst = static_cast<uint16_t*>(dw.markov_w1_t.host_ptr());
    for (size_t r = 0; r < R; ++r) {
      const uint16_t* src_r = tmp.data() + r * V;
      for (size_t v = 0; v < V; ++v) dst[v * R + r] = src_r[v];
    }
    bytes += V * R * 2;
  }
  // Pack markov_w2 BF16 [201216, 256] -> g=32 symmetric INT4 (28.98 MiB total, fits 100% in 32 MiB MALL!)
  {
    constexpr size_t V = Ernie55Config::VOCAB_SIZE, R = 256;
    std::vector<uint16_t> tmp(V * R);
    st.read_tensor(*req_tensor_p(st, "model.mtp.markov_head.markov_w2.weight"), tmp.data(), tmp.size() * 2);
    dw.markov_w2_q4 = ctx.alloc_buffer(V * 32 * 4, true, false);
    dw.markov_w2_sc = ctx.alloc_buffer(V * 8 * 2, true, false);
    auto* qp = static_cast<uint32_t*>(dw.markov_w2_q4.host_ptr());
    auto* sp = static_cast<uint16_t*>(dw.markov_w2_sc.host_ptr());
    const int nt = std::max(1, std::min(opts.io_threads, 16));
    std::vector<std::thread> workers;
    for (int ti = 0; ti < nt; ++ti) {
      workers.emplace_back([&, ti]() {
        size_t v0 = (V * ti) / nt, v1 = (V * (ti + 1)) / nt;
        for (size_t v = v0; v < v1; ++v) {
          const uint16_t* row = tmp.data() + v * R;
          uint32_t* qrow = qp + v * 32;
          uint16_t* srow = sp + v * 8;
          for (int g = 0; g < 8; ++g) {
            float amax = 0.0f;
            float vals[32];
            for (int k = 0; k < 32; ++k) {
              vals[k] = bf16_to_f32(row[g * 32 + k]);
              amax = std::max(amax, std::fabs(vals[k]));
            }
            float sc = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
            uint16_t sc_h = f32_to_f16_rne(sc);
            srow[g] = sc_h;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int l = 0; l < 4; ++l) {
              uint32_t pk = 0;
              for (int j = 0; j < 8; ++j) {
                int q = static_cast<int>(std::lrintf(vals[l * 8 + j] * inv));
                if (q < -7) q = -7;
                if (q > 7) q = 7;
                pk |= (static_cast<uint32_t>(q + 8) & 15u) << (4 * j);
              }
              qrow[g * 4 + l] = pk;
            }
          }
        }
      });
    }
    for (auto& th : workers) th.join();
    bytes += V * (32 * 4 + 8 * 2);
  }

  constexpr int NUM_DRAFT_LAYERS = 3;
  dw.layers.resize(NUM_DRAFT_LAYERS);
  for (int d = 0; d < NUM_DRAFT_LAYERS; ++d) {
    auto& L = dw.layers[d];
    L.layer_idx = d;
    L.is_dsa = false;
    L.is_dense_mlp = false;
    const std::string pfx = "model.mtp." + std::to_string(d);

    L.input_norm     = load_raw_buf(ctx, st, pfx + ".input_layernorm.weight", bytes);
    L.post_attn_norm = load_raw_buf(ctx, st, pfx + ".post_attention_layernorm.weight", bytes);
    L.hc_attn = load_mhc(ctx, st, pfx + ".self_attention_hyper_connection", bytes);
    L.hc_ffn  = load_mhc(ctx, st, pfx + ".mlp_hyper_connection", bytes);

    // SWA-only HCA attention (no compressor)
    const std::string ap = pfx + ".self_attn";
    L.hca.q_down  = load_htr_linear(ctx, st, ap + ".linear_q_down_proj", 1024, 4096, 5, bytes, opts.repack_b128);
    L.hca.kv_proj = load_htr_linear(ctx, st, ap + ".linear_kv_proj", 512, 4096, 5, bytes, opts.repack_b128);
    L.hca.q_up    = load_htr_linear(ctx, st, ap + ".linear_q_up_proj", 32768, 1024, 5, bytes, opts.repack_b128);
    L.hca.o_gate  = load_htr_linear(ctx, st, ap + ".gate_proj", 8192, 1024, 5, bytes, opts.repack_b128);
    L.hca.wo_b    = load_htr_linear(ctx, st, ap + ".o_proj", 4096, 8192, 5, bytes, opts.repack_b128);

    const size_t qw_g = 64ULL * 256ULL * 40ULL * 4ULL;
    const size_t sc_g = 1024ULL * 2ULL;
    const size_t su_g = 512ULL;
    const size_t sv_g = 128ULL;
    L.hca.woa_qw     = ctx.alloc_buffer(8 * qw_g, true, false);
    L.hca.woa_scales = ctx.alloc_buffer(8 * sc_g, true, false);
    L.hca.woa_su     = ctx.alloc_buffer(8 * su_g, true, false);
    L.hca.woa_sv     = ctx.alloc_buffer(8 * sv_g, true, false);
    for (int g = 0; g < 8; ++g) {
      std::string gp = ap + ".linear_o_group_proj.g" + std::to_string(g);
      if (opts.repack_b128) {
        std::vector<uint32_t> tmp(qw_g / 4);
        st.read_tensor(*req_tensor_p(st, gp + ".htr_qweight"), tmp.data(), qw_g);
        repack_k5_to_w32soa_b128(tmp.data(),
            reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(L.hca.woa_qw.host_ptr()) + g * qw_g),
            64, 256);
      } else {
        st.read_tensor(*req_tensor_p(st, gp + ".htr_qweight"),
                       static_cast<uint8_t*>(L.hca.woa_qw.host_ptr()) + g * qw_g, qw_g);
      }
      st.read_tensor(*req_tensor_p(st, gp + ".htr_scales"),
                     static_cast<uint8_t*>(L.hca.woa_scales.host_ptr()) + g * sc_g, sc_g);
      st.read_tensor(*req_tensor_p(st, gp + ".htr_su"),
                     static_cast<uint8_t*>(L.hca.woa_su.host_ptr()) + g * su_g, su_g);
      st.read_tensor(*req_tensor_p(st, gp + ".htr_sv"),
                     static_cast<uint8_t*>(L.hca.woa_sv.host_ptr()) + g * sv_g, sv_g);
    }
    bytes += 8 * (qw_g + sc_g + su_g + sv_g);

    L.hca.q_norm     = load_raw_buf(ctx, st, ap + ".q_layernorm.weight", bytes);
    L.hca.kv_norm    = load_raw_buf(ctx, st, ap + ".kv_layernorm.weight", bytes);
    L.hca.attn_sink  = load_raw_buf(ctx, st, ap + ".core_attention.attn_sink", bytes);
    L.hca.vha_m_bf16 = fold_vha_bf16(ctx, st, ap, bytes);

    // K=2 MoE block
    const std::string mp = pfx + ".block_sparse_moe";
    L.moe.expert_K = 2;
    {
      std::vector<float> tmp(512ULL * 4096ULL);
      L.moe.gate_bf16 = ctx.alloc_buffer(1024ULL * 4096ULL * 2ULL, true, false);
      auto* dst = static_cast<uint16_t*>(L.moe.gate_bf16.host_ptr());
      for (int half = 0; half < 2; ++half) {
        std::string gk = mp + (half == 0 ? ".gate.weight" : ".gate.weight_1");
        st.read_tensor(*req_tensor_p(st, gk), tmp.data(), tmp.size() * 4);
        uint16_t* out = dst + half * 512ULL * 4096ULL;
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = f32_to_bf16_rne(tmp[i]);
      }
      bytes += 1024ULL * 4096ULL * 2ULL;
    }
    L.moe.e_bias_f32       = load_raw_buf(ctx, st, mp + ".e_score_correction_bias", bytes);
    L.moe.routed_scale_f32 = load_raw_buf(ctx, st, mp + ".gate.routed_scaling_factor_param", bytes);
    L.moe.fc1_latent       = load_htr_linear(ctx, st, mp + ".fc1_latent_proj", 2048, 4096, 5, bytes, opts.repack_b128);
    L.moe.latent_norm      = load_raw_buf(ctx, st, mp + ".latent_norm.weight", bytes);
    L.moe.fc2_latent       = load_htr_linear(ctx, st, mp + ".fc2_latent_proj", 4096, 2048, 5, bytes, opts.repack_b128);
    L.moe.sh_w1            = load_htr_linear(ctx, st, mp + ".shared_experts.w1", 2048, 4096, 5, bytes, opts.repack_b128);
    L.moe.sh_w3            = load_htr_linear(ctx, st, mp + ".shared_experts.w3", 2048, 4096, 5, bytes, opts.repack_b128);
    L.moe.sh_w2            = load_htr_linear(ctx, st, mp + ".shared_experts.w2", 4096, 2048, 5, bytes, opts.repack_b128);

    if (opts.load_experts) {
      constexpr int E = Ernie55Config::NUM_ROUTED_EXPERTS;
      const size_t qw_e = 128ULL * 128ULL * 16ULL * 4ULL;  // K=2: 1,048,576 B (1.0 MiB)
      const size_t sc_e = 2048ULL * 2ULL;
      const size_t su_e = 256ULL;
      L.moe.w1_qw = ctx.alloc_buffer(E * qw_e, true, false);
      L.moe.w3_qw = ctx.alloc_buffer(E * qw_e, true, false);
      L.moe.w2_qw = ctx.alloc_buffer(E * qw_e, true, false);
      L.moe.w1_sc = ctx.alloc_buffer(E * sc_e, true, false);
      L.moe.w3_sc = ctx.alloc_buffer(E * sc_e, true, false);
      L.moe.w2_sc = ctx.alloc_buffer(E * sc_e, true, false);
      L.moe.w1_su = ctx.alloc_buffer(E * su_e, true, false);
      L.moe.w3_su = ctx.alloc_buffer(E * su_e, true, false);
      L.moe.w2_su = ctx.alloc_buffer(E * su_e, true, false);
      L.moe.w1_sv = ctx.alloc_buffer(E * su_e, true, false);
      L.moe.w3_sv = ctx.alloc_buffer(E * su_e, true, false);
      L.moe.w2_sv = ctx.alloc_buffer(E * su_e, true, false);

      std::atomic<int> next_e{0};
      const int nt = std::max(1, std::min(opts.io_threads, 16));
      std::vector<std::thread> workers;
      workers.reserve(nt);
      for (int ti = 0; ti < nt; ++ti) {
        workers.emplace_back([&]() {
          while (true) {
            int e = next_e.fetch_add(1);
            if (e >= E) break;
            const std::string ep = mp + ".experts." + std::to_string(e);
            auto rd = [&](const char* role, HrxBuffer& q, HrxBuffer& s, HrxBuffer& u, HrxBuffer& v) {
              std::string rp = ep + "." + role;
              if (opts.repack_b128) {
                std::vector<uint32_t> tmp(qw_e / 4);
                st.read_tensor(*req_tensor_p(st, rp + ".htr_qweight"), tmp.data(), qw_e);
                repack_k2_to_w32soa_b128(tmp.data(),
                    reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q.host_ptr()) + e * qw_e),
                    1, 128, 128);
              } else {
                st.read_tensor(*req_tensor_p(st, rp + ".htr_qweight"),
                               static_cast<uint8_t*>(q.host_ptr()) + e * qw_e, qw_e);
              }
              st.read_tensor(*req_tensor_p(st, rp + ".htr_scales"),
                             static_cast<uint8_t*>(s.host_ptr()) + e * sc_e, sc_e);
              st.read_tensor(*req_tensor_p(st, rp + ".htr_su"),
                             static_cast<uint8_t*>(u.host_ptr()) + e * su_e, su_e);
              st.read_tensor(*req_tensor_p(st, rp + ".htr_sv"),
                             static_cast<uint8_t*>(v.host_ptr()) + e * su_e, su_e);
            };
            rd("w1", L.moe.w1_qw, L.moe.w1_sc, L.moe.w1_su, L.moe.w1_sv);
            rd("w3", L.moe.w3_qw, L.moe.w3_sc, L.moe.w3_su, L.moe.w3_sv);
            rd("w2", L.moe.w2_qw, L.moe.w2_sc, L.moe.w2_su, L.moe.w2_sv);
          }
        });
      }
      for (auto& th : workers) th.join();
      bytes += 3ULL * E * (qw_e + sc_e + 2 * su_e);
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  dw.total_gpu_bytes = bytes;
  dw.load_seconds = std::chrono::duration<double>(t1 - t0).count();
  dw.loaded = true;
  std::printf("[Ernie55DraftWeights] Loaded 3L DSpark K=2 draft (%.2f GiB GPU-visible) in %.2f s (%.2f GiB/s)\n",
              static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0),
              dw.load_seconds,
              (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) / std::max(1e-6, dw.load_seconds));
  return dw;
}

}  // namespace htr
