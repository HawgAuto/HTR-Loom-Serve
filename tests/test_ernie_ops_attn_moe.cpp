#include "hrx_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

static uint16_t f32_to_bf16(float f) {
  uint32_t u = 0; std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0; std::memcpy(&f, &u, 4);
  return f;
}
static uint32_t f32_bits(float f) {
  uint32_t u = 0; std::memcpy(&u, &f, 4); return u;
}

int main() {
  std::printf("=== Milestone 3B: ERNIE-5.5 Attention/MoE/LM-Head .loom Kernels Parity Test ===\n");
  using namespace htr;
  auto ctx = HrxContext::create({.enable_npu = false});
  auto mod = ctx.load_hsaco("build/ernie_ops_attn_moe.hsaco");
  std::printf("Exports:");
  for (const auto& e : mod.list_exports()) std::printf(" %s", e.c_str());
  std::printf("\n");

  // 1) vha_mix_bf16 (T=3, H=64, D=512)
  {
    constexpr uint32_t T = 3, H = 64, D = 512;
    auto bm = ctx.alloc_buffer(H * H * 2, true);
    auto bo = ctx.alloc_buffer(T * H * D * 2, true);
    auto bout = ctx.alloc_buffer(T * H * D * 2, true);
    auto* mp = static_cast<uint16_t*>(bm.host_ptr());
    auto* op = static_cast<uint16_t*>(bo.host_ptr());
    for (uint32_t h = 0; h < H; ++h)
      for (uint32_t k = 0; k < H; ++k)
        mp[h * H + k] = f32_to_bf16((h == k ? 1.0f : 0.0f) + 0.05f * std::sin(0.11f * (h * H + k)));
    for (uint32_t i = 0; i < T * H * D; ++i)
      op[i] = f32_to_bf16(std::cos(0.017f * i) * 1.5f);
    int32_t d_bytes = D * 2;
    hrx_buffer_ref_t refs[3] = {bm.ref(), bo.ref(), bout.ref()};
    ctx.dispatch(mod, "vha_mix_bf16", D / 64, 8, T, refs, 3, &d_bytes, 4);
    ctx.sync();
    const auto* got = static_cast<const uint16_t*>(bout.host_ptr());
    float max_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t d = 0; d < D; ++d) {
          float acc = 0.0f;
          for (uint32_t k = 0; k < H; ++k)
            acc += bf16_to_f32(mp[h * H + k]) * bf16_to_f32(op[(t * H + k) * D + d]);
          float err = std::fabs(acc - bf16_to_f32(got[(t * H + h) * D + d]));
          max_err = std::max(max_err, err);
        }
      }
    }
    std::printf("[vha_mix_bf16  ] max_err=%.3e -> %s\n", max_err, max_err < 3e-2f ? "PASS" : "FAIL");
    if (max_err >= 3e-2f) return 1;
  }

  // 2) rope_neox64_bf16 (fwd + inv round-trip) & rope_gptj64_bf16
  {
    constexpr uint32_t T = 4, H = 64, HD = 512, ROPE_OFF = 448, MAXP = 64;
    auto bcs = ctx.alloc_buffer(MAXP * 32 * 2 * 4, true);
    auto bpos = ctx.alloc_buffer(T * 4, true);
    auto* csp = static_cast<float*>(bcs.host_ptr());
    auto* posp = static_cast<int32_t*>(bpos.host_ptr());
    for (uint32_t p = 0; p < MAXP; ++p) {
      for (uint32_t i = 0; i < 32; ++i) {
        double freq = std::pow(8000000.0, -2.0 * i / 64.0);
        double ang = p * freq;
        csp[p * 64 + 2 * i] = static_cast<float>(std::cos(ang));
        csp[p * 64 + 2 * i + 1] = static_cast<float>(std::sin(ang));
      }
    }
    posp[0] = 0; posp[1] = 7; posp[2] = 31; posp[3] = 59;

    // NeoX test
    auto bx = ctx.alloc_buffer(T * H * HD * 2, true);
    std::vector<uint16_t> orig(T * H * HD);
    for (size_t i = 0; i < orig.size(); ++i) orig[i] = f32_to_bf16(std::sin(0.031f * i) * 2.0f);
    std::memcpy(bx.host_ptr(), orig.data(), orig.size() * 2);
    struct { int32_t tok_s, head_s, roff, sm; } args{HD * H * 2, HD * 2, ROPE_OFF * 2, 0};
    hrx_buffer_ref_t refs[3] = {bx.ref(), bpos.ref(), bcs.ref()};
    ctx.dispatch(mod, "rope_neox64_bf16", H, T, 1, refs, 3, &args, sizeof(args));
    ctx.sync();
    const auto* got = static_cast<const uint16_t*>(bx.host_ptr());
    float max_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      int p = posp[t];
      for (uint32_t h = 0; h < H; ++h) {
        size_t base = (t * H + h) * HD + ROPE_OFF;
        for (uint32_t i = 0; i < 32; ++i) {
          float c = csp[p * 64 + 2 * i], s = csp[p * 64 + 2 * i + 1];
          float x0 = bf16_to_f32(orig[base + i]), x1 = bf16_to_f32(orig[base + 32 + i]);
          float r0 = x0 * c - x1 * s;
          float r1 = x1 * c + x0 * s;
          max_err = std::max(max_err, std::fabs(r0 - bf16_to_f32(got[base + i])));
          max_err = std::max(max_err, std::fabs(r1 - bf16_to_f32(got[base + 32 + i])));
        }
      }
    }
    std::printf("[rope_neox64   ] max_err=%.3e -> %s\n", max_err, max_err < 2e-2f ? "PASS" : "FAIL");
    if (max_err >= 2e-2f) return 1;

    // GPT-J test (DSA: HD=256, ROPE_OFF=192)
    constexpr uint32_t HD2 = 256, ROFF2 = 192;
    auto bx2 = ctx.alloc_buffer(T * H * HD2 * 2, true);
    std::vector<uint16_t> orig2(T * H * HD2);
    for (size_t i = 0; i < orig2.size(); ++i) orig2[i] = f32_to_bf16(std::cos(0.027f * i) * 2.0f);
    std::memcpy(bx2.host_ptr(), orig2.data(), orig2.size() * 2);
    struct { int32_t tok_s, head_s, roff, sm; } args2{HD2 * H * 2, HD2 * 2, ROFF2 * 2, 0};
    hrx_buffer_ref_t refs2[3] = {bx2.ref(), bpos.ref(), bcs.ref()};
    ctx.dispatch(mod, "rope_gptj64_bf16", H, T, 1, refs2, 3, &args2, sizeof(args2));
    ctx.sync();
    const auto* got2 = static_cast<const uint16_t*>(bx2.host_ptr());
    float max_err2 = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      int p = posp[t];
      for (uint32_t h = 0; h < H; ++h) {
        size_t base = (t * H + h) * HD2 + ROFF2;
        for (uint32_t i = 0; i < 32; ++i) {
          float c = csp[p * 64 + 2 * i], s = csp[p * 64 + 2 * i + 1];
          float x0 = bf16_to_f32(orig2[base + 2 * i]), x1 = bf16_to_f32(orig2[base + 2 * i + 1]);
          float r0 = x0 * c - x1 * s;
          float r1 = x1 * c + x0 * s;
          max_err2 = std::max(max_err2, std::fabs(r0 - bf16_to_f32(got2[base + 2 * i])));
          max_err2 = std::max(max_err2, std::fabs(r1 - bf16_to_f32(got2[base + 2 * i + 1])));
        }
      }
    }
    std::printf("[rope_gptj64   ] max_err=%.3e -> %s\n", max_err2, max_err2 < 2e-2f ? "PASS" : "FAIL");
    if (max_err2 >= 2e-2f) return 1;
  }

  // 3) bf16_gemv_f32 (router shape T=4, M=1024, K=4096) & bf16_gemv_bf16 (kv_a shape T=4, M=576, K=4096)
  {
    constexpr uint32_t T = 4, M = 1024, K = 4096;
    auto bx = ctx.alloc_buffer(T * K * 2, true);
    auto bw = ctx.alloc_buffer(M * K * 2, true);
    auto bo_f = ctx.alloc_buffer(T * M * 4, true);
    auto bo_b = ctx.alloc_buffer(T * M * 2, true);
    auto* xp = static_cast<uint16_t*>(bx.host_ptr());
    auto* wp = static_cast<uint16_t*>(bw.host_ptr());
    for (uint32_t i = 0; i < T * K; ++i) xp[i] = f32_to_bf16(std::sin(0.013f * i) * 0.25f);
    for (uint32_t i = 0; i < M * K; ++i) wp[i] = f32_to_bf16(std::cos(0.007f * i) * 0.25f);
    struct { int32_t m_dim, k_bytes; } gargs{M, K * 2};
    hrx_buffer_ref_t rf[3] = {bx.ref(), bw.ref(), bo_f.ref()};
    hrx_buffer_ref_t rb[3] = {bx.ref(), bw.ref(), bo_b.ref()};
    ctx.dispatch(mod, "bf16_gemv_f32", M / 8, T, 1, rf, 3, &gargs, sizeof(gargs));
    ctx.dispatch(mod, "bf16_gemv_bf16", M / 8, T, 1, rb, 3, &gargs, sizeof(gargs));
    ctx.sync();
    const auto* of = static_cast<const float*>(bo_f.host_ptr());
    const auto* ob = static_cast<const uint16_t*>(bo_b.host_ptr());
    float ef = 0.0f, eb = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t m = 0; m < M; m += 17) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k)
          acc += double(bf16_to_f32(xp[t * K + k])) * double(bf16_to_f32(wp[m * K + k]));
        ef = std::max(ef, std::fabs(float(acc) - of[t * M + m]));
        eb = std::max(eb, std::fabs(float(acc) - bf16_to_f32(ob[t * M + m])));
      }
    }
    std::printf("[bf16_gemv_f32 ] max_err=%.3e -> %s\n", ef, ef < 1e-2f ? "PASS" : "FAIL");
    std::printf("[bf16_gemv_bf16] max_err=%.3e -> %s\n", eb, eb < 2e-1f ? "PASS" : "FAIL");
    if (ef >= 1e-2f || eb >= 2e-1f) return 1;
  }

  // 4) router_split_sigmoid_topk10 (T=8, E=512, topk=10)
  {
    constexpr uint32_t T = 8, E = 512, TOPK = 10;
    auto bl = ctx.alloc_buffer(T * 2 * E * 4, true);
    auto bb = ctx.alloc_buffer(E * 4, true);
    auto bs = ctx.alloc_buffer(E * 4, true);
    auto bi = ctx.alloc_buffer(T * TOPK * 4, true);
    auto bw = ctx.alloc_buffer(T * TOPK * 4, true);
    auto* lp = static_cast<float*>(bl.host_ptr());
    auto* bp = static_cast<float*>(bb.host_ptr());
    auto* sp = static_cast<float*>(bs.host_ptr());
    for (uint32_t i = 0; i < T * 2 * E; ++i) lp[i] = std::sin(0.173f * i) * 3.0f;
    for (uint32_t e = 0; e < E; ++e) {
      bp[e] = std::cos(0.091f * e) * 0.25f;
      sp[e] = 2.5f + 0.5f * std::sin(0.05f * e);
    }
    hrx_buffer_ref_t refs[5] = {bl.ref(), bb.ref(), bs.ref(), bi.ref(), bw.ref()};
    ctx.dispatch(mod, "router_split_sigmoid_topk10", T, 1, 1, refs, 5);
    ctx.sync();
    const auto* gids = static_cast<const int32_t*>(bi.host_ptr());
    const auto* gw = static_cast<const float*>(bw.host_ptr());
    int id_mm = 0;
    float w_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      std::vector<float> sc(E), ky(E);
      for (uint32_t e = 0; e < E; ++e) {
        float l0 = lp[t * 2 * E + e], l1 = lp[t * 2 * E + E + e];
        sc[e] = 1.0f / (1.0f + std::exp(-l0)) + 1.0f / (1.0f + std::exp(-l1));
        ky[e] = sc[e] + bp[e];
      }
      std::vector<int> ord(E);
      std::iota(ord.begin(), ord.end(), 0);
      std::partial_sort(ord.begin(), ord.begin() + TOPK, ord.end(),
                        [&](int a, int b) { return ky[a] > ky[b]; });
      float ssum = 0.0f;
      for (uint32_t r = 0; r < TOPK; ++r) ssum += sc[ord[r]];
      for (uint32_t r = 0; r < TOPK; ++r) {
        if (gids[t * TOPK + r] != ord[r]) ++id_mm;
        float refw = (sc[ord[r]] / std::max(ssum, 1e-20f)) * sp[ord[r]];
        w_err = std::max(w_err, std::fabs(refw - gw[t * TOPK + r]));
      }
    }
    std::printf("[router_topk10 ] id_mismatches=%d w_err=%.3e -> %s\n",
                id_mm, w_err, (id_mm == 0 && w_err < 1e-5f) ? "PASS" : "FAIL");
    if (id_mm != 0 || w_err >= 1e-5f) return 1;
  }

  // 5) multimax_f32 (T=2, V=201216)
  {
    constexpr uint32_t T = 2, V = 201216;
    auto bl = ctx.alloc_buffer(T * V * 4, true);
    auto br = ctx.alloc_buffer(4 * 4, true);
    auto bt = ctx.alloc_buffer(4 * 4, true);
    auto* lp = static_cast<float*>(bl.host_ptr());
    auto* rp = static_cast<float*>(br.host_ptr());
    auto* tp = static_cast<float*>(bt.host_ptr());
    rp[0] = -2.0f; rp[1] = 2.0f; rp[2] = -5.0f; rp[3] = 5.0f;
    tp[0] = 0.25f; tp[1] = -0.15f; tp[2] = 0.05f; tp[3] = -0.02f;
    std::vector<float> orig(T * V);
    for (uint32_t i = 0; i < T * V; ++i) {
      orig[i] = std::sin(0.011f * i) * 8.0f;
      lp[i] = orig[i];
    }
    int32_t v_bytes = V * 4;
    hrx_buffer_ref_t refs[3] = {bl.ref(), br.ref(), bt.ref()};
    ctx.dispatch(mod, "multimax_f32", V / 256, T, 1, refs, 3, &v_bytes, 4);
    ctx.sync();
    float max_err = 0.0f;
    for (uint32_t i = 0; i < T * V; ++i) {
      float x = orig[i];
      float a = std::max(0.0f, rp[0] - x), b = std::max(0.0f, x - rp[1]);
      float c = std::max(0.0f, rp[2] - x), d = std::max(0.0f, x - rp[3]);
      float ref = x + tp[0] * a + tp[1] * b + tp[2] * c * c + tp[3] * d * d;
      max_err = std::max(max_err, std::fabs(ref - lp[i]));
    }
    std::printf("[multimax_f32  ] max_err=%.3e -> %s\n", max_err, max_err < 1e-5f ? "PASS" : "FAIL");
    if (max_err >= 1e-5f) return 1;
  }

  // 6) hc_head_contract_bf16 (T=4, 4 streams x 4096)
  {
    constexpr uint32_t T = 4, H = 4096;
    auto bres = ctx.alloc_buffer(T * 4 * H * 2, true);
    auto blg = ctx.alloc_buffer(T * 4 * 4, true);
    auto bss = ctx.alloc_buffer(T * 4, true);
    auto bsc = ctx.alloc_buffer(4, true);
    auto bbs = ctx.alloc_buffer(4 * 4, true);
    auto bout = ctx.alloc_buffer(T * H * 2, true);
    auto* resp = static_cast<uint16_t*>(bres.host_ptr());
    auto* lgp = static_cast<float*>(blg.host_ptr());
    auto* ssp = static_cast<float*>(bss.host_ptr());
    auto* scp = static_cast<float*>(bsc.host_ptr());
    auto* bsp = static_cast<float*>(bbs.host_ptr());
    *scp = 0.35f;
    for (int m = 0; m < 4; ++m) bsp[m] = -0.2f + 0.15f * m;
    for (uint32_t t = 0; t < T; ++t) {
      double ss = 0.0;
      for (uint32_t i = 0; i < 4 * H; ++i) {
        float v = std::sin(0.019f * (t * 4 * H + i)) * 1.5f;
        uint16_t bv = f32_to_bf16(v);
        resp[t * 4 * H + i] = bv;
        float fv = bf16_to_f32(bv);
        ss += double(fv) * double(fv);
      }
      ssp[t] = static_cast<float>(ss);
      for (int m = 0; m < 4; ++m) lgp[t * 4 + m] = std::cos(0.37f * (t * 4 + m)) * 2.0f;
    }
    struct { uint32_t rms_eps, hc_eps; } hargs{f32_bits(1e-6f), f32_bits(1e-6f)};
    hrx_buffer_ref_t refs[6] = {bres.ref(), blg.ref(), bss.ref(), bsc.ref(), bbs.ref(), bout.ref()};
    ctx.dispatch(mod, "hc_head_contract_bf16", T, 1, 1, refs, 6, &hargs, sizeof(hargs));
    ctx.sync();
    const auto* got = static_cast<const uint16_t*>(bout.host_ptr());
    float max_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      float inv_rms = 1.0f / std::sqrt(ssp[t] / 16384.0f + 1e-6f);
      float w[4];
      for (int m = 0; m < 4; ++m) {
        float z = lgp[t * 4 + m] * inv_rms * (*scp) + bsp[m];
        w[m] = 1.0f / (1.0f + std::exp(-z)) + 1e-6f;
      }
      for (uint32_t h = 0; h < H; ++h) {
        float acc = 0.0f;
        for (int m = 0; m < 4; ++m) acc += w[m] * bf16_to_f32(resp[(t * 4 + m) * H + h]);
        max_err = std::max(max_err, std::fabs(acc - bf16_to_f32(got[t * H + h])));
      }
    }
    std::printf("[hc_head_contr ] max_err=%.3e -> %s\n", max_err, max_err < 3e-2f ? "PASS" : "FAIL");
    if (max_err >= 3e-2f) return 1;
  }

  std::printf("=== ALL MILESTONE 3B ATTENTION/MOE/LM-HEAD KERNELS PASSED ===\n");
  return 0;
}
