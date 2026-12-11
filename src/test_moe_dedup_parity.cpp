#include "paths.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "hrx_ctx.hpp"

using namespace htr;

static uint16_t f32_to_bf16(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

int main() {
  HrxContext ctx = HrxContext::create();
  HrxModule mod_orig  = ctx.load_hsaco(htr::kernel_dir() + "/htr_k3_k2_moe_prod.hsaco");
  HrxModule mod_dedup = ctx.load_hsaco(htr::kernel_dir() + "/ernie_ops_moe_dedup.hsaco");
  std::mt19937 rng(99);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

  const int E = 64, M = 2048, N = 2048, TOPK = 10;
  for (int K : {3, 2}) {
    const size_t qw_e = 128ULL * 128ULL * (8ULL * K) * 4ULL;
    HrxBuffer qw = ctx.alloc_buffer(E * qw_e);
    HrxBuffer sc = ctx.alloc_buffer(E * M * 2);
    HrxBuffer su = ctx.alloc_buffer(E * (N / 8));
    HrxBuffer sv = ctx.alloc_buffer(E * (M / 8));
    auto* qp = static_cast<uint32_t*>(qw.host_ptr());
    for (size_t i = 0; i < (E * qw_e) / 4; ++i) qp[i] = rng();
    auto* sp = static_cast<uint16_t*>(sc.host_ptr());
    for (int i = 0; i < E * M; ++i) sp[i] = 0x3400;
    auto* sup = static_cast<uint8_t*>(su.host_ptr());
    for (int i = 0; i < E * (N / 8); ++i) sup[i] = static_cast<uint8_t>(rng());
    auto* svp = static_cast<uint8_t*>(sv.host_ptr());
    for (int i = 0; i < E * (M / 8); ++i) svp[i] = static_cast<uint8_t>(rng());

    for (int T : {6, 24}) {
      const int nslots = T * TOPK;
      HrxBuffer eids = ctx.alloc_buffer(nslots * 4);
      auto* ep = static_cast<int32_t*>(eids.host_ptr());
      // Create realistic overlap (1..6 tokens per expert, exercising chunking > 4 too!)
      std::uniform_int_distribution<int> edist(0, (T == 6) ? 24 : 55);
      for (int i = 0; i < nslots; ++i) ep[i] = edist(rng);

      HrxBuffer grp_e = ctx.alloc_buffer(nslots * 4);
      HrxBuffer grp_off = ctx.alloc_buffer(nslots * 4);
      HrxBuffer grp_cnt = ctx.alloc_buffer(nslots * 4);
      HrxBuffer s_sl = ctx.alloc_buffer(nslots * 4);
      HrxBuffer s_tk = ctx.alloc_buffer(nslots * 4);
      HrxBuffer ng = ctx.alloc_buffer(16);

      struct { int32_t T_d, topk; } pargs{T, TOPK};
      hrx_buffer_ref_t prefs[7] = {eids.ref(), grp_e.ref(), grp_off.ref(), grp_cnt.ref(), s_sl.ref(), s_tk.ref(), ng.ref()};
      ctx.dispatch(mod_dedup, "moe_plan_bucket4_gpu", 1, 1, 1, prefs, 7, &pargs, sizeof(pargs));
      ctx.sync();
      int num_g = static_cast<const int32_t*>(ng.host_ptr())[0];

      for (int ips : {0, 1}) {
        const int x_rows = ips ? nslots : T;
        HrxBuffer x = ctx.alloc_buffer(size_t(x_rows) * N * 2);
        auto* xp = static_cast<uint16_t*>(x.host_ptr());
        for (int i = 0; i < x_rows * N; ++i) xp[i] = f32_to_bf16(dist(rng));
        HrxBuffer y_ref = ctx.alloc_buffer(size_t(nslots) * M * 2);
        HrxBuffer y_new = ctx.alloc_buffer(size_t(nslots) * M * 2);
        std::memset(y_ref.host_ptr(), 0, size_t(nslots) * M * 2);
        std::memset(y_new.host_ptr(), 0, size_t(nslots) * M * 2);

        const char* k_orig  = (K == 3) ? "htr_k3_moe_gemv_w32soa4_bf16" : "htr_k2_moe_gemv_w32soa4_bf16";
        const char* k_dedup = (K == 3) ? "htr_k3_moe_gemv_dedup4_w32soa4_bf16" : "htr_k2_moe_gemv_dedup4_w32soa4_bf16";

        struct { int32_t M, N, topk, ips; } oa{M, N, TOPK, ips};
        hrx_buffer_ref_t oref[7] = {qw.ref(), x.ref(), eids.ref(), sc.ref(), su.ref(), sv.ref(), y_ref.ref()};
        ctx.dispatch(mod_orig, k_orig, M / 128, T, TOPK, oref, 7, &oa, sizeof(oa));

        struct { int32_t M, N, ips; } da{M, N, ips};
        hrx_buffer_ref_t dref[12] = {qw.ref(), x.ref(), sc.ref(), su.ref(), sv.ref(),
                                     grp_e.ref(), grp_off.ref(), grp_cnt.ref(), s_sl.ref(), s_tk.ref(), ng.ref(), y_new.ref()};
        ctx.dispatch(mod_dedup, k_dedup, M / 128, nslots, 1, dref, 12, &da, sizeof(da));
        ctx.sync();

        const auto* a = static_cast<const uint16_t*>(y_ref.host_ptr());
        const auto* b = static_cast<const uint16_t*>(y_new.host_ptr());
        int mm = 0;
        for (int i = 0; i < nslots * M; ++i) if (a[i] != b[i]) ++mm;

        double u_orig = 0, u_ded = 0;
        if (ips == 0) {
          auto t0 = std::chrono::steady_clock::now();
          for (int it = 0; it < 20; ++it)
            ctx.dispatch(mod_orig, k_orig, M / 128, T, TOPK, oref, 7, &oa, sizeof(oa));
          ctx.sync();
          u_orig = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;

          t0 = std::chrono::steady_clock::now();
          for (int it = 0; it < 20; ++it) {
            ctx.dispatch(mod_dedup, "moe_plan_bucket4_gpu", 1, 1, 1, prefs, 7, &pargs, sizeof(pargs));
            ctx.dispatch(mod_dedup, k_dedup, M / 128, nslots, 1, dref, 12, &da, sizeof(da));
          }
          ctx.sync();
          u_ded = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
        }
        std::printf("[MoE K=%d T=%2d ips=%d G=%2d/%3d] bit_mm=%d %s",
                    K, T, ips, num_g, nslots, mm, mm == 0 ? "PASS (BIT-EXACT!)" : "FAIL");
        if (ips == 0) std::printf(" | orig=%.1f us -> dedup4=%.1f us (%.2fx!)", u_orig, u_ded, u_orig / u_ded);
        std::printf("\n");
        if (mm != 0) return 1;
      }
    }
  }
  return 0;
}
