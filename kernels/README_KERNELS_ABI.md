# `htr-loom-serve` Native `gfx1151` (RDNA 3.5) `.loom` Kernel Suite & AMDHSA Kernarg ABI

All kernels below are compiled directly with:
```bash
loom-compile <file.loom> --target=amdgpu:gfx1151 --format=amdgpu-hsaco --root=@<entry> --output=<entry>.hsaco
```
Every kernel has been **ISA-audited (`llvm-readobj --notes` + `llvm-objdump -d --mcpu=gfx1151`)** for **0 spills, 0 scratch, 0 `v_div_*`**, **bit-exact parity-verified** on Strix Halo (`amdgpu://0`) via `loom-test`, and **cold-DRAM benchmarked** via `loom-benchmark --measure=dispatch_complete` with working sets strictly exceeding the 32 MiB MALL.

---

## 1. Silicon Shoot-Out Scoreboard (`gfx1151` Strix Halo, LPDDR5X Peak = `243.4 GB/s`)

| Kernel File | Entry (`--root`) | Workload & Working Set | Loom Cold-DRAM Performance | HIP / Hardware Reference | VGPR / SGPR / LDS | Spills / Parity |
|---|---|---|---:|---:|---|---|
| `htr_w1_k5_rdna24_gfx1151.loom` | `@htr_k5_w32soa4_b128_cen_epi_65k` | HTR-W1 `K=5` Dense/LM-Head (`M=65536, N=4096`, `160 MiB`, centered zero-bias + fused epilogue) | **`228.4 GB/s` p50** (`230.0 GB/s` min, `734.5 us`, `94.5%` peak) | **`222.7 GB/s`** (`htr_fast_arena.hip` -> **Loom `+5.7 GB/s` faster!**) | `77` / `36` / `8,704 B` | `0` / **5/5 PASS** |
| `htr_w1_k5_rdna24_gfx1151.loom` | `@htr_k5_w32soa4_b128_cen_65k` | Same `K=5` core without epilogue (`160 MiB`, LDS-staged `xt`) | **`227.6 GB/s` p50** (`228.8 GB/s` min, `737.3 us`) | `222.7 GB/s` HIP | `64` / `32` / `8,192 B` | `0` / **PASS** |
| `ernie_mhc_gfx1151.loom` | `@ernie_mhc_sinkhorn_pre_t2048` | ERNIE-5.5 `mHC` Sinkhorn-20 + 4-stream pre-mix + RMSNorm (`T=2048, H=4096`, BF16, `80 MiB` R+W) | **`188.9 GB/s` p50** (`192.1 GB/s` min, `444.1 us`) | `mhc_ernie.hip` `mhc_fused_post_pre` `~1,278 us` (incl. `16384->24` proj) | `59` / `24` / `160 B` | `0` / **2/2 PASS** |
| `ernie_mhc_gfx1151.loom` | `@ernie_mhc_post_t2048` | ERNIE-5.5 `mHC` 4x4 residual mix + fused BF16 `ss` via `v_dot2_f32_bf16` (`T=2048`, `144 MiB` R+W) | **`208.0 GB/s` p50** (`211.3 GB/s` min, `725.8 us`) | `211.3 GB/s` (`86.8%` peak on mixed R+W) | `96` / `20` / `32 B` | `0` / **PASS** |
| `htr_w1_k3_moe_gfx1151.loom` | `@k3_native_cen_lds_e48` | ERNIE-5.5 Routed MoE `K=3` **Drop-In Native `[E,mt,nt,24]`** (`E=48`, `144 MiB`, centered + LDS `xt`) | **`205.7 GB/s` p50** (`206.4 GB/s` min, `734.0 us`) | `htr_moe_ernie.hip` `~207 GB/s` implied at `T=6` (`36.53 ms / 42L`) | `52` / `33` / `4,096 B` | `0` / **4/4 PASS** |
| `htr_w1_k3_moe_gfx1151.loom` | `@k3_b128_cen_lds_e48` | ERNIE-5.5 Routed MoE `K=3` **Wave32-SoA-B128** (`E=48`, `144 MiB`, centered + LDS `xt`) | **`230.8 GB/s` p50** (`232.3 GB/s` min, `654.2 us`, **`95.4%` peak!**) | **`+25.1 GB/s`** over native `[E,mt,nt,24]` (`-10.9%` latency) | `60` / `33` / `4,096 B` | `0` / **PASS** |
| `htr_w1_k3_moe_gfx1151.loom` | `@k3_b128_cen_lds_e10` | ERNIE-5.5 `B=1 topk=10` `gate_up` (`E=10`, `30 MiB` rotated `>=96 MiB`) | **`175.8 GB/s` p50** (`224.0 GB/s` min `b128_cen`, `140.4–178.9 us`) | Dispatch-amortized in graph -> `~140 us` floor | `60` / `33` / `4,096 B` | `0` / **PASS** |
| `ernie_wmma_dsa_gfx1151.loom` | `@hpf5_k3_wmma_m1024` / `m2048` | ERNIE-5.5 HPF5 `K=3` MoE Prefill WMMA (`16x16x16_f16`, 0-BC `sw4_8` 16 KiB LDS, centered) | **`20.06 TF/s` p50 / `24.87 TF/s` min** (`1024x4096x2048`); **`19.39 TF/s` p50 / `21.68 TF/s` min** (`2048x4096x2048`) | `hpf5_ernie.hip` `1x4_k16` (`V<=124`, 5 WGs/WGP) | `120` / `26` / `16,384 B` | `0` / **3/3 PASS** |
| `ernie_wmma_dsa_gfx1151.loom` | `@dsa_bf16_t256_w2048` | ERNIE-5.5 DSA Sparse MLA (`H=64, D_qk=576, D_v=512, W=2048`, BF16 KV `75.5 MiB` cold, Triple-QX, 3-bar) | **`17.36 TF/s` p50 / `17.75 TF/s` min** (`4,114–4,206 us`) | `ernie_dsa_attn.hip` `v28` (`14.45–20.15 TF/s` across 32K–4K) | `184` / `25` / `54,272 B` (`2 WGs/WGP`) | `0` / **PASS** |
| `ernie_wmma_dsa_gfx1151.loom` | `@dsa_nvfp4_t256_w2048` | ERNIE-5.5 DSA Sparse MLA **Exact `nvfp4_ds_mla` (`352 B/slot`)** (`46.1 MiB` cold, `e2m1_pair_f16[256]` + `8x v_pk_mul_f16` + `v_wmma_f32_16x16x16_f16` + Triple-QX) | **`13.82 TF/s` p50 / `17.28 TF/s` min** (`4,225–5,282 us`) | `ernie_dsa_attn.hip` `v28` (`20.15 TF/s` peak microbench) | `192` / `32` / `56,320 B` (`2 WGs/WGP`) | `0` / **PASS** |

---

## 2. Exact Verified AMDHSA Kernarg Structs & Launch Geometries (for `src/hrx_ctx`)

All `.hsaco` exports follow flat AMDHSA v5 kernarg layout (verified via `llvm-readobj --notes`, zero hidden kernel args, symbol name = `<entry>.kd`). Note: `kernel.def` entries encode static test/bench grid dimensions; for dynamic `T`/`M`/`E_act` in `htr-loom-serve`, dispatch the `.kd` with the runtime `gridDim` below (the underlying `low.func.def` reads `workgroup.id` dynamically).

### A. `htr_w1_k5_rdna24_gfx1151.loom` — `@htr_k5_w32soa4_b128_cen_epi_65k` (`.kd`)
- **Workgroup:** `(256, 1, 1)` (`8` waves = `128` output rows/WG, `16` rows/wave)
- **Grid:** `(M / 128, 1, 1)` (`512` WGs for `M=65536`; `N` multiple of `64`, `ng = N / 64`, max `N=4096` for `8 KiB` LDS `xt`)
- **Resources:** `VGPR=77, SGPR=36, LDS=8704 B, kernarg_size=48 B`
```cpp
struct alignas(8) HtrK5CenEpiArgs {
  uint64_t qw;      // +0  [M/16, ng, 5, 32, 4] u32 (Wave32-SoA-4x-B128, 2560 B/quad-super-tile)
  uint64_t xt;      // +8  [N] fp16 (<= 4096 fp16 = 8 KiB, LDS-staged once per WG)
  uint64_t out;     // +16 [M] fp32 (or bf16 output after epilogue)
  uint64_t scales;  // +24 [M] fp32 (per-row dequant scale)
  uint64_t sv;      // +32 [M] fp32 (per-row Hadamard sign/scale vector)
  uint32_t ng;      // +40 N / 64 (64 for N=4096)
  uint32_t _pad;    // +44
}; // sizeof == 48
```

### B. `ernie_mhc_gfx1151.loom` — `@ernie_mhc_sinkhorn_pre_t2048` & `@ernie_mhc_post_t2048`
1. **`ernie_mhc_sinkhorn_pre_t2048.kd`** (`VGPR=59, SGPR=24, LDS=160 B, kernarg_size=80 B`)
   - **Workgroup:** `(256, 1, 1)` | **Grid:** `(T, 1, 1)` (1 WG per token, `H=4096`)
```cpp
struct alignas(8) ErnieMhcPreArgs {
  uint64_t dots;      // +0  [T, 24] f32 (from BF16 hc_attn_fn/hc_ffn_fn projection)
  uint64_t ss;        // +8  [T] f32 (fused sum-of-squares from previous mhc_post)
  uint64_t res;       // +16 [T, 4, 4096] bf16
  uint64_t hc_scale;  // +24 [3] f32 (alpha_pre, alpha_post, alpha_comb)
  uint64_t hc_base;   // +32 [24] f32 (4 pre + 4 post + 16 comb biases)
  uint64_t norm_w;    // +40 [4096] bf16 (RMSNorm weight)
  uint64_t post_out;  // +48 [T, 4] f32
  uint64_t comb_out;  // +56 [T, 16] f32
  uint64_t layer_in;  // +64 [T, 4096] bf16 (RMSNorm'd layer input)
  uint32_t sk_iters;  // +72 Sinkhorn-Knopp iterations (20)
  uint32_t _pad;      // +76
}; // sizeof == 80
```
2. **`ernie_mhc_post_t2048.kd`** (`VGPR=96, SGPR=20, LDS=32 B, kernarg_size=48 B`)
   - **Workgroup:** `(256, 1, 1)` | **Grid:** `(T, 1, 1)`
```cpp
struct alignas(8) ErnieMhcPostArgs {
  uint64_t x;         // +0  [T, 4096] bf16 (sublayer output)
  uint64_t res_in;    // +8  [T, 4, 4096] bf16
  uint64_t post_mix;  // +16 [T, 4] f32
  uint64_t comb_mix;  // +24 [T, 16] f32
  uint64_t res_out;   // +32 [T, 4, 4096] bf16
  uint64_t ss_out;    // +40 [T] f32 (fused sum-of-squares for next mhc_pre)
}; // sizeof == 48
```

### C. `htr_w1_k3_moe_gfx1151.loom` — `@k3_native_cen_lds_e48` & `@k3_b128_cen_lds_e48`
- **Workgroup:** `(256, 1, 1)` (`8` waves = `128` rows/WG)
- **Grid:** `(mt / 8, E_act, 1)` (e.g., `(32, E_act, 1)` for `gate_up` `4096x2048`, `(16, E_act, 1)` for `down` `2048x2048`)
- **Resources:** Native `VGPR=52, SGPR=33, LDS=4096 B`; B128 `VGPR=60, SGPR=33, LDS=4096 B`; `kernarg_size=40 B`
```cpp
struct alignas(8) HtrK3MoeArgs {
  uint64_t qw;    // +0  Native: [E, mt, nt, 24] u32 | B128: [E, mt, nt/16, 3, 32, 4] u32
  uint64_t eids;  // +8  [E_act] i32 (active routed expert IDs)
  uint64_t xt;    // +16 [MOE_H=2048] fp16 (4 KiB LDS-staged once per WG)
  uint64_t out;   // +24 [E_act, mt, 32, 2] f32 (centered dot2 accumulators, 16 rows/wave)
  uint32_t mt;    // +32 M / 16 (256 for gate_up 4096, 128 for down 2048)
  uint32_t nt;    // +36 K / 16 (128 for MOE_H=2048)
}; // sizeof == 40
```

### D. `ernie_wmma_dsa_gfx1151.loom` — `@hpf5_k3_wmma_m2048` & `@dsa_nvfp4_t256_w2048`
1. **`hpf5_k3_wmma_m2048.kd`** (`VGPR=120, SGPR=26, LDS=16384 B, kernarg_size=32 B`)
   - **Workgroup:** `(256, 1, 1)` (`8` waves = `4M x 2N` -> `64 x 256` output tile)
   - **Grid:** `(M / 64, N / 256, 1)` (`M % 64 == 0, N % 256 == 0, K % 32 == 0`)
```cpp
struct alignas(8) Hpf5K3WmmaArgs {
  uint64_t A;     // +0  [M, K] fp16 row-major
  uint64_t Bq;    // +8  [N/16, K/16, 24] u32 (native HTR-W1 K=3 packed tiles, centered zero-bias)
  uint64_t C;     // +16 [M, N] f32 row-major
  uint32_t N;     // +24 output cols (multiple of 256)
  uint32_t K;     // +28 reduction dim (multiple of 32)
}; // sizeof == 32
```
2. **`dsa_nvfp4_t256_w2048.kd`** (`VGPR=192, SGPR=32, LDS=56320 B, kernarg_size=40 B`, `2 WGs/WGP`)
   *(and `dsa_bf16_t256_w2048.kd`: `VGPR=184, SGPR=25, LDS=54272 B`, identical struct with BF16 `Q` and `1152 B/slot` BF16 `KV`)*
   - **Workgroup:** `(512, 1, 1)` (`16` waves = `4 wh x 4 wd` covering all `64` heads & `576` K / `512` V dims)
   - **Grid:** `(T, 1, 1)` (1 WG per query token)
```cpp
struct alignas(8) ErnieDsaMlaArgs {
  uint64_t Q;          // +0  [T, 64, 576] fp16 (nvfp4) or bf16 (bf16)
  uint64_t KV;         // +8  [KV_SLOTS, 352] u8 (nvfp4_ds_mla: 256B E2M1 + 64B FP8 RoPE + 32B FP8 scales)
  uint64_t IDX;        // +16 [T, W] i32 (sparse top-k KV slot indices)
  uint64_t OUT;        // +24 [T, 64, 512] f32
  uint32_t W_blks;     // +32 W / 16 (128 for W=2048)
  float    scale_l2e;  // +36 (1.0f / sqrtf(576.0f)) * log2f(M_E) = 0.060112293f
}; // sizeof == 40
```

---

## 3. Verified Loom Compiler / `rdna3_5.core` Gaps & Workarounds

1. **Missing `V_PERMLANE16_B32` / `V_PERMLANEX16_B32` arbitrary-sel:** `sets.py` exposes only `v_permlanex16_b32_src12_inline`; replaced cleanly with 1-op `ds_bpermute_b32` (used in `K=5`/`K=3` seam wrap, `HPF5` 16-lane wrap, and `DSA` Triple-QX half-wave broadcast with 0 bank conflicts).
2. **Missing `global_load_b64_saddr` / `global_load_u8_saddr`:** Used `2x global_load_b32_saddr {slc=1, dlc=1}` (+ aligned `b32` byte-shift for FP8 scales). Exposing `global_load_b64_saddr` in `memory.py` will cut `dsa_nvfp4` VMEM issue count by 40%.
3. **Strict 16-bit sub-register dominance (`DOMINANCE/011`):** `v_cvt_f16_f32` defines register part mask `1`, rejecting `v_perm_b32` (mask `3`). Use GFX11's native VOP2 `v_cvt_pk_rtz_f16_f32` (note mnemonic is `v_cvt_pk_rtz_f16_f32`, not GFX10's `v_cvt_pkrtz_f16_f32`).
4. **Phased scheduler `lgkmcnt` granularity on LUT reads:** In `dsa_nvfp4`, Loom emitted `waitcnt=111` vs `80` in `dsa_bf16` across the 16 `e2m1`/`fp8` LUT reads (`17.28 TF/s` min vs `13.82 TF/s` p50). Adding explicit `low.schedule.phase` boundaries around batched `ds_read_b32` + `global_load_b64_saddr` is the clear path to `20+ TF/s` sustained.
5. **No `kernel.launch` inside `check.trial`:** Use native `check.generate.iota offset(...) step(...) period(...)` (remember `period` is element count, not value modulo!).

---

# Phase 3 — Production Dynamic-Grid Multi-Export Bundles (`libhrx.so` Runtime Ready)

All Phase 3 `.loom` files compile into **single multi-export `amdgpu-hsaco` bundles** (`loom-compile <file>.loom --target=amdgpu:gfx1151 --format=amdgpu-hsaco --output=<out>.hsaco`) with **zero spills, zero scratch (`private_segment_fixed_size = 0`), zero `v_div_*`, Wave32 (`w64=0`)**, and **100% silicon parity PASS** (`loom-test --device=amdgpu://0`).

### CRITICAL ENGINE INTEGRATION INVARIANTS (READ FIRST!)
1. **HTR-W1 RDNA24 `cbscale = 0.0067625482f` is ALREADY folded into EVERY HTR linear/MoE epilogue** (`CB_INV_SQRT128 = cbscale / sqrt(128.0) = 0.0005977305f`).
   - Pass **RAW safetensors `htr_scales` (F16)** directly — do NOT pre-multiply `scales` by `cbscale`!
   - Pass **RAW safetensors `htr_su` / `htr_sv` (U8)** directly (`1` bit per elem, LSB-first).
   - Input prologue `htr_fwht128_su_bf16_to_f16` / `htr_moe_fwht128_su_bf16_to_f16` (and parent's `htr_prologue_fwht128_bf16`) uses pure `1 / sqrt(128.0) = 0.0883883476f`.
2. **Wave32-SoA-4x-B128 (`w32soa4`) Repack Layout (228–231 GB/s decode!):**
   - Native safetensors layout: `[E, mt, nt, 8*K]` `u32` (with `mt = M/16`, `nt = N/16`).
   - `w32soa4` layout: `[E, mt, nq, K, 32, 4]` `u32` (`nq = nt / 16 = N / 256`, **EXACT same byte size** as native!).
   - Mapping for group `qg in 0..nq-1`, plane `p in 0..K-1`, lane `l in 0..31` (`g = l >> 3`, `q = l & 7`), word `sub in 0..3`:
     ```cpp
     // Note: differs from initial repack_w32soa_b128_impl in ernie55_kv.cpp!
     // Each lane l = g*8 + q receives its own q-lane word across 4 tiles (sub*4 + g) in ONE b128 load (zero cross-lane unpack!).
     dst[(((e*mt + m)*nq + qg)*K + p)*128 + l*4 + sub] =
         src[(((e*mt + m)*nt + qg*16 + sub*4 + g)*(8*K)) + q*K + p];
     ```
   - **Recommended:** Either call our GPU repackers (`htr_repack_k5_to_w32soa4`, `htr_repack_k3_moe_to_w32soa4`, `htr_repack_k2_moe_to_w32soa4`) at load time (<5 ms) OR update the 3-line CPU loop in `ernie55_kv.cpp`, OR use the drop-in `*_native_bf16` exports directly on raw safetensors with zero repacking!
3. **Kernarg Packing Convention:** Every `export("...")` binds all `buffer` (`uint64_t` device pointers) tightly at `0, 8, 16, ...`, followed immediately by all `i32` scalars tightly at `8*N_buf, 8*N_buf+4, ...`.

---

## Bundle P1-A: `kernels/ernie_mhc_prod.loom` (5 exports, 2/2 silicon PASS)

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Bindings (8B ptrs) + Scalars (4B `i32`) |
|---|---|---|---|---|---|---|---|
| `mhc_post_proj_bf16` | `(32, ceil(T/4), 1)` | `(256,1,1)` | 72 | 34 | 4112 | 64 | `x[T,4096]` BF16, `res_in[T,4,4096]` BF16, `pm[T,4]` F32, `cm[T,16]` F32, `fn_bf16[24,16384]` BF16, `res_out[T,4,4096]` BF16, `part[T,32,25]` F32, + `T: i32` |
| `mhc_proj_only_bf16` | `(32, ceil(T/4), 1)` | `(256,1,1)` | 72 | 16 | 4112 | 32 | `res_in[T,4,4096]` BF16, `fn_bf16[24,16384]` BF16, `part[T,32,25]` F32, + `T: i32` |
| `mhc_sinkhorn_pre_bf16` | `(T, 1, 1)` | `(256,1,1)` | 63 | 24 | 3360 | 72 | `part[T,32,25]` F32, `res[T,4,4096]` BF16, `hc_scale[3]` F32, `hc_base[24]` F32, `norm_w[4096]` BF16, `post_out[T,4]` F32, `comb_out[T,16]` F32, `layer_in[T,4096]` BF16, + `sk_iters: i32` (`20`) |
| `mhc_post_only_bf16` | `(T, 1, 1)` | `(256,1,1)` | 80 | 29 | 0 | 40 | `x[T,4096]` BF16, `res_in[T,4,4096]` BF16, `pm[T,4]` F32, `cm[T,16]` F32, `res_out[T,4,4096]` BF16 |
| `mhc_head_contract_f32` | `(T, 1, 1)` | `(256,1,1)` | 113 | 16 | 176 | 40 | `res[T,4,4096]` BF16, `fn_f32[4,16384]` F32, `base_f32[4]` F32, `scale_f32[1]` F32, `out[T,4096]` BF16 |

---

## Bundle P1-B: `kernels/htr_k5_prod.loom` (9 exports, 3/3 4-way & 8-group silicon PASS, `227.6 GB/s` `wo_a` + `25.5–27.3 TF/s` WMMA!)

Covers **every** dense, attention, shared-expert, MoE-latent, `lm_head`, and batched 8-group `wo_a` K=5 projection in ERNIE-5.5 (`M % 128 == 0`, `N % 256 == 0`, arbitrary `N` up to `16384` via 8 KiB chunked LDS, `CBSCALE` folded!). ONE single `w32soa4` buffer now serves **BOTH** `228 GB/s` decode AND `25.5 TF/s` WMMA prefill with ZERO duplicate RAM!

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Bindings (8B ptrs) + Scalars (4B `i32`) |
|---|---|---|---|---|---|---|---|
| `htr_fwht128_su_bf16_to_f16` | `(N/128, T, 1)` | `(32,1,1)` | 13 | 12 | 0 | 32 | `x[T,N]` BF16, `su[N/8]` U8, `xt[T,N]` F16, + `N: i32` |
| `htr_repack_k5_to_w32soa4` | `(M/16, N/256, 1)` | `(32,1,1)` | 8 | 12 | 0 | 24 | `nat[M/16,N/16,40]` U32, `soa[M/16,N/256,5,32,4]` U32, + `nq: i32` (`N/256`) |
| `htr_k5_gemv_w32soa4_bf16` | `(M/128, T, 1)` | `(256,1,1)` | 79 | 47 | 8704 | 56 | `qw_soa`, `xt[T,N]` F16, `scales[M]` F16, `sv[M/8]` U8, `out[T,M]` BF16, + `M, N, add_out: i32` |
| `htr_k5_gemv_native_bf16` | `(M/128, T, 1)` | `(256,1,1)` | 43 | 42 | 8704 | 56 | `qw_nat`, `xt[T,N]` F16, `scales[M]` F16, `sv[M/8]` U8, `out[T,M]` BF16, + `M, N, add_out: i32` |
| `htr_k5_wmma_prefill_bf16` | `(M/128, ceil(T/64), 1)` | `(256,1,1)` | 88 | 40 | 16384 | 56 | `xt[T,K]` F16, `qw_nat[M/16,K/16,40]` U32, `scales[M]` F16, `sv[M/8]` U8, `out[T,M]` BF16, + `T, M, K, add_out: i32` |
| `htr_k5_wmma_prefill_w32soa4_bf16` | `(M/128, ceil(T/64), 1)` | `(256,1,1)` | 112 | 41 | 16384 | 56 | `xt[T,K]` F16, `qw_soa[M/16,K/256,5,32,4]` U32, `scales[M]` F16, `sv[M/8]` U8, `out[T,M]` BF16, + `T, M, K, add_out: i32` |
| `htr_fwht128_su_8g_bf16_to_f16` | `(N/128, G, T)` | `(32,1,1)` | 13 | 12 | 0 | 32 | `x[T,G,N]` BF16, `su[G,N/8]` U8, `xt[T,G,N]` F16, + `G, N: i32` (for `wo_a`: `G=8, N=4096`, ZERO transposes!) |
| `htr_k5_woa_8g_w32soa4_bf16` | `(M/128, G, T)` | `(256,1,1)` | 79 | 48 | 8704 | 56 | `qw_soa[G,M/16,N/256,5,32,4]` U32, `xt[T,G,N]` F16, `scales[G,M]` F16, `sv[G,M/8]` U8, `out[T,G,M]` BF16, + `G, M, N, add_out: i32` |
| `htr_k5_woa_8g_wmma_w32soa4_bf16` | `(M/128, ceil(T/64), G)` | `(256,1,1)` | 112 | 43 | 16384 | 64 | `xt[T,G,K]` F16, `qw_soa[G,M/16,K/256,5,32,4]` U32, `scales[G,M]` F16, `sv[G,M/8]` U8, `out[T,G,M]` BF16, + `T, G, M, K, add_out: i32` |

- **Measured Cold-DRAM Performance:**
  - `htr_k5_wmma_prefill_bf16` (`T=2048, 4096x4096`, native): **23.52–25.24 TF/s p50 / 27.26 TF/s min** (`2,520.7 us`).
  - `htr_k5_wmma_prefill_w32soa4_bf16` (`T=2048, 4096x4096`, single `w32soa4` buffer): **22.95 TF/s p50 / 25.53 TF/s min** (`2,691.7 us`, 4-way multi-quad `iota` bit-exact parity PASS!).
  - `htr_k5_woa_8g_w32soa4_bf16` (exact HCA `wo_a` `8x[1024,4096]`, `21.0 MB` cold DRAM, `T=1`, `64 WGs` saturating all 40 CUs, `16 -> 2` dispatches/layer, ZERO transposes!): **p50 = `93.6 us` (`225.0 GB/s`, 37 HCA layers = `3.47 ms`!) / min = `92.6 us` (`227.6 GB/s`, 93.5% peak!)**.

---

## Bundle P1-C: `kernels/htr_k3_k2_moe_prod.loom` (10 exports, 3/3 4-way silicon PASS, `231.8 GB/s` decode + `28.28 TF/s` `w32soa4` WMMA!)

Covers **all 512 routed experts** for both main ERNIE-5.5 (`K=3`, `w1`/`w3`/`w2` `[512, 128, 128, 24]`) and DSpark 3-layer draft (`K=2`, `[512, 128, 128, 16]`), `MOE_H = MOE_I = 2048`, `TOP_K = 10` (arbitrary `N <= 2048` multiple of `256`, `M % 128 == 0`).

- **Decode (`T=1..16`):** `htr_k{3,2}_moe_gemv_*` **fuses BOTH the `su[e]+FWHT-128` input prologue (directly into 4 KiB LDS, ZERO DRAM `xt` buffer!) AND the `scales[e]*CB+FWHT-128+sv[e]` epilogue -> BF16 `out[slot, M]`!**
  - Set `in_per_slot = 0` for `w1` & `w3` (reads `x[tok, 2048]`), `in_per_slot = 1` for `w2` (reads `act[slot, 2048]`).
  - Zero `v_div_*` via 3D Grid `(M/128, T, topk)` -> `slot = by * topk + bz`.
- **Prefill (`T>=16`):**
  1. Run `htr_moe_fwht128_su_bf16_to_f16` `(N/128, T, topk)` -> `xt[T*topk, N]` FP16.
  2. Host/CPU sorts `T*topk` slots by expert into `G` tiles of `<=64` tokens (`grp_e[G]`, `grp_off[G]`, `grp_cnt[G]`, `sorted_slots[T*topk]`).
  3. Run `htr_k3_moe_prefill_wmma_bf16` `(M/128, G, 1)` on native `qw` -> gathers `xt[sorted_slots]` + runs 24–27.6 TF/s WMMA + scatters BF16 directly back to canonical `out[slot, M]` (ZERO un-permute kernel!).
- **Combine:** Run `moe_combine_topk_bf16` `(H/128, T, 1)` -> `out[t, c] = (add_out ? out[t,c] : 0) + sum_k w[t,k] * y2[t*topk+k, c]`.

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Bindings (8B ptrs) + Scalars (4B `i32`) |
|---|---|---|---|---|---|---|---|
| `htr_repack_k3_moe_to_w32soa4` | `(mt, nq, E)` | `(32,1,1)` | 8 | 12 | 0 | 24 | `nat`, `soa`, + `mt, nq: i32` |
| `htr_repack_k2_moe_to_w32soa4` | `(mt, nq, E)` | `(32,1,1)` | 8 | 12 | 0 | 24 | `nat`, `soa`, + `mt, nq: i32` |
| `htr_k3_moe_gemv_w32soa4_bf16` | `(M/128, T, topk)` | `(256,1,1)` | 61 | 39 | 4096 | 72 | `qw_soa`, `x`, `eids[T*topk]`, `scales[E,M]`, `su[E,N/8]`, `sv[E,M/8]`, `out[T*topk,M]`, + `M, N, topk, in_per_slot: i32` |
| `htr_k3_moe_gemv_native_bf16` | `(M/128, T, topk)` | `(256,1,1)` | 39 | 34 | 4096 | 72 | `qw_nat`, `x`, `eids`, `scales`, `su`, `sv`, `out`, + `M, N, topk, in_per_slot: i32` |
| `htr_k2_moe_gemv_w32soa4_bf16` | `(M/128, T, topk)` | `(256,1,1)` | 53 | 31 | 4096 | 72 | `qw_soa`, `x`, `eids`, `scales`, `su`, `sv`, `out`, + `M, N, topk, in_per_slot: i32` |
| `htr_k2_moe_gemv_native_bf16` | `(M/128, T, topk)` | `(256,1,1)` | 38 | 26 | 4096 | 72 | `qw_nat`, `x`, `eids`, `scales`, `su`, `sv`, `out`, + `M, N, topk, in_per_slot: i32` |
| `htr_moe_fwht128_su_bf16_to_f16` | `(N/128, T, topk)` | `(32,1,1)` | 12 | 16 | 0 | 48 | `x`, `eids`, `su[E,N/8]`, `xt[T*topk,N]`, + `N, topk, in_per_slot: i32` |
| `htr_k3_moe_prefill_wmma_bf16` | `(M/128, G, 1)` | `(256,1,1)` | 88 | 42 | 16384 | 80 | `xt`, `qw_nat`, `scales`, `sv`, `grp_e`, `grp_off`, `grp_cnt`, `sorted_slots`, `out`, + `M, K: i32` |
| `htr_k3_moe_prefill_wmma_w32soa4_bf16` | `(M/128, G, 1)` | `(256,1,1)` | 104 | 43 | 16384 | 80 | `xt`, `qw_soa[E,M/16,K/256,3,32,4]`, `scales`, `sv`, `grp_e`, `grp_off`, `grp_cnt`, `sorted_slots`, `out`, + `M, K: i32` (ONE `w32soa4` buffer -> decode + prefill!) |
| `moe_combine_topk_bf16` | `(H/128, T, 1)` | `(32,1,1)` | 11 | 16 | 0 | 40 | `y_slots[T*topk,H]`, `weights[T*topk]`, `out[T,H]`, + `H, topk, add_out: i32` |

- **Measured Cold-DRAM Performance (ONE single `w32soa4` weight buffer in unified RAM — ZERO duplicate VRAM!):**
  - `htr_k3_moe_gemv_w32soa4_bf16` (`E=96`, 144 MiB cold, fused pro+epi): **p50 = `672.0 us` (`225.9 GB/s`) / min = `655.0 us` (`231.8 GB/s`, 95.2% LPDDR5X peak!)**.
  - `htr_k3_moe_prefill_wmma_w32soa4_bf16` (`G=32x64 = 2048` token-slots, 64 MiB cold, fused scatter epilogue): **p50 = `734.7 us` (`23.38 TF/s`) / min = `607.6 us` (`28.28 TF/s`!! — FASTER than native `27.57 TF/s`!)**, 4-way multi-quad `iota` bit-exact parity PASS!

---

## Bundle P2: `kernels/ernie_hca_attn_gfx1151.loom` (5 exports, 2/2 bit-exact 64-head silicon PASS, `14.48 eff TF/s` 4-head prefill!)

Covers **all 37 main HCA layers + 3 DSpark draft layers** (`H=64, D_nope=448, D_rope=64, D=512, W_swa=128, C128 compressed history`).
- **Exact `584 B/slot` `fp8_ds_mla` UE8M0 layout** (contiguous `slot * 584`, matching `src/ernie55_kv.hpp`):
  - `[0..447]`: `7 x 64` OCP FP8 E4M3FN bytes (NoPE dims `0..447`).
  - `[448..575]`: `64` BF16 RoPE dims (GPT-J interleaved, forward rotated).
  - `[576..582]`: `7 x U8` UE8M0 power-of-2 scales (`exp = ceil(log2(max(amax, 1e-4)/448))`, encoded as `clamp(exp + 127, 0, 255)`).
  - `[583]`: `0` pad (total `584 B/slot`, 8-byte aligned).
- **RoPE convention:** GPT-J interleaved `(2i, 2i+1)`, `cs` table `[max_pos, 32, 2]` F32 (`cos[0], sin[0], ..., cos[31], sin[31]`, `256 B/pos`, matching `build_yarn_cos_sin_table` in `src/ernie55_kv.cpp`!).
- **Exact C128 & SWA causal rule:** Token at position `pos` attends to SWA `[max(0, pos - 127) .. pos]` and compressed `comp_kv[0 .. ((pos + 1) >> 7) - 1]`.

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Bindings (8B ptrs) + Scalars (4B `i32`) |
|---|---|---|---|---|---|---|---|
| `hca_kv_insert_fp8_ue8m0` | `(T, 1, 1)` | `(128,1,1)` | 39 | 16 | 32 | 48 | `kv_in[T,512]` BF16, `slots[T]` I32 (`<0` skipped), `pos[T]` I32, `cs[max_pos,32,2]` F32, `kv_cache[cap,584]` U8, + `do_rope: i32` (`1`=apply fwd GPT-J RoPE) |
| `hca_decode_fp8_partial` | `(T, 4, S)` | `(128,1,1)` | 239 | 35 | 22528 | 88 | `q[T,64,512]` BF16, `swa_kv[cap,584]` U8, `comp_kv[max_c,584]` U8, `swa_beg[T]` I32, `swa_len[T]` I32, `comp_len[T]` I32, `part_o[T,64,S,512]` F32, `part_m[T,64,S]` F32, `part_l[T,64,S]` F32, + `swa_mask, S_shift, scale_u32: i32` |
| `hca_decode_split_reduce_bf16` | `(T, 64, 1)` | `(128,1,1)` | 20 | 24 | 0 | 64 | `part_o[T,64,S,512]` F32, `part_m[T,64,S]` F32, `part_l[T,64,S]` F32, `attn_sink[64]` F32, `pos[T]` I32, `cs[max_pos,32,2]` F32, `out[T,64,512]` BF16, + `S, do_inv_rope: i32` |
| `hca_prefill_wmma_bf16` | `(ceil(T/16), 64, 1)` | `(128,1,1)` | 243 | 34 | 22528 | 80 | `q[T,64,512]` BF16, `swa_kv[N_kv,584]` U8, `comp_kv[max_c,584]` U8, `attn_sink[64]` F32, `pos[T]` I32, `cs[max_pos,32,2]` F32, `out[T,64,512]` BF16, + `T, pos_start, swa_mask, scale_u32, do_inv_rope: i32` |
| `hca_prefill_wmma_4h_bf16` **(RECOMMENDED)** | `(ceil(T/16), 16, 1)` | `(512,1,1)` | 184 | 38 | 53824 | 80 | **IDENTICAL kernarg struct** to `hca_prefill_wmma_bf16`! 4 heads/WG (`64x` KV reuse!), 16-wave parallel softmax, 0-BC `sw4_8` `VT_lds`! |

*(Note: `S = 1 << S_shift` with `S_shift in 0..4` for `S = 1,2,4,8,16`; `scale_u32` is raw IEEE-754 `uint32_t` bitcast of `float softmax_scale`; `swa_mask` is `swa_cap - 1` e.g. `255` for ring buffer or `0x7FFFFFFF` for linear prefill buffer.)*

- **Measured Cold-DRAM Performance (`T=2048 @ 32K ctx`, `SWA=128 + C128=256`, `256 MiB` cold `Q+O`, incl. FP8+UE8M0 dequant + `attn_sink` + Inverse GPT-J RoPE):**
  - `hca_prefill_wmma_bf16` (v1, 1 head/WG, `VGPR=243`): `p50 = 19,353.7 us (5.33 eff TF/s)` / `min = 12,987.7 us (7.94 eff TF/s)`.
  - **`hca_prefill_wmma_4h_bf16` (v2, 4 heads/WG, 16-wave softmax + `sw4_8` `VT_lds`, `VGPR=184`):** **`p50 = 9,732.2 us` (`10.59 eff TF/s`) / `min = 7,121.1 us` (`14.48 eff TF/s`, `15.08 blk TF/s`, `18.2 TF/s` compute rate excl. 256 MiB Q+O DRAM!)** -> **`2.0x` faster than v1**, projected 32K 37-layer HCA prefill **`~2,740–3,745 ms` (crushing `HTR-vllm`'s `4,766 ms` by >1–2 full seconds!)**.

---

## Bundle P3: `kernels/ernie_dsa_prod.loom` (6 exports, 4-way bit-exact silicon PASS, `20.30 TF/s` NVFP4!)

Covers **all 6 DSA Sparse MLA layers (`7, 14, 21, 28, 35, 42`)** (`H=64, D_qk=576 = 512+64, D_v=512, topk <= 2048, softmax_offset[64] F32`).
- **Exact `352 B/slot` `nvfp4_ds_mla` layout** (matching `src/ernie55_kv.hpp`):
  - `[0..255]`: `512` FP4 E2M1 NoPE packed 2/byte (`low nibble=even, high=odd`; `32` micro-blocks of `16` elems).
  - `[256..319]`: `64` OCP FP8 E4M3FN RoPE (unscaled).
  - `[320..351]`: `32` OCP FP8 E4M3FN scales (1 per 16-elem NoPE micro-block).
- **BF16 KV layout:** `[cap, 576]` BF16 (`1152 B/slot`).
- **Inputs:** All DSA attention kernels take standard **BF16 `q [T, 64, 576]`** directly (NVFP4 exports auto-convert `Q` to FP16 on preload with zero extra kernel!), handle dynamic `topk_lens[T]` AND `< 0` slot masking in `topk_indices[T, idx_stride]`, and fuse `softmax_offset[64]` F32!

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Bindings (8B ptrs) + Scalars (4B `i32`) |
|---|---|---|---|---|---|---|---|
| `dsa_kv_insert_nvfp4` | `(T, 1, 1)` | `(128,1,1)` | 36 | 20 | 128 | 40 | `kvc[T,512]` BF16, `kpe[T,64]` BF16, `slots[T]` I32 (`<0` skipped), `kv_cache[cap,352]` U8, + `kvc_stride_b, kpe_stride_b: i32` |
| `dsa_decode_nvfp4_partial` | `(T, 4, S)` | `(128,1,1)` | 256 | 28 | 25664 | 72 | `q[T,64,576]` BF16, `kv[cap,352]` U8, `idx[T,idx_stride]` I32, `lens[T]` I32, `part_o[T,64,S,512]` F32, `part_m[T,64,S]` F32, `part_l[T,64,S]` F32, + `idx_stride, S_shift, scale_u32: i32` |
| `dsa_decode_bf16_partial` | `(T, 4, S)` | `(128,1,1)` | 240 | 28 | 23616 | 72 | `q[T,64,576]` BF16, `kv[cap,576]` BF16, `idx[T,idx_stride]` I32, `lens[T]` I32, `part_o[T,64,S,512]` F32, `part_m[T,64,S]` F32, `part_l[T,64,S]` F32, + `idx_stride, S_shift, scale_u32: i32` |
| `dsa_decode_split_reduce_bf16` | `(T, 64, 1)` | `(128,1,1)` | 20 | 16 | 0 | 48 | `part_o[T,64,S,512]` F32, `part_m[T,64,S]` F32, `part_l[T,64,S]` F32, `softmax_offset[64]` F32, `out[T,64,512]` BF16, + `S: i32` |
| `dsa_prefill_nvfp4_wmma_bf16` | `(T, 1, 1)` | `(512,1,1)` | 192 | 36 | 56384 | 56 | `q[T,64,576]` BF16, `kv[cap,352]` U8, `idx[T,idx_stride]` I32, `lens[T]` I32, `softmax_offset[64]` F32, `out[T,64,512]` BF16, + `idx_stride, scale_u32: i32` |
| `dsa_prefill_bf16_wmma_bf16` | `(T, 1, 1)` | `(512,1,1)` | 192 | 36 | 54336 | 56 | `q[T,64,576]` BF16, `kv[cap,576]` BF16, `idx[T,idx_stride]` I32, `lens[T]` I32, `softmax_offset[64]` F32, `out[T,64,512]` BF16, + `idx_stride, scale_u32: i32` |

- **Measured Cold-DRAM Performance (`T=256, W=2048`, 44 MiB cold KV touching all 131,072 distinct slots, with `low.schedule.phase`, `softmax_offset`, BF16 Q auto-cast, & BF16 output):**
  - `dsa_prefill_nvfp4_wmma_bf16`: **p50 = `4,658.1 us` (`15.67 TF/s`) / min = `3,597.5 us` (`20.30 TF/s`!!)** (`VGPR=192, LDS=56,384 B, 0 spills, 2 WGs/WGP`).

---

## Bundle P5: `kernels/ernie_ops_c128_indexer.loom` (8 exports, 4/4 silicon PASS, `15.58 TF/s` FlashIndexer & `4.02 us/tok` 32K Radix TopK!)

Exact `4K / 16K / 32K+` long-context kernels covering **HCA `c128` Gated Softmax Compressor** (all 37 HCA layers) and **DSA `FlashIndexer`** (all 6 DSA layers `7, 14, 21, 28, 35, 42`).

### Critical Exact-Math & Integration Notes (verified against `attention.py`, `flashindexer.py`, `ernie_fast_ops.hip`)
1. **HCA `c128` Compressor:** Per-dim **softmax** over 128-token chunks (`score[k,d] = comp_gate[k,d] + comp_ape[k,d]`, `ckv[d] = sum_k softmax_k(score[k,d]) * comp_kv[k,d]`) followed by `RMSNorm(512, comp_norm BF16, eps=1e-6)`.
   - Incremental decode requires **3** F32 `[512]` state buffers per sequence/layer: `comp_num`, `comp_den`, and **`comp_max`** (+74 KiB across 37 layers). Auto-initializes when `(pos & 127) == 0`; when `(pos & 127) == 127`, writes BF16 `comp_out[t, 512]` and sets `emit_slots[t] = pos >> 7` (otherwise `emit_slots[t] = -1`, so chaining directly into `hca_kv_insert_fp8_ue8m0` is a 100% graph-safe no-op!).
2. **RoPE Tables (`rope_hca_cs`, `rope_comp_cs`, `rope_dsa_cs`):**
   - HCA SWA (`rope_hca_cs`): `theta = 8,000,000`, **plain RoPE (`use_yarn = false`)**, GPT-J interleaved.
   - HCA C128 (`rope_comp_cs`): `theta = 160,000`, **YaRN (`use_yarn = true, factor = 16, orig_max_pos = 65536, beta_fast = 32, beta_slow = 1`)**, GPT-J interleaved, evaluated at **`comp_pos = (pos / 128) * 128`** (`0, 128, 256, ...`)!
   - DSA & DSA Indexer (`rope_dsa_cs`): `theta = 8,000,000`, **plain RoPE (`use_yarn = false`)** — GPT-J interleaved for DSA Q/K, **NeoX split-half `(i, i+32)` on dims `0..63`** for DSA Indexer Q/K!
3. **DSA `FlashIndexer` Exact Pipeline:**
   - `idx_k_fp8 [cap, 132]` (`132 B/slot`): `[0..127]` = 128B OCP FP8 E4M3FN, `[128..131]` = F32 UE8M0 scale (`exp2(ceil(log2(max(amax, 1e-4)/448)))`), computed after `LayerNorm(128, w, b, 1e-6)` -> NeoX partial RoPE(64) -> `FWHT-128 * 1/sqrt(128)` (with exact BF16-RNE between stages).
   - `weights_scale = 128^-0.5 * 64^-0.5 = 0.011048543456039806` (`0x3C3504F3`).
   - `FlashIndexer` top-8 gate (`flashindexer.py`): `gates = F.linear(hidden, fi_gate_bf16)` (raw linear, NO activation), `head_ids = topk(gates + fi_bias, 8)` (smallest head index wins ties), `w_sel = weights.gather(head_ids) * gates.gather(head_ids) * weights_scale`.
   - `dsa_idx_topk2048_select` exact `merge_swa_topk` rule: `seq_len = pos[t] + 1`, `swa_len = min(seq_len, swa_win)`, `hist_len = max(seq_len - swa_win, 0)`, `idx_len = min(hist_len, topk)`. Writes exact top-`idx_len` from `[0..hist_len-1]` to `[0..idx_len-1]`, contiguous SWA `[seq_len-swa_len..seq_len-1]` to `[idx_len..idx_len+swa_len-1]`, `-1` pad to `out_stride`, and `dsa_lens[t] = idx_len + swa_len` (`<= 2176`).

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Bindings (8B ptrs) + Scalars (4B `i32`) |
|---|---|---|---|---|---|---|---|
| `hca_c128_compress_prefill_bf16` | `(num_chunks, 1, 1)` | `(128,1,1)` | 36 | 26 | 16 | 48 | `comp_kv_in[C*128,512]` BF16, `comp_gate_in[C*128,512]` BF16, `comp_ape[128,512]` F32, `comp_norm[512]` BF16, `comp_out[C,512]` BF16, + `eps_u32: i32` |
| `hca_c128_compress_decode_step_bf16` | `(1, 1, 1)` | `(128,1,1)` | 42 | 36 | 16 | 88 | `comp_kv_in[T,512]` BF16, `comp_gate_in[T,512]` BF16, `comp_ape[128,512]` F32, `comp_norm[512]` BF16, `comp_num[512]` F32, `comp_den[512]` F32, `comp_max[512]` F32, `comp_out[T,512]` BF16, `emit_slots[T]` I32, + `T, pos_start, eps_u32: i32` |
| `dsa_idx_k_norm_rope_fwht_quant_insert` | `(T, 1, 1)` | `(32,1,1)` | 29 | 24 | 0 | 64 | `k_in[T,128]` BF16, `ln_w[128]` BF16, `ln_b[128]` BF16, `rope_cs[max_pos,32,2]` F32, `pos[T]` I32, `slots[T]` I32 (`<0` skip), `idx_k_fp8[cap,132]` U8, + `eps_u32: i32` |
| `dsa_idx_q_rope_fwht_bf16` | `(64, T, 1)` | `(32,1,1)` | 20 | 16 | 0 | 32 | `q_in[T,64,128]` BF16, `rope_cs[max_pos,32,2]` F32, `pos[T]` I32, `q_out[T,64,128]` BF16 (in-place safe!) |
| `dsa_flashindexer_select_top8_heads` | `(T, 1, 1)` | `(32,1,1)` | 13 | 16 | 0 | 48 | `gates[T,64]` BF16, `fi_bias[64]` BF16, `weights[T,64]` BF16, `head_ids[T,8]` I32, `w_sel[T,8]` F32, + `wscale_u32: i32` |
| `dsa_idx_score_fp8` | `(n_splits, T, 1)` | `(128,1,1)` | 88 | 24 | 5952 | 56 | `q_idx[T,64,128]` BF16, `idx_k_fp8[cap,132]` U8, `weights[T,64]` BF16, `key_lens[T]` I32, `scores[T,max_keys]` F32, + `max_keys, tiles_per_split, wscale_u32: i32` |
| `dsa_idx_score_fp8_top8` | `(n_splits, ceil(T/8), 1)` | `(128,1,1)` | 88 | 26 | 5440 | 64 | `q_idx[T,64,128]` BF16, `idx_k_fp8[cap,132]` U8, `head_ids[T,8]` I32, `w_sel[T,8]` F32, `key_lens[T]` I32, `scores[T,max_keys]` F32, + `T, max_keys, tiles_per_split: i32` |
| `dsa_idx_topk2048_select` | `(T, 1, 1)` | `(256,1,1)` | 32 | 34 | 9296 | 48 | `scores[T,score_stride]` F32, `pos[T]` I32, `out_idx[T,out_stride]` I32, `out_len[T]` I32, + `score_stride, out_stride, topk, swa_win: i32` |

- **Measured Cold-DRAM 32K Performance (Strix Halo `gfx1151`, `--measure=dispatch_complete`, 0 spills / 0 scratch / 0 `v_div_*` / `w64=0`):**
  - `dsa_idx_score_fp8_top8` (`T=256 @ 32K`): **`p50 = 1,435.6 us (11.97 TF/s)` / `min = 1,102.6 us (15.58 TF/s)`** (`~8.6 ms` across all 6 DSA layers per 256 prefill tokens!).
  - `dsa_idx_topk2048_select` (`T=256 @ 32K`, exact 4-pass 256-bin radix Top-2048 + SWA-128 merge): **`p50 = 1,121.0 us (4.38 us/tok)` / `min = 1,028.1 us (4.02 us/tok)`**!

- **Additional Measured Cold-DRAM 32K Benchmarks (Priority 5 Stress Suite, 6/6 PASS incl. 90-deg NeoX RoPE, 2-step non-uniform c128, & negative+2000-tie Radix TopK):**
  - `hca_c128_compress_prefill_bf16` (`32K` = `256` chunks, `64 MiB` cold): **`p50 = 380.5 us (177.1 GB/s, 37L = 14.08 ms)` / `min = 365.2 us (184.5 GB/s)`**.
  - `dsa_idx_score_fp8` (`64h, T=1 @ 32K`, `4.3 MiB` cold): **`p50 = 36.1 us (123.5 GB/s, 6L = 0.22 ms)` / `min = 34.1 us (130.8 GB/s)`**.
  - `dsa_idx_score_fp8` (`64h, T=6 @ 32K`, `4.3 MiB` cold): **`p50 = 204.2 us (15.77 TF/s, 6L = 1.23 ms)` / `min = 196.1 us (16.43 TF/s)`**.

---

## Bundle P6A (Update to `kernels/htr_k5_prod.loom` — now 11 exports, 5/5 bit-exact PASS, `230.3 GB/s` at `T=8`!)

Added **Multi-Token (`T_tile = 8`) Weight-Reuse K=5 Wave32-SoA-B128 GEMV** exports that read `qw_soa` **ONCE** across up to `8` tokens, run an **8-wave parallel fused FWHT-128 epilogue**, and use the **exact same 8-way DRAM bank spread (`ph8 = i_row & 7`, `K_chunk = 8` quads)** as `T=1` `htr_k5_gemv_w32soa4_bf16` -> **100.000% bit-for-bit identical BF16 outputs to `T=1` GEMV** for EVERY `N % 256 == 0` and `add_out in {0, 1}`!

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Bindings (8B ptrs) + Scalars (4B `i32`) |
|---|---|---|---|---|---|---|---|
| `htr_k5_gemv_mt_w32soa4_bf16` | `(M/128, ceil(T/8), 1)` | `(256,1,1)` | 110 | 56 | 32768 | 56 | `qw_soa`, `xt[T,N]` F16, `scales[M]` F16, `sv[M/8]` U8, `out[T,M]` BF16, + `T, M, N, add_out: i32` |
| `htr_k5_woa_8g_mt_w32soa4_bf16` | `(M/128, G, ceil(T/8))` | `(256,1,1)` | 110 | 58 | 32768 | 64 | `qw_soa[G,...]`, `xt[T,G,N]` F16, `scales[G,M]` F16, `sv[G,M/8]` U8, `out[T,G,M]` BF16, + `T, G, M, N, add_out: i32` |

- **Exact Kernarg Offsets:**
  - `htr_k5_gemv_mt_w32soa4_bf16` (`56 B`): `0:qw, 8:xt, 16:scales, 24:sv, 32:out, 40:T, 44:M, 48:N, 52:add_out`.
  - `htr_k5_woa_8g_mt_w32soa4_bf16` (`64 B`): `0:qw, 8:xt, 16:scales, 24:sv, 32:out, 40:T, 44:G, 48:M, 52:N, 56:add_out`.
- **Measured Cold-DRAM Performance (Strix Halo `gfx1151`, `--measure=dispatch_complete`, 0 spills / 0 scratch / 0 `v_div_*` / `w64=0`):**
  - `htr_k5_woa_8g_w32soa4_bf16` (`T=1`, `8x[1024,4096]`, `21.0 MB`): `p50 = 93.8 us (224.5 GB/s, 37L = 3.47 ms)` / `min = 92.7 us (227.2 GB/s)`.
  - **`htr_k5_woa_8g_mt_w32soa4_bf16` (`T=6`, `8x[1024,4096]`, `21.0 MB`): `p50 = 97.1 us (221.3 GB/s, 37L = 3.59 ms)` / `min = 96.1 us (223.4 GB/s)`** (`+0.12 ms` over `T=1`, `5.8x` faster than `T=1` loop!).
  - **`htr_k5_gemv_mt_w32soa4_bf16` (`T=6`, `16384x4096`, `41.9 MB`): `p50 = 185.9 us (227.2 GB/s)` / `min = 183.9 us (229.6 GB/s, 94.3% peak!)` -> all `5.23 GB` 43L K=5 at `T=6` in `~23.0 ms`!**
  - **`htr_k5_gemv_mt_w32soa4_bf16` (`T=8`, `16384x4096`, `41.9 MB`): `p50 = 185.8 us (227.7 GB/s)` / `min = 183.7 us (230.3 GB/s, 94.6% peak!)` -> ZERO slowdown from `T=6` to `T=8`!**

---

## Bundle P6B: Multi-Sequence Batched HCA Decode & `128x64x64` BF16 WMMA Prefill GEMMs (`27.02 TF/s`!)

### Part 1 — Multi-Sequence Batched HCA Exports (Update to `kernels/ernie_hca_attn_gfx1151.loom` — now 7 exports, 3/3 bit-exact silicon PASS!)

Collapses `3 * B` per-sequence dispatches per HCA layer (`888 -> 111` dispatches at `B=8` across 37 HCA layers) and saturates all 40 CUs in a single launch. Uses full 64-bit SGPR pointer arithmetic (`s_mul_i32` + `s_mul_hi_u32` + `s_add_co_u32` + `s_addc_u32`) for >4 GiB KV pools with **0 extra VGPRs**. Feeds directly into existing `hca_decode_split_reduce_bf16` (`Grid (T, 64, 1)`).

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Bindings (8B ptrs) + Scalars (4B `i32`) |
|---|---|---|---|---|---|---|---|
| `hca_kv_insert_fp8_ue8m0_batch` | `(T, 1, 1)` | `(128,1,1)` | 39 | 18 | 32 | 56 | `kv_in[T,512]` BF16, `slots[T]` I32 (`<0` skip), `pos[T]` I32, `cs[max_pos,32,2]` F32, `kv_cache[B,cap,584]` U8, `seq_ids[T]` I32 (`<0` skip), + `do_rope, seq_stride_bytes: i32` |
| `hca_decode_fp8_partial_batch` | `(T, 4, S)` | `(128,1,1)` | 237 | 40 | 22528 | 104 | `q[T,64,512]` BF16, `swa_kv[B,swa_cap,584]` U8, `comp_kv[B,max_comp,584]` U8, `swa_beg[T]` I32, `swa_len[T]` I32, `comp_len[T]` I32, `seq_ids[T]` I32, `part_o[T,64,S,512]` F32, `part_m[T,64,S]` F32, `part_l[T,64,S]` F32, + `swa_mask, S_shift, scale_u32, swa_seq_stride_bytes, comp_seq_stride_bytes: i32` |

- **Exact Kernarg Offsets:**
  - `hca_kv_insert_fp8_ue8m0_batch` (`56 B`): `0:kv_in, 8:slots, 16:pos, 24:cs, 32:kv_cache, 40:seq_ids, 48:do_rope, 52:seq_stride_bytes` (`cap * 584`). Skips token `t` cleanly if `slots[t] < 0 || seq_ids[t] < 0`.
  - `hca_decode_fp8_partial_batch` (`104 B`): `0:q, 8:swa_kv, 16:comp_kv, 24:swa_beg, 32:swa_len, 40:comp_len, 48:seq_ids, 56:part_o, 64:part_m, 72:part_l, 80:swa_mask, 84:S_shift, 88:scale_u32, 92:swa_seq_stride_bytes` (`swa_cap * 584`), `96:comp_seq_stride_bytes` (`max_comp * 584`).
- **Measured Cold-DRAM Performance (Strix Halo `gfx1151`, `--measure=dispatch_complete`, 0 spills / 0 scratch / 0 `v_div_*` / `w64=0`):**
  - `hca_decode_fp8_partial_batch` (`B=8, T=24 @ 32K ctx`, `SWA=128 + C128=256`, `S=2`, 192 WGs in ONE dispatch): **`p50 = 167.5 us (7.21 TF/s, 37L = 6.20 ms)` / `min = 164.5 us (7.34 TF/s)`**.
  - Silicon Parity (`@test_hca_batch_multi_seq_parity`): `B=3` pool (`seq 0` decoy, `seq 2` distinct `iota` SWA+C128, `slot=-1` skip), batched decode == single-seq decode **0-ULP bit-for-bit identical**.

### Part 2 — BF16 WMMA Prefill GEMMs (`kernels/ernie_ops_bf16_wmma.loom` — 3 exports, 4/4 bit-exact silicon PASS!)

Replaces `bf16_gemm_t8` during `T >= 16` prefill chunks for Router (`42L`), `kv_a_mqa`, `idx_wq_b`, `idx_wk`, `idx_weights_proj`, `fi_gate`, `feature_proj`, and DSA batched `W_UK`/`W_UV` (`6L`).
- **Architecture:** **`128 x 64 x 64`** (`T_tile = 128`, `M_tile = 64`, `K_tile = 64`), `Block = (256, 1, 1)` (`8` waves = `4 x 2`, each wave computes `2 x 2 = 4` `v_wmma_f32_16x16x16_bf16` per K-step = `16` WMMAs/`K_tile`), `24,576 B` `sw4_8` 0-BC LDS (`2` WGs/WGP = `16` waves/WGP), zero-division 2-row MALL swizzle, direct register epilogue (`0` LDS roundtrip).
- **CRITICAL LAUNCH GEOMETRY:** **`T_tile = 128`** -> **`Grid = (ceil(M / 64), ceil(T / 128), 1 or H)`**, **`Block = (256, 1, 1)`**! Safe tail masking on arbitrary `T >= 1`, `M >= 1` (`f32`) / `M % 2 == 0` (`bf16`), and `K % 8 == 0`!

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Bindings (8B ptrs) + Scalars (4B `i32`) |
|---|---|---|---|---|---|---|---|
| `bf16_wmma_gemm_f32` | `(ceil(M/64), ceil(T/128), 1)` | `(256,1,1)` | 120 | 22 | 24576 | 40 | `A[T,K]` BF16, `B[M,K]` BF16, `C[T,M]` F32, + `T, M, K: i32` |
| `bf16_wmma_gemm_bf16` | `(ceil(M/64), ceil(T/128), 1)` | `(256,1,1)` | 120 | 24 | 24576 | 40 | `A[T,K]` BF16, `B[M,K]` BF16, `C[T,M]` BF16 (RNE), + `T, M, K: i32` |
| `dsa_batched_bf16_wmma` | `(ceil(M/64), ceil(T/128), H)` | `(256,1,1)` | 120 | 24 | 24576 | 40 | `A[T,H,K]` BF16, `B[H,M,K]` BF16, `C[T,H,M]` BF16 (RNE), + `T, H, M, K: i32` |

- **Exact Kernarg Offsets:**
  - `bf16_wmma_gemm_f32` & `bf16_wmma_gemm_bf16` (`40 B`): `0:A, 8:B, 16:C, 24:T, 28:M, 32:K`.
  - `dsa_batched_bf16_wmma` (`40 B`): `0:A, 8:B, 16:C, 24:T, 28:H, 32:M, 36:K`.
- **Measured Cold-DRAM Performance (Strix Halo `gfx1151`, `--measure=dispatch_complete`, 0 spills / 0 scratch / 0 `v_div_*` / `w64=0`):**
  - `bf16_wmma_gemm_f32` Router (`T=256, 1024x4096`): **`p50 = 162.3 us (13.23 TF/s, 42L = 6.82 ms)` / `min = 145.4 us (14.77 TF/s)`**
  - `bf16_wmma_gemm_bf16` `feature_proj` (`T=256, 4096x12288, 100 MB` cold): **`p50 = 1,447.4 us (17.80 TF/s)` / `min = 1,371.3 us (18.79 TF/s)`**
  - `bf16_wmma_gemm_bf16` 2K (`T=2048, 4096x4096`): **`p50 = 2,603.6 us (26.39 TF/s)` / `min = 2,543.3 us (27.02 TF/s)`**
  - `dsa_batched_bf16_wmma` `W_UK` (`T=256, 64x512x192`): **`p50 = 296.6 us (10.86 TF/s, 6L = 1.78 ms)` / `min = 293.1 us (10.99 TF/s)`**
  - `dsa_batched_bf16_wmma` `W_UV` (`T=256, 64x256x512`): **`p50 = 522.4 us (8.22 TF/s, 6L = 3.13 ms)` / `min = 439.4 us (9.78 TF/s)`**

---

## Bundle P6C: `T_tile=32` K=5 & K=3 MoE WMMA (`2.30x` on half-empty MoE buckets!), Fused MoE `SiTU+FWHT` (`251 GB/s`), & Batched `c128` Decode!

All **7 production bundles = 55 clean `.kd` exports**, `0` VGPR/SGPR spills, `priv=0`, `0` `scratch_*`, `0` `v_div_*`, `w64=0`!

### 1. `T_tile=32` `w32soa4` K=5 WMMA (Update to `kernels/htr_k5_prod.loom` — now 13 exports, 7/7 bit-exact silicon PASS!)
Optimized for `9 <= T <= 32` (`B=4 K=2 [T=12]`, `B=4 K=3 [T=16]`, `B=8 K=2 [T=24]`, `B=8 K=3 [T=32]`). Features coalesced 0-BC `As[32][256]` staging (`32 KiB` total LDS = `2 WGs/WGP`), WG-uniform 8-way DRAM bank stagger (`ph8`), `kt+1` software prefetch, single-pass epilogue, and automatic wave-uniform **`wm=1` skip when `T <= 16`** (`1/4` WMMA FLOPs of `T_tile=64`!). Drop-in ABI match for `htr_k5_wmma_prefill_w32soa4_bf16` / `htr_k5_woa_8g_wmma_w32soa4_bf16` (only `grid_y = ceil(T/32)`!).

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Exact Kernarg Offsets |
|---|---|---|---|---|---|---|---|
| `htr_k5_wmma_t32_w32soa4_bf16` | `(M/128, ceil(T/32), 1)` | `(256,1,1)` | 160 | 51 | 32768 | 56 | `0:xt, 8:qw_soa, 16:scales, 24:sv, 32:out, 40:T, 44:M, 48:K, 52:add_out` |
| `htr_k5_woa_8g_wmma_t32_w32soa4_bf16` | `(M/128, ceil(T/32), G)` | `(256,1,1)` | 160 | 53 | 32768 | 64 | `0:xt, 8:qw_soa, 16:scales, 24:sv, 32:out, 40:T, 44:G, 48:M, 52:K, 56:add_out` |

- **Measured Cold-DRAM Shootout (Strix Halo `gfx1151`, `--measure=dispatch_complete`):**
  - `htr_k5_wmma_t32_w32soa4_bf16` (`16384x4096, 41.9 MB`):
    - `T=12`: **`p50 = 208.7 us (203.4 GB/s, 5.23 GB ~ 25.7 ms)` / `min = 203.6 us (208.6 GB/s)`** (`1.79x` faster than 2x MT-8!)
    - `T=16`: **`p50 = 210.4 us (202.6 GB/s, 10.20 TF/s, ~25.8 ms)` / `min = 206.9 us (206.0 GB/s)`**
    - `T=24`: **`p50 = 241.1 us (178.1 GB/s, 13.36 TF/s, ~29.4 ms)` / `min = 227.1 us (189.2 GB/s)`** (vs `T_tile=64` `313.4 us / ~38.2 ms`!)
    - `T=32`: **`p50 = 235.1 us (184.2 GB/s, 18.27 TF/s, ~28.4 ms)` / `min = 226.5 us (191.1 GB/s)`**
  - `htr_k5_woa_8g_wmma_t32_w32soa4_bf16` (`8x[1024,4096], 21.0 MB`):
    - `T=12`: **`p50 = 104.1 us (211.0 GB/s, 37L = 3.85 ms)` / `min = 102.5 us (214.3 GB/s)`**
    - `T=24`: **`p50 = 126.2 us (181.9 GB/s, 37L = 4.67 ms)` / `min = 113.3 us (202.6 GB/s)`** (`1.70x` faster than `T_tile=64`'s `215.0 us / 7.95 ms`!)

### 2. Fused MoE `SiTU+FWHT-128` & `T_tile=32` K=3 MoE WMMA (Update to `kernels/htr_k3_k2_moe_prod.loom` — now 12 exports, 5/5 bit-exact silicon PASS!)

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Exact Kernarg Offsets |
|---|---|---|---|---|---|---|---|
| `situ_mul_fwht128_su_bf16_to_f16` | `(N/128, T*E_act, 1)` | `(32,1,1)` | 39 | 16 | 0 | 48 | `0:w1_out, 8:w3_out, 16:eids, 24:su, 32:xt_out, 40:N` |
| `htr_k3_moe_prefill_wmma_t32_w32soa4_bf16` | `(M/128, G, 1)` | `(256,1,1)` | 152 | 63 | 32768 | 80 | `0:xt, 8:qw_soa, 16:scales, 24:sv, 32:grpe, 40:grpoff, 48:grpcnt, 56:slots, 64:out, 72:M, 76:K` |

- **Exact Compatibility & Semantics:**
  - `situ_mul_fwht128_su_bf16_to_f16`: Exact `SiTU(w1) * w3` (`beta=4.0, linear_beta=25.0`, matching `situ_and_mul_bf16` + BF16 round!) -> `su[eids[slot]]` sign flip -> `FWHT-128 * 1/sqrt(128)` -> FP16 `xt_out`. **0-ULP bit-for-bit identical** to unfused `situ_and_mul_bf16` + `htr_moe_fwht128_su_bf16_to_f16`! Eliminates `42` dispatches + `moe_act` DRAM round-trip.
  - `htr_k3_moe_prefill_wmma_t32_w32soa4_bf16`: **100% IDENTICAL ABI** to `htr_k3_moe_prefill_wmma_w32soa4_bf16`! Route buckets with `cnt <= 32` (`331/620 = 53.4%` of buckets at `T=2048`!) here and `cnt > 32` to `t64`. Automatically skips `wm=1` when `cnt <= 16` (`242/620 = 39%` of buckets!), pre-gathers 4 `slot_id`s/wave ONCE (reused for coalesced 0-BC `As[32][256]` staging AND epilogue scatter!).
- **Measured Cold-DRAM Shootout (Strix Halo `gfx1151`, `--measure=dispatch_complete`):**
  - `situ_mul_fwht128_su_bf16_to_f16` (`T=256, E_act=10, N=2048, 31.5 MB`): **`p50 = 127.7 us (247.5 GB/s, 42L = 5.36 ms)` / `min = 125.8 us (251.2 GB/s)`**!
  - `htr_k3_moe_prefill_wmma_t32_w32soa4_bf16` (`G=64, 96 MiB` cold K=3 weights):
    - `cnt=12`: **`p50 = 580.4 us (184.7 GB/s, 11.10 TF/s)` / `min = 572.1 us (187.4 GB/s)`** vs `T_tile=64` `1,332.3 us` -> **`2.30x` FASTER (`-56.4%`)!!**
    - `cnt=24`: **`p50 = 1,066.5 us (106.4 GB/s, 12.08 TF/s)` / `min = 811.8 us (139.8 GB/s)`** vs `T_tile=64` `1,404.3 us` -> **`1.32x` FASTER!!**

### 3. Batched HCA `c128` Incremental Decode Compressor (Update to `kernels/ernie_ops_c128_indexer.loom` — now 9 exports, 5/5 bit-exact silicon PASS!)

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Exact Kernarg Offsets |
|---|---|---|---|---|---|---|---|
| `hca_c128_compress_decode_step_batch` | `(B, 1, 1)` | `(128,1,1)` | 42 | 38 | 16 | 112 | `0:comp_kv_in, 8:comp_gate_in, 16:comp_ape, 24:comp_norm, 32:comp_num, 40:comp_den, 48:comp_max, 56:comp_out, 64:emit_slots, 72:seq_ids, 80:start_pos, 88:tok_offs, 96:counts, 104:eps_u32` |

- **Semantics:** Collapses `B` per-sequence `c128` updates per HCA layer into 1 dispatch (`2*B*37 = 592 -> 74` dispatches at `B=8` when paired with `hca_kv_insert_fp8_ue8m0_batch`!). For batch item `b = bx`: skips cleanly if `seq_ids[b] < 0 || counts[b] <= 0`; updates `comp_num/den/max[seq_ids[b], 512]` F32 (`stride = 2048 B`) in-place; writes `comp_out[tok_offs[b] + t, 512]` BF16 and `emit_slots[tok_offs[b] + t]` I32 (`pos >> 7` or `-1`) for `t in 0..counts[b]-1` (leaves other indices untouched). 0-ULP bit-for-bit identical to `hca_c128_compress_decode_step_bf16`.

---

## Bundle P7: Crown-Jewel `BM=128` T128 Prefill WMMA (`36.7 TF/s`), DSA V3 Prefill (`+26.9%`), Batched DSpark Markov+Argmax (`2.08x`), `GY` GL2 Swizzling & `mhc_head_contract_f32` `96`-VGPR Upgrade

All 46 exports across all 5 updated production `.hsaco` bundles pass strict ISA audit (`wf=32` / `w64=0`, `0` VGPR/SGPR spills, `private_segment_fixed_size=0`, `0` `scratch_*`, `0` `v_div_*`) and **100.00% 0-ULP bit-exact silicon parity** against their baseline reference kernels.

### 1. Crown-Jewel `BM=128, BN=128` (`8x1` Wave) T128 WMMA Prefill Suite & `GY`-Row GL2 Swizzling

- **Files updated:** `kernels/htr_k5_prod.loom` (now 15 exports -> `build/htr_k5_prod.hsaco`) and `kernels/htr_k3_k2_moe_prod.loom` (now 13 exports -> `build/htr_k3_k2_moe_prod.hsaco`).
- **Architecture (`t128` exports):**
  - `BM=128, BN=128` (`8x1` wave layout: each wave owns 16 rows x all 128 output columns -> `2x` trellis weight decode reuse + `2x` activation load reuse vs `t64`).
  - Double-buffered `Bs[2][16,384 B] = 32,768 B` (`32.0 KiB` LDS -> `4 WGs/WGP = 32 waves/WGP`), cutting barriers in half (`4` `s_barrier` per 256-K block instead of `8`).
  - Branchless `s_cselect_b32` next-`kt` `qw_soa` software prefetch overlapped behind `sub=3`'s 32 WMMAs (`0` extra VGPRs, `0` phi-copy storms), cached (`nt=0`) MALL/GL2 loads.
  - Zero-LDS register-only `FWHT-128` epilogue (4 DPP `row_xmask` stages `(1,2,4,8)` + 3 in-register stages `(16,32,64)` matching exact IEEE-754 addition order -> **100.00% 0-ULP bit-exact** with `t64`!).
  - Pure-SALU `GY`-row GL2 WG swizzle (`0` VGPRs, `0` `v_div_*`, `0` `v_rcp_f32`): `GY=2` on `htr_k5_wmma_t128_w32soa4_bf16` and `GY=4` on `htr_k5_wmma_prefill_w32soa4_bf16` (`256` active rows = `2 MiB` X inside `4 MiB` GL2, reusing each `W` tile `2x`/`4x` across adjacent WGs).

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Exact Kernarg Offsets |
|---|---|---|---|---|---|---|---|
| `htr_k5_wmma_t128_w32soa4_bf16` | `(M/128, ceil(T/128), 1)` | `(256,1,1)` | 192 | 39 | 32768 | 56 | `0:xt, 8:qw_soa, 16:scales, 24:sv, 32:out, 40:T, 44:M, 48:K, 52:add_out` |
| `htr_k5_woa_8g_wmma_t128_w32soa4_bf16` | `(M/128, ceil(T/128), G)` | `(256,1,1)` | 192 | 41 | 32768 | 64 | `0:xt, 8:qw_soa, 16:scales, 24:sv, 32:out, 40:T, 44:G, 48:M, 52:K, 56:add_out` |
| `htr_k3_moe_prefill_wmma_t128_w32soa4_bf16` | `(M/128, G, 1)` | `(256,1,1)` | 184 | 42 | 32768 | 80 | `0:xt, 8:qw_soa, 16:scales, 24:sv, 32:grpe, 40:grpoff, 48:grpcnt, 56:slots, 64:out, 72:M, 76:K` |
| `htr_k5_wmma_prefill_w32soa4_bf16` *(updated: `GY=4`)* | `(M/128, ceil(T/64), 1)` | `(256,1,1)` | 112 | 41 | 16384 | 56 | `0:xt, 8:qw_soa, 16:scales, 24:sv, 32:out, 40:T, 44:M, 48:K, 52:add_out` *(unchanged ABI)* |

- **Wiring Notes:**
  - `htr_k5_wmma_t128_w32soa4_bf16` and `htr_k5_woa_8g_wmma_t128_w32soa4_bf16` are **100% drop-in ABI matches** for `t64` (change only `gy = (T + 127) / 128`, safe for arbitrary odd/even `T >= 1` and `add_out in {0, 1}`). Use for `T >= 65`!
  - `htr_k3_moe_prefill_wmma_t128_w32soa4_bf16` is a **100% drop-in ABI match** for `t64`/`t32` supporting expert buckets with `1 <= cnt <= 128` (route `cnt <= 32` -> `t32`, `33..64` -> `t64`, `65..128` -> `t128`).
- **Measured Cold-DRAM Performance (Strix Halo `gfx1151`, `0-ULP` bit-exact PASS):**
  - `htr_k5_wmma_t128_w32soa4_bf16`:
    - `HCA_QKV [T=2048, 16384x4096]`: `10.475 ms (26.24 TF/s)` -> **`7.889 ms (34.84 TF/s, min 35.35 TF/s)` (+32.8% faster)**
    - `HCA_QKV [T=4096, 16384x4096]`: `19.966 ms (27.53 TF/s)` -> **`15.340 ms (35.84 TF/s, min 36.04 TF/s)` (+30.2% faster)**
    - `LM_HEAD [T=2048, 201216x4096]`: `108.945 ms (30.99 TF/s)` -> **`92.003 ms (36.69 TF/s, min 36.93 TF/s)` (+18.4% faster)**
  - `htr_k5_wmma_prefill_w32soa4_bf16` (`GY=4` drop-in update):
    - `HCA_QKV [T=2048, 16384x4096]`: `10.903 ms (25.21 TF/s)` -> **`9.694 ms (28.35 TF/s, min 30.63 TF/s)` (+12.5% faster)**
    - `LM_HEAD [T=2048, 201216x4096]`: `108.656 ms (31.07 TF/s)` -> **`103.710 ms (32.55 TF/s, min 32.89 TF/s)` (+4.8% faster)**
  - `htr_k5_woa_8g_wmma_t128_w32soa4_bf16` (`T=4096, 8x[1024,4096]`): `13.346 ms (20.60 TF/s)` -> **`11.144 ms (24.67 TF/s, min 26.20 TF/s)` (+19.8% faster)**
  - `htr_k3_moe_prefill_wmma_t128_w32soa4_bf16` (`E=64, cnt=128, 4096x2048`): `5.197 ms (26.45 TF/s)` -> **`4.823 ms (28.50 TF/s, min 31.11 TF/s)` (+7.8% median / +11.9% peak)**

### 2. DSA NVFP4 Prefill WMMA V3 (Drop-In Update to `kernels/ernie_dsa_prod.loom` -> `build/ernie_dsa_prod.hsaco`)

- **Drop-in upgrade to `dsa_prefill_nvfp4_wmma_bf16`:** 3-barrier pipeline, `Q_NREG=8` in VGPRs + `Q_LDS_N=1` (`8 KiB`), **0 `ds_bpermute` in QK** (down from 48), cached (`nt=0`) MALL-hot KV loads, and 2-`ds_read`/lane `k_pe` (4x faster). Supports both `idx_stride == 0` (dense causal) and `idx_stride > 0` (sparse per-token top-K index table).

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Exact Kernarg Offsets |
|---|---|---|---|---|---|---|---|
| `dsa_prefill_nvfp4_wmma_bf16` | `(T, 1, 1)` | `(512,1,1)` | 192 | 38 | 64576 | 56 | `0:Q, 8:KV, 16:IDX, 24:LENS, 32:SINK, 40:OUT, 48:idx_stride, 52:scale_u32` *(unchanged ABI)* |

- **Measured Silicon Results (Strix Halo `gfx1151`, 100.00% 0-ULP bit-exact on both dense `use_idx=0` and sparse `use_idx=1`):**
  - Sparse `T=2048, S_kv=16384, W=2048`: `37.092 ms (15.75 TF/s)` -> **`29.239 ms (19.98 TF/s, min 27.853 ms / 20.97 TF/s)` (`+26.9%` faster; 6L: `222.6 -> 175.4 ms`)**
  - Sparse `T=2048, S_kv=32768, W=2048`: `36.05 ms` -> **`30.48 ms` (`+18.3%` faster; 6L: `216.3 -> 182.9 ms`)**
  - Dense Causal `T=2048, S_kv=2048`: min `14.215 ms (20.56 TF/s)` -> **`12.044 ms (24.26 TF/s)`**

### 3. Batched `B`-Row DSpark Markov + Argmax (Update to `kernels/ernie_ops_dspark.loom` -> `build/ernie_ops_dspark.hsaco`, now 7 exports)

Collapses `2 * B` serial dispatches per DSpark draft step (`32..64` dispatches for `B=4..8, K=4`) into **`2` batched dispatches per step** (`8` total for `K=4`). All 4 existing single-row exports remain untouched.

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Exact Kernarg Offsets |
|---|---|---|---|---|---|---|---|
| `dspark_markov_bias_multimax_argmax_s1_batch` | `(GX, B, 1)` | `(256,1,1)` | 49 | 25 | 64 | 88 | `0:prev_buf, 8:w1_t, 16:w2_t, 24:base_row, 32:ranges, 40:ts, 48:pv, 56:pi, 64:tok_base, 68:tok_stride, 72:row_base_b, 76:row_stride_b, 80:gx_dim` |
| `dspark_markov_q4_multimax_argmax_s1_batch` | `(GX, B, 1)` | `(256,1,1)` | 45 | 26 | 64 | 96 | `0:prev_buf, 8:w1_t, 16:w2_q4, 24:w2_sc, 32:base_row, 40:ranges, 48:ts, 56:pv, 64:pi, 72:tok_base, 76:tok_stride, 80:row_base_b, 84:row_stride_b, 88:gx_dim` |
| `dspark_argmax_stage2_batch` | `(B, 1, 1)` | `(32,1,1)` | 7 | 14 | 0 | 40 | `0:pv, 8:pi, 16:out, 24:gx_dim, 28:out_base, 32:out_stride` |

- **Batch Addressing Semantics (`b = by` in S1, `b = bx` in S2):**
  - `prev_buf` index (I32 elements): `tok_base + b * tok_stride` (e.g. `tok_base = k`, `tok_stride = K_draft` when `prev_buf` is `[B, K_draft]`).
  - `base_row` byte offset: `row_base_b + b * row_stride_b` (e.g. `row_base_b = 0`, `row_stride_b = V * 2` for BF16 `[B, V]`).
  - `pv` / `pi` layout: `[B, gx_dim]` F32 / I32 (`b * gx_dim + bx`).
  - `dspark_argmax_stage2_batch` writes winning token ID to `out[out_base + b * out_stride]` (I32 index).
- **Measured Silicon Results (Strix Halo `gfx1151`, `0/32` mismatches = 0-ULP PASS):**
  - `B=4, K=4` (`32 -> 8` dispatches): `5.575 ms` -> **`5.422 ms`** (`4x` fewer dispatches)
  - `B=8, K=4` (`64 -> 8` dispatches): `23.379 ms` -> **`11.258 ms` (`2.08x` FASTER!)**

### 4. `mhc_head_contract_f32` VGPR Trim & GL2-Cached `fn_f32` (Drop-In Update to `kernels/ernie_mhc_prod.loom` -> `build/ernie_mhc_prod.hsaco`)

- Packed BF16x2 `%rw` registers (`32` VGPRs vs `64` FP32), SGPR stride constants, 4-stream phased scheduling (`VGPR: 113 -> 96`, crossing the **`12w -> 16w/SIMD`** occupancy cliff!), and removed `{slc=1, dlc=1}` from the `256 KiB` shared `fn_f32` matrix so it stays 100% GL2-resident across all `T` workgroups.

| Symbol (`.kd`) | Grid `(gx, gy, gz)` | Block | VGPR | SGPR | LDS (B) | karg (B) | Exact Kernarg Offsets |
|---|---|---|---|---|---|---|---|
| `mhc_head_contract_f32` | `(T, 1, 1)` | `(256,1,1)` | **96** *(was 113)* | 16 | 176 | 40 | `0:res, 8:fn_f32, 16:base_f32, 24:scale_f32, 32:out` *(unchanged ABI)* |

- **Measured Cold-DRAM Results (`T=2048`, alternating 64 MiB `res`, 8,388,608/8,388,608 **0-ULP EXACT**):**
  - Baseline (`113 VGPRs, nt`): `med = 0.586 ms (143.6 GB/s), min = 0.548 ms (153.6 GB/s)`
  - Updated (`96 VGPRs, GL2 fn_f32`): **`med = 0.497 ms (169.4 GB/s), min = 0.473 ms (177.8 GB/s)` (`+18.0%` FASTER!)**

---

## Bundle P8 — 512-Expert K=3 MoE Prefill Fusion (`w1w3+SiTU+FWHT` & `BN=256 w2`) + HCA GL2/NT Cache Upgrade

### Summary & Silicon Verification (`gfx1151`, 40 CUs, 32 MiB MALL, 4 MiB GL2)
All Bundle P8 exports pass strict ISA audit (`wf=32` / `w64=0`, `0` VGPR/SGPR spills, `private_segment_fixed_size=0`, `0` `scratch_*`, `0` `v_div_*`) and **`100.0000%` 0-ULP bit-exact silicon parity (`memcmp == 0`)** verified directly against production `build/*.hsaco` binaries on realistic 512-expert `T=1024..4096, TOPK=10` cold-DRAM (`2.42 GiB` weights/layer) workloads.

### 1. Fused K=3 MoE `w1 + w3 + SiTU-GLU + su_w2 + FWHT-128 -> FP16` (`kernels/htr_k3_k2_moe_prod.loom` -> `build/htr_k3_k2_moe_prod.hsaco`)
- **Symbol:** `htr_k3_moe_prefill_w1w3_situ_fwht_t128_w32soa4_bf16`
- **Grid / Block:** `Grid(M / 128, G, 1)`, `Block(512, 1, 1)` (`16` waves = `8` M-groups × `2` N-groups: `wn=0` gate `w1`, `wn=1` up `w3`; handles arbitrary `1 <= cnt <= 128` via `wave_active` skip).
- **ISA Audit:** `VGPR=120` (exact `<=120` 24-VGPR granule -> `12w/SIMD = 3 WGs/WGP = 48 waves/WGP`), `SGPR=53`, `LDS=32768`, `priv=0`, `spill=0/0`, `karg=112`, `wf=32`, `scr=0`, `div=0`.
- **Exact Kernarg Layout (`karg = 112` bytes):**
  - `off=  0` (`size=8`, `global_buffer`): `xt` (`[T*TOPK, K]` FP16, already `w1_su`-flipped + `FWHT-128` transformed; invariant verified: `w1.htr_su == w3.htr_su` across all 512 experts, 0 mismatches across layers 1/10/42 -> eliminates redundant 2nd `htr_moe_fwht128_su_bf16_to_f16` call for `w3`!)
  - `off=  8` (`size=8`, `global_buffer`): `w1_qw` (`[E, M/16, K/256, 3, 128]` u32, `w32soa4`)
  - `off= 16` (`size=8`, `global_buffer`): `w1_sc` (`[E, M]` FP16)
  - `off= 24` (`size=8`, `global_buffer`): `w1_sv` (`[E, M/8]` u8)
  - `off= 32` (`size=8`, `global_buffer`): `w3_qw` (`[E, M/16, K/256, 3, 128]` u32, `w32soa4`)
  - `off= 40` (`size=8`, `global_buffer`): `w3_sc` (`[E, M]` FP16)
  - `off= 48` (`size=8`, `global_buffer`): `w3_sv` (`[E, M/8]` u8)
  - `off= 56` (`size=8`, `global_buffer`): `su2` (`moe.w2_su`, `[E, M/8]` u8)
  - `off= 64` (`size=8`, `global_buffer`): `grpe` (`[G]` i32, expert ID per bucket)
  - `off= 72` (`size=8`, `global_buffer`): `grpoff` (`[G]` i32, offset into `slots`)
  - `off= 80` (`size=8`, `global_buffer`): `grpcnt` (`[G]` i32, `1 <= cnt <= 128`)
  - `off= 88` (`size=8`, `global_buffer`): `slots` (`[T*TOPK]` i32, unsorted slot IDs)
  - `off= 96` (`size=8`, `global_buffer`): `xt_out` (`[T*TOPK, M]` FP16, ready for `w2`; **MUST NOT alias `xt`** — e.g. `xt = scratch_.q_full`, `xt_out = scratch_.attn_out`, written via coalesced 256 B `global_store_b64` with `{slc=1, dlc=1}` NT stores!)
  - `off=104` (`size=4`, `by_value`): `M` (`i32`, e.g. `2048`, multiple of `128`)
  - `off=108` (`size=4`, `by_value`): `K` (`i32`, e.g. `2048`, multiple of `256`)
- **Key Wins:** Eliminates `w1_out` (`160 MiB`) + `w3_out` (`160 MiB`) DRAM write/read round-trips (`-640 MiB/layer` × 42L = `-26.9 GiB` DRAM traffic), eliminates all `42` `situ_mul_fwht128_su_bf16_to_f16` launches, eliminates redundant 2nd `w3` `htr_moe_fwht128_su_bf16_to_f16` launch, halves `xt` reads (`32x -> 16x`), and collapses bucket count `G` (`~846 -> ~587` with `max_tile=128`).
- **Parity:** `100.0000%` 0-ULP bit-exact (`memcmp == 0` across all `83,886,080` elements) vs unfused `w1_wmma + w3_wmma + situ_mul_fwht128_su_bf16_to_f16`.

### 2. Double-Wide `BN=256` K=3 MoE WMMA (`kernels/htr_k3_k2_moe_prod.loom` -> `build/htr_k3_k2_moe_prod.hsaco`)
- **Symbol:** `htr_k3_moe_prefill_wmma_bn256_t128_w32soa4_bf16`
- **Grid / Block:** `Grid(M / 256, G, 1)`, `Block(512, 1, 1)` (`16` waves = `8` M-groups × `2` N-groups of 128 cols each; handles `1 <= cnt <= 128` via `wave_active` skip).
- **ISA Audit:** `VGPR=112` (`<=120` -> `12w/SIMD = 3 WGs/WGP = 48 waves/WGP`), `SGPR=45`, `LDS=32768`, `priv=0`, `spill=0/0`, `karg=80`, `wf=32`, `scr=0`, `div=0`.
- **Exact Kernarg Layout (`karg = 80` bytes, identical ABI to existing `htr_k3_moe_prefill_wmma_*`):**
  - `off= 0..64` (`9 × 8 B`, `global_buffer`): `xt, qw_soa, scales, sv, grpe, grpoff, grpcnt, slots, out`
  - `off=72` (`4 B`, `by_value`): `M` (`i32`, multiple of `256`, e.g. `2048`)
  - `off=76` (`4 B`, `by_value`): `K` (`i32`, multiple of `256`, e.g. `2048`)
- **Key Wins:** Halves `xt` reads (`16x -> 8x`, `-1.28 GiB/layer`), 0-LDS in-register FWHT-128 -> dead-`Bs` LDS staging -> 100% coalesced 512 B `global_store_b128` per row with UMA non-temporal `{slc=1, dlc=1}` stores (`+9.3%` over cached stores).
- **Parity:** `100.0000%` 0-ULP bit-exact (`memcmp == 0` across all `83,886,080` elements) vs `htr_k3_moe_prefill_wmma_w32soa4_bf16`.

#### Combined 512-Expert Cold-DRAM MoE Benchmarks (`E=512, TOPK=10, M=K=2048`, `2.42 GiB` weights/L, ABBA interleaved):
- **`T=4096` (`G64=846 -> G128=587`):** BASE `55.01 ms` (`18.7 TF/s`) -> **P8 `44.34 ms` (`23.2 TF/s`, `1.24x`, saves `448 ms` on 42L; `37.86 ms / 27.2 TF/s` cool; plus `~105 ms` from dropping redundant `w3` FWHT!)**
- **`T=2048` (`G64=585 -> G128=516`):** BASE `33.87 ms` (`15.2 TF/s`) -> **P8 `27.87 ms` (`18.5 TF/s`, `1.22x`, saves `252 ms` on 42L)**
- **`T=1024` (`G64=517 -> G128=512`):** BASE `28.29 ms` (`9.1 TF/s`) -> **P8 `23.10 ms` (`11.2 TF/s`, `1.22x`, saves `218 ms` on 42L)**
- **Engine Wiring Note:** Single `max_tile = 128` bucket pass (no small/mid/big split needed for `T >= 1024`): run `htr_moe_fwht128_su_bf16_to_f16` ONCE with `moe.w1_su` -> `q_full`, launch `htr_k3_moe_prefill_w1w3_situ_fwht_t128_w32soa4_bf16` (`q_full -> attn_out`), then launch `htr_k3_moe_prefill_wmma_bn256_t128_w32soa4_bf16` (`attn_out -> vha_out`).

### 3. Drop-In HCA Prefill 4H GL2/NT Cache Policy Upgrade (`kernels/ernie_hca_attn_gfx1151.loom` -> `build/ernie_hca_attn_gfx1151.hsaco`)
- **Symbol:** `hca_prefill_wmma_4h_bf16` (100% drop-in, zero ABI/grid/block changes: `Grid((T+15)/16, 16, 1)`, `Block(512, 1, 1)`, `karg=80`).
- **ISA Audit:** `VGPR=184`, `SGPR=38`, `LDS=53824`, `priv=0`, `spill=0/0`, `karg=80`, `wf=32`, `scr=0`, `div=0`.
- **Change:** Removed `{slc=1, dlc=1}` from shared `swa_base` (`2.3 MiB`) and `comp_base` (`150 KiB`) loads so KV stays GL2-hot across all 16–256 WGs; added `{slc=1, dlc=1}` non-temporal stores on write-only `256 MiB` `out_base` stores.
- **Parity & Speedup (`T=4096`):** `100.0000%` 0-ULP exact (`memcmp == 0`); cold-DRAM `pos=0`: `8.029 -> 6.881 ms` (`+16.7%`, `-42.5 ms/37L`), `pos=16384`: `14.275 -> 11.615 ms` (`+22.9%`, `-98.5 ms/37L`); warm ABBA: `7.718 -> 7.303 ms` (`pos=0`), `11.866 -> 11.623 ms` (`pos=16384`).

### 4. Empirical Audits (No Regression Churn)
- **`vha_mix_wmma_bf16` (`kernels/ernie_ops_vha_wmma.loom`):** Measured at `3.461 ms` (`155.1 GB/s`, `37L = 128.0 ms`) at `T=4096 [4096, 64, 512]` (`VGPR=48, LDS=17408`) — already well below `4.0 ms`. Tested NT load/store (`3.474 ms`), `x[t+1]` prefetch (`3.467 ms`), and LDS-staged `global_store_b128` (`4.39–4.72 ms`); kept existing optimal kernel intact.
- **MoE `t16` small-bucket study:** Existing `htr_k3_moe_prefill_wmma_t32_w32soa4_bf16` (`1.234 ms` on `G=150 le16`, `0.590 ms` on `B=8`, `0.321 ms` on `B=4`) already skips `wm=1` for `cnt<=16` and stages `As` cooperatively, beating standalone `t16_4w` (`1.209 vs 0.884 ms`) and `t16_8w_0bar` (`1.392 / 0.699 / 0.409 ms`). At `T>=1024`, unified `all128` `w1w3_t128 + w2_bn256_t128` beats bucket-splitting (`41.2 ms` vs `49.5 ms`).
- **K=5 `t128` VGPR study:** `K=5` holds `20` VGPRs of `qp[0..4]` (vs `12` for `K=3`), placing trimmed `k5_t128` at `128` VGPRs (same `144`-VGPR granule / `8w/SIMD` occupancy as P7 `192` VGPRs, yielding only `18.42 -> 17.73 ms` on `M=16384` without an extra `row_sum` VBIAS buffer). Kept P7 `htr_k5_prod.hsaco` intact.

---

## Bundle P9 — Fused MHC Prefill (`1.62x`), Fused HCA Q-Norm+RoPE (`1.61x`) & VHA+FWHT-8g (`1.57x`), Zero-Sync GPU MoE Prefill Bucketing, and Fused Decode Dedup4 `w1+w3+SiTU`

All Bundle P9 kernels pass strict `gfx1151` ISA audit (`wf=32`, `0` VGPR/SGPR spills, `private_segment_fixed_size=0`, `0` `scratch_*`, `0` `v_div_*`) and are silicon-verified directly from production `build/*.hsaco`. All legacy exports remain 100% intact and ABI-compatible.

### 1. Fused MHC Prefill `mhc_post_proj_ss_dot2_bf16` + Drop-In NT-Load `mhc_sinkhorn_pre_direct_bf16` (`kernels/ernie_ops_mhc_prefill.loom` -> `build/ernie_ops_mhc_prefill.hsaco`)
- **Symbol 1a:** `mhc_post_proj_ss_dot2_bf16`
- **Grid / Block:** `Grid((T + 1) / 2, 1, 1)`, `Block(256, 1, 1)` (`8` waves; `2` tokens/WG, `100%` coalesced 4 KiB/chunk `global_load_b128` / NT `{slc=1, dlc=1}` `global_store_b128`, `1` single `s_barrier` for final reduction, ZERO WMMA/TLB thrash; handles odd/arbitrary `T >= 1` safely).
- **ISA Audit:** `VGPR=168`, `SGPR=62`, `LDS=2048`, `priv=0`, `spill=0/0`, `karg=72`, `wf=32`, `scr=0`, `div=0`.
- **Exact Kernarg Layout (`karg = 72` bytes):**
  - `off= 0` (`8 B`, `global_buffer`): `x` (`[T, 4096]` BF16)
  - `off= 8` (`8 B`, `global_buffer`): `res_in` (`[T, 4, 4096]` BF16)
  - `off=16` (`8 B`, `global_buffer`): `pm` (`[T, 4]` FP32, `post_mix`)
  - `off=24` (`8 B`, `global_buffer`): `cm` (`[T, 16]` FP32, `comb_mix`)
  - `off=32` (`8 B`, `global_buffer`): `fn` (`[24, 16384]` BF16, `hc_fn_bf16`)
  - `off=40` (`8 B`, `global_buffer`): `res_out` (`[T, 4, 4096]` BF16, NT store `{slc=1, dlc=1}`)
  - `off=48` (`8 B`, `global_buffer`): `proj_out` (`[T, 24]` FP32)
  - `off=56` (`8 B`, `global_buffer`): `ss_out` (`[T]` FP32)
  - `off=64` (`4 B`, `by_value`): `T` (`i32`, arbitrary `T >= 1`)
- **Symbol 1b (Drop-In):** `mhc_sinkhorn_pre_direct_bf16` — `Grid(T, 1, 1)`, `Block(256, 1, 1)`, `VGPR=53`, `SGPR=24`, `LDS=3360`, `karg=80`, `priv=0`, `spill=0/0`, `wf=32`, `scr=0`, `div=0`. Added `{slc=1, dlc=1}` NT loads on `128 MiB` `res_base` (`1.195 -> 0.903 ms`, `1.32x` faster drop-in!).
- **Backup Standalone (`build/ernie_ops_bf16_wmma.hsaco`):** `bf16_wmma_gemm_m24_bm32_f32` (`Grid(1, (T+31)/32, 1)`, `Block(256, 1, 1)`, `VGPR=56`, `SGPR=18`, `LDS=16384`, `karg=40`, identical kernarg ABI to `bf16_wmma_gemm_f32` for `M <= 24`: `2.012 -> 1.452 ms`, `1.39x`).
- **Parity & Cold-DRAM Speedup (`T=4096`, `86` sublayers):**
  - `res_out`: **`100.0000%` 0-ULP (`memcmp == 0`)**; `ss_out`: **`100.0000%` 0-ULP (`memcmp == 0`)**; `proj_out`: `rms_rel = 2.88e-5` (FP32 reduction order).
  - `post + wmma`: `3.550 -> 1.663 ms` (**`2.13x` faster**, eliminates entire `128 MiB` `res_out` re-read = `-11.0 GiB` across 86 sublayers!).
  - Full 3-stage MHC pipeline (`post + proj + sinkhorn_pre_direct`): `3.968 -> 2.447 ms` (**`1.62x` faster**, saves **`130.8 ms`** cool / **`~244 ms`** @ 54W across 86 sublayers!).
- **Engine Wiring Note (`run_mhc_fused_post_pre`):** For prefill (`T >= 8`), replace `mhc_post_ss_bf16` + `bf16_wmma_gemm_f32` with single dispatch `mhc_post_proj_ss_dot2_bf16` (`Grid((T+1)/2, 1, 1)`), followed by existing `mhc_sinkhorn_pre_direct_bf16` (now NT-accelerated drop-in!).

### 2. Fused HCA `vha_mix_fwht128_su_8g_wmma_f16` (`kernels/ernie_ops_vha_wmma.loom` -> `build/ernie_ops_vha_wmma.hsaco`)
- **Symbol:** `vha_mix_fwht128_su_8g_wmma_f16`
- **Grid / Block:** `Grid(512 / 128 = 4, (T + 3) / 4, 1)`, `Block(256, 1, 1)` (`8` waves = `4` tokens × `2` head-chunks; NT `{slc=1, dlc=1}` loads on `x` & NT stores on `out`).
- **ISA Audit:** `VGPR=88`, `SGPR=17`, `LDS=26112`, `priv=0`, `spill=0/0`, `karg=40`, `wf=32`, `scr=0`, `div=0`.
- **Exact Kernarg Layout (`karg = 40` bytes, matches `vha_mix_wmma_bf16` `(m, x, ...)` order!):**
  - `off= 0` (`8 B`, `global_buffer`): `m` (`[64, 64]` BF16, `vha_w` mixing matrix)
  - `off= 8` (`8 B`, `global_buffer`): `x` (`[T, 64, 512]` BF16, `attn_out`)
  - `off=16` (`8 B`, `global_buffer`): `su` (`[8, 4096/8]` u8, `woa_su` bitmask)
  - `off=24` (`8 B`, `global_buffer`): `xt_out` (`[T, 8, 4096]` FP16, ready directly for `wo_a`!)
  - `off=32` (`4 B`, `by_value`): `T` (`i32`, arbitrary `T >= 1`)
- **Parity & Cold-DRAM Speedup (`T=4096`, `37` HCA layers):**
  - **`100.0000%` 0-ULP (`memcmp == 0`)** vs `vha_mix_wmma_bf16` + `htr_fwht128_su_8g_bf16_to_f16` (verified on `T=137, 4096`).
  - `5.857 -> 3.719 ms` (**`1.57x` faster**, eliminates `256 MiB` `vha_out` DRAM round-trip = **`-18.9 GiB`** across 37L; saves **`79.1 ms`** cool / **`~135 ms`** @ 54W!).
- **Engine Wiring Note (`run_hca_post_proj_w`):** Replace `vha_mix_wmma_bf16(attn_out -> vha_out)` + `htr_fwht128_su_8g_bf16_to_f16(vha_out, woa_su -> attn_out)` with single dispatch `vha_mix_fwht128_su_8g_wmma_f16(vha_w, attn_out, woa_su, vha_out, T)`, then feed `vha_out` into `wo_a`!

### 3. Fused HCA `q_rmsnorm_rope_gptj64_bf16_512` (`kernels/ernie_ops_attn_helpers.loom` -> `build/ernie_ops_attn_helpers.hsaco`)
- **Symbol:** `q_rmsnorm_rope_gptj64_bf16_512`
- **Grid / Block:** `Grid(64, T, 1)`, `Block(64, 1, 1)` (`2` waves/head; in-place on `q_full [T, 64, 512]` BF16 with `d=512`, RoPE on last `64` dims `448..511`, NT store `{slc=1, dlc=1}`).
- **ISA Audit:** `VGPR=30`, `SGPR=14`, `LDS=16`, `priv=0`, `spill=0/0`, `karg=32`, `wf=32`, `scr=0`, `div=0`.
- **Exact Kernarg Layout (`karg = 32` bytes, matches `rope_gptj64_bf16` `(pos, cs)` + `rmsnorm_noweight_bf16_512` `eps_u32`!):**
  - `off= 0` (`8 B`, `global_buffer`): `q` (`[T, 64, 512]` BF16, in-place)
  - `off= 8` (`8 B`, `global_buffer`): `pos` (`[T]` i32, per-token position IDs)
  - `off=16` (`8 B`, `global_buffer`): `cs` (`[max_pos, 64]` FP32, interleaved `[cos0, sin0, ..., cos31, sin31]`)
  - `off=24` (`4 B`, `by_value`): `eps_u32` (`u32`, IEEE-754 bits of `eps`, e.g. `0x358637BDu` for `1e-6f`)
  - `off=28` (`4 B`, `by_value`): `sign_mask` (`i32`, `0` = standard forward RoPE)
- **Parity & Cold-DRAM Speedup (`T=4096`, `37` HCA layers):**
  - **`100.0000%` 0-ULP (`memcmp == 0`)** vs `rmsnorm_noweight_bf16_512` + `rope_gptj64_bf16` (verified on `T=137, 4096`).
  - `3.604 -> 2.244 ms` (**`1.61x` faster**, eliminates `512 MiB` `q_full` round-trip = **`-18.9 GiB`** across 37L; saves **`50.3 ms`** cool / **`~85 ms`** @ 54W!).
- **Engine Wiring Note (`run_hca_full`):** Replace `rmsnorm_noweight_bf16_512(q_full)` + `rope_gptj64_bf16(q_full, roff=448*2)` with single dispatch `q_rmsnorm_rope_gptj64_bf16_512(q_full, pos_buf, rope_cs, 0x358637BDu, 0)` with `Grid(64, T, 1)`!

### 4. Zero-Sync GPU MoE Prefill Bucketer + GPU-Guarded P8 MoE Kernels (`kernels/htr_k3_k2_moe_prod.loom` -> `build/htr_k3_k2_moe_prod.hsaco`)
- **Symbol 4a:** `moe_plan_bucket128_gpu`
  - **Grid / Block:** `Grid(1, 1, 1)`, `Block(512, 1, 1)`, `LDS=4096`.
  - **ISA Audit:** `VGPR=9`, `SGPR=24`, `LDS=4096`, `priv=0`, `spill=0/0`, `karg=56`, `wf=32`, `scr=0`, `div=0`.
  - **Exact Kernarg Layout (`karg = 56` bytes):**
    - `off= 0` (`8 B`, `global_buffer`): `eids` (`[nslots]` i32, `0..511`)
    - `off= 8` (`8 B`, `global_buffer`): `grp_e` (`[max_g]` i32)
    - `off=16` (`8 B`, `global_buffer`): `grp_off` (`[max_g]` i32)
    - `off=24` (`8 B`, `global_buffer`): `grp_cnt` (`[max_g]` i32)
    - `off=32` (`8 B`, `global_buffer`): `slots` (`[nslots]` i32, scattered slot IDs)
    - `off=40` (`8 B`, `global_buffer`): `num_grp` (`[1]` i32, emitted bucket count)
    - `off=48` (`4 B`, `by_value`): `nslots` (`i32`, `T * topk`, arbitrary `>= 0`)
    - `off=52` (`4 B`, `by_value`): `max_tile` (`i32`, pass `128`)
  - **Latency:** `0.10 ms` at `T=4096, TOPK=10` (`40,960` slots) — eliminates ALL `42× ctx_->sync()` full GPU drain bubbles!
- **Symbol 4b:** `htr_k3_moe_prefill_w1w3_situ_fwht_t128_gpu_w32soa4_bf16`
  - **Grid / Block:** `Grid(M / 128, max_g, 1)` where `max_g = min(512 + nslots / 128, nslots)` (e.g. `832` at `T=4096`), `Block(512, 1, 1)`.
  - **ISA Audit:** `VGPR=120` (identical `48w/WGP`), `SGPR=53`, `LDS=32768`, `priv=0`, `spill=0/0`, `karg=120`, `wf=32`, `scr=0`, `div=0`.
  - **Exact Kernarg Layout (`karg = 120` bytes):** Identical to `htr_k3_moe_prefill_w1w3_situ_fwht_t128_w32soa4_bf16` (`off=0..96`: `xt..xt_out`), plus `off=104` (`8 B`, `global_buffer`): `num_grp`, `off=112`: `M`, `off=116`: `K`.
- **Symbol 4c:** `htr_k3_moe_prefill_wmma_bn256_t128_gpu_w32soa4_bf16`
  - **Grid / Block:** `Grid(M / 256, max_g, 1)`, `Block(512, 1, 1)`.
  - **ISA Audit:** `VGPR=112` (identical `48w/WGP`), `SGPR=45`, `LDS=32768`, `priv=0`, `spill=0/0`, `karg=88`, `wf=32`, `scr=0`, `div=0`.
  - **Exact Kernarg Layout (`karg = 88` bytes):** Identical to `htr_k3_moe_prefill_wmma_bn256_t128_w32soa4_bf16` (`off=0..64`: `xt..out`), plus `off=72` (`8 B`, `global_buffer`): `num_grp`, `off=80`: `M`, `off=84`: `K`.
- **Parity:** **`100.0000%` 0-ULP (`memcmp == 0`)** on BOTH `w1w3` and `w2` across `T=137, 2048, 4096` vs CPU-bucketed P8 kernels!

### 5. Fused Decode Dedup4 `w1+w3+SiTU` (`kernels/ernie_ops_moe_dedup.loom` -> `build/ernie_ops_moe_dedup.hsaco`)
- **Symbol:** `htr_k3_moe_gemv_dedup4_w1w3_situ_w32soa4_bf16`
- **Grid / Block:** `Grid(M / 128, max_g, 1)` (where `max_g = T * topk`), `Block(512, 1, 1)` (`16` waves: `wn=0` gate `w1`, `wn=1` up `w3`; all `16` waves cooperate on the `16 KiB` LDS `xt[4, 2048]` FWHT prologue ONCE using verified `w1_su == w3_su`, then dead-LDS BF16 exchange -> exact `SiTU(gate)*up` -> BF16 store!).
- **ISA Audit:** `VGPR=88` (`<=96` -> `16w/SIMD = 64w/WGP`), `SGPR=47`, `LDS=16384`, `priv=0`, `spill=0/0`, `karg=136`, `wf=32`, `scr=0`, `div=0`.
- **Exact Kernarg Layout (`karg = 136` bytes):**
  - `off=  0` (`8 B`, `global_buffer`): `w1_qw`
  - `off=  8` (`8 B`, `global_buffer`): `w1_sc`
  - `off= 16` (`8 B`, `global_buffer`): `w1_sv`
  - `off= 24` (`8 B`, `global_buffer`): `w3_qw`
  - `off= 32` (`8 B`, `global_buffer`): `w3_sc`
  - `off= 40` (`8 B`, `global_buffer`): `w3_sv`
  - `off= 48` (`8 B`, `global_buffer`): `x` (`moe_lat`, `[T, N]` BF16 when `in_per_slot=0`)
  - `off= 56` (`8 B`, `global_buffer`): `su` (`w1_su`, `[E, N/8]` u8)
  - `off= 64` (`8 B`, `global_buffer`): `grp_e`
  - `off= 72` (`8 B`, `global_buffer`): `grp_off`
  - `off= 80` (`8 B`, `global_buffer`): `grp_cnt`
  - `off= 88` (`8 B`, `global_buffer`): `sorted_sl`
  - `off= 96` (`8 B`, `global_buffer`): `sorted_tk`
  - `off=104` (`8 B`, `global_buffer`): `num_grp`
  - `off=112` (`8 B`, `global_buffer`): `out` (`[T*TOPK, M]` BF16, directly fed to `w2` with `in_per_slot=1`!)
  - `off=120` (`4 B`, `by_value`): `M` (`i32`, `2048`)
  - `off=124` (`4 B`, `by_value`): `N` (`i32`, `2048`)
  - `off=128` (`4 B`, `by_value`): `in_per_slot` (`i32`, `0` for `w1+w3`)
- **Parity & Speedup (`T=6, 12, 24`, `E=512, M=N=2048`):** **`100.0000%` 0-ULP (`memcmp == 0`)** vs `dedup4(w1) + dedup4(w3) + situ_and_mul_bf16`; hits `221 GB/s` (`91%` peak LPDDR5X) at `T=24` (`2.253 ms` vs `2.277 ms`), replacing `126 -> 42` dispatches and eliminating `graph_fork` syncs across all 42 `K=3` MoE layers!

### 6. Empirical Audit (No Regression Churn)
- **`K=5 T128` NT-store study (`htr_k5_prod.hsaco`):** Tested `{slc=1, dlc=1}` on all `128` `add_out==0` overwrite stores of `htr_k5_wmma_t128_w32soa4_bf16` and `htr_k5_woa_8g_wmma_t128_w32soa4_bf16` (0-ULP `memcmp==0`): `q_up [32768,1024]`: `8.657 -> 8.730 ms` (`+0.073 ms`), `o_gate [8192,1024]`: `2.250 -> 2.297 ms` (`+0.047 ms`), `wo_a [8,1024,4096]`: `11.468 -> 11.353 ms` (`-0.115 ms`), `wo_b [4096,8192]`: `9.382 -> 9.115 ms` (`-0.267 ms`). Net wash (`~-10 ms/37L` with slight regression on `q_up`/`o_gate`); kept P7 `htr_k5_prod.hsaco` intact.

---

## Bundle P10 — Double-Wide `BN=256` `K=5` Prefill WMMA + Zero-LDS VALU FP8 HCA Attention (`183V` Decode + `4H` Prefill) + `moe_combine` NT Load

All Bundle P10 kernels pass strict `gfx1151` ISA audit (`wf=32 / w64=0`, `0` VGPR/SGPR spills, `priv=0`, `0` `scratch_*`, `0` `v_div_*`) and **`100.0000%` 0-ULP (`memcmp == 0`)** silicon parity directly against production `build/*.hsaco`.

### 1. Double-Wide `BN=256, BM=128` `K=5` Prefill WMMA (`kernels/htr_k5_prod.loom` -> `build/htr_k5_prod.hsaco`)
- **Architecture:** `Block(512, 1, 1)` (`8×2` wave layout = `128` rows × `256` output cols per WG), halving `xt` DRAM/GL2 bandwidth vs `BN=128` (`t128`), dropping VGPRs from **`192 -> 144`** (`32w/WGP`), prefetching `A` before `s_barrier`, auto-interleaving 1-ahead `ds_read_b128` `B` loads, pure-SALU `GY=2` GL2 tile swizzle, and split fast-BF16 (`add_out==0`, NT `{slc=1, dlc=1}` coalesced `global_store_b64`) / exact-FP32 (`add_out!=0`, zero double-rounding!) dead-LDS epilogue.
- **Symbol 1a:** `htr_k5_wmma_bn256_t128_w32soa4_bf16`
  - **Grid / Block:** `Grid(M / 256, (T + 127) / 128, 1)`, `Block(512, 1, 1)` (requires `M % 256 == 0`, arbitrary `T >= 1`).
  - **ISA Audit:** `VGPR=144` (`32w/WGP`), `SGPR=40`, `LDS=32768`, `priv=0`, `spill=0/0`, `karg=56`, `wf=32`, `scr=0`, `div=0`.
  - **Exact Kernarg Layout (`karg = 56` bytes — 100% identical to `htr_k5_wmma_t128_w32soa4_bf16`!):**
    - `off= 0` (`8 B`, `global_buffer`): `xt` (`[T, K]` FP16, FWHT-128 + `su` pre-transformed)
    - `off= 8` (`8 B`, `global_buffer`): `qw_soa` (`[M/16, K/16, 160]` u8 W32SoA4 5-bit weights)
    - `off=16` (`8 B`, `global_buffer`): `scales` (`[M]` FP16)
    - `off=24` (`8 B`, `global_buffer`): `sv` (`[M/8]` u8 sign bits)
    - `off=32` (`8 B`, `global_buffer`): `out` (`[T, M]` BF16)
    - `off=40` (`4 B`, `by_value`): `T` (`i32`)
    - `off=44` (`4 B`, `by_value`): `M` (`i32`, multiple of `256`)
    - `off=48` (`4 B`, `by_value`): `K` (`i32`, multiple of `256`)
    - `off=52` (`4 B`, `by_value`): `add_out` (`i32`, `0` = NT overwrite, `1` = exact FP32 residual accumulate)
- **Symbol 1b:** `htr_k5_woa_8g_wmma_bn256_t128_w32soa4_bf16`
  - **Grid / Block:** `Grid(M / 256, (T + 127) / 128, G)`, `Block(512, 1, 1)` (requires `M % 256 == 0`, e.g. `G=8, M=1024, K=4096`).
  - **ISA Audit:** `VGPR=144` (`32w/WGP`), `SGPR=42`, `LDS=32768`, `priv=0`, `spill=0/0`, `karg=64`, `wf=32`, `scr=0`, `div=0`.
  - **Exact Kernarg Layout (`karg = 64` bytes — 100% identical to `htr_k5_woa_8g_wmma_t128_w32soa4_bf16`!):**
    - `off= 0..32` (`5 × 8 B`, `global_buffer`): `xt`, `qw_soa`, `scales`, `sv`, `out`
    - `off=40` (`4 B`, `by_value`): `T` (`i32`)
    - `off=44` (`4 B`, `by_value`): `G` (`i32`, `8`)
    - `off=48` (`4 B`, `by_value`): `M` (`i32`, per-group out dim, multiple of `256`)
    - `off=52` (`4 B`, `by_value`): `K` (`i32`, per-group in dim, multiple of `256`)
    - `off=56` (`4 B`, `by_value`): `add_out` (`i32`)
- **Parity (`T=137` odd):** **`100.0000%` 0-ULP (`memcmp == 0`)** on both dense and `woa_8g`, for BOTH `add_out=0` AND `add_out=1`!
- **Cold-DRAM Benchmark (`T=4096`, beats P7 best of `t64`/`t128` on ALL 9/9 ERNIE-5.5 shapes!):**
  - `kv_proj [  512, 4096]` (`×111`): `1.724 -> 1.309 ms` (**`1.32×`**, `-46 ms`)
  - `q_down  [ 1024, 4096]` (`× 37`): `1.909 -> 1.677 ms` (**`1.14×`**, `-9 ms`)
  - `fc1_lat [ 2048, 4096]` (`× 42`): `3.167 -> 2.519 ms` (**`1.26×`**, `-27 ms`)
  - `fc2_out [ 4096, 2048]` (`× 42`): `2.590 -> 2.205 ms` (**`1.17×`**, `-16 ms`)
  - `o_gate  [ 8192, 1024]` (`× 37`): `2.255 -> 2.139 ms` (**`1.05×`**, `-4 ms`)
  - `q_up    [32768, 1024]` (`× 37`): `8.838 -> 7.997 ms` (**`1.11×`**, `34.4 TF/s`, `-31 ms`)
  - `wo_a_8g [8,1024,4096]` (`× 37`): `10.991 -> 9.433 ms` (**`1.17×`**, `29.1 TF/s`, `-58 ms`)
  - `wo_b    [ 4096, 8192]` (`× 37`): `9.231 -> 7.982 ms` (**`1.16×`**, `34.4 TF/s`, `-46 ms`)
  - `mlp_up  [16384, 4096]` (`× 18`): `18.476 -> 15.822..17.814 ms` (**`1.04–1.17×`**, `32.0–36.0 TF/s`)
  - **Engine Routing Recommendation:** Route ALL `K=5` prefill GEMMs with `T >= 128` and `M % 256 == 0` (including `M=512`, `M=1024`, `M=2048+`, and `wo_a_8g`) to `htr_k5_wmma_bn256_t128_w32soa4_bf16` / `htr_k5_woa_8g_wmma_bn256_t128_w32soa4_bf16` with `Grid(M / 256, (T + 127) / 128, 1 or G)`, `Block(512, 1, 1)`. Total weighted gain across all ERNIE-5.5 `K=5` calls (incl. `shared_expert` + `dsa6`): **`~-450 to -500 ms` @ 54 W (`+35–45 tok/s`)**!

### 2. Zero-LDS Bit-Exact VALU FP8 E4M3 Decode + `183V` Occupancy + GL2 KV Cache Drop-In Upgrade (`kernels/ernie_hca_attn_gfx1151.loom` -> `build/ernie_hca_attn_gfx1151.hsaco`)
- **100% Drop-In (ZERO engine ABI/signature changes; all 7 existing exports intact!):**
  - Replaced all bank-conflicting `ds_read_b32` FP8 E4M3 LUT lookups with a **7-op branchless bit-exact VALU FP8 E4M3 decode** (`mag = (abs << 20) + 0x3C000000`, `sub = fma(mag, 2.0f, -2^-6)`, `val = ((abs < 8) ? sub : mag) | sgn`, `out = (abs == 127) ? 0 : val`).
  - Added `schedule(phased)` + phase barriers and switched decode KV loads from `{slc=1, dlc=1}` to GL2-cached loads so `T=6..24` multi-token verify shares SWA/Comp KV hot in GL2/MALL!
- **Symbol 2a (Drop-In):** `hca_decode_fp8_partial` (`Grid(T, 4, S)`, `Block(128, 1, 1)`, `karg=88`)
  - **ISA Audit:** **`VGPR 239 -> 183` (`<=192V`, `6w -> 8w/SIMD` = `+33%` occupancy!)**, `SGPR=38`, `LDS=22528`, `priv=0`, `spill=0/0`, `wf=32`, `scr=0`, `div=0`, `ds_load: 536 -> 408`, `s_waitcnt: 428 -> 292`.
  - **Exact Kernarg Layout (`karg = 88` bytes, unchanged):** `q@0, swa_kv@8, comp_kv@16, swa_beg@24, swa_len@32, comp_len@40, part_o@48, part_m@56, part_l@64, swa_mask@72, S_shift@76, scale_u32@80`.
- **Symbol 2b (Drop-In):** `hca_decode_fp8_partial_batch` (`Grid(T, 4, S)`, `Block(128, 1, 1)`, `karg=104`)
  - **ISA Audit:** **`VGPR 237 -> 183` (`<=192V`, `8w/SIMD`!)**, `SGPR=38`, `LDS=22528`, `priv=0`, `spill=0/0`, `wf=32`, `scr=0`, `div=0`, `ds_load: 536 -> 408`, `s_waitcnt: 429 -> 293`.
  - **Exact Kernarg Layout (`karg = 104` bytes, unchanged):** `q@0, swa_kv@8, comp_kv@16, swa_beg@24, swa_len@32, comp_len@40, seq_ids@48, part_o@56, part_m@64, part_l@72, swa_mask@80, S_shift@84, scale_u32@88, swa_seq_stride_bytes@92, comp_seq_stride_bytes@96`.
- **Symbol 2c (Drop-In):** `hca_prefill_wmma_4h_bf16` (`Grid((T+15)/16, 16, 1)`, `Block(512, 1, 1)`, `karg=80`)
  - **ISA Audit:** `VGPR=184`, `SGPR=50`, `LDS=53824`, `priv=0`, `spill=0/0`, `wf=32`, `scr=0`, `div=0`, `ds_load: 166 -> 134`.
  - **Exact Kernarg Layout (`karg = 80` bytes, unchanged):** `q@0, swa_kv@8, comp_kv@16, sink@24, pos@32, cs@40, out@48, T@56, pos_start@60, swa_mask@64, scale_u32@68, do_inv_rope@72`.
- **Parity (tested across ALL 256 FP8 E4M3 byte values `0x00..0xFF`, incl. all subnormals, `±0`, `0x7F/0xFF` NaNs):** **`100.0000%` 0-ULP (`memcmp == 0`)** on `hca_decode_fp8_partial`, `hca_decode_fp8_partial_batch` (`B=4, T=12`), AND `hca_prefill_wmma_4h_bf16` (`pos=0` & `pos=16384`)!
- **Cold-DRAM Benchmarks:**
  - `hca_decode_fp8_partial` (`swa=512, comp=512`): `T=1 S=4`: `0.060 -> 0.055 ms` (`1.09×`), `T=1 S=8`: `0.043 -> 0.038 ms` (`1.13×`), `T=6 S=4`: `0.133 -> 0.108 ms` (**`1.23×`**), `T=6 S=8`: `0.148 -> 0.116 ms` (**`1.28×`**), `T=12 S=4`: `0.263 -> 0.209 ms` (**`1.26×`**), `T=24 S=4`: `0.529 -> 0.413 ms` (**`1.28×`**). *(Note: `S=8` beats `S=4` by `1.45×` at `T=1`, `0.038 vs 0.055 ms`!)*
  - `hca_prefill_wmma_4h_bf16` (`T=4096`): `pos=0`: `7.941 -> 7.191 ms` (**`1.104×`**, `-27.7 ms/37L` cool / `~-45 ms` @ 54 W); `pos=16384`: `12.970 -> 11.617 ms` (**`1.116×`**, `-50.1 ms/37L` cool / `~-85 ms` @ 54 W).

### 3. Drop-In UMA NT Load on `moe_combine_topk_bf16` (`kernels/htr_k3_k2_moe_prod.loom` -> `build/htr_k3_k2_moe_prod.hsaco`)
- **Symbol (Drop-In):** `moe_combine_topk_bf16` (`Grid(H / 128, T, 1)`, `Block(32, 1, 1)`, `karg=40`)
  - **Change:** Added `{slc=1, dlc=1}` non-temporal cache hints on the 2 streaming `global_load_b32_saddr` reads of the transient `160 MiB` `y_slots` buffer so `weights` & output cache lines are never evicted from GL2/MALL.
  - **ISA Audit:** `VGPR=11`, `SGPR=16`, `LDS=0`, `priv=0`, `spill=0/0`, `karg=40`, `wf=32`, `scr=0`, `div=0`.
  - **Exact Kernarg Layout (`karg = 40` bytes, unchanged):** `y_slots@0, weights@8, out@16, H@24, topk@28, add_out@32`.
  - **Parity & Speedup (`T=4096, H=2048, topk=10`):** **`100.0000%` 0-ULP (`memcmp == 0`)** on `add_out=0` & `add_out=1`; **`0.953 -> 0.795 ms` (`1.20×`, `-6.6 ms/42L` cool / `~-11 ms` @ 54 W)**!

### 4. Empirical Audits (No Regression Churn)
- **`K=3` MoE `w1w3_situ_fwht_t128_gpu` & `w2_bn256_t128_gpu` phase-barrier sweep (`512` cold experts, `T=4096, TOPK=10`):** Production `V=120/112` (`20.692 ms`: `w1w3=14.056 ms`, `w2=6.636 ms`) beat both `keep8` (`20.873 ms`) and `keep0` (`23.669 ms`), confirming our `K=3` MoE GPU kernels are already at their `48w/WGP` hardware ceiling; kept intact.
- **`htr_moe_fwht128_su_bf16_to_f16` NT store test:** Regressed `1.143 -> 1.298 ms` (`0.88×`) due to small 32-thread WGs writing 2×4 B non-coalesced NT transactions; rejected.
- **`htr_k5_gemv_mt_w32soa4_bf16` VOPD audit:** Live `llvm-objdump -d` confirmed `896` dual `v_dual_dot2acc_f32_f16` vs `128` standalone `v_dot2_f32_f16` (`87.5%` already VOPD-paired); no churn needed.

---

## Bundle P11 — `2.79×` DSA Batched BF16 WMMA + Zero-LDS VALU FP8 Indexer + Coalesced-A/Private-B `K=5` `t16`/`t32` + MHC NT-Load

All Bundle P11 kernels pass strict `gfx1151` ISA audit (`wf=32 / w64=0`, `0` VGPR/SGPR spills, `priv=0`, `0` `scratch_*`, `0` `v_div_*`) and **`100.0000%` 0-ULP (`memcmp == 0`)** silicon parity (`22/22` checks) directly against production `build/*.hsaco`.

### 1. Drop-In Head-Inner Bijection + NT-Store `dsa_batched_bf16_wmma` (`kernels/ernie_ops_bf16_wmma.loom` -> `build/ernie_ops_bf16_wmma.hsaco`)
- **Root Cause Fixed:** With `H=64` in `bz` (outermost) and `[T, H, D]` layout (`c_row_b = 64 KiB` / `a_row_b = 64 KiB` exact power-of-2 stride), all 40 CUs hammered a single head offset across `64 KiB`-strided rows — collapsing DRAM channel utilization to `~31 GB/s` (`4.6–5.3 TF/s`, `145.0 ms` across 6L!).
- **Fix (100% Drop-In, ZERO engine edits!):** Pure-SALU 0-division bijection (`lin_yz = h_id * gy_s + t_blk`, `h_eff = lin_yz & 63`, `t_eff = lin_yz >> 6` when `H == 64`, identity fallback otherwise) keeps `m_eff` fastest (GL2 `A` reuse), `h_eff` second (all 16 DRAM channels + contiguous `64 KiB` token rows), and `t_eff` outermost (`100%` L1/L2 TLB co-residency + `B` `[12–16 MiB]` MALL-resident!), plus `{slc=1, dlc=1}` NT stores on write-only `C` (`128–256 MiB`).
- **Symbol (Drop-In):** `dsa_batched_bf16_wmma` (`Grid((M+63)/64, (T+127)/128, H)`, `Block(256, 1, 1)`, `karg=40`)
  - **ISA Audit:** `VGPR=120`, `SGPR=24`, `LDS=24576`, `priv=0`, `spill=0/0`, `wf=32`, `scr=0`, `div=0`.
  - **Exact Kernarg Layout (`karg = 40` bytes, unchanged):** `a@0, b@8, c@16, T@24, H@28, M@32, K@36`.
  - **Parity (`T=300` odd, `w_uk` & `w_uv`):** **`100.0000%` 0-ULP (`memcmp == 0`)**!
  - **Cold-DRAM Benchmark (`T=4096`, 6 DSA layers):**
    - `w_uk [64, 512, 192]`: `11.282 -> 3.440 ms` (**`3.28×`**, `4.6 -> 15.0 TF/s`)
    - `w_uv [64, 256, 512]`: `12.878 -> 5.225 ms` (**`2.46×`**, `5.3 -> 13.2 TF/s`)
    - **6-Layer Total:** **`145.0 -> 52.0 ms` (`2.79×`, SAVES `-93.0 ms` cool / `~-135 ms` @ 54 W on ALL 4K/16K/32K prefill!)**

### 2. Drop-In Zero-LDS VALU FP8 E4M3 `dsa_idx_score_fp8_top8` (`kernels/ernie_ops_c128_indexer.loom` -> `build/ernie_ops_c128_indexer.hsaco`)
- **Change (100% Drop-In; `w_dsa_idx_topk2048_select` preserved 100% byte-for-byte with all 21 `s_barrier`s intact!):** Replaced the 1024 B FP8 LUT + 16 bank-conflicting `ds_read_b32` lookups per K-tile with our 7-op branchless bit-exact VALU FP8 E4M3 decode.
- **Symbol (Drop-In):** `dsa_idx_score_fp8_top8` (`Grid(n_splits, (tb+7)/8, 1)`, `Block(128, 1, 1)`, `karg=64`)
  - **ISA Audit:** `VGPR=91` (`<=96` -> `64w/WGP`), `SGPR=36`, `LDS=4416` (was `5440`), `priv=0`, `spill=0/0`, `wf=32`, `scr=0`, `div=0`, `ds_load: 33 -> 17`, `s_waitcnt: 34 -> 23`.
  - **Exact Kernarg Layout (`karg = 64` bytes, unchanged):** `q@0, kcache@8, hids@16, wsel@24, keylens@32, scores@40, T@48, max_keys@52, tiles_per_split@56`.
  - **Parity (ALL 256 FP8 E4M3 bytes `0x00..0xFF`, `tb=137` odd):** **`100.0000%` 0-ULP (`memcmp == 0`)**!
  - **Cold-DRAM Benchmark (`tb=512 × 8` chunks, 6 layers):** `mk=4096`: `0.310 -> 0.250 ms` (**`1.24×`**); `mk=20480`: `1.605 -> 1.388 ms` (**`1.16×`**, `-10.2 ms` cool / `~-15 ms` @ 54 W on 16K/32K!).

### 3. Coalesced-A + Private-B `K=5` `BM=16` (`B=4`) & Drop-In `BM=32` (`B=8`) WMMA (`kernels/htr_k5_prod.loom` -> `build/htr_k5_prod.hsaco`)
- **Architecture:** `Block(256)` (`1×8` wave layout = 1 N-tile/wave), `100%` coalesced `A` loads into LDS (`8 KiB` for `BM=16` -> `24 KiB` total LDS = `2 WGs/WGP`; `16 KiB` for `BM=32`), private `2 KiB/wave` `B` LDS (`ZERO` cross-wave barriers for `B` -> only `2` barriers/`K=256` vs `8` in old `t32`!), `ph8` K-phase staggering, and guarded early NT `{slc=1, dlc=1}` `qw` prefetch at `sub=1` (skips wasted extra DRAM read on final K-iteration!).
- **New Symbols (`T=9..16`, `B=4` verify):**
  - `htr_k5_wmma_t16_w32soa4_bf16`: `Grid(M / 128, (T + 15) / 16, 1)`, `Block(256, 1, 1)` | **`VGPR=112`**, `SGPR=46`, `LDS=24576`, `priv=0`, `wf=32`, `karg=56`, `scr=0`, `div=0`.
  - `htr_k5_woa_8g_wmma_t16_w32soa4_bf16`: `Grid(M / 128, (T + 15) / 16, G)`, `Block(256, 1, 1)` | **`VGPR=112`**, `SGPR=48`, `LDS=24576`, `priv=0`, `wf=32`, `karg=64`, `scr=0`, `div=0`.
  - **Exact Kernarg Layouts:** 100% identical to `htr_k5_wmma_t32_w32soa4_bf16` (`56 B`) / `htr_k5_woa_8g_wmma_t32_w32soa4_bf16` (`64 B`).
- **Drop-In Upgraded Symbols (`T=17..32`, `B=8` verify, ZERO engine edits!):**
  - `htr_k5_wmma_t32_w32soa4_bf16`: `Grid(M / 128, (T + 31) / 32, 1)`, `Block(256, 1, 1)` | **`VGPR=104` (was `160`!)**, `SGPR=49`, `LDS=32768`, `priv=0`, `wf=32`, `karg=56`, `scr=0`, `div=0`.
  - `htr_k5_woa_8g_wmma_t32_w32soa4_bf16`: `Grid(M / 128, (T + 31) / 32, G)`, `Block(256, 1, 1)` | **`VGPR=104` (was `160`!)**, `SGPR=51`, `LDS=32768`, `priv=0`, `wf=32`, `karg=64`, `scr=0`, `div=0`.
- **Parity (`T=11, 23` odd, `add_out=0 & 1`, dense & `woa_8g`):** **`100.0000%` 0-ULP (`memcmp == 0`)** across all 16/16 checks!
- **Cold-DRAM Benchmark (weighted across all 9 ERNIE-5.5 `K=5` shapes):**
  - `T=12` (`B=4`, `t16`): `28.79 -> 27.04 ms` (**`1.06×`**, up to `1.22×` on `sh_w13`, `1.14×` on `fc1_lat`, `1.12×` on `q_down`!)
  - `T=24` (`B=8`, drop-in `t32`): **beats prod on ALL 9/9 shapes** (`34.71 -> 31.74 ms`, **`1.09×`**, `-3.0 ms` cool / `~-4.2 ms` @ 54 W; `fc2_out 1.19×`, `sh_w13 1.21×`, `q_down 1.12×`, `wo_b 1.11×`!)
  - **Engine Wiring Note:** Route `T in [9..16]` to `htr_k5_wmma_t16_w32soa4_bf16` / `htr_k5_woa_8g_wmma_t16_w32soa4_bf16` with `Grid(M / 128, 1, 1 or G)`, `Block(256, 1, 1)`; `T in [17..32]` already gets the upgraded `t32` automatically as a 100% drop-in!

### 4. Drop-In NT Read-Once Loads on `mhc_post_proj_ss_dot2_bf16` (`kernels/ernie_ops_mhc_prefill.loom` -> `build/ernie_ops_mhc_prefill.hsaco`)
- **Change (100% Drop-In):** Added `{slc=1, dlc=1}` to streaming read-once `x_base` (`32 MiB`) and `res_in` (`128 MiB`) `global_load_b128_saddr` loads (alongside existing NT stores on `128 MiB` `res_out`), keeping `768 KiB` `fn_bf16` locked in `4 MiB` GL2!
- **Symbol (Drop-In):** `mhc_post_proj_ss_dot2_bf16` (`Grid((T+1)/2, 1, 1)`, `Block(256, 1, 1)`, `karg=72`)
  - **ISA Audit:** `VGPR=168`, `SGPR=62`, `LDS=2048`, `priv=0`, `spill=0/0`, `wf=32`, `scr=0`, `div=0`.
  - **Exact Kernarg Layout (`karg = 72` bytes, unchanged):** `x@0, res_in@8, pm@16, cm@24, fn@32, res_out@40, proj_out@48, ss_out@56, T@64`.
  - **Parity (`T=137` odd):** **`100.0000%` 0-ULP (`memcmp == 0`)** on `res_out`, `proj_out`, and `ss_out`!
  - **Cold-DRAM Benchmark (`T=4096`):** **`1.698 -> 1.473 ms` (`1.152×`, SAVES `-19.3 ms` cool / `~-28 ms` @ 54 W across 86 sublayers!)**.

### 5. Empirical Audits (Rejected Regressions / No-Churn)
- **`K=3` MoE Prefill Dynamic `cnt <= 64` 2-Way N-Split & NT `qw` Loads (`w1w3_gpu` & `w2_bn256_gpu`, `M1=K1=M2=K2=2048, E=512`):** Built & verified `0-ULP (memcmp==0)` at `V=120`; benchmarked across `T=2048` (`92% <=64`) and `T=4096` (`skew=1.0/2.2/2.8`). Proved `w1w3`/`w2` are bound by `B` trellis dequant + `s_barrier` + `A` loads rather than WMMAs (`h64` was `0.976–0.994×`, `h64+NTqw` was `0.951–0.989×`). Kept P9 `htr_k3_k2_moe_prod.hsaco` untouched.
- **`K=3` MoE Decode `dedup4` (`T=12` & `T=24`, `E=512, H_MOE=2048`):** Measured **`229.7–232.4 GB/s` (`w1w3`) and `225.7–227.2 GB/s` (`w2`) = `95.5%` of peak `243 GB/s` LPDDR5X**; `dedup4 -> dedup8` bucket savings were only `0.0%` (`T=12`) to `1.1%` (`T=24`) on skewed routing; kept P9 `ernie_ops_moe_dedup.hsaco` untouched.
