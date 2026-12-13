# Research & References

`HTR-Loom-Serve` is a bare-host C++20 and Loom Low-IR serving engine for **ERNIE-5.5** on **AMD Strix Halo** (`gfx1151` GPU + `XDNA2` `AIE2P` NPU + Zen 5 CPU). This page tracks the published research papers, hardware manuals, and open-source systems whose ideas or architectures are directly incorporated into this repository.

For the underlying trellis quantization format, calibration schema, and quantizer bibliography (`QTIP`, `QuIP#`, `CurveTQ`, `MaCa`, `MoEQuant`), see [`HawgAuto/HTR-HaloTrellis-Quantizer/docs/REFERENCES.md`](https://github.com/HawgAuto/HTR-HaloTrellis-Quantizer/blob/main/docs/REFERENCES.md) and [`LINEAGE.md`](https://github.com/HawgAuto/HTR-HaloTrellis-Quantizer/blob/main/docs/LINEAGE.md).

---

## 1. Speculative Decoding, Suffix Drafting & Anchor Retention

| Method / Component | Paper / Source | Link | How it connects to `HTR-Loom-Serve` |
|---|---|---|---|
| **Speculative Decoding (`T > 0` Exact Rejection Sampling)** | Y. Leviathan, M. Kalman, Y. Matias, *Fast Inference from Transformers via Speculative Decoding*; C. Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling* | ICML 2023 · [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) · [arXiv:2302.01318](https://arxiv.org/abs/2302.01318) | Exact lossless (`0-TV`) rejection sampling and residual resampling `norm(max(0, p - q))` implemented in `src/sampler.{hpp,cpp}` and `src/ernie55_scheduler.cpp` for DSpark and suffix proposals. |
| **StreamingLLM (Attention Sinks & Re-RoPE Anchors)** | G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis, *Efficient Streaming Language Models with Attention Sinks* | ICLR 2024 · [arXiv:2309.17453](https://arxiv.org/abs/2309.17453) | Directly inspired `precompute_draft_anchor_kv()` and `refresh_draft_anchor_comp_kv()` in `src/ernie55_engine.cpp`: pins prompt anchor tokens into the already-allocated DSpark `comp_kv` buffer and re-rotates their RoPE positions into `[cur_pos + K - 128 ..]` so the `SWA-128` drafter retains prompt visibility past token 128 without kernel changes. |
| **Dual-SAM (Bounded Reverse-Chain Suffix Matcher)** | ALDRISE Engine (`Aldrise/aldrise-qwen4-spark`, Apache-2.0); see also *SAM-Decoding* & *SuffixDecoding* | [Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark) · [arXiv:2411.10666](https://arxiv.org/abs/2411.10666) · [arXiv:2411.04975](https://arxiv.org/abs/2411.04975) | Directly inspired `src/dual_sam.hpp` (`SuffixDraftMatcher`): a bounded `~1.0 MiB` intrusive 4-gram reverse-chain suffix matcher with exact `0-TV` Dirac verification (`T = 0` and `T > 0`) for high-overlap code, JSON, and multi-turn edits. |

---

## 2. Attention, Prefix Caching & Model Architecture

| Method / Component | Paper / Source | Link | How it connects to `HTR-Loom-Serve` |
|---|---|---|---|
| **Virtual Head Attention (VHA)** | X. Ding et al., *Virtual Head Attention* | [arXiv:2610.17959](https://arxiv.org/abs/2610.17959) | Underlies the ERNIE-5.5 HCA virtual-head mixing kernels (`kernels/ernie_ops_vha_wmma.loom`, fused `vha_mix_fwht128_su_8g_wmma_f16`). |
| **FlashAttention-2 (Online Softmax Tiling)** | T. Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* | ICLR 2024 · [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | Tiled online-softmax and split-KV reduction structure used in `kernels/ernie_hca_attn_gfx1151.loom` and `kernels/ernie_dsa_prod.loom`. |
| **Radix / Block-Aligned Prefix Caching** | L. Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* | NeurIPS 2024 · [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) | Motivates the unified Block-128 UMA prefix cache (`src/prefix_cache.{hpp,cpp}`) snapshotting HCA SWA/c128, DSA NVFP4, and DSpark KV states across multi-turn sessions. |
| **Sinkhorn Manifold-Constrained Hyper-Connections (`mHC`)** | R. Sinkhorn (1964), *A Relationship Between Arbitrary Positive Matrices and Doubly Stochastic Matrices*; Baidu ERNIE-5.5 architecture | Ann. Math. Stat. 1964 · [ERNIE-5.5-Flash-Preview-HTR](https://huggingface.co/hstolte/ERNIE-5.5-Flash-Preview-HTR) | Fused BF16 Sinkhorn-20 doubly-stochastic 4-stream residual projections and contractions (`kernels/ernie_mhc_prod.loom`, `kernels/ernie_ops_mhc_prefill.loom`). |

---

## 3. Quantization, RDNA 3.5 (`gfx1151`) & XDNA2 (`AIE2P`) Systems Lineage

| Method / Component | Paper / Source | Link | How it connects to `HTR-Loom-Serve` |
|---|---|---|---|
| **HTR Trellis Codec (`HTR-W1` / `K=2, 3, 5`)** | `HawgAuto/HTR-HaloTrellis-Quantizer`; built on **QTIP** (Tseng et al., NeurIPS 2024), **QuIP#** (ICML 2024), & **CurveTQ** | [HTR-HaloTrellis-Quantizer](https://github.com/HawgAuto/HTR-HaloTrellis-Quantizer) · [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) · [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) · [arXiv:2610.09212](https://arxiv.org/abs/2610.09212) | Defines the `K=2/3/5` Wave32-SoA trellis weight layouts, FWHT-128 incoherence transforms, and `v_sad_u8`/`v_sad_hi_u8` FP16 unpack kernels in `kernels/htr_k5_prod.loom` and `kernels/htr_k3_k2_moe_prod.loom`. |
| **HRX / Loom Low-IR Runtime & Compiler** | AMD ROCm `hrx-system` (`libhrx.so`, `loom-compile`) | [ROCm/hrx-system](https://github.com/ROCm/hrx-system) | Bare-host unified GPU (`amdgpu://0`) + NPU (`xdna://0`) runtime (`src/hrx_ctx.{hpp,cpp}`) and Low-IR assembler for all `.loom` kernels. |
| **AMD `XDNA2` (`AIE2P`) & `FastFlowLM` Full-Box Lineage** | AMD *Versal AI Edge Series Gen 2 / AIE-ML v2 Architecture Manual* (`AM027`); `ROCm/FastFlowLM` | [AMD AM027](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/Overview) · [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM) | Informs 8-column / 32-tile `AIE2P` Mem-Tile horizontal broadcast, `64 B`-aligned DMA, and heterogeneous `strix-fullbox` (`amdgpu://0 + xdna://0`) co-execution (`src/fullbox_shared_expert.{hpp,cpp}`, `src/fullbox_attn_offload.{hpp,cpp}`). |
| **Halogen (`peonist-ai` / `HT4`)** | `peonist-ai/halogen-flash-server` & `peonist-ai/halogen-qwen4-35b-a3b-ht4` (Apache-2.0) | [halogen-flash-server](https://github.com/peonist-ai/halogen-flash-server) · [halogen-qwen4-ht4](https://huggingface.co/peonist-ai/halogen-qwen4-35b-a3b-ht4) | Directly inspired `gate_up`-interleaved fused SwiGLU MoE prefill (`w1+w3` sharing DRAM row buffers), shared per-layer `experts.su` FWHT cancellation, and native `gfx1151` `v_dot2` / single-model serving patterns (`kernels/htr_k3_k2_moe_prod.loom`, `kernels/htr_k5_prod.loom`). |
| **CIRU (`ciru-ai` / `Ciru G4`)** | CIRU Strix Halo RDNA 3.5 (`gfx1151`) low-bit serving & kernel work (`ciru-ai`, `CIRU-IU4`) | [ciru-ai](https://github.com/ciru-ai) · [CIRU-IU4](https://huggingface.co/jcbtc/Qwen3.8-Flash-CIRU-STRIX-IU4) | Directly inspired `nobin0` radix Top-K indexing, 4-column GL2/MALL raster swizzling, fused `gate+up` SwiGLU WMMA MoE prefill (`HPF4`), `Wave32-SoA` super-tile layouts, and draft vocab shortlist optimizations (`kernels/ernie_ops_c128_indexer.loom`, `kernels/htr_k5_prod.loom`, `kernels/htr_k3_k2_moe_prod.loom`, `src/ernie55_engine.cpp`). |
| **ExLlamaV3 / EXL3 & `exlr8`** | `turboderp-org/exllamav3`, `kindlingai/exlr8` | [exllamav3](https://github.com/turboderp-org/exllamav3) · [exlr8](https://github.com/kindlingai/exlr8) | Foundational trellis-codec and low-bit kernel co-design lineage inherited through HTR. |
