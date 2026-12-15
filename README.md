# HTR Loom Serve

Bare-host, native C++20 OpenAI-compatible server for **ERNIE-5.5 (280B MoE, HTR-quantized)** on **AMD Strix Halo** (`gfx1151` GPU + XDNA2 NPU + Zen 5 CPU, unified LPDDR5X).

No Docker, no PyTorch, no ROCm userspace. The binary links only `libhrx.so` (from [`hrx-system`](https://github.com/ROCm/hrx-system)) plus libc/libstdc++. All GPU kernels are written in Loom Low-IR (`kernels/*.loom`) and compiled to `gfx1151` code objects with `loom-compile`.

> **Successor to [`HTR-vllm`](https://github.com/HawgAuto/HTR-vllm)**, which is deprecated.
> Through **Specs v1–v28.0**, `htr-loom-serve` delivers **`1.6×` faster 100K exact prefill** (`724 tok/s`, **`85/100` AA-LCR** lossless), **~4× faster cold boot**, lower RAM, **1M-context (`--max-seq-len 1048576`)**, **NVMe-persistent Tier-2 `PrefixRingCache`** (`--kv-cache-dir`, `112×–124×` faster TTFT across restarts), **Deep-SAM `T<=48` single-pass `HrxGraph` lossless decode** (`105–140 tok/s` `B=1` on code/RAG), **high-concurrency `B=16/32/48` continuous batching** (`111–159 tok/s` aggregate lossless), DSpark `DDTree+SMART` exact 0-TV speculation, `--think-budget`, Prometheus `/metrics`, and opt-in **1M-context EFP3 PHOTON** (`--photon-adapter`, `--photon-hops {0,1,2,3}`).

## Modes

Pick the mode with `--mode` (or `HTR_MODE`):

| Mode | Hardware | Notes |
|---|---|---|
| `strix-fullbox` *(default)* | GPU + XDNA2 NPU (+ CPU helpers) | NPU runs the shared expert (`K128_VSW`), attention offload (`Phase 2A LITE`), and a slice of routed-MoE chunks in parallel with the GPU over unified memory. Best prefill and overall throughput. |
| `strix-gpu` | GPU only | Simplest. Leaves the NPU idle. |

Device pool profiles live in `configs/devices.strix-fullbox.json` and `configs/devices.strix-gpu.json`.

## Performance

Measured on AMD Strix Halo (`gfx1151`, 40 CU, 128 GB LPDDR5X-8000, XDNA2 NPU) at 54 W sustained package power (`--mode strix-fullbox --dspark-k 5 --repack-b128`), comparing against `HTR-vllm` (`main @ 2c2a385`).

### Exact `1×` Serving (Default, Lossless)

| Metric | HTR-vllm | `htr-loom-serve` (`strix-fullbox`, Spec v25.0) | Notes |
|---|---:|---:|---|
| Cold boot | `192 s` | **`~44–54 s`** | `~4×` faster startup |
| Memory in use | `119.5 GiB` | **`~107–111 GiB`** | `101.56 GiB` weights + drafter + KV + scratch |
| Warm prefill `4K` (`T=4096`, 43L) | `655.7 tok/s` | **`844.8 tok/s`** | Bit-exact 32 KiB DB-LDS MoE (`E25.1`) + zero-reread NT mHC / 2-pass HCA / DSA (`v24.0`) |
| Cold prefill `16K` / `32K` | `678.9` / `679.4 tok/s` | **`824.0`** / **`811.8 tok/s`** | `1.20×–1.21×` faster |
| Long-context `100K` prefill (1M ctx) | `~450 tok/s` | **`724 tok/s`** (`1.6×` vllm-htr) | Verified **`85/100`** AA-LCR v1.1 (lossless Exact `1×`) |
| Decode `B=1`, DSpark (`K=5`, free-form) | `34.95 tok/s` | **`30–37 tok/s`** | Zero-D2H GPU sparse filter, DDTree+SMART (`0-TV` exact), AdaptiveSpecController |
| Decode `B=1`, **Deep-SAM (`T<=48`)** code / RAG | `~65 tok/s` | **`105.5–140.3 tok/s`** (**`4.4×–5.9×` vs `T=1`**) | Spec v27.0: 100% lossless (`0-TV` / bit-exact) dynamic suffix escalation in 1 `HrxGraph` pass |
| Prefill `33.6K`, **NVMe Tier-2 KV Cache** (`--kv-cache-dir`) | `~45 s` cold | **`363–400 ms` TTFT** (**`112×–124×`**) | Spec v27.0: `101.3 MiB` `.htrkv` restored in `17.7–38.7 ms` (`2.6–5.6 GiB/s`) across full restarts |
| Decode `B=16` / `B=32` / `B=48` concurrent | — | **`111.1`** / **`149.1`** / **`158.9 tok/s`** | Spec v27.0: `32/32` exact math pass, `T<=48` `HrxGraph`, **`5.5×–6.6×`** aggregate lossless decode |
| Decode `B=1` Roofline Kernels (`T=1` & `T=6`) | — | **Router `226.4 GB/s` (`+28.5%`)**, **`q_up` `207.8 GB/s` (`+14.0%`)** | Spec v28.0: `ernie_ops_dec_v28.hsaco` cyclic-stagger NT Router (`T<=8`) & 1-wave/128-row zero-epilogue-barrier `K=1024` K5 GEMV (`0` diffs, `+2.34%` DSpark math, `+0.68%` `T=1`) |

### Opt-In 1M-Context EFP3 PHOTON Long-Context Prefill (Spec v26.1)

When `--photon-adapter <path.hfp>` is passed (e.g., `photon_ernie55_c4_s1l8_dagger.hfp`, `157.8 MiB`, `C=4, S1=L0..L7` exact, 2-round multi-chunk DAgger + non-overfitting Diagonal-Only HCA), `htr-loom-serve` runs O(1)-RAM streaming Stage 1/2a (`~386–642 MiB` temp RAM up to 1M context), Clean-Base dual-checkpoint `PrefixCache`, Contrastive Differential FlashIndexer probing, and configurable **`--photon-hops {0,1,2,3}`**:

| Flag | Behavior | 100K Cold Prefill | Prefix-Hit Refresh | Notes (1M-ctx 10-Q AA-LCR Pilot & 100K NIAH) |
|---|---|---:|---:|---|
| *(no `--photon-adapter`)* | **Exact `1×` (default)** | `724 tok/s` (`1.00×`) | `< 1 s` | **`8/10`** pilot (`85/100` full), `0` CJK, `0` loops |
| `--photon-hops 0` | Stage 2a compressed only (`0` islands) | **`~1.95×`** | `0 s` | Fastest summarization / gist |
| `--photon-hops 1` *(default w/ PHOTON)* | Prefill Contrastive FlashIndexer + Lexical Stage 2c (`c2=1024`) | **`1,260–1,286 tok/s`** (**`1.75×`**) | `~9.5 s` | **`4/4` verbatim 100K NIAH**, `5/10` AA-LCR pilot, `0` CJK, `0` loops |
| `--photon-hops 2` | Hop 1 + **1 Demand-Paged `L7+L42` mid-`<think>` hop** (`think=160`, `0 ms` probe) | **`~1.55×`** | `~18 s` | Zero overhead if `</think>` closes `< 160` |
| `--photon-hops 3` | Hop 1 + **2 Demand-Paged `L7+L42` mid-`<think>` hops** (`think=160, 480`, `0 ms` probe) | **`~1.40×`** | `~27 s` | `5–6/10` AA-LCR pilot (`0` CJK, `0` loops); unlocks hidden hop-2 tables (e.g. `qid=8`) |

> **Honest scope:** Exact `1×` remains the default for precision multi-hop reasoning (`85/100` AA-LCR). Opt-in PHOTON (`C=4, S1=8`) is tuned for fast long-context RAG, NIAH (`4/4` verbatim), and single-hop synthesis up to 1M context with `0` CJK drift and `0` loops, with a documented `-20 to -30 pt` tradeoff on dense hidden multi-hop AA-LCR due to ERNIE-5.5 MLA's shared 512-dim `c_kv` latent.

## Build

Requirements: Linux, an AMD Strix Halo machine, a built `hrx-system` (providing `libhrx.so` and `loom-compile`), `g++` with C++20 and AVX-512.

```bash
make -j8 all HRX_ROOT=/path/to/hrx-system LOOM_COMP=/path/to/loom-compile   # defaults: ../hrx-system, loom-compile on PATH
```

Some kernels use `v_sad_u8` / `v_sad_hi_u8`, so `loom-compile` must include those instruction descriptors (present in recent `hrx-system`).

## Run

Download the weights (the same checkpoint vLLM HTR uses; the 44 root shards, `draft/` and `flashindexer/` are all read):

```bash
hf download hstolte/ERNIE-5.5-Flash-Preview-HTR --local-dir models/ERNIE-5.5-Flash-Preview-HTR
```

Start the server (Exact `1×` default, up to 1M context):

```bash
HTR_PREFIX_CACHE_MB=1024 build/htr-loom-serve \
  --model models/ERNIE-5.5-Flash-Preview-HTR \
  --kernels build \
  --mode strix-fullbox \
  --dspark-k 5 --repack-b128 \
  --max-seqs 1 --max-seq-len 1048576 --max-batch-tokens 4096 \
  --prefix-cache-mb 1024 --kv-cache-dir /var/cache/htr-kv --kv-cache-gb 32 \
  --host 0.0.0.0 --port 8000
```

Optional: enable **1M-context EFP3 PHOTON** (`--photon-hops 0|1|2|3`):

```bash
HTR_PREFIX_CACHE_MB=1024 build/htr-loom-serve \
  --model models/ERNIE-5.5-Flash-Preview-HTR \
  --kernels build --mode strix-fullbox --dspark-k 5 --repack-b128 \
  --max-seqs 1 --max-seq-len 1048576 \
  --photon-adapter models/ERNIE-5.5-Flash-Preview-HTR/photon_ernie55_c4_s1l8_dagger.hfp \
  --photon-dsa-budget 3072 --photon-hops 1 \
  --host 0.0.0.0 --port 8000
```

Then use any OpenAI client against `http://host:8000/v1` (Prometheus metrics at `/metrics`).

Default sampling follows Baidu's `generation_config.json` (`temperature=1.0`, `top_p=0.95`, no `top_k`); any request can override it.

### Key Flags & Env Vars

- **Flags:** `--mode {strix-fullbox,strix-gpu}`, `--dspark-k <0..5>`, `--repack-b128`, `--no-graph`, `--think-budget <N>`, `--photon-adapter <path.hfp>`, `--photon-min-len <N>`, `--photon-dsa-budget <N>`, `--photon-hops <0..3>`, `--draft-dir`, `--max-layers`, `--no-experts`.
- **Env vars:** `HTR_PREFIX_CACHE_MB` (BLAKE3-128 `PrefixRingCache`), `HTR_FB_MOE_CHUNKS` (default 6 in fullbox, 0 in gpu), `HTR_PREFILL_YIELD=1`, `HTR_PHOTON_PROBE=0|1`, `HTR_PHOTON_C2_BATCH` (default `1024`), `HTR_PHOTON_HOP2_AT` / `HTR_PHOTON_HOP2_BUDGET`, plus per-spec kernel kill-switches (`HTR_E25_MOE_DB=0`, `HTR_E24_{MHC,HCA,DSA}=0`, `HTR_E23_K2_MOE=0`, `HTR_E22_{MOE_FWHT,K5_T32SK}=0`, `HTR_E21_{HCA_S1,ROUTER,MHC}=0`).

Silicon is shared: do not run two instances, or benchmarks alongside a server, on the same GPU/NPU.

## Tests

`tests/` and `src/test_*.cpp` hold kernel parity tests and benchmarks (`test_longctx_prefill`, `test_dspark_e2e`, `test_batch_shootout`, ...). Set `HTR_MODEL_DIR` (model directory) and `HTR_KERNEL_DIR` (built `.hsaco` directory, default `build`) before running them.

## Layout

- `src/` engine, scheduler, HTTP server, tokenizer, BLAKE3-128 `PrefixRingCache`, full-box NPU offload, EFP3 PHOTON runtime
- `kernels/` Loom Low-IR GPU/NPU kernels (`v1`–`v25`)
- `tools/` EFP3 PHOTON teacher/DAgger rollout dumper & PyTorch distiller
- `configs/` device-pool profiles
- `scratch/` kernel generator scripts
- `docs/` research references and architecture notes ([`docs/REFERENCES.md`](docs/REFERENCES.md))

## Status

Active bare-host production/research server for AMD Strix Halo. API surface and flags may evolve.

## References and acknowledgments

See [`docs/REFERENCES.md`](docs/REFERENCES.md) for the research papers, hardware manuals, and open-source projects incorporated into `HTR-Loom-Serve` (including `ROCm/hrx-system`, `HawgAuto/HTR-HaloTrellis-Quantizer`, `Halogen`, `CIRU`, `StreamingLLM`, `ALDRISE` `Dual-SAM`, `Virtual Head Attention`, and `FlashAttention-2`).
