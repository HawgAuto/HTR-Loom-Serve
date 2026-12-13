# HTR Loom Serve

Bare-host, native C++20 OpenAI-compatible server for **ERNIE-5.5 (280B MoE, HTR-quantized)** on **AMD Strix Halo** (`gfx1151` GPU + XDNA2 NPU + Zen 5 CPU, unified LPDDR5X).

No Docker, no PyTorch, no ROCm userspace. The binary links only `libhrx.so` (from [`hrx-system`](https://github.com/ROCm/hrx-system)) plus libc/libstdc++. All GPU kernels are written in Loom Low-IR (`kernels/*.loom`) and compiled to `gfx1151` code objects with `loom-compile`.

> **Successor to [`HTR-vllm`](https://github.com/HawgAuto/HTR-vllm)**, which is deprecated.
> Prefill is faster, boot is about 4x faster and RAM use is lower. Decode at B=4/B=8 is still **slower** than HTR-vllm. See [Performance](#performance).

## Modes

Pick the mode with `--mode` (or `HTR_MODE`):

| Mode | Hardware | Notes |
|---|---|---|
| `strix-gpu` (default) | GPU only | Simplest. Leaves the NPU idle. |
| `strix-fullbox` | GPU + XDNA2 NPU (+ CPU helpers) | NPU runs the shared expert and a slice of routed-MoE chunks in parallel with the GPU, using the same unified memory (no extra weight RAM). Best prefill. |

Device pool profiles live in `configs/devices.strix-gpu.json` and `configs/devices.strix-fullbox.json`.

## Performance

Measured on a Strix Halo box at 54 W sustained package power, one request at a time, exact needle-retrieval check passing. Baseline is HTR-vllm `main @ 2c2a385` on the same machine.

| | HTR-vllm | `--mode strix-gpu` | `--mode strix-fullbox` |
|---|---:|---:|---:|
| Cold boot | 192 s | about 41 s | about 44 s |
| Memory in use | 119.5 GiB | roughly 107 GiB (estimated) | roughly 111 GiB (estimated) |
| Cold prefill 4K (tok/s) | 655.7 | 843.7 | **863.2** |
| Cold prefill 16K (tok/s) | 678.9 | 747.7 * | **824.0** |
| Cold prefill 32K (tok/s) | 679.4 | 732.1 * | **811.8** |
| Decode B=1, DSpark (tok/s) | 34.95 | about 31 to 37 (roughly even) | about 31 to 35 (roughly even) |
| Decode B=4 aggregate (tok/s) | 61.7 | about 57 (**slower**) | about 57 (**slower**) |
| Decode B=8 aggregate (tok/s) | 75.6 | about 68 (**slower**) | about 68 (**slower**) |

\* `strix-gpu` 16K/32K figures predate the latest DSA indexer kernel and have not been re-measured.

Memory figures are estimated from the load logs (101.6 GiB of weights plus the drafter, KV cache and scratch), not separately measured. Decode is the open work item. Numbers are from internal benchmark runs, not a published benchmark suite; treat them as indicative.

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

Then start the server:

```bash
build/htr-loom-serve \
  --model models/ERNIE-5.5-Flash-Preview-HTR \
  --kernels build \
  --mode strix-fullbox \
  --dspark-k 5 --repack-b128 \
  --max-seqs 8 --max-seq-len 32768 --max-batch-tokens 4096 \
  --host 0.0.0.0 --port 8000
```

Then use any OpenAI client against `http://host:8000/v1`.

Default sampling follows Baidu's `generation_config.json` (`temperature=1.0`, `top_p=0.95`, no `top_k`); any request can override it.

Useful flags: `--no-graph` (disable decode graphs), `--draft-dir`, `--max-layers`, `--no-experts` (debug).
Useful env vars: `HTR_FB_MOE_CHUNKS` (NPU routed-MoE chunks, default 6 in fullbox, 0 in gpu), `HTR_P35_DSA_IDX=0` / `HTR_P33_MOE=0` (fall back to older kernels), `HTR_PREFIX_CACHE_MB`.

Silicon is shared: do not run two instances, or benchmarks alongside a server, on the same GPU/NPU.

## Tests

`tests/` and `src/test_*.cpp` hold kernel parity tests and benchmarks (`test_longctx_prefill`, `test_dspark_e2e`, `test_batch_shootout`, ...). Set `HTR_MODEL_DIR` (model directory) and `HTR_KERNEL_DIR` (built `.hsaco` directory, default `build`) before running them.

## Layout

- `src/` engine, scheduler, HTTP server, tokenizer, prefix cache, full-box NPU offload
- `kernels/` Loom Low-IR GPU/NPU kernels
- `configs/` device-pool profiles
- `scratch/` kernel generator scripts
- `docs/` research references and architecture notes ([`docs/REFERENCES.md`](docs/REFERENCES.md))

## Status

Research-grade. Single-user serving is the tested path. API surface and flags may change.

## References and acknowledgments

See [`docs/REFERENCES.md`](docs/REFERENCES.md) for the research papers, hardware manuals, and open-source projects incorporated into `HTR-Loom-Serve` (including `ROCm/hrx-system`, `HawgAuto/HTR-HaloTrellis-Quantizer`, `Halogen`, `CIRU`, `StreamingLLM`, `ALDRISE` `Dual-SAM`, `Virtual Head Attention`, and `FlashAttention-2`).
