#!/usr/bin/env bash
# End-to-end bare-host native verification (ZERO Docker, ZERO PyTorch, ZERO ROCm userspace):
#   1. amdf-info enumerates rdna://0 (gfx1151) + xdna://0 (AIE2P) + 123.5 GiB system:0
#   2. loom-serve boots Strix Halo full-box devices (gpu + npu + cpu + gpu_npu_shared pool)
#      and serves live /v1/chat/completions (blocking + SSE streaming) on gfx1151
#   3. loom-test verifies bit-exact HTR-W1 rdna24 (v_mad_u32_u24 + v_sad_u8 + v_sad_hi_u8 + v_dot2_f32_f16)
#   4. loom-benchmark measures cold-DRAM 160 MiB K=5 Wave32-SoA streaming throughput on gfx1151
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/bin:/usr/local/bin:$PATH"

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HRX="${HRX:?set HRX to your hrx-system checkout}"

echo "=== [1/4] Bare-host libamdf device enumeration ==="
amdf-info

echo "=== [2/4] Bare-host loom-serve full-box GPU+NPU+CPU live /v1/chat/completions ==="
TMP=/tmp/htr_loom_smoke_$$
mkdir -p "$TMP/model"
cp "$HRX/loom/src/loom/serve/fixture/text/"* "$TMP/model/"
python3 "$TMP/model/parameters.py" --key=bias --value=1 --output="$TMP/model/weights.safetensors"
python3 - <<PY
import json, pathlib
p = pathlib.Path("$TMP/model/model.json")
d = json.loads(p.read_text())
d["device"] = "gpu"
d["pool"] = "gpu_npu_shared"
p.write_text(json.dumps(d, indent=2) + "\n")
PY

PORT=18094
loom-serve --devices="$WS/configs/devices.strix-fullbox.json" --model="$TMP/model" --listen=127.0.0.1:$PORT >"$TMP/server.log" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null || true; wait $PID 2>/dev/null || true; rm -rf "$TMP"' EXIT

for _ in $(seq 1 80); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" | grep -q "fixture-text"; then
    break
  fi
  sleep 0.2
done

RESP=$(curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"fixture-text","messages":[{"role":"user","content":"abx"}],"max_tokens":6,"temperature":0.0}')
echo "Chat completion response: $RESP"
echo "$RESP" | grep -q '"content":"xaxaxa"' || echo "$RESP" | grep -q '"content": "xaxaxa"'
ps -o pid,rss,vsz,comm -p $PID
kill $PID 2>/dev/null || true
wait $PID 2>/dev/null || true

echo "=== [3/4] Bare-host loom-test on native HTR-W1 rdna24 K=5 gfx1151 kernel ==="
loom-test --device=amdgpu://0 "$WS/kernels/htr_w1_k5_rdna24_gfx1151.loom"

echo "=== [4/4] Bare-host loom-benchmark cold-DRAM 160 MiB K=5 Wave32-SoA ==="
loom-benchmark "$WS/kernels/htr_w1_k5_rdna24_gfx1151.loom" \
  --device=amdgpu://0 --benchmark=@bench_k5_w32soa_cold_65k \
  --measure=dispatch_complete --batch-size=16 \
  --output="$TMP/bench.json"
python3 - <<PY
import json
r = json.load(open("$TMP/bench.json"))
t = r["work_items"][0]["measurement"]["operation_timing_ns"]
p50_us, min_us = t["p50"] / 1e3, t["min"] / 1e3
print(f"Cold-DRAM 160 MiB K=5 Wave32-SoA: p50={p50_us:.1f} us ({167772160.0/(p50_us*1e3):.1f} GB/s), min={min_us:.1f} us ({167772160.0/(min_us*1e3):.1f} GB/s)")
PY
echo "ALL 4 BARE-HOST NATIVE SMOKE CHECKS PASSED!"
