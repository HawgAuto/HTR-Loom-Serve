#!/usr/bin/env bash
set -euo pipefail
HRX="${HRX:?set HRX to your hrx-system checkout}"
BIN="${HOME}/.local/bin"
mkdir -p "$BIN"
for pair in \
  "amdf-info:bazel-bin/libamdf/tool/amdf-info/amdf-info" \
  "loom-serve:bazel-bin/loom/src/loom/tools/loom-serve/loom-serve" \
  "loom-compile:bazel-bin/loom/src/loom/tools/loom-compile/loom-compile" \
  "loom-run:bazel-bin/loom/src/loom/tools/loom-run/loom-run" \
  "loom-test:bazel-bin/loom/src/loom/tools/loom-test/loom-test" \
  "loom-check:bazel-bin/loom/src/loom/tools/loom-check/loom-check" \
  "loom-benchmark:bazel-bin/loom/src/loom/tools/loom-benchmark/loom-benchmark"; do
  name="${pair%%:*}"
  rel="${pair#*:}"
  ln -sf "$HRX/$rel" "$BIN/$name"
done
echo "Installed 7 bare-host HRX/Loom tools into $BIN:"
ls -lh "$BIN"/{amdf-info,loom-serve,loom-compile,loom-run,loom-test,loom-check,loom-benchmark}
