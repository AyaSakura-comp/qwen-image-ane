#!/bin/bash
# Builds out/bench_conc (links the engine's ane_rt.m directly).
set -e
R=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p "$R/out"
clang -O2 -fobjc-arc -I"$R/Sources/ANERuntime/include" -o "$R/out/bench_conc" "$R/Tools/bench/conc/bench_conc.m" \
  "$R/Sources/ANERuntime/ane_rt.m" -framework Foundation -framework IOSurface -ldl
