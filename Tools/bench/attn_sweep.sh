#!/bin/bash
# usage: Tools/bench/attn_sweep.sh [--check] cfg...   compiles outside the lock, then times under the lock
cd /Volumes/Transcend/Developer/qia-wt/attn-tiling
PY=~/.venvs/qimg/bin/python
CHK=""; [ "$1" = "--check" ] && { CHK="--check"; shift; }
$PY Tools/bench/attn_tiling.py --compile-only "$@" 2>&1 | grep -v compiled
/Volumes/Transcend/Developer/qwen-image-ane/Tools/bench/ane_lock.sh $PY Tools/bench/attn_tiling.py $CHK base:C=128,H=32,T=3140 "$@" 2>&1
