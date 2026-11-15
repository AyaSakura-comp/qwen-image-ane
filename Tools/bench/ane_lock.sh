#!/bin/bash
# Serialise ANE/GPU timing runs across parallel agents: Tools/bench/ane_lock.sh <command...>
# Holds an exclusive flock on a shared lock file while the command runs, so measurements do not overlap.
LOCK=/Volumes/Transcend/Developer/qwen-image-ane/out/.ane_bench.lock
touch "$LOCK"
exec /usr/bin/python3 -c '
import fcntl, os, subprocess, sys, time
f = open(sys.argv[1], "w"); t0 = time.time()
fcntl.flock(f, fcntl.LOCK_EX)
w = time.time() - t0
if w > 1: print(f"[ane_lock] waited {w:.0f}s", file=sys.stderr)
sys.exit(subprocess.call(sys.argv[2:]))
' "$LOCK" "$@"
