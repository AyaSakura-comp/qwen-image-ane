# Brief for the DiT speed-up experiments (read fully before starting)

Repo: /Volumes/Transcend/Developer/qwen-image-ane (git, local only). Qwen-Image-2.1-Turbo text-to-image, every network
runs on the Apple Neural Engine through private AppleNeuralEngine.framework (MIL text + weight blob compiled in memory,
IOSurface I/O). Mac mini M4 (16 GB, ANE ~19 TFLOPS fp16 peak / 38 TOPS int8), macOS 27. The goal is a faster DiT
denoise step; the same engine also runs on an iPhone 14 Pro Max (A16), so ideas must stay ANE-only unless your topic says otherwise.

## Current profile (720p = 1088x720, 4-bit phone pack models/ane_phone, measured in the Swift engine)
9.3 s per denoise step (8 steps). Per step = 32 blocks x 24 chunks of 128 tokens:
| phase | s/step | effective rate |
|---|---|---|
| p0_qkv (LN*(1+s1) -> q,k,v 4096->3x4096, per-head RMSNorm, RoPE)   | 1.73 | ~5.7 TFLOPS |
| attention (weight-free program, q chunk 128 x T=3140 keys, 32 heads x 128, softmax) | 3.06 | ~1.65 TFLOPS |
| p1_post (wo 4096x4096, tanh gate, LN*(1+s2), SwiGLU FFN ~4096->~12k->4096) | 4.21 | ~7 TFLOPS |
| CPU copies (memcpy of x/q/k/v between surfaces) | 0.30 | |
Micro-benchmark of one block (same programs): `Tools/bench/bench_block.py` -> qkv 52.9 + attn 95.4 + post 130.3 = 278.6 ms/block = 8.91 s/step.
For reference, stable-diffusion.cpp on the M4 GPU (Metal, same Q4_K_M GGUF) needs ~27 s/step at 720p.

## Where things are
- `Sources/QwenImageCore/DiT.swift`: DiTRunner (chunked `layer()`, attentionMIL(C:T:), K/V handling). `Program.swift`: surfaces/views.
- `Sources/ANERuntime/ane_rt.m`: compile/load/eval (`evaluateWithQoS`), surface sizing from NetworkStatusList, hash-load.
- `Tools/qimg/mil.py`: MIL writer (Weights.fp16/lut/lut_pre, Fn ops: linear, matmul, softmax, layer_norm, rms_norm, conv, ...).
- `Tools/qimg/convert_dit.py`: builds the block programs (p0_qkv / p1_post), txt_in / img_in / final, attention programs. Quantised weights come from `models/quant/dit_gptq4/blkNN.npz` (keys `{nm}_idx`, `{nm}_lut`, `{nm}_shape`) via `--quant`; fp32 weights from the GGUF via `common.GGUF`.
- `Tools/qimg/ane.py`: ctypes wrapper over `build/libqa.dylib` (Program(entry, dir), .eval(proc), views, SurfacePool, bind). Build lib:
  `clang -O2 -fobjc-arc -dynamiclib -ISources/ANERuntime/include -o build/libqa.dylib Sources/ANERuntime/qa_bridge.m Sources/ANERuntime/ane_rt.m -framework Foundation -framework IOSurface -ldl`
- Existing probes: `Tools/qimg/bench_attn.py`, `Tools/qimg/dev/prof_dit.py`, `Tools/probe/qprobe.m` (roofline probe), `Tools/qimg/test_dit_block.py`.
- Models (read-only, shared, do NOT modify or delete): `models/ane_phone/{te_lut4,dit_lut4,vae_lut8}` (hashed, compiled), `models/ane/*` (LUT8), `models/quant/dit_gptq4`, GGUFs in `models/`.
- Python: `~/.venvs/qimg/bin/python` (numpy, torch w/ MPS, numba). Install extra packages with `uv pip install --python ~/.venvs/qimg/bin/python ...` only if really needed.

## ANE quirks already learned
- Program inputs/outputs AND procedures (functions) are ordered alphabetically by name -> names carry a_/b_/o0_ and p0_/p1_ prefixes.
- Surface rows are padded to >= 64 bytes; layouts come from NetworkStatusList (RowStride/PlaneStride/BatchStride) - use the layout views.
- A program's scratch memory is sized by its LARGEST procedure and wired at first eval (32 blocks x 512-token procedures once cost 8.6 GB).
- All procedures of a program share one weight blob. constexpr_lut_to_dense palettes per 8-row group work (uint4/6/8). Blockwise int4 / per-K-block LUT were rejected by the compiler in earlier probes.
- upsample_nearest_neighbor needs an int32 scale. fp16 everywhere: watch overflow (|x| of the residual stream reaches ~5000).
- A process can do only ~119 real compiles; loading already-cached programs is unlimited. aned caches compiles (purgeable).

## Rules for every experiment agent
1. Work ONLY in your own git worktree: `git -C /Volumes/Transcend/Developer/qwen-image-ane worktree add /Volumes/Transcend/Developer/qia-wt/<topic> -b exp/<topic>`
   (exFAT: run `git config core.fileMode false` there; delete `._*` files before `swift build`). Never edit files in the main checkout. Use absolute paths to the main repo's `models/` (worktrees have no models). Put scratch output under `/Volumes/Transcend/Developer/qia-wt/<topic>/out/` (create it).
   Build your own `build/libqa.dylib` inside the worktree if you change ane_rt.m (the python wrapper loads `<ROOT>/build/libqa.dylib`; in the worktree set ROOT appropriately or copy the main one).
2. EVERY timing run (ANE or GPU) must go through the lock so the 10 parallel experiments don't disturb each other:
   `/Volumes/Transcend/Developer/qwen-image-ane/Tools/bench/ane_lock.sh <cmd ...>`  — keep each locked run short (< 3 min), do compiles outside the lock when possible, and re-measure the baseline (`bench_block.py`) yourself in the same session for a fair comparison.
3. Memory is tight (16 GB, other agents running): prototype on ONE block / one program; do not load all 32 blocks or the full pipeline except at most one final validation run (under the lock, `QIMG_PROFILE=1 .build/release/qimg --models <pack> --resident --width 1088 --height 720 ...`).
4. Correctness: a speed-up only counts if outputs match the baseline program on the same inputs (report cosine / max-abs error vs baseline; target cos > 0.999 for exact rewrites; state clearly if your idea is approximate).
5. Never delete models, other worktrees, or anything outside your worktree. No `rm -rf` on broad paths. Don't touch other processes.
6. Commit your work on your branch (message ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`). Do not merge into main.
7. Final report (concise, <= 300 words): idea, what you implemented (files/commit), measured numbers vs your baseline measurement (ms per block / projected s per step at 720p), correctness, whether it applies to the iPhone (A16), and how to integrate it into the Swift engine. Negative results are valuable - report them honestly with numbers.
