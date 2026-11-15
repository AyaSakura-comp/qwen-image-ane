"""Baseline micro-benchmark of ONE DiT block at 720p (1088x720: S=3060 image tokens padded to 3072 = 24 chunks of 128,
T = 80 text + 3060 image = 3140 keys). Times p0_qkv x24, attention x24, p1_post x24 exactly like DiTRunner.layer.
Full step = 32 blocks x this + img_in/final (small). Run under Tools/bench/ane_lock.sh.
  python Tools/bench/bench_block.py [--pack models/ane_phone/dit_lut4] [--block 0] [--reps 3]
"""
import argparse, os, sys, time, tempfile
import numpy as np
ROOT = "/Volumes/Transcend/Developer/qwen-image-ane"
sys.path.insert(0, os.path.join(ROOT, "Tools/qimg"))
from ane import Program, SurfacePool  # noqa
import json

ap = argparse.ArgumentParser()
ap.add_argument("--pack", default=os.path.join(ROOT, "models/ane_phone/dit_lut4"))
ap.add_argument("--block", type=int, default=0)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--T", type=int, default=3140)
ap.add_argument("--chunks", type=int, default=24)
a = ap.parse_args()
C, NH, HD, H = 128, 32, 128, 4096
man = json.load(open(os.path.join(a.pack, "manifest.json")))
blk = Program(man["programs"][f"dit_b{a.block:02d}"], a.pack)
d = tempfile.mkdtemp(dir=os.path.join(ROOT, "out"))
T = a.T
# same MIL as attentionMIL(C:T:) in DiT.swift
hdr = 'program(1.3)\n[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3500.14.1"}, {"coremlc-version", "3500.32.1"}})]\n{\n'
body = f'''    func p0_attn<ios18>(tensor<fp16, [1, 32, {C}, 128]> a_q, tensor<fp16, [1, 32, {T}, 128]> b_k, tensor<fp16, [1, 32, {T}, 128]> c_v) {{
        bool bF = const()[name = string("bF"), val = bool(false)];
        bool bT = const()[name = string("bT"), val = bool(true)];
        int32 ax = const()[name = string("ax"), val = int32(-1)];
        tensor<int32, [4]> pm = const()[name = string("pm"), val = tensor<int32, [4]>([0, 2, 1, 3])];
        tensor<int32, [3]> sh = const()[name = string("sh"), val = tensor<int32, [3]>([1, {C}, 4096])];
        tensor<fp16, [1, 32, {C}, {T}]> s = matmul(transpose_x = bF, transpose_y = bT, x = a_q, y = b_k)[name = string("s")];
        tensor<fp16, [1, 32, {C}, {T}]> a = softmax(axis = ax, x = s)[name = string("a")];
        tensor<fp16, [1, 32, {C}, 128]> o = matmul(transpose_x = bF, transpose_y = bF, x = a, y = c_v)[name = string("o")];
        tensor<fp16, [1, {C}, 32, 128]> ot = transpose(perm = pm, x = o)[name = string("ot")];
        tensor<fp16, [1, {C}, 4096]> o_o = reshape(shape = sh, x = ot)[name = string("o_o")];
    }} -> (o_o);
}}
'''
open(os.path.join(d, "a.mil"), "w").write(hdr + body)
attn = Program({"name": "a", "mil": "a.mil", "bin": None, "procs": [{"name": "p0_attn",
               "inputs": [["a_q", [1, NH, C, HD]], ["b_k", [1, NH, T, HD]], ["c_v", [1, NH, T, HD]]],
               "outputs": [["o_o", [1, C, H]]]}]}, d)
rng = np.random.default_rng(0)
res = {"qkv": [], "attn": [], "post": []}
for r in range(a.reps):
    t = {"qkv": 0.0, "attn": 0.0, "post": 0.0}
    for c in range(a.chunks):
        t0 = time.perf_counter(); blk.eval("p0_qkv"); t["qkv"] += time.perf_counter() - t0
    for c in range(a.chunks):
        t0 = time.perf_counter(); attn.eval("p0_attn"); t["attn"] += time.perf_counter() - t0
        t0 = time.perf_counter(); blk.eval("p1_post"); t["post"] += time.perf_counter() - t0
    for k in t: res[k].append(t[k])
best = {k: min(v) for k, v in res.items()}
tot = sum(best.values())
print(f"block {a.block} 720p ({a.chunks} chunks, T={T}): qkv {best['qkv']*1e3:.1f} ms  attn {best['attn']*1e3:.1f} ms  "
      f"post {best['post']*1e3:.1f} ms  = {tot*1e3:.1f} ms/block  -> x32 = {tot*32:.2f} s/step")
