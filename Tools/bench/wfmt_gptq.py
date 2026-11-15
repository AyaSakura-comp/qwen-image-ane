"""Block-0 GPTQ in other weight formats, reusing Tools/qimg/dit_gptq.py unchanged (monkeypatched, CPU only):
  --mode lut --group 16   GPTQ-LUT4 with one palette per 16 rows      -> out/quant/lut_g16/blk00.npz (dit_gptq keys)
  --mode u4               GPTQ onto a per-row asymmetric uniform 4-bit grid (constexpr_blockwise_shift_scale uint4)
                                                                       -> out/quant/u4/blk00.npz ({nm}_idx/_lut/_shape
                          with _lut = per-row palette (e - z) * s, plus {nm}_s, {nm}_z)
Calibration = the main repo's out/calib_dit (14 prompts, steps 0,1,3,5,7), exactly as models/quant/dit_gptq4.
"""
import argparse
import os
import sys

os.environ["QDEV"] = "cpu"
MAIN = "/Volumes/Transcend/Developer/qwen-image-ane"
WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, "Tools/qimg"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="lut")
ap.add_argument("--group", type=int, default=16)
a = ap.parse_args()
name = f"lut_g{a.group}" if a.mode == "lut" else "u4"
outdir = os.path.join(WT, "out", "quant", name)
os.makedirs(outdir, exist_ok=True)
# dit_gptq reads ROOT/out/calib_dit and MODELS/<gguf>, writes MODELS/quant/dit_gptq4: point them at main (read) / here (write)
common.ROOT = MAIN
common.DIT_GGUF = os.path.join(MAIN, "models/qwen-image-2.1-turbo-Q4_K_M.gguf")
import ref  # noqa: E402
ref.DIT_GGUF = common.DIT_GGUF
ref.DiT.__init__.__defaults__ = (common.DIT_GGUF, None)
import gptq_lut as GL  # noqa: E402
import dit_gptq as DG  # noqa: E402
DG.MODELS = os.path.join(WT, "out", "quant", "_tmp")
DG.DIT_GGUF = common.DIT_GGUF
EXTRA = {}


def gptq_uniform(W, bits=4, group=8, prepared=None, **_):
    """GPTQ with a per-row asymmetric uniform grid pal[r, e] = (e - z_r) * s_r, z_r integer (uint4 offset)."""
    Hinv_cpu, diag, dead = prepared
    Wn = np.array(W, np.float32)
    N, K = Wn.shape
    if dead.any():
        Wn[:, dead.cpu().numpy()] = 0
    E = 1 << bits
    d = (diag.clamp(min=0).cpu().numpy() + 1e-8 * float(diag.mean())).astype(np.float32)
    best_err = np.full(N, np.inf, np.float32)
    S = np.zeros(N, np.float32); Z = np.zeros(N, np.float32)
    lo0, hi0 = Wn.min(1), Wn.max(1)
    for shrink in np.linspace(1.0, 0.6, 9):  # importance-weighted clipping search
        lo, hi = lo0 * shrink, hi0 * shrink
        s = (np.maximum(hi - lo, 1e-8) / (E - 1)).astype(np.float16).astype(np.float32)
        z = np.clip(np.round(-lo / s), 0, E - 1)
        q = (np.clip(np.round(Wn / s[:, None] + z[:, None]), 0, E - 1) - z[:, None]) * s[:, None]
        err = (((q - Wn) ** 2) * d[None]).sum(1)
        m = err < best_err
        best_err[m] = err[m]; S[m] = s[m]; Z[m] = z[m]
    pal = ((np.arange(E, dtype=np.float32)[None] - Z[:, None]) * S[:, None]).astype(np.float32)  # [N, E] sorted
    Wt = torch.from_numpy(Wn)
    Ht = torch.from_numpy(Hinv_cpu)
    Qn = np.empty((N, K), np.float32); In = np.empty((N, K), np.uint8)
    for i1 in range(0, K, 128):
        i2 = min(i1 + 128, K)
        W1 = Wn[:, i1:i2].copy(); E1 = np.empty_like(W1)
        GL._gptq_block(W1, np.ascontiguousarray(Hinv_cpu[i1:i2, i1:i2]), pal, 1, Qn[:, i1:i2], In[:, i1:i2], E1)
        if i2 < K:
            Wt[:, i2:].addmm_(torch.from_numpy(E1), Ht[i1:i2, i2:], alpha=-1.0)
    EXTRA.setdefault("sz", []).append((S.astype(np.float16), Z.astype(np.uint8)))
    return GL.pack_bits(In.reshape(-1), bits), pal.astype(np.float16), Qn


if a.mode == "lut":
    _orig = GL.gptq_lut
    DG.gptq_lut = lambda W, bits=4, group=8, prepared=None, **k: _orig(W, bits=bits, group=a.group, prepared=prepared)
else:
    DG.gptq_lut = gptq_uniform
sys.argv = ["dit_gptq.py", "--bits", "4", "--blocks", "1"]
DG.main()
src = os.path.join(DG.MODELS, "quant", "dit_gptq4", "blk00.npz")
z = dict(np.load(src))
if a.mode == "u4":
    for nm, (s, zz) in zip(("wq", "wk", "wv", "wo", "wg", "wu", "wd"), EXTRA["sz"]):
        z[nm + "_s"], z[nm + "_z"] = s, zz
np.savez(os.path.join(outdir, "blk00.npz"), **z)
os.remove(src)
print("saved", os.path.join(outdir, "blk00.npz"))
