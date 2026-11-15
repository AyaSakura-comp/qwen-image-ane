"""GPTQ-LUT quantisation of the Qwen-Image-2.1 DiT blocks, calibrated on real denoising trajectories.

Calibration samples (out/calib_dit/*.npz from calib_dit_data.py): per prompt the text tokens (t = 0, causal) and the
image tokens at several steps (each step's modulation, attending to the block's text K/V). Blocks are processed in
order, each stage (q/k/v -> o -> gate/up -> down) quantised on activations from already-quantised predecessors.
Works in the converted layout (q/k rows de-interleaved per head, rotate-half RoPE), so the saved indices/palettes
drop straight into convert_dit --quant.
  python dit_gptq.py --bits 4 [--steps 0,1,3,5,7]
"""
import argparse
import glob
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_dit as cd  # noqa: E402
import ref  # noqa: E402
from common import GGUF, DIT_GGUF, MODELS, ROOT  # noqa: E402
from gptq_lut import gptq_lut, dequant  # noqa: E402

H, NH, HD, NL, F_ = 4096, 32, 128, 32, 12288
PX = cd.PX
T_ = torch.from_numpy


def rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_half(x, cos, sin):  # x [n, h, 128], cos/sin [n, 1, 128]
    x1, x2 = x[..., :64], x[..., 64:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def cs(ang):
    a = T_(np.asarray(ang)).float()
    c, s = torch.cos(a), torch.sin(a)
    return torch.cat([c, c], -1)[:, None], torch.cat([s, s], -1)[:, None]


class Sample:
    def __init__(self, kind, pid, x, row, cos, sin):
        self.kind, self.pid, self.x, self.row, self.cos, self.sin = kind, pid, x, row, cos, sin


def block_forward(W, norms, s, mod, txt_kv, collect=None, store_kv=None):
    """One block on sample s (converted layout). Returns new x."""
    m = mod[s.row]
    s1, g1, s2, g2 = 1 + m[:H], torch.tanh(m[H:2 * H]), 1 + m[2 * H:3 * H], torch.tanh(m[3 * H:])
    x = s.x
    n = x.shape[0]
    xm = F.layer_norm(x, (H,), eps=1e-6) * s1
    if collect: collect("x_attn", xm)
    q = rope_half(rms((xm @ W["wq"].T).view(n, NH, HD), norms["nq"]), s.cos, s.sin)   # nq includes 1/sqrt(d)
    k = rope_half(rms((xm @ W["wk"].T).view(n, NH, HD), norms["nk"]), s.cos, s.sin)
    v = (xm @ W["wv"].T).view(n, NH, HD)
    if s.kind == "txt":
        if store_kv is not None: store_kv[s.pid] = (k, v)
        sc = torch.einsum("qhd,khd->hqk", q, k) + torch.full((n, n), float("-inf")).triu(1)
        o = torch.einsum("hqk,khd->qhd", sc.softmax(-1), v)
    else:
        tk, tv = txt_kv[s.pid]
        kk, vv = torch.cat([tk, k]), torch.cat([tv, v])
        o = torch.empty(n, NH, HD)
        for q0 in range(0, n, 512):
            sc = torch.einsum("qhd,khd->hqk", q[q0:q0 + 512], kk)
            o[q0:q0 + 512] = torch.einsum("hqk,khd->qhd", sc.softmax(-1), vv)
    o = o.reshape(n, H)
    if collect: collect("x_o", o)
    x1 = x + g1 * (o @ W["wo"].T)
    xm2 = F.layer_norm(x1, (H,), eps=1e-6) * s2
    if collect: collect("x_ffn", xm2)
    a = F.silu(xm2 @ W["wg"].T) * (xm2 @ W["wu"].T)
    if collect: collect("x_down", a)
    return x1 + g2 * (a @ W["wd"].T)


STAGES = [(["wq", "wk", "wv"], "x_attn"), (["wo"], "x_o"), (["wg", "wu"], "x_ffn"), (["wd"], "x_down")]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--steps", default="0,1,3,5,7")
    ap.add_argument("--blocks", type=int, default=NL)
    a = ap.parse_args()
    steps = [int(x) for x in a.steps.split(",")]
    out = os.path.join(MODELS, "quant", f"dit_gptq{a.bits}")
    os.makedirs(out, exist_ok=True)
    g = GGUF(DIT_GGUF)
    tab = cd.timestep_tables(g)
    mod = T_(tab["mod"]).float()
    dit = ref.DiT()
    samples = []
    files = sorted(glob.glob(os.path.join(ROOT, "out", "calib_dit", "*.npz")))
    for pid, f in enumerate(files):
        z = np.load(f)
        e, lats, (w, h) = z["emb"], z["lats"], [int(v) for v in z["size"]]
        L = e.shape[0]
        hh, ww = h // 16, w // 16
        ang = ref.dit_rope_angles(L, hh, ww).numpy()
        tc, ts = cs(ang[:L]); ic, isn = cs(ang[L:])
        samples.append(Sample("txt", pid, dit.txt_in(T_(e)), 0, tc, ts))
        for st in steps:
            x = T_(lats[st]).float() @ dit.small["img_in.weight"].T
            samples.append(Sample("img", pid, x, st + 1, ic, isn))
    ntok = sum(s.x.shape[0] for s in samples)
    print(f"calibration: {len(files)} prompts, {len(samples)} samples, {ntok} tokens", flush=True)
    # text samples first so their K/V exist when image samples of the same block run
    samples.sort(key=lambda s: 0 if s.kind == "txt" else 1)
    for b in range(a.blocks):
        t0 = time.time()
        p = f"{PX}transformer_blocks.{b}."
        gu = g.get(p + "img_mlp.gate_up.weight")
        Wf = {"wq": T_(g.get(p + "attn.to_q.weight")[cd.ROW_PERM]), "wk": T_(g.get(p + "attn.to_k.weight")[cd.ROW_PERM]),
              "wv": T_(g.get(p + "attn.to_v.weight")), "wo": T_(g.get(p + "attn.to_out.0.weight")),
              "wg": T_(np.ascontiguousarray(gu[:F_])), "wu": T_(np.ascontiguousarray(gu[F_:])), "wd": T_(g.get(p + "img_mlp.out.weight"))}
        del gu
        norms = {"nq": T_(g.get(p + "attn.norm_q.weight")[cd.HEAD_PERM] / math.sqrt(HD)), "nk": T_(g.get(p + "attn.norm_k.weight")[cd.HEAD_PERM])}
        Wq = dict(Wf)
        fpath = os.path.join(out, f"blk{b:02d}.npz")
        if os.path.exists(fpath):
            z = np.load(fpath)
            for nm in Wf:
                Wq[nm] = T_(dequant(z[nm + "_idx"].tobytes(), z[nm + "_lut"], z[nm + "_shape"], a.bits, 8))
        else:
            saved = {}
            for names, inp in STAGES:
                Hs = torch.zeros(Wf[names[0]].shape[1], Wf[names[0]].shape[1], dtype=torch.float64)
                def collect(nm, X):
                    if nm == inp:
                        Xd = X.double(); Hs.add_(Xd.T @ Xd)
                kv = {}
                for s in samples:
                    block_forward(Wq, norms, s, mod, kv, collect=collect, store_kv=kv)
                for nm in names:
                    packed, pal, deq = gptq_lut(Wf[nm].numpy(), Hs, a.bits, 8)
                    Wq[nm] = T_(deq)
                    saved[nm + "_idx"] = np.frombuffer(packed, np.uint8)
                    saved[nm + "_lut"] = pal
                    saved[nm + "_shape"] = np.array(Wf[nm].shape)
                del Hs
            np.savez(fpath, **saved)
        kv = {}
        for s in samples:
            s.x = block_forward(Wq, norms, s, mod, kv, store_kv=kv)
        print(f"block {b}: {time.time() - t0:.1f}s  |x|max {max(float(s.x.abs().max()) for s in samples):.0f}", flush=True)


if __name__ == "__main__":
    main()
