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
import gptq_lut as GL  # noqa: E402
from gptq_lut import gptq_lut, dequant  # noqa: E402

H, NH, HD, NL, F_ = 4096, 32, 128, 32, 12288
PX = cd.PX
DEV = GL.DEV
T_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEV)  # noqa: E731


def rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_half(x, cos, sin):  # x [n, h, 128], cos/sin [n, 1, 128]
    x1, x2 = x[..., :64], x[..., 64:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def cs(ang):
    a = T_(np.asarray(ang, dtype=np.float32))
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
        sc = torch.einsum("qhd,khd->hqk", q, k) + torch.full((n, n), float("-inf"), device=DEV).triu(1)
        o = torch.einsum("hqk,khd->qhd", sc.softmax(-1), v)
    else:
        tk, tv = txt_kv[s.pid]
        kk, vv = torch.cat([tk, k]), torch.cat([tv, v])
        o = torch.empty(n, NH, HD, device=DEV)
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
    import gc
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
    img_in_w = dit.small["img_in.weight"].to(DEV)
    samples = []
    files = sorted(glob.glob(os.path.join(ROOT, "out", "calib_dit", "*.npz")))
    for pid, f in enumerate(files):
        z = np.load(f)
        e, lats, (w, h) = z["emb"], z["lats"], [int(v) for v in z["size"]]
        L = e.shape[0]
        hh, ww = h // 16, w // 16
        ang = ref.dit_rope_angles(L, hh, ww).numpy()
        tc, ts = cs(ang[:L]); ic, isn = cs(ang[L:])
        samples.append(Sample("txt", pid, dit.txt_in(torch.from_numpy(e)).cpu(), 0, tc, ts))
        for st in steps:
            x = (T_(lats[st].astype(np.float32)) @ img_in_w.T).cpu()
            samples.append(Sample("img", pid, x, st + 1, ic, isn))
    del dit, img_in_w
    gc.collect()
    if DEV.type == "mps":
        torch.mps.empty_cache()
    ntok = sum(s.x.shape[0] for s in samples)
    print(f"calibration: {len(files)} prompts, {len(samples)} samples, {ntok} tokens", flush=True)
    # text samples first so their K/V exist when image samples of the same block run
    samples.sort(key=lambda s: 0 if s.kind == "txt" else 1)
    for b in range(a.blocks):
        t0 = time.time()
        p = f"{PX}transformer_blocks.{b}."
        norms = {"nq": T_(g.get(p + "attn.norm_q.weight")[cd.HEAD_PERM] / math.sqrt(HD)),
                 "nk": T_(g.get(p + "attn.norm_k.weight")[cd.HEAD_PERM])}
        errs = {}
        fpath = os.path.join(out, f"blk{b:02d}.npz")
        if os.path.exists(fpath):
            z = np.load(fpath)
            Wq = {nm: T_(dequant(z[nm + "_idx"].tobytes(), z[nm + "_lut"], z[nm + "_shape"], a.bits, 8))
                  for nm in ("wq", "wk", "wv", "wo", "wg", "wu", "wd")}
            kv = {}
            for s in samples:
                sx_dev = s.x.to(DEV)
                s.x = sx_dev
                s.x = block_forward(Wq, norms, s, mod, kv, store_kv=kv).cpu()
            del kv, Wq, norms
            gc.collect()
            if DEV.type == "mps":
                torch.mps.empty_cache()
            print(f"block {b}: resumed ({time.time() - t0:.1f}s)  |x|max {max(float(s.x.abs().max()) for s in samples):.0f}", flush=True)
            continue

        gu = g.get(p + "img_mlp.gate_up.weight")
        Wf = {"wq": np.ascontiguousarray(g.get(p + "attn.to_q.weight")[cd.ROW_PERM]),
              "wk": np.ascontiguousarray(g.get(p + "attn.to_k.weight")[cd.ROW_PERM]),
              "wv": g.get(p + "attn.to_v.weight"),
              "wo": g.get(p + "attn.to_out.0.weight"),
              "wg": np.ascontiguousarray(gu[:F_]),
              "wu": np.ascontiguousarray(gu[F_:]),
              "wd": g.get(p + "img_mlp.out.weight")}
        del gu
        saved = {}
        Wq = {}

        def quant_stage(names, Hs):
            prep = GL.prepare_hessian(Hs)
            del Hs
            for nm in names:
                w0 = Wf.pop(nm)
                packed, pal, deq = gptq_lut(w0, bits=a.bits, group=8, prepared=prep)
                rel = float(np.sqrt(((deq - w0) ** 2).mean() / (w0 ** 2).mean()))
                if not np.isfinite(rel) or rel > 0.5:
                    from lut import kmeans_lut
                    packed, pal, deq = kmeans_lut(w0, a.bits, 8)
                    rel_fb = float(np.sqrt(((deq - w0) ** 2).mean() / (w0 ** 2).mean()))
                    print(f"  block {b} {nm}: GPTQ rel err {rel:.2f} -> plain k-means fallback ({rel_fb:.3f})", flush=True)
                    rel = rel_fb
                errs[nm] = round(rel, 3)
                Wq[nm] = T_(deq)
                saved[nm + "_idx"] = np.frombuffer(packed, np.uint8)
                saved[nm + "_lut"] = pal
                saved[nm + "_shape"] = np.array(w0.shape)
            del prep

        # Stage 1: wq, wk, wv share x_attn
        Hs = torch.zeros(H, H, device=DEV)
        for s in samples:
            s1 = 1 + mod[s.row][:H]
            xm = F.layer_norm(s.x.to(DEV), (H,), eps=1e-6) * s1
            Hs.add_(xm.T @ xm)
            del xm
        quant_stage(["wq", "wk", "wv"], Hs)
        del Hs

        # Stage 2: wo sees attention output from quantised wq, wk, wv
        Hs = torch.zeros(H, H, device=DEV)
        kv = {}
        os_cpu = []
        for s in samples:
            s1 = 1 + mod[s.row][:H]
            xm = F.layer_norm(s.x.to(DEV), (H,), eps=1e-6) * s1
            n = xm.shape[0]
            q = rope_half(rms((xm @ Wq["wq"].T).view(n, NH, HD), norms["nq"]), s.cos, s.sin)
            k = rope_half(rms((xm @ Wq["wk"].T).view(n, NH, HD), norms["nk"]), s.cos, s.sin)
            v = (xm @ Wq["wv"].T).view(n, NH, HD)
            del xm
            if s.kind == "txt":
                kv[s.pid] = (k, v)
                sc = torch.einsum("qhd,khd->hqk", q, k) + torch.full((n, n), float("-inf"), device=DEV).triu(1)
                o = torch.einsum("hqk,khd->qhd", sc.softmax(-1), v)
            else:
                tk, tv = kv[s.pid]
                kk, vv = torch.cat([tk, k]), torch.cat([tv, v])
                o = torch.empty(n, NH, HD, device=DEV)
                for q0 in range(0, n, 512):
                    sc = torch.einsum("qhd,khd->hqk", q[q0:q0 + 512], kk)
                    o[q0:q0 + 512] = torch.einsum("hqk,khd->qhd", sc.softmax(-1), vv)
            o = o.reshape(n, H)
            Hs.add_(o.T @ o)
            os_cpu.append(o.cpu())
            del q, k, v, o
        del kv
        Wq.pop("wq"); Wq.pop("wk"); Wq.pop("wv")
        quant_stage(["wo"], Hs)
        del Hs

        # Stage 3: wg, wu share x_ffn
        Hs = torch.zeros(H, H, device=DEV)
        x1_cpu = []
        xm2_cpu = []
        for s, o_c in zip(samples, os_cpu):
            m = mod[s.row]
            g1, s2 = torch.tanh(m[H:2 * H]), 1 + m[2 * H:3 * H]
            x1 = s.x.to(DEV) + g1 * (o_c.to(DEV) @ Wq["wo"].T)
            xm2 = F.layer_norm(x1, (H,), eps=1e-6) * s2
            Hs.add_(xm2.T @ xm2)
            x1_cpu.append(x1.cpu())
            xm2_cpu.append(xm2.cpu())
            del x1, xm2
        del os_cpu
        Wq.pop("wo")
        quant_stage(["wg", "wu"], Hs)
        del Hs

        # Stage 4: wd sees SwiGLU activations from quantised wg, wu
        Hs = torch.zeros(F_, F_, device=DEV)
        a_cpu = []
        for xm2_c in xm2_cpu:
            xm2 = xm2_c.to(DEV)
            a_act = F.silu(xm2 @ Wq["wg"].T) * (xm2 @ Wq["wu"].T)
            Hs.add_(a_act.T @ a_act)
            a_cpu.append(a_act.cpu())
            del xm2, a_act
        del xm2_cpu
        Wq.pop("wg"); Wq.pop("wu")
        quant_stage(["wd"], Hs)
        del Hs

        tmp = fpath[:-4] + ".tmp.npz"
        np.savez(tmp, **saved)
        os.replace(tmp, fpath)
        for s, x1_c, a_c in zip(samples, x1_cpu, a_cpu):
            g2 = torch.tanh(mod[s.row][3 * H:])
            s.x = (x1_c.to(DEV) + g2 * (a_c.to(DEV) @ Wq["wd"].T)).cpu()
        del x1_cpu, a_cpu, Wq, Wf, saved, norms
        gc.collect()
        if DEV.type == "mps":
            torch.mps.empty_cache()
        print(f"block {b}: {time.time() - t0:.1f}s  |x|max {max(float(s.x.abs().max()) for s in samples):.0f}  rel {errs}  gptq {dict((k, round(v, 1)) for k, v in GL.PROF.items())}", flush=True)
        GL.PROF.clear()


if __name__ == "__main__":
    main()
