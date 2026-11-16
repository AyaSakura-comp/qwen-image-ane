"""Run the converted vision encoder (convert_vision.py pack) on the ANE from Python and compare with ref_vision.py.

  python test_vision.py --pack out/vision_c256_b8 --image img.png --size 1088x736 [--ref ref.npz] [--attn-rows 256 --kb 2]
Prints cosine / max-abs vs the fp32 reference (main embeddings, DeepStack, per-layer hidden if the ref has them)
and the ANE time per phase (sum of eval wall times; python copies excluded).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings  # noqa: E402
warnings.filterwarnings("ignore")
import ane  # noqa: E402
import ref_vision as rv  # noqa: E402
from convert_vision import attention_entry, D, NH, HD, NL, OUT, DEEPSTACK  # noqa: E402


class VisionANE:
    def __init__(self, pack, attn_rows=None, kb=1):
        self.pack = pack
        self.man = json.load(open(os.path.join(pack, "manifest.json")))
        self.C = self.man["chunk"]
        self.CA = attn_rows or self.C
        self.KB = kb
        t0 = time.time()
        self.p = {n: ane.Program(e, pack) for n, e in self.man["programs"].items() if n.startswith("vis_")}
        self.load_s = time.time() - t0
        self.table = np.fromfile(os.path.join(pack, "pos_embed.f32"), np.float32).reshape(-1, D)
        self.attn = {}

    def attention(self, T):
        if T not in self.attn:
            rt = os.path.join(self.pack, "runtime"); os.makedirs(rt, exist_ok=True)
            e = attention_entry(self.CA, T, self.KB, rt)
            self.attn[T] = ane.Program(e, rt)
        return self.attn[T]

    def run(self, img, hidden=False):
        C, CA = self.C, self.CA
        tm = {"embed": 0.0, "qkv": 0.0, "attn": 0.0, "post": 0.0, "merge": 0.0, "copy+py": 0.0}
        T0 = time.time()
        patches, gh, gw = rv.patchify(img)
        N = gh * gw
        Np = math.ceil(N / C) * C
        Na = math.ceil(N / CA) * CA
        pos = np.zeros((Np, D), np.float32); pos[:N] = rv.pos_embed(self.table, gh, gw)
        P = np.zeros((Np, patches.shape[1]), np.float32); P[:N] = patches
        cos, sin = rv.rope_tables(gh, gw)
        cs = np.zeros((Np, HD), np.float32); sn = np.zeros((Np, HD), np.float32)
        cs[:N], sn[:N] = cos, sin
        at = self.attention(N)

        def ev(prog, proc, key):
            t = time.time(); prog.eval(proc); tm[key] += time.time() - t

        x = np.zeros((Np, D), np.float16)
        pe = self.p["vis_embed"]
        for r in range(0, Np, C):
            pe.set("p0_embed", "a_p", P[r:r + C][None]); pe.set("p0_embed", "b_pos", pos[r:r + C][None])
            ev(pe, "p0_embed", "embed")
            x[r:r + C] = pe["p0_embed", "o_x"][0]
        hid, ds = {}, []
        for i in range(NL):
            pl = self.p[f"vis_l{i:02d}"]
            K = np.zeros((NH, N, HD), np.float16); V = np.zeros((NH, N, HD), np.float16)
            Q = np.zeros((NH, Na, HD), np.float16)
            for r in range(0, Np, C):
                pl.set("p0_qkv", "a_x", x[r:r + C][None])
                pl.set("p0_qkv", "d_cos", cs[r:r + C, None][None]); pl.set("p0_qkv", "e_sin", sn[r:r + C, None][None])
                ev(pl, "p0_qkv", "qkv")
                n = min(C, N - r)
                if n <= 0:
                    continue
                K[:, r:r + n] = pl["p0_qkv", "o0_k"][0, :, :n]
                V[:, r:r + n] = pl["p0_qkv", "o1_v"][0, :, :n]
                Q[:, r:r + n] = pl["p0_qkv", "o2_q"][0, :, :n]
            at.set("p0_attn", "b_k", K[None]); at.set("p0_attn", "c_v", V[None])
            O = np.zeros((Np, D), np.float16)
            for r in range(0, Na, CA):
                at.set("p0_attn", "a_q", Q[:, r:r + CA][None])
                ev(at, "p0_attn", "attn")
                m = min(CA, Np - r)
                if m > 0:
                    O[r:r + m] = at["p0_attn", "o_o"][0, :m]
            for r in range(0, Np, C):
                pl.set("p1_post", "a_x", x[r:r + C][None]); pl.set("p1_post", "b_o", O[r:r + C][None])
                ev(pl, "p1_post", "post")
                x[r:r + C] = pl["p1_post", "o_x"][0]
            if hidden:
                hid[i] = x[:N].astype(np.float32)
            if i in DEEPSTACK:
                ds.append(self.merge(f"vis_ds{i:02d}", "p0_ds", x, N, ev))
        out = self.merge("vis_merger", "p0_merge", x, N, ev)
        total = time.time() - T0
        tm["copy+py"] = total - sum(v for k, v in tm.items() if k != "copy+py")
        tm["total"] = total
        return {"embeds": out, "deepstack": np.stack(ds), "hidden": hid, "times": tm, "N": N}

    def merge(self, name, proc, x, N, ev):
        C = self.C
        pm = self.p[name]
        y = np.zeros((x.shape[0] // 4, OUT), np.float32)
        for r in range(0, x.shape[0], C):
            pm.set(proc, "a_x", x[r:r + C][None])
            ev(pm, proc, "merge")
            y[r // 4:(r + C) // 4] = pm[proc, "o_y"][0]
        return y[:N // 4]


def report(r, ref):
    print(f"main      cos {rv.cos_sim(r['embeds'], ref['embeds']):.6f}  maxabs {np.abs(r['embeds'] - ref['embeds']).max():.4f}")
    for i in range(3):
        print(f"deepstack{i} cos {rv.cos_sim(r['deepstack'][i], ref['deepstack'][i]):.6f}  "
              f"maxabs {np.abs(r['deepstack'][i] - ref['deepstack'][i]).max():.4f}")
    for i, h in r["hidden"].items():
        k = f"h{i}"
        if k in ref:
            print(f"  layer {i:2d} cos {rv.cos_sim(h, ref[k]):.6f} maxabs {np.abs(h - ref[k]).max():.3f} (|ref| {np.abs(ref[k]).max():.0f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--size", default=None)
    ap.add_argument("--ref", default=None, help="ref_vision.py npz of the same image/size (computed if missing)")
    ap.add_argument("--attn-rows", type=int, default=256)
    ap.add_argument("--kb", type=int, default=4)
    ap.add_argument("--hidden", action="store_true")
    ap.add_argument("--repeat", type=int, default=2)
    a = ap.parse_args()
    size = tuple(int(v) for v in a.size.split("x")) if a.size else None
    img = rv.load_image(a.image, size)
    v = VisionANE(a.pack, a.attn_rows, a.kb)
    print(f"loaded {len(v.p)} programs in {v.load_s:.1f}s (C={v.C}, attention rows {v.CA}, KB={v.KB})")
    for k in range(a.repeat):
        r = v.run(img, hidden=a.hidden)
        print(f"run {k}: N={r['N']} -> {r['N'] // 4} tokens; " + ", ".join(f"{n} {t * 1e3:.0f} ms" for n, t in r["times"].items()))
    if a.ref and os.path.exists(a.ref):
        ref = dict(np.load(a.ref))
    else:
        ref = rv.encode(img, keep_hidden=a.hidden)
        ref = {"embeds": ref["embeds"], "deepstack": ref["deepstack"], **{f"h{k}": h for k, h in ref["hidden"].items()}}
        if a.ref:
            np.savez(a.ref, **ref)
    report(r, ref)
