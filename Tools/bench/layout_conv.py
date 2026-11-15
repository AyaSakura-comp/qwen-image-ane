"""Channel-first [1, C, 1, S] + 1x1-conv block procedures vs the baseline [1, S, C] + linear procedures (one DiT block,
same GPTQ-LUT4 weights from models/quant/dit_gptq4/blkNN.npz).

  python Tools/bench/layout_conv.py build  [--S 128,256,512]          # compile (outside the lock)
  python Tools/bench/layout_conv.py check  [--S 128,256,512]          # correctness vs baseline (no timing)
  ane_lock.sh python Tools/bench/layout_conv.py bench [--S ...]       # timing (programs come from the aned cache)

Variants (one program per variant x S, both procedures share one weight blob like dit_bNN):
  base : convert_dit.qkv_fn / post_fn (row-major, linear)
  cf   : channel-first, conv 1x1, LN over axis 1, q/k/v out as [1, 32, 128(hd), S]  (attention must use that layout)
  cft  : like cf but q/k/v transposed back to the old [1, 32, S, 128] layout        (drop-in for the current attention)
  hyb  : baseline I/O layout (drop-in program), transposed to channel-first inside the procedures
  fsN  : baseline layout, FFN split into N hidden chunks of F/N (wd partial sums accumulated)  (drop-in program)
  spN  : baseline layout and ops, each procedure split into N sub-chunks of S/N tokens inside (drop-in program)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN = "/Volumes/Transcend/Developer/qwen-image-ane"
sys.path.insert(0, os.path.join(WT, "Tools/qimg"))
import convert_dit as cd  # noqa: E402
from mil import Weights, Fn, program_text  # noqa: E402
from common import GGUF  # noqa: E402

H, NH, HD, F = cd.H, cd.NH, cd.HD, cd.F
DIT_GGUF = os.path.join(MAIN, "models/qwen-image-2.1-turbo-Q4_K_M.gguf")
QUANT = os.path.join(MAIN, "models/quant/dit_gptq4")
OUT = os.path.join(WT, "out/progs")
NAMES = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")


# ------------------------------------------------------------------------------------------- channel-first procedures
def rope_axis2(fn, x, shape, cos, sin):
    """rotate-half RoPE over axis 2 (head dim) of [1, NH, HD, S]; cos/sin [1, 1, HD, S]."""
    hs = list(shape); hs[2] = HD // 2
    x1, x2 = fn.split2(x, 2, HD // 2, HD // 2, hs, hs)
    rot = fn.concat([fn.mul(x2, fn.scalar(-1.0), hs), x1], 2, shape)
    return fn.add(fn.mul(x, cos, shape), fn.mul(rot, sin, shape), shape)


def to_cf(fn, x, S, n=H):
    """[1, S, n] row-major -> [1, n, 1, S] inside the program."""
    return fn.reshape(fn.transpose(x, [0, 2, 1], [1, n, S]), [1, n, 1, S])


def qkv_cf(fn, S, transpose_out, hybrid=False):
    xs, s4 = [1, H, 1, S], [1, NH, HD, S]
    if hybrid:  # baseline I/O layout, channel-first inside
        ax, s1 = to_cf(fn, "a_x", S), fn.reshape("f_s1", [1, H, 1, 1])
        cs = [fn.transpose(c, [0, 2, 3, 1], [1, 1, HD, S]) for c in ("d_cos", "e_sin")]
    else:
        ax, s1, cs = "a_x", "f_s1", ["d_cos", "e_sin"]
    xm = fn.mul(fn.layer_norm(ax, [1], 1e-6, xs), s1, xs)
    for w, nw, out, rope in (("wk", "nk", "o0_k", True), ("wq", "nq", "o2_q", True), ("wv", None, "o1_v", False)):
        t = fn.reshape(fn.conv1x1(xm, w, xs), s4, name=None if (nw or rope or transpose_out) else out)
        if nw:
            t = fn.rms_norm(t, s4, axis=2, weight=nw)
        if rope:
            t = rope_axis2(fn, t, s4, cs[0], cs[1])
        if transpose_out:
            fn.transpose(t, [0, 1, 3, 2], [1, NH, S, HD], name=out)
        elif nw or rope:
            fn.op(s4, f"identity(x = {t})", name=out)
    for o in ("o0_k", "o1_v", "o2_q"):
        fn.output(o)


def post_cf(fn, S, hybrid=False):
    xs, fs = [1, H, 1, S], [1, F, 1, S]
    if hybrid:
        ax, bo = to_cf(fn, "a_x", S), to_cf(fn, "b_o", S)
        g1, s2, g2 = (fn.reshape(n, [1, H, 1, 1]) for n in ("g_g1", "h_s2", "i_g2"))
    else:
        ax, bo, g1, s2, g2 = "a_x", "b_o", "g_g1", "h_s2", "i_g2"
    o = fn.mul(fn.conv1x1(bo, "wo", xs), g1, xs)
    x1 = fn.add(ax, o, xs)
    xm = fn.mul(fn.layer_norm(x1, [1], 1e-6, xs), s2, xs)
    gt = fn.conv1x1(xm, "wg", fs)
    up = fn.conv1x1(xm, "wu", fs)
    m = fn.mul(fn.conv1x1(fn.mul(fn.silu(gt, fs), up, fs), "wd", xs), g2, xs)
    if hybrid:
        y = fn.add(x1, m, xs)
        fn.transpose(fn.reshape(y, [1, H, S]), [0, 2, 1], [1, S, H], name="o_x")
    else:
        fn.add(x1, m, xs, name="o_x")
    fn.output("o_x")


# ------------------------------------------------------------- row-major, split into sub-chunks inside the procedure
def splitn(fn, x, axis, n, shape):
    """split x into n equal parts along axis."""
    ax = fn.int1(axis)
    part = list(shape); part[axis] //= n
    names = [fn._v("p") for _ in range(n)]
    decl = ", ".join(f"{cd_ty(part)} {nm}" for nm in names)
    fn.line(f'{decl} = split(axis = {ax}, num_splits = {fn.int1(n)}, x = {x})[name = string("{names[0]}")];')
    return names


def cd_ty(shape):
    from mil import ty
    return ty(shape)


def post_split(fn, S, n):
    c = S // n
    xs_, bs_ = splitn(fn, "a_x", 1, n, [1, S, H]), splitn(fn, "b_o", 1, n, [1, S, H])
    outs = []
    for ax, bo in zip(xs_, bs_):
        o = fn.mul(fn.linear(bo, "wo", [1, c, H]), "g_g1", [1, c, H])
        x1 = fn.add(ax, o, [1, c, H])
        xm = fn.mul(fn.layer_norm(x1, [-1], 1e-6, [1, c, H]), "h_s2", [1, c, H])
        gt = fn.linear(xm, "wg", [1, c, F])
        up = fn.linear(xm, "wu", [1, c, F])
        m = fn.mul(fn.linear(fn.mul(fn.silu(gt, [1, c, F]), up, [1, c, F]), "wd", [1, c, H]), "i_g2", [1, c, H])
        outs.append(fn.add(x1, m, [1, c, H]))
    fn.concat(outs, 1, [1, S, H], name="o_x")
    fn.output("o_x")


def qkv_split(fn, S, n):
    c = S // n
    s4, st = [1, c, NH, HD], [1, NH, c, HD]
    xs_ = splitn(fn, "a_x", 1, n, [1, S, H])
    cs_ = splitn(fn, "d_cos", 1, n, [1, S, 1, HD])
    ss_ = splitn(fn, "e_sin", 1, n, [1, S, 1, HD])
    res = {"o0_k": [], "o1_v": [], "o2_q": []}
    for ax, cs, sn in zip(xs_, cs_, ss_):
        xm = fn.mul(fn.layer_norm(ax, [-1], 1e-6, [1, c, H]), "f_s1", [1, c, H])
        for w, nw, out, rope in (("wk", "nk", "o0_k", True), ("wq", "nq", "o2_q", True), ("wv", None, "o1_v", False)):
            t = fn.reshape(fn.linear(xm, w, [1, c, H]), s4)
            if nw:
                t = fn.rms_norm(t, s4, weight=nw)
            if rope:
                t = fn.rope_half(t, s4, cs, sn)
            res[out].append(fn.transpose(t, [0, 2, 1, 3], st))
    for o in ("o0_k", "o1_v", "o2_q"):
        fn.concat(res[o], 2, [1, NH, S, HD], name=o)
        fn.output(o)


# --------------------------------------------- row-major S, FFN split into N hidden (F) chunks with accumulated wd partials
def ffn_split_weights(W, z, n):
    """wg/wu row blocks and wd column blocks of the GPTQ-LUT payload (4-bit packed 2 per byte, palette per 8 rows)."""
    fc = F // n
    for nm in ("wg", "wu"):
        idx = z[nm + "_idx"].reshape(F, H // 2)
        lut = z[nm + "_lut"]
        for j in range(n):
            W.lut_pre(f"{nm}{j}", idx[j * fc:(j + 1) * fc].tobytes(), lut[j * fc // 8:(j + 1) * fc // 8], [fc, H], 4, 8)
    idx = z["wd_idx"].reshape(H, F // 2)
    for j in range(n):
        W.lut_pre(f"wd{j}", np.ascontiguousarray(idx[:, j * fc // 2:(j + 1) * fc // 2]).tobytes(), z["wd_lut"], [H, fc], 4, 8)


def post_fsplit(fn, S, n):
    fc = F // n
    o = fn.mul(fn.linear("b_o", "wo", [1, S, H]), "g_g1", [1, S, H])
    x1 = fn.add("a_x", o, [1, S, H])
    xm = fn.mul(fn.layer_norm(x1, [-1], 1e-6, [1, S, H]), "h_s2", [1, S, H])
    acc = None
    for j in range(n):
        gt = fn.linear(xm, f"wg{j}", [1, S, fc])
        up = fn.linear(xm, f"wu{j}", [1, S, fc])
        d = fn.linear(fn.mul(fn.silu(gt, [1, S, fc]), up, [1, S, fc]), f"wd{j}", [1, S, H])
        acc = d if acc is None else fn.add(acc, d, [1, S, H])
    m = fn.mul(acc, "i_g2", [1, S, H])
    fn.add(x1, m, [1, S, H], name="o_x")
    fn.output("o_x")


def io_spec(variant, S):
    if BASEIO(variant):
        return cd.QKV_IN(S), cd.QKV_OUT(S), cd.POST_IN(S), cd.POST_OUT(S)
    qkv_in = [("a_x", [1, H, 1, S]), ("d_cos", [1, 1, HD, S]), ("e_sin", [1, 1, HD, S]), ("f_s1", [1, H, 1, 1])]
    oshape = [1, NH, S, HD] if variant == "cft" else [1, NH, HD, S]
    qkv_out = [("o0_k", oshape), ("o1_v", oshape), ("o2_q", oshape)]
    post_in = [("a_x", [1, H, 1, S]), ("b_o", [1, H, 1, S]), ("g_g1", [1, H, 1, 1]), ("h_s2", [1, H, 1, 1]),
               ("i_g2", [1, H, 1, 1])]
    return qkv_in, qkv_out, post_in, [("o_x", [1, H, 1, S])]


ROWMAJOR = lambda v: v in ("base", "cvt") or v.startswith("sp") or v.startswith("fs")  # noqa: E731
BASEIO = lambda v: v in ("base", "hyb", "cvt") or v.startswith("sp") or v.startswith("fs")  # noqa: E731


def build(g, variant, S, block=0):
    name = f"{variant}_s{S}"
    W = Weights(4, 8)
    p = f"{cd.PX}transformer_blocks.{block}."
    z = np.load(os.path.join(QUANT, f"blk{block:02d}.npz"))
    for nm in NAMES:
        if variant.startswith("fs") and nm in ("wg", "wu", "wd"):
            continue
        W.lut_pre(nm, z[nm + "_idx"].tobytes(), z[nm + "_lut"], z[nm + "_shape"], 4, 8, conv=not ROWMAJOR(variant))
    if variant.startswith("fs"):
        ffn_split_weights(W, z, int(variant[2:]))
    nq = g.get(p + "attn.norm_q.weight")[cd.HEAD_PERM] / math.sqrt(HD)
    nk = g.get(p + "attn.norm_k.weight")[cd.HEAD_PERM]
    if ROWMAJOR(variant):  # (hyb: channel-first inside, baseline I/O)
        W.fp16("nq", nq); W.fp16("nk", nk)
    else:
        W.fp16("nq", nq.reshape(HD, 1)); W.fp16("nk", nk.reshape(HD, 1))
    qi, qo, pi, po = io_spec(variant, S)
    f0, f1 = Fn("p0_qkv", qi, W), Fn("p1_post", pi, W)
    if variant in ("base", "cvt"):  # cvt: convert_dit.py's own procedures with its default sub-chunk split
        sub, cd.SUB = cd.SUB, (0 if variant == "base" else cd.SUB)
        cd.qkv_fn(f0, S); cd.post_fn(f1, S)
        cd.SUB = sub
    elif variant.startswith("fs"):
        cd.qkv_fn(f0, S); post_fsplit(f1, S, int(variant[2:]))
    elif variant.startswith("sp"):
        qkv_split(f0, S, int(variant[2:])); post_split(f1, S, int(variant[2:]))
    else:
        qkv_cf(f0, S, variant in ("cft", "hyb"), hybrid=variant == "hyb"); post_cf(f1, S, hybrid=variant == "hyb")
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    e = cd.save_program(d, name, [f0, f1], W, [cd.proc(f0, qi, qo), cd.proc(f1, pi, po)])
    json.dump(e, open(os.path.join(d, "entry.json"), "w"))
    return e, d


def load(variant, S):
    from ane import Program
    d = os.path.join(OUT, f"{variant}_s{S}")
    return Program(json.load(open(os.path.join(d, "entry.json"))), d)


# ----------------------------------------------------------------------------------------------- realistic inputs
def inputs(g, S, seed=0, deep=False):
    """Block-0 image tokens: x = img_in(latent of a calibration trajectory), modulation of step 2, real 2-D RoPE."""
    import torch  # noqa: F401
    import ref
    z = np.load(os.path.join(MAIN, "out/calib_dit/01.npz"))
    lat = z["lats"][2]  # [256, 64]
    reps = -(-S // lat.shape[0])
    lat = np.concatenate([lat] * reps)[:S]
    x = lat @ g.get(cd.PX + "img_in.weight").T
    if deep:  # residual stream of a deep block: large magnitudes and outlier channels (|x| ~ 5000)
        rng = np.random.default_rng(seed)
        x = x * 30 + rng.standard_normal(x.shape) * 20
        x[:, rng.choice(H, 8, replace=False)] += 4000 * np.sign(rng.standard_normal(8))
    tab = cd.timestep_tables(g)
    m = tab["mod"][3]
    ang = ref.dit_rope_angles(1, 16, 16).numpy()[1:]  # [256, 64]
    ang = np.concatenate([ang] * reps)[:S]
    cos = np.concatenate([np.cos(ang), np.cos(ang)], 1)  # [S, 128]
    sin = np.concatenate([np.sin(ang), np.sin(ang)], 1)
    return dict(x=x.astype(np.float32), cos=cos, sin=sin, s1=1 + m[:H], g1=np.tanh(m[H:2 * H]),
                s2=1 + m[2 * H:3 * H], g2=np.tanh(m[3 * H:]))


def set_qkv(P, variant, I):
    S = I["x"].shape[0]
    if BASEIO(variant):
        P.set("p0_qkv", "a_x", I["x"].reshape(1, S, H)); P.set("p0_qkv", "f_s1", I["s1"].reshape(1, 1, H))
        P.set("p0_qkv", "d_cos", I["cos"].reshape(1, S, 1, HD)); P.set("p0_qkv", "e_sin", I["sin"].reshape(1, S, 1, HD))
    else:
        P.set("p0_qkv", "a_x", I["x"].T.reshape(1, H, 1, S)); P.set("p0_qkv", "f_s1", I["s1"].reshape(1, H, 1, 1))
        P.set("p0_qkv", "d_cos", I["cos"].T.reshape(1, 1, HD, S)); P.set("p0_qkv", "e_sin", I["sin"].T.reshape(1, 1, HD, S))


def get_qkv(P, variant):
    out = {}
    for n in ("o0_k", "o1_v", "o2_q"):
        a = np.array(P[("p0_qkv", n)], np.float32)
        out[n] = a.transpose(0, 1, 3, 2) if variant == "cf" else a  # -> [1, NH, S, HD]
    return out


def set_post(P, variant, x, bo, I):
    S = x.shape[0]
    if BASEIO(variant):
        P.set("p1_post", "a_x", x.reshape(1, S, H)); P.set("p1_post", "b_o", bo.reshape(1, S, H))
        for k, n in (("g1", "g_g1"), ("s2", "h_s2"), ("g2", "i_g2")):
            P.set("p1_post", n, I[k].reshape(1, 1, H))
    else:
        P.set("p1_post", "a_x", x.T.reshape(1, H, 1, S)); P.set("p1_post", "b_o", bo.T.reshape(1, H, 1, S))
        for k, n in (("g1", "g_g1"), ("s2", "h_s2"), ("g2", "i_g2")):
            P.set("p1_post", n, I[k].reshape(1, H, 1, 1))


def get_post(P, variant):
    a = np.array(P[("p1_post", "o_x")], np.float32)
    return a.reshape(-1, H) if BASEIO(variant) else a.reshape(H, -1).T


def attn_np(q, k, v):
    """q/k/v [1, NH, S, HD] -> [S, H] (attention over this chunk only: realistic-scale input for p1_post)."""
    s = np.einsum("bhqd,bhkd->bhqk", q, k)
    s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
    o = np.einsum("bhqk,bhkd->bhqd", s, v)
    return o[0].transpose(1, 0, 2).reshape(-1, H)


def cmp(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)), float(np.abs(a - b).max()), float(np.abs(b).max())


# ------------------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "check", "bench"])
    ap.add_argument("--S", default="128,256,512")
    ap.add_argument("--variants", default="base,cf,cft,hyb")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--iters", type=int, default=24)
    a = ap.parse_args()
    Ss = [int(s) for s in a.S.split(",")]
    vs = a.variants.split(",")
    if a.mode == "build":
        g = GGUF(DIT_GGUF)
        for S in Ss:
            for v in vs:
                t0 = time.time()
                build(g, v, S)
                P = load(v, S)
                print(f"{v}_s{S}: built+compiled {time.time() - t0:.1f}s (compile {P.seconds:.1f}s cached={P.cached})", flush=True)
                P.close()
    elif a.mode == "check":
        g = GGUF(DIT_GGUF)
        for S in Ss:
            for deep in (False, True):
                I = inputs(g, S, deep=deep)
                res = {}
                for v in vs:
                    P = load(v, S)
                    set_qkv(P, v, I); P.eval("p0_qkv"); qkv = get_qkv(P, v)
                    if v == "base":
                        bo = attn_np(qkv["o2_q"], qkv["o0_k"], qkv["o1_v"])
                    set_post(P, v, I["x"], bo, I); P.eval("p1_post")
                    res[v] = (qkv, get_post(P, v))
                    P.close()
                tag = "deep" if deep else "blk0"
                for v in vs:
                    if v == "base":
                        continue
                    line = [f"S={S} {tag:4s} {v:4s} vs base:"]
                    for n in ("o0_k", "o1_v", "o2_q"):
                        c, m, r = cmp(res[v][0][n], res["base"][0][n])
                        line.append(f"{n} cos {c:.6f} max {m:.3g}/{r:.3g}")
                    c, m, r = cmp(res[v][1], res["base"][1])
                    line.append(f"o_x cos {c:.6f} max {m:.3g}/{r:.3g}")
                    # delta of the block (o_x - x) is what matters for the residual stream
                    c2, m2, r2 = cmp(res[v][1] - I["x"], res["base"][1] - I["x"])
                    line.append(f"delta cos {c2:.6f}")
                    print("  ".join(line), flush=True)
    else:
        rows = []
        for S in Ss:
            for v in vs:
                P = load(v, S)
                assert P.cached, f"{v}_s{S} not cached: run build first"
                n = a.iters * 128 // S  # same token count as 24 chunks of 128 (one 720p block)
                for proc in ("p0_qkv", "p1_post"):
                    P.eval(proc)
                    best = 1e9
                    for _ in range(a.reps):
                        t0 = time.perf_counter()
                        for _ in range(n):
                            P.eval(proc)
                        best = min(best, time.perf_counter() - t0)
                    flop = 2 * S * n * (3 * H * H if proc == "p0_qkv" else H * H + 3 * H * F)
                    rows.append((v, S, proc, best * 1e3, best * 1e3 / n, flop / best / 1e12))
                    print(f"{v:4s} S={S:3d} {proc}: {best * 1e3:7.1f} ms per 3072 tokens ({best * 1e3 / n:6.2f} ms/call)  "
                          f"{flop / best / 1e12:5.2f} TFLOPS", flush=True)
                P.close()
