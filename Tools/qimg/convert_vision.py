"""Convert the Qwen3-VL-8B vision encoder (mmproj GGUF) into direct-ANE programs (see ref_vision.py for the model).

Pack layout (all token work in chunks of C sequence rows; rows are in 2x2 merge-block order, so C/4 output tokens):
  vis_embed   p0_embed : patches [1,C,768] (normalized, (c,y,x)) -> linear (W0+W1, bias) + pos [1,C,1152]  -> o_x
  vis_lNN     p0_qkv   : LN1 (folded into the linear) -> fused [k; v; q] (+bias, q * 1/sqrt(72)) -> 2-D RoPE
                         -> o0_k, o1_v, o2_q [1,16,C,72]
              p1_post  : x + attn_out(o) ; LN2 (folded) -> fc1 4304 -> GELU(tanh) -> fc2 -> + residual   -> o_x
  vis_ds08/16/24 p0_ds : view [C/4, 4608] -> LN(4608) (folded) -> fc1 -> GELU(erf) -> fc2 4096     -> o_y [1,C/4,4096]
  vis_merger  p0_merge : LN(1152) (folded) -> view [C/4, 4608] -> fc1 -> GELU(erf) -> fc2 4096       -> o_y
  attention   weight-free, built at run time for the image's token count T (VisionEncoder.swift / attention_mil)
  pos_embed.f32  learned 48x48 position table (2304 x 1152 float32), interpolated on the CPU per image size
The LayerNorm affine parameters are folded into the following linear (W diag(g), W b + c).
GELU is written out (ANE gelu op is too coarse), linears carry an x8 output pre-scale (fp16 subnormal products).

Measured (M4, fp16 pack, C 512, Swift VisionEncoder, resident): 1088x736 (782 tokens) 1.67 s = attention 1.01 +
post 0.37 + qkv 0.13 + mergers 0.04 + CPU 0.1; 1024x1024 (1024 tokens) 2.35 s; 512x512 (256 tokens) 0.31 s.
Accuracy vs the fp32 reference at 1088x736: embeddings cos 0.99964, DeepStack 0.99999 / 0.99989 / 0.99972
(ANE vs stable-diffusion.cpp Metal: 0.99981). LUT8 (--bits 8, 0.59 GB): embeddings cos 0.987 only.

  python convert_vision.py [--bits 16|8] [--chunk 512] [--out models/ane_phone/vision]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GGUF, MODELS  # noqa: E402
from mil import Weights, Fn, program_text, ty  # noqa: E402
from ref_vision import VISION_GGUF, D, NH, HD, FF, NL, OUT, DEEPSTACK, PATCH, MERGE, GRID, THETA  # noqa: E402

PD = 3 * PATCH * PATCH           # 768
# Rows per sub-piece inside a procedure (0 = none; split along the sequence, outputs concatenated: same results).
# M4, 3128 tokens, fp16, ms per layer: C=256 unsplit: qkv 5.5, post 18.5, DeepStack merger 18.3; post in 128-row
# pieces 13.8; 64-row pieces are slower everywhere here (qkv 9.0, post 20.7, merger 63), unlike the DiT.
# C=512 with qkv in 256-row pieces, post in 128-row pieces, mergers unsplit: qkv 4.7, post 13.7, merger 10.0 (default).
SUB = {k: int(os.environ.get(f"QIMG_VIS_SUB_{k.upper()}", v)) for k, v in (("qkv", "256"), ("post", "128"), ("merge", "0"), ("embed", "0"))}


# ------------------------------------------------------------------------------------------------ helpers
def _pieces(fn, x, axis, shape, n):
    if n == 1:
        return [x]
    part = list(shape); part[axis] //= n
    ax, ns = fn.int1(axis), fn.int1(n)
    names = [fn._v("p") for _ in range(n)]
    fn.line(f'{", ".join(f"{ty(part)} {nm}" for nm in names)} = split(axis = {ax}, num_splits = {ns}, x = {x})'
            f'[name = string("{names[0]}")];')
    return names


def _nsub(C, kind):
    sub = SUB[kind]
    return C // sub if sub and C > sub and C % sub == 0 else 1


def gelu(fn, x, shape, exact):
    """The ANE's gelu op (both modes) is a coarse approximation: on real FFN activations cos 0.99997 vs fp32, which
    compounds over 27 blocks to cos 0.998 on the embeddings. Explicit forms (probe on layer-4 fc1 outputs):
      tanh form as x / (1 + exp(-2a)), a = sqrt(2/pi) (t + 0.044715 t^3), t = clip(x, +-10), 2a clipped to +-11
      (no fp16 overflow, no 1 + tanh cancellation): cos 0.9999998
      exact (erf) form 0.5 x (1 + erf(x / sqrt 2)): cos 0.999996 (only used once per merger)."""
    if exact:
        e = fn.op(shape, f"erf(x = {fn.mul(x, fn.scalar(0.7071067811865476), shape)})")
        return fn.mul(fn.mul(x, fn.scalar(0.5), shape), fn.add(e, fn.scalar(1.0), shape), shape)
    c = 2 * math.sqrt(2 / math.pi)
    t = fn.clip(x, -10.0, 10.0, shape)
    a = fn.mul(t, fn.add(fn.mul(fn.mul(t, t, shape), fn.scalar(-c * 0.044715), shape), fn.scalar(-c), shape), shape)
    e = fn.op(shape, f"exp(x = {fn.clip(a, -11.0, 11.0, shape)})")
    return fn.op(shape, f"real_div(x = {x}, y = {fn.add(e, fn.scalar(1.0), shape)})")


def ln(fn, x, shape):
    return fn.layer_norm(x, [-1], 1e-6, shape)


def gather(fn, outs, axis, shape, name, n):
    if n > 1:
        fn.concat(outs, axis, shape, name=name)
    fn.output(name)


# Output pre-scale per linear (weights and bias x s, output x 1/s): the ANE flushes fp16 subnormal products, and
# with |w| ~ 0.02 about 40% of w*x products are below 6e-5. x8 cuts the error of the qkv projection 3x (probe on
# layer 0 V: cos 0.9999989 -> 0.9999996). s must keep |output| * s well inside fp16: the block-26 FFN output reaches
# 15k (s = 1 there); every other projection stays below ~450 (fc1 of block 26), i.e. < 4k after x8.
LIN_SCALE = float(os.environ.get("QIMG_VIS_LINSCALE", "8"))


def lin(fn, x, w, b, shape, name=None):
    s = getattr(fn, "scales", {}).get(w, 1.0)
    if s == 1.0:
        return fn.linear_b(x, w, b, shape, name)
    return fn.mul(fn.linear_b(x, w, b, shape), fn.scalar(1.0 / s), shape, name)


def matrix(W, name, w, bits, s=1.0):
    w = w * s
    if bits == 16:
        W.fp16(name, w)
    else:
        W.lut(name, w, bits=bits, init="cuberoot")


def fold_ln(w, b, g, beta):
    """linear(LN(x) * g + beta) = (w * g) LN(x) + (w @ beta + b)"""
    return (w * g[None, :]).astype(np.float32), (w @ beta + b).astype(np.float32)


# ------------------------------------------------------------------------------------------------ procedures
EMBED_IN = lambda C: [("a_p", [1, C, PD]), ("b_pos", [1, C, D])]  # noqa: E731
EMBED_OUT = lambda C: [("o_x", [1, C, D])]  # noqa: E731
QKV_IN = lambda C: [("a_x", [1, C, D]), ("d_cos", [1, C, 1, HD]), ("e_sin", [1, C, 1, HD])]  # noqa: E731
QKV_OUT = lambda C: [("o0_k", [1, NH, C, HD]), ("o1_v", [1, NH, C, HD]), ("o2_q", [1, NH, C, HD])]  # noqa: E731
POST_IN = lambda C: [("a_x", [1, C, D]), ("b_o", [1, C, D])]  # noqa: E731
POST_OUT = lambda C: [("o_x", [1, C, D])]  # noqa: E731
MRG_IN = lambda C: [("a_x", [1, C, D])]  # noqa: E731
MRG_OUT = lambda C: [("o_y", [1, C // 4, OUT])]  # noqa: E731


def embed_fn(fn, C):
    n = _nsub(C, "embed"); c = C // n
    outs = [fn.add(lin(fn, p, "wpe", "bpe", [1, c, D]), pos, [1, c, D], name="o_x" if n == 1 else None)
            for p, pos in zip(_pieces(fn, "a_p", 1, [1, C, PD], n), _pieces(fn, "b_pos", 1, [1, C, D], n))]
    gather(fn, outs, 1, [1, C, D], "o_x", n)


def qkv_fn(fn, C):
    n = _nsub(C, "qkv"); c = C // n
    s4, st = [1, c, NH, HD], [1, NH, c, HD]
    res = {"o0_k": [], "o1_v": [], "o2_q": []}
    for ax, cs, sn in zip(_pieces(fn, "a_x", 1, [1, C, D], n), _pieces(fn, "d_cos", 1, [1, C, 1, HD], n),
                          _pieces(fn, "e_sin", 1, [1, C, 1, HD], n)):
        lk, lv, lq = fn.split(lin(fn, ln(fn, ax, [1, c, D]), "wkvq", "bkvq", [1, c, 3 * D]), -1, [D, D, D],
                              [[1, c, D]] * 3)
        for t, out, rope in ((lk, "o0_k", True), (lv, "o1_v", False), (lq, "o2_q", True)):
            t = fn.reshape(t, s4)
            if rope:
                t = fn.rope_half(t, s4, cs, sn)
            res[out].append(fn.transpose(t, [0, 2, 1, 3], st, name=out if n == 1 else None))
    for o in ("o0_k", "o1_v", "o2_q"):
        gather(fn, res[o], 2, [1, NH, C, HD], o, n)


def post_fn(fn, C):
    n = _nsub(C, "post"); c = C // n
    outs = []
    for ax, bo in zip(_pieces(fn, "a_x", 1, [1, C, D], n), _pieces(fn, "b_o", 1, [1, C, D], n)):
        x1 = fn.add(ax, lin(fn, bo, "wo", "bo", [1, c, D]), [1, c, D])
        u = gelu(fn, lin(fn, ln(fn, x1, [1, c, D]), "w1", "b1", [1, c, FF]), [1, c, FF], exact=False)
        outs.append(fn.add(x1, lin(fn, u, "w2", "b2", [1, c, D]), [1, c, D], name="o_x" if n == 1 else None))
    gather(fn, outs, 1, [1, C, D], "o_x", n)


def merge_fn(fn, C, post_norm):
    """post_norm=False: final merger (LN over 1152 first); True: DeepStack merger (LN over 4608 after the view)."""
    n = _nsub(C, "merge"); c = C // n
    outs = []
    for ax in _pieces(fn, "a_x", 1, [1, C, D], n):
        if post_norm:
            h = ln(fn, fn.reshape(ax, [1, c // 4, 4 * D]), [1, c // 4, 4 * D])
        else:
            h = fn.reshape(ln(fn, ax, [1, c, D]), [1, c // 4, 4 * D])
        u = gelu(fn, lin(fn, h, "w1", "b1", [1, c // 4, 4 * D]), [1, c // 4, 4 * D], exact=True)
        outs.append(lin(fn, u, "w2", "b2", [1, c // 4, OUT], name="o_y" if n == 1 else None))
    gather(fn, outs, 1, [1, C // 4, OUT], "o_y", n)


# ------------------------------------------------------------------------------------------------ attention
def attention_mil(C, T, KB=1, nh=NH, hd=HD, vw=None):
    """Weight-free attention of C query rows (q pre-scaled) against T keys: explicit softmax (max, exp, e@v), keys
    split in KB blocks combined flash-style (fewer long fp16 accumulations: KB 4 at T 3128 is 7x more accurate than
    KB 1, same speed). vw (e.g. 80): V comes padded to vw columns with column hd = 1.0, so e@v also yields the softmax
    denominator (no separate e@ones pass). vw None: plain V [.., hd] and l = e@ones (as DiT.swift attentionMIL)."""
    tb = [T // KB + (1 if i < T % KB else 0) for i in range(KB)]
    t4 = lambda s: ty(s)  # noqa: E731
    W_ = vw or hd
    L = ['bool bF = const()[name = string("bF"), val = bool(false)];',
         'bool bT = const()[name = string("bT"), val = bool(true)];',
         'tensor<int32, [1]> ax = const()[name = string("ax"), val = tensor<int32, [1]>([-1])];',
         'fp16 one = const()[name = string("one"), val = fp16(0x1p+0)];',
         'tensor<int32, [4]> pm = const()[name = string("pm"), val = tensor<int32, [4]>([0, 2, 1, 3])];',
         f'tensor<int32, [3]> sh = const()[name = string("sh"), val = tensor<int32, [3]>([1, {C}, {nh * hd}])];']
    ks, vs = ["b_k"], ["c_v"]
    if KB > 1:
        L.append('int32 a2 = const()[name = string("a2"), val = int32(2)];')
        L.append(f'tensor<int32, [{KB}]> tb = const()[name = string("tb"), val = tensor<int32, [{KB}]>([{", ".join(map(str, tb))}])];')
        ks, vs = [f"k{i}" for i in range(KB)], [f"v{i}" for i in range(KB)]
        for nm, src, parts, w in (("k", "b_k", ks, hd), ("v", "c_v", vs, W_)):
            lhs = ", ".join(f"{t4([1, nh, t, w])} {p}" for p, t in zip(parts, tb))
            L.append(f'{lhs} = split(axis = a2, split_sizes = tb, x = {src})[name = string("{nm}0")];')
    for i, t in enumerate(tb):
        L.append(f'{t4([1, nh, C, t])} s{i} = matmul(transpose_x = bF, transpose_y = bT, x = a_q, y = {ks[i]})[name = string("s{i}")];')
        L.append(f'{t4([1, nh, C, 1])} m{i} = reduce_max(axes = ax, keep_dims = bT, x = s{i})[name = string("m{i}")];')
        L.append(f'{t4([1, nh, C, t])} d{i} = sub(x = s{i}, y = m{i})[name = string("d{i}")];')
        L.append(f'{t4([1, nh, C, t])} e{i} = exp(x = d{i})[name = string("e{i}")];')
        L.append(f'{t4([1, nh, C, W_])} u{i} = matmul(transpose_x = bF, transpose_y = bF, x = e{i}, y = {vs[i]})[name = string("u{i}")];')
        if vw is None:
            L.append(f'tensor<int32, [4]> os{i} = const()[name = string("os{i}"), val = tensor<int32, [4]>([1, {nh}, {t}, 1])];')
            L.append(f'{t4([1, nh, t, 1])} n{i} = fill(shape = os{i}, value = one)[name = string("n{i}")];')
            L.append(f'{t4([1, nh, C, 1])} l{i} = matmul(transpose_x = bF, transpose_y = bF, x = e{i}, y = n{i})[name = string("l{i}")];')
    if KB == 1:
        acc = "u0"
    else:
        cs = [1, nh, C, KB]
        L.append('int32 a3 = const()[name = string("a3"), val = int32(3)];')
        L.append('bool il = const()[name = string("il"), val = bool(false)];')
        L.append(f'{t4(cs)} mc = concat(axis = a3, interleave = il, values = ({", ".join(f"m{i}" for i in range(KB))}))[name = string("mc")];')
        L.append(f'{t4([1, nh, C, 1])} mm = reduce_max(axes = ax, keep_dims = bT, x = mc)[name = string("mm")];')
        L.append(f'{t4(cs)} wd = sub(x = mc, y = mm)[name = string("wd")];')
        L.append(f'{t4(cs)} w = exp(x = wd)[name = string("w")];')
        L.append(f'tensor<int32, [{KB}]> ones = const()[name = string("ones"), val = tensor<int32, [{KB}]>([{", ".join(["1"] * KB)}])];')
        L.append(f'{", ".join(f"{t4([1, nh, C, 1])} w{i}" for i in range(KB))} = split(axis = a3, split_sizes = ones, x = w)[name = string("w0")];')
        if vw is None:
            L.append(f'{t4(cs)} lc = concat(axis = a3, interleave = il, values = ({", ".join(f"l{i}" for i in range(KB))}))[name = string("lc")];')
            L.append(f'{t4(cs)} wl = mul(x = w, y = lc)[name = string("wl")];')
            L.append(f'{t4([1, nh, C, 1])} ls = reduce_sum(axes = ax, keep_dims = bT, x = wl)[name = string("ls")];')
        L.append(f'{t4([1, nh, C, W_])} a0 = mul(x = u0, y = w0)[name = string("a0")];')
        acc = "a0"
        for i in range(1, KB):
            L.append(f'{t4([1, nh, C, W_])} p{i} = mul(x = u{i}, y = w{i})[name = string("p{i}")];')
            L.append(f'{t4([1, nh, C, W_])} a{i}x = add(x = {acc}, y = p{i})[name = string("a{i}x")];')
            acc = f"a{i}x"
    if vw is None:
        L.append(f'{t4([1, nh, C, hd])} o = real_div(x = {acc}, y = {"l0" if KB == 1 else "ls"})[name = string("o")];')
    else:
        L.append('int32 a3b = const()[name = string("a3b"), val = int32(3)];')
        L.append(f'tensor<int32, [3]> vs = const()[name = string("vs"), val = tensor<int32, [3]>([{hd}, 1, {vw - hd - 1}])];')
        L.append(f'{t4([1, nh, C, hd])} un, {t4([1, nh, C, 1])} ld, {t4([1, nh, C, vw - hd - 1])} lz = '
                 f'split(axis = a3b, split_sizes = vs, x = {acc})[name = string("un")];')
        L.append(f'{t4([1, nh, C, hd])} o = real_div(x = un, y = ld)[name = string("o")];')
    L.append(f'{t4([1, C, nh, hd])} ot = transpose(perm = pm, x = o)[name = string("ot")];')
    L.append(f'{t4([1, C, nh * hd])} o_o = reshape(shape = sh, x = ot)[name = string("o_o")];')
    from mil import HEADER
    sig = f"{t4([1, nh, C, hd])} a_q, {t4([1, nh, T, hd])} b_k, {t4([1, nh, T, W_])} c_v"
    return HEADER + f"    func p0_attn<ios18>({sig}) {{\n" + "\n".join("        " + s for s in L) + "\n    } -> (o_o);\n}\n"


def attention_entry(C, T, KB, outdir):
    name = f"vattn_c{C}_t{T}_kb{KB}"
    open(os.path.join(outdir, name + ".mil"), "w").write(attention_mil(C, T, KB))
    return {"name": name, "mil": name + ".mil", "bin": None, "procs": [{
        "name": "p0_attn", "inputs": [("a_q", [1, NH, C, HD]), ("b_k", [1, NH, T, HD]), ("c_v", [1, NH, T, HD])],
        "outputs": [("o_o", [1, C, D])]}], "weight_bytes": 0}


# ------------------------------------------------------------------------------------------------ programs
def save(outdir, name, fns, W, procs):
    open(os.path.join(outdir, name + ".mil"), "w").write(program_text(fns))
    open(os.path.join(outdir, name + ".bin"), "wb").write(W.blob.finish())
    return {"name": name, "mil": name + ".mil", "bin": name + ".bin", "procs": procs, "weight_bytes": W.stats["bytes"]}


def proc(fn, ins, outs):
    return {"name": fn.name, "inputs": ins, "outputs": outs}


def build_embed(g, C, bits, outdir):
    W = Weights(bits if bits < 16 else 8)
    w = (g.get("v.patch_embd.weight") + g.get("v.patch_embd.weight.1")).reshape(D, PD)
    sc = {"wpe": LIN_SCALE}
    matrix(W, "wpe", w, bits, sc["wpe"])
    W.fp16("bpe", g.get("v.patch_embd.bias") * sc["wpe"])
    f = Fn("p0_embed", EMBED_IN(C), W); f.scales = sc; embed_fn(f, C)
    return save(outdir, "vis_embed", [f], W, [proc(f, EMBED_IN(C), EMBED_OUT(C))])


def build_layer(g, i, C, bits, outdir):
    W = Weights(bits if bits < 16 else 8)
    p = f"v.blk.{i}."
    wqkv, bqkv = g.get(p + "attn_qkv.weight"), g.get(p + "attn_qkv.bias")
    wqkv, bqkv = fold_ln(wqkv, bqkv, g.get(p + "ln1.weight"), g.get(p + "ln1.bias"))
    s = 1 / math.sqrt(HD)
    wq, wk, wv = wqkv[:D] * s, wqkv[D:2 * D], wqkv[2 * D:]
    bq, bk, bv = bqkv[:D] * s, bqkv[D:2 * D], bqkv[2 * D:]
    sc = {"wkvq": LIN_SCALE, "wo": LIN_SCALE, "w1": LIN_SCALE, "w2": 1.0 if i == NL - 1 else LIN_SCALE}
    matrix(W, "wkvq", np.concatenate([wk, wv, wq]), bits, sc["wkvq"])
    W.fp16("bkvq", np.concatenate([bk, bv, bq]) * sc["wkvq"])
    matrix(W, "wo", g.get(p + "attn_out.weight"), bits, sc["wo"])
    W.fp16("bo", g.get(p + "attn_out.bias") * sc["wo"])
    w1, b1 = fold_ln(g.get(p + "ffn_up.weight"), g.get(p + "ffn_up.bias"), g.get(p + "ln2.weight"), g.get(p + "ln2.bias"))
    matrix(W, "w1", w1, bits, sc["w1"])
    W.fp16("b1", b1 * sc["w1"])
    matrix(W, "w2", g.get(p + "ffn_down.weight"), bits, sc["w2"])
    W.fp16("b2", g.get(p + "ffn_down.bias") * sc["w2"])
    f0 = Fn("p0_qkv", QKV_IN(C), W); f0.scales = sc; qkv_fn(f0, C)
    f1 = Fn("p1_post", POST_IN(C), W); f1.scales = sc; post_fn(f1, C)
    return save(outdir, f"vis_l{i:02d}", [f0, f1], W, [proc(f0, QKV_IN(C), QKV_OUT(C)), proc(f1, POST_IN(C), POST_OUT(C))])


def build_merger(g, which, C, bits, outdir):
    """which: 'merger' or a DeepStack layer index."""
    W = Weights(bits if bits < 16 else 8)
    if which == "merger":
        gam, bet = np.tile(g.get("v.post_ln.weight"), 4), np.tile(g.get("v.post_ln.bias"), 4)
        w1, b1, w2, b2 = (g.get(n) for n in ("mm.0.weight", "mm.0.bias", "mm.2.weight", "mm.2.bias"))
        name, fname = "vis_merger", "p0_merge"
    else:
        p = f"v.deepstack.{which}."
        gam, bet = g.get(p + "norm.weight"), g.get(p + "norm.bias")
        w1, b1, w2, b2 = (g.get(p + n) for n in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"))
        name, fname = f"vis_ds{which:02d}", "p0_ds"
    w1, b1 = fold_ln(w1, b1, gam, bet)
    sc = {"w1": LIN_SCALE, "w2": LIN_SCALE}
    matrix(W, "w1", w1, bits, sc["w1"]); W.fp16("b1", b1 * sc["w1"])
    matrix(W, "w2", w2, bits, sc["w2"]); W.fp16("b2", b2 * sc["w2"])
    f = Fn(fname, MRG_IN(C), W); f.scales = sc; merge_fn(f, C, post_norm=(which != "merger"))
    return save(outdir, name, [f], W, [proc(f, MRG_IN(C), MRG_OUT(C))])


def convert(out, bits=16, C=512, only=None):
    os.makedirs(out, exist_ok=True)
    g = GGUF(VISION_GGUF)
    mpath = os.path.join(out, "manifest.json")
    man = json.load(open(mpath)) if os.path.exists(mpath) else {"programs": {}}
    man.update({"kind": "vision", "bits": bits, "chunk": C, "layers": NL, "hidden": D, "heads": NH, "head_dim": HD,
                "out_dim": OUT, "deepstack": list(DEEPSTACK), "patch": PATCH, "merge": MERGE, "pos_grid": GRID,
                "rope_theta": THETA, "lin_scale": LIN_SCALE, "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "sub_rows": SUB,
                "pos_embed": {"file": "pos_embed.f32", "rows": GRID * GRID, "dim": D},
                "source": os.path.basename(VISION_GGUF)})
    g.get("v.position_embd.weight").astype(np.float32).tofile(os.path.join(out, "pos_embed.f32"))
    jobs = [("embed", lambda: build_embed(g, C, bits, out))]
    jobs += [(f"l{i}", (lambda i=i: build_layer(g, i, C, bits, out))) for i in range(NL)]
    jobs += [(f"ds{d}", (lambda d=d: build_merger(g, d, C, bits, out))) for d in DEEPSTACK]
    jobs += [("merger", lambda: build_merger(g, "merger", C, bits, out))]
    for tag, job in jobs:
        if only and tag not in only:
            continue
        t0 = time.time()
        e = job()
        man["programs"][e["name"]] = e
        json.dump(man, open(mpath, "w"), indent=1)
        print(f"{e['name']}: {e['weight_bytes'] / 1e6:.1f} MB in {time.time() - t0:.1f}s", flush=True)
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=16, help="16 = fp16 weights (default; cos 0.9996 at 1088x736), or LUT bits "
                    "4/6/8 (k-means, cube-root init: LUT8 only reaches cos ~0.987 on the embeddings)")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--out", default=os.path.join(MODELS, "ane_phone", "vision"))
    ap.add_argument("--only", default=None, help="comma list: embed,l0..l26,ds8,ds16,ds24,merger")
    a = ap.parse_args()
    convert(a.out, a.bits, a.chunk, set(a.only.split(",")) if a.only else None)
