"""Alternative MIL formulations of the weight-free image attention (one query chunk of C rows against T keys,
32 heads x 128).  build(variant, C, T, dir) -> Program with inputs a_q / b_k / c_v and output o_o.
A variant name is "_"-separated tokens:
  normalisation:  (none)/base = softmax op | dec_max = reduce_max,sub,exp,reduce_sum,div then PV
                  post_max = exp(S-max) V / rowsum | post_nomax = exp(S) V / rowsum | post_cN = exp(S-N) V / rowsum
                  sdpa = iOS18 scaled_dot_product_attention | softT = transposed scores | r3 = rank-3 batch | f32soft
  ktrans = helper program transposing K once per block (a_k [1,32,T,128] -> b_k [1,32,128,T])
  modifiers:      qT = a_q fed [1,32,128,C] | recip = mul by inverse(rowsum) instead of real_div | exp2 = exp2 with log2(e) folded into q
                  kT = b_k fed pre-transposed [1,32,128,T] | vT = c_v fed [1,32,128,T]
                  o4 = o_o is [1,32,C,128] (head merge left to the consumer) | oT = o_o is [1,4096,C] (V^T P^T)
q/k are per-head RMS-normalised with 1/sqrt(128) folded into q (as produced by p0_qkv).
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Tools/qimg"))
from mil import Weights, Fn, program_text  # noqa
from ane import Program  # noqa

NH, HD = 32, 128
H = NH * HD

VARIANTS = [
    "base", "base_o4", "base_oT", "kT", "kT_o4", "kT_oT", "r3", "softT", "sdpa", "sdpa_o4",
    "dec_max", "dec_max_recip", "post_max", "post_max_recip", "post_nomax", "post_nomax_recip",
    "post_nomax_kT_o4", "post_nomax_kT_oT", "f32soft",
]


def toks(v):
    return set(v.split("_"))


def _fn(v, C, T):
    t = toks(v)
    if v == "ktrans":  # helper program: K [1,32,T,128] -> [1,32,128,T] once per block
        ins = [("a_k", [1, NH, T, HD])]
        fn = Fn("p0_ktrans", ins, Weights())
        fn.transpose("a_k", [0, 1, 3, 2], [1, NH, HD, T], name="b_k"); fn.output("b_k")
        return fn, ins, [1, NH, HD, T]
    kT, vT, qT, o4, oT = "kT" in t, "vT" in t, "qT" in t, "o4" in t, "oT" in t
    ins = [("a_q", [1, NH, HD, C] if qT else [1, NH, C, HD]), ("b_k", [1, NH, HD, T] if kT else [1, NH, T, HD]),
           ("c_v", [1, NH, HD, T] if vT else [1, NH, T, HD])]
    fn = Fn("p0_attn", ins, Weights())
    S = [1, NH, C, T]
    R = [1, NH, C, 1]
    q = "a_q"

    def pv(p, normalise=None):
        """p [1,32,C,T] @ V -> per-head output; normalise = row vector [1,32,C,1] to divide by (after PV)."""
        div = (lambda a, b, sh: fn.mul(a, b, sh)) if "recip" in t else (lambda a, b, sh: fn.op(sh, f"real_div(x = {a}, y = {b})"))
        if normalise is not None and "recip" in t:
            eps = fn.scalar(1e-4)
            normalise = fn.op(R, f"inverse(epsilon = {eps}, x = {normalise})")
        if oT:
            o = fn.matmul("c_v", p, [1, NH, HD, C], tx=not vT, ty_=True)
            if normalise is not None:
                o = div(o, fn.transpose(normalise, [0, 1, 3, 2], [1, NH, 1, C]), [1, NH, HD, C])
            return o
        o = fn.matmul(p, "c_v", [1, NH, C, HD], ty_=vT)
        if normalise is not None:
            o = div(o, normalise, [1, NH, C, HD])
        return o

    if "sdpa" in t:
        q = fn.mul("a_q", fn.scalar(math.sqrt(HD)), [1, NH, C, HD])
        o = fn.op([1, NH, C, HD], f"scaled_dot_product_attention(key = b_k, query = {q}, value = c_v)")
    elif "r3" in t:
        q3 = fn.reshape("a_q", [NH, C, HD]); k3 = fn.reshape("b_k", [NH, T, HD]); v3 = fn.reshape("c_v", [NH, T, HD])
        s = fn.softmax(fn.matmul(q3, k3, [NH, C, T], ty_=True), [NH, C, T])
        o = fn.reshape(fn.matmul(s, v3, [NH, C, HD]), [1, NH, C, HD])
    elif "softT" in t:
        st = fn.matmul("b_k", q, [1, NH, T, C], ty_=True)
        st = fn.softmax(st, [1, NH, T, C], axis=2)
        o = fn.matmul(st, "c_v", [1, NH, C, HD], tx=True)
    else:
        if "exp2" in t:
            q = fn.mul("a_q", fn.scalar(1 / math.log(2)), [1, NH, C, HD])
        s = fn.matmul(q, "b_k", S, ty_=not kT, tx=qT)
        ax = fn.ints([-1]); kd = fn.boolc(True)
        ex = "exp2" if "exp2" in t else "exp"
        if "post" in t or "dec" in t:
            if "nomax" in t:
                e = fn.op(S, f"{ex}(x = {s})")
            elif "max" in t:
                m = fn.op(R, f"reduce_max(axes = {ax}, keep_dims = {kd}, x = {s})")
                e = fn.op(S, f"{ex}(x = {fn.op(S, f'sub(x = {s}, y = {m})')})")
            else:
                c = [x for x in t if x.startswith("c") and x[1:].isdigit()][0]
                e = fn.op(S, f"{ex}(x = {fn.op(S, f'sub(x = {s}, y = {fn.scalar(float(c[1:]))})')})")
            z = fn.op(R, f"reduce_sum(axes = {ax}, keep_dims = {kd}, x = {e})")
            if "dec" in t:
                if "recip" in t:
                    p = fn.mul(e, fn.op(R, f"inverse(epsilon = {fn.scalar(1e-4)}, x = {z})"), S)
                else:
                    p = fn.op(S, f"real_div(x = {e}, y = {z})")
                o = pv(p)
            else:
                o = pv(e, z)
        else:
            if "f32soft" in t:
                f32 = fn.strc("fp32"); f16 = fn.strc("fp16")
                fn.line(f'tensor<fp32, [{", ".join(map(str, S))}]> s32 = cast(dtype = {f32}, x = {s})[name = string("s32")];')
                ax1 = fn.int1(-1)
                fn.line(f'tensor<fp32, [{", ".join(map(str, S))}]> p32 = softmax(axis = {ax1}, x = s32)[name = string("p32")];')
                p = fn.op(S, f"cast(dtype = {f16}, x = p32)")
            else:
                p = fn.softmax(s, S)
            o = pv(p)
    if oT:
        fn.reshape(o, [1, H, C], name="o_o"); fn.output("o_o")
        return fn, ins, [1, H, C]
    if o4:
        fn.op([1, NH, C, HD], f"identity(x = {o})", name="o_o"); fn.output("o_o")
        return fn, ins, [1, NH, C, HD]
    fn.reshape(fn.transpose(o, [0, 2, 1, 3], [1, C, NH, HD]), [1, C, H], name="o_o"); fn.output("o_o")
    return fn, ins, [1, C, H]


def mil_text(v, C, T):
    return program_text([_fn(v, C, T)[0]])


def build(v, C, T, d):
    fn, ins, oshape = _fn(v, C, T)
    path = os.path.join(d, f"{v}_c{C}_t{T}.mil")
    open(path, "w").write(program_text([fn]))
    p = Program({"name": v, "mil": os.path.basename(path), "bin": None,
                 "procs": [{"name": fn.name, "inputs": ins, "outputs": [(fn.outputs[0], oshape)]}]}, d)
    p.proc = fn.name
    p.variant = v
    return p


def feed(p, q, k, v):
    """q [32,C,128], k/v [32,T,128] (fp16) -> program inputs in the variant's layout."""
    t = toks(p.variant)
    if p.variant == "ktrans":
        p.set("p0_ktrans", "a_k", k[None]); return
    p.set("p0_attn", "a_q", (q.transpose(0, 2, 1) if "qT" in t else q)[None])
    p.set("p0_attn", "b_k", (k.transpose(0, 2, 1) if "kT" in t else k)[None])
    p.set("p0_attn", "c_v", (v.transpose(0, 2, 1) if "vT" in t else v)[None])


def result(p):
    """o_o -> canonical [C, 4096] (head-major columns), float32."""
    o = np.array(p["p0_attn", "o_o"], np.float32)
    t = toks(p.variant)
    if "oT" in t:
        return o[0].T.copy()
    if "o4" in t:
        return o[0].transpose(1, 0, 2).reshape(o.shape[2], H)
    return o[0]


def reference(q, k, v):
    """fp32 exact attention -> ([C, 4096], max |score|, min over rows of the row max score)."""
    q, k, v = (np.asarray(a, np.float32) for a in (q, k, v))
    s = np.einsum("hcd,htd->hct", q, k)
    m = s.max(-1, keepdims=True)
    e = np.exp(s - m)
    o = np.einsum("hct,htd->hcd", e / e.sum(-1, keepdims=True), v)
    return o.transpose(1, 0, 2).reshape(q.shape[1], H), float(np.abs(s).max()), float(m.min())
