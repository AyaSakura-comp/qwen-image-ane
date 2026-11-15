"""Element-wise cost ablation + cheaper exact rewrites for the DiT block programs (p0_qkv / p1_post), ONE block.

  python Tools/bench/ew_exp.py build              # write MIL + blobs for every variant (out/ew/<name>/)
  python Tools/bench/ew_exp.py compile [names..]  # compile (outside the lock; aned caches)
  Tools/bench/ane_lock.sh python Tools/bench/ew_exp.py time [names..]   # time (cached loads), 24 chunks per rep
  python Tools/bench/ew_exp.py check [names..]    # numerics vs the baseline variant (same inputs)

Weights come from models/quant/dit_gptq4/blkNN.npz (identical bytes to models/ane_phone/dit_lut4) + nq/nk from the pack.
"""
import json
import math
import os
import re
import sys
import time

import numpy as np

ROOT = "/Volumes/Transcend/Developer/qwen-image-ane"
WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, "Tools/qimg"))
from mil import Weights, Fn, program_text  # noqa: E402

BLOCK = int(os.environ.get("EW_BLOCK", "0"))
PACK = os.path.join(ROOT, "models/ane_phone/dit_lut4")
QUANT = os.path.join(ROOT, "models/quant/dit_gptq4")
OUT = os.path.join(WT, "out", "ew")
C, H, NH, HD, F = 128, 4096, 32, 128, 12288
S4, ST = [1, C, NH, HD], [1, NH, C, HD]


# ------------------------------------------------------------------------------------------------ weights
_npz = None


def npz():
    global _npz
    if _npz is None:
        _npz = np.load(os.path.join(QUANT, f"blk{BLOCK:02d}.npz"))
    return _npz


def pack_norms():
    mil = open(os.path.join(PACK, f"dit_b{BLOCK:02d}.mil")).read()
    out = {}
    with open(os.path.join(PACK, f"dit_b{BLOCK:02d}.bin"), "rb") as f:
        for nm in ("nq", "nk"):
            off = int(re.search(rf"> {nm} = const\(\).*?offset = uint64\((\d+)\)", mil).group(1))
            f.seek(off + 64)
            out[nm] = np.frombuffer(f.read(256), np.float16).astype(np.float32)
    return out


def add_lut(W, name, parts, scales=None):
    z = npz()
    idx = b"".join(z[p + "_idx"].tobytes() for p in parts)
    sc = scales or {}
    lut = np.concatenate([(z[p + "_lut"].astype(np.float32) * sc.get(p, 1.0)).astype(np.float16) for p in parts])
    N = sum(int(z[p + "_shape"][0]) for p in parts)
    K = int(z[parts[0] + "_shape"][1])
    W.lut_pre(name, idx, lut, (N, K), 4, 8)


def add_lut4(W, name, parts):
    """head-major weight [1, NHt, 128, K] (rows of the [N, K] weight grouped per head), LUT per 8 rows."""
    z = npz()
    idx = b"".join(z[p + "_idx"].tobytes() for p in parts)
    lut = np.ascontiguousarray(np.concatenate([z[p + "_lut"] for p in parts]), np.float16)
    N = sum(int(z[p + "_shape"][0]) for p in parts)
    K = int(z[parts[0] + "_shape"][1])
    nh = N // HD
    offI = W.blob.append(idx, 11)
    offL = W.blob.append(lut.tobytes(), 1)
    from mil import ty, blobref
    W.decl.append(f'{ty([1, nh, HD, K])} {name} = constexpr_lut_to_dense(indices = {ty([1, nh, HD, K], "uint4")}({blobref(offI)}), '
                  f'lut = {ty([1, nh, HD // 8, 1, 16, 1])}({blobref(offL)}))[name = string("{name}")];')


def rot_matrix(w=None):
    """linear weight R with  linear(t, R) = rotate_half(t)  (= t @ R.T);  with w: rotate_half(t * w)."""
    R = np.zeros((HD, HD), np.float32)
    h = HD // 2
    for i in range(h):
        R[i, i + h] = -1.0
        R[i + h, i] = 1.0
    if w is not None:
        R = R * w[None, :]
    return R


# ------------------------------------------------------------------------------------------------ ops
def split_n(fn, x, axis, sizes, shapes):
    ax = fn.int1(axis)
    ss = fn.ints(sizes)
    names = [fn._v("p") for _ in sizes]
    lhs = ", ".join(f"{fn_ty(s)} {n}" for n, s in zip(names, shapes))
    fn.line(f'{lhs} = split(axis = {ax}, split_sizes = {ss}, x = {x})[name = string("{names[0]}")];')
    return names


def fn_ty(shape):
    return f"tensor<fp16, [{', '.join(str(int(s)) for s in shape)}]>"


def l2norm(fn, x, shape, eps=1e-12):
    ax = fn.ints([-1])
    e = fn.scalar(eps)
    return fn.op(shape, f"l2_norm(axes = {ax}, epsilon = {e}, x = {x})")


def reduce(fn, op, x, shape_out, axes=(-1,)):
    ax = fn.ints(list(axes))
    kd = fn.boolc(True)
    return fn.op(shape_out, f"{op}(axes = {ax}, keep_dims = {kd}, x = {x})")


def rsqrt(fn, x, shape, eps):
    e = fn.scalar(eps)
    return fn.op(shape, f"rsqrt(epsilon = {e}, x = {x})")


def inverse(fn, x, shape, eps):
    e = fn.scalar(eps)
    return fn.op(shape, f"inverse(epsilon = {e}, x = {x})")


# ------------------------------------------------------------------------------------------------ p0_qkv variants
QKV_IN = [("a_x", [1, C, H]), ("d_cos", [1, C, 1, HD]), ("e_sin", [1, C, 1, HD]), ("f_s1", [1, 1, H])]
QKV_OUT = [("o0_k", ST), ("o1_v", ST), ("o2_q", ST)]
QKV_OUT_RAW = [("o0_k", [1, C, H]), ("o1_v", [1, C, H]), ("o2_q", [1, C, H])]

# norm: cat | none | l2 | rsq | lnplain(inexact reference) ; rope: half | none | mm | mmf ; lin: sep | fused
# layout: late (transpose at end) | early (transpose right after the linear, elementwise in [1,32,C,128]) | raw (no reshape)
# ln: ln | none (skip LN, keep mod mul) | bare (xm = a_x)
QKV_VARIANTS = {
    "q_base":    dict(),
    "q_linraw":  dict(norm="none", rope="none", layout="raw"),
    "q_linT":    dict(norm="none", rope="none"),
    "q_norope":  dict(rope="none"),
    "q_nonorm":  dict(norm="none"),
    "q_noln":    dict(ln="none"),
    "q_bare":    dict(ln="bare", norm="none", rope="none", layout="raw"),
    "q_fused":   dict(lin="fused"),
    "q_fusedraw": dict(lin="fused", norm="none", rope="none", layout="raw"),
    "q_l2":      dict(norm="l2"),
    "q_rsq":     dict(norm="rsq"),
    "q_lnplain": dict(norm="lnplain"),
    "q_mm":      dict(rope="mm"),
    "q_mmf":     dict(rope="mmf"),
    "q_early":   dict(layout="early"),
    "q_l2_mmf":  dict(norm="l2", rope="mmf"),
    "q_rsq_mmf": dict(norm="rsq", rope="mmf"),
    "q_best":    dict(norm="l2", rope="mmf", lin="fused"),
    "q_best_e":  dict(norm="l2", rope="mmf", lin="fused", layout="early"),
    "q_rsqf":    dict(norm="rsq", rope="mmf", lin="fused"),
    "q_f_linT":  dict(lin="fused", norm="none", rope="none"),
    "q_f_norope": dict(lin="fused", rope="none"),
    "q_f_nonorm": dict(lin="fused", norm="none"),
    "q_f_rsq":   dict(lin="fused", norm="rsq"),
    "q_f_mmf":   dict(lin="fused", rope="mmf"),
    "q_f_rsq_mm": dict(lin="fused", norm="rsq", rope="mm"),
    "q_f_early": dict(lin="fused", layout="early"),
    "q_rsqf_e":  dict(lin="fused", norm="rsq", rope="mmf", layout="early"),
    "q_hm_raw":  dict(lin="hm", layout="raw"),
    "q_hmf_raw": dict(lin="hmf", layout="raw"),
    "q_hm":      dict(lin="hm"),
    "q_hmf":     dict(lin="hmf"),
    "q_hm_rsq_mmf": dict(lin="hm", norm="rsq", rope="mmf"),
    "q_hmf_rsq_mmf": dict(lin="hmf", norm="rsq", rope="mmf"),
    "q_hmf_rsq": dict(lin="hmf", norm="rsq"),
}


def qkv_variant(fn, W, norms, norm="cat", rope="half", lin="sep", layout="late", ln="ln"):
    if ln == "ln":
        xm = fn.mul(fn.layer_norm("a_x", [-1], 1e-6, [1, C, H]), "f_s1", [1, C, H])
    elif ln == "none":
        xm = fn.mul("a_x", "f_s1", [1, C, H])
    else:
        xm = "a_x"
    hm = lin in ("hm", "hmf")
    if hm:
        layout = "hm" if layout != "raw" else "raw"
        x4 = fn.reshape(xm, [1, 1, C, H])
        if lin == "hmf":
            add_lut4(W, "wkvq", ["wk", "wv", "wq"])
            kvq = fn.matmul(x4, "wkvq", [1, 3 * NH, C, HD], ty_=True)
            lk, lv, lq = split_n(fn, kvq, 1, [NH, NH, NH], [ST] * 3)
        else:
            for nm in ("wk", "wv", "wq"):
                add_lut4(W, nm, [nm])
            lk, lv, lq = (fn.matmul(x4, w, ST, ty_=True) for w in ("wk", "wv", "wq"))
        if layout == "raw":
            for o, t in {"o0_k": lk, "o1_v": lv, "o2_q": lq}.items():
                fn.line(f'{fn_ty(ST)} {o} = reshape(shape = {fn.ints(ST)}, x = {t})[name = string("{o}")];')
                fn.output(o)
            return QKV_OUT
    elif lin == "fused":
        add_lut(W, "wkvq", ["wk", "wv", "wq"])
        kvq = fn.linear(xm, "wkvq", [1, C, 3 * H])
        lk, lv, lq = split_n(fn, kvq, -1, [H, H, H], [[1, C, H]] * 3)
    else:
        for nm in ("wk", "wv", "wq"):
            add_lut(W, nm, [nm])
        lk, lv, lq = (fn.linear(xm, w, [1, C, H]) for w in ("wk", "wv", "wq"))
    if layout == "raw":
        outs = {"o0_k": lk, "o1_v": lv, "o2_q": lq}
        for o, t in outs.items():
            fn.line(f'{fn_ty([1, C, H])} {o} = reshape(shape = {fn.ints([1, C, H])}, x = {t})[name = string("{o}")];')
        for o in ("o0_k", "o1_v", "o2_q"):
            fn.output(o)
        return QKV_OUT_RAW
    shp = S4 if layout == "late" else ST
    cs_shape = [1, C, 1, HD] if layout == "late" else [1, 1, C, HD]
    if layout in ("early", "hm"):
        cos = fn.reshape("d_cos", cs_shape)
        sin = fn.reshape("e_sin", cs_shape)
    else:
        cos, sin = "d_cos", "e_sin"

    def heads(t, name=None):
        if layout == "hm":
            return t
        r = fn.reshape(t, S4)
        if layout == "early":
            return fn.transpose(r, [0, 2, 1, 3], ST, name=name)
        return r

    def finish(t, name):
        if layout in ("early", "hm"):
            fn.line(f'{fn_ty(ST)} {name} = reshape(shape = {fn.ints(ST)}, x = {t})[name = string("{name}")];')
        else:
            fn.transpose(t, [0, 2, 1, 3], ST, name=name)

    for lt, wn, out in ((lk, "nk", "o0_k"), (lq, "nq", "o2_q")):
        w = norms[wn]
        t = heads(lt)
        scale_after = None  # per-row factor (tensor) applied after rope
        if norm == "cat":
            t = fn.rms_norm(t, shp, weight=None if rope == "mmf" else W.fp16(f"{wn}_w", w))
        elif norm == "lnplain":
            t = fn.layer_norm(t, [-1], 1e-6, shp)
            if rope != "mmf":
                t = fn.mul(t, W.fp16(f"{wn}_w", w), shp)
        elif norm == "l2":
            t = l2norm(fn, t, shp)
            sc = math.sqrt(HD)
            if rope != "mmf":
                t = fn.mul(t, W.fp16(f"{wn}_w", w * sc), shp)
        elif norm == "rsq":
            c = 1.0 / 16.0
            ts = fn.mul(t, fn.scalar(c), shp)
            ss = reduce(fn, "reduce_sum_square", ts, shp[:-1] + [1])
            r = rsqrt(fn, ss, shp[:-1] + [1], 1e-6 * HD * c * c)
            t = fn.mul(t, r, shp)
            sc = math.sqrt(HD) * c
            if rope != "mmf":
                t = fn.mul(t, W.fp16(f"{wn}_w", w * sc), shp)
        if norm in ("l2",):
            wf = w * math.sqrt(HD)
        elif norm == "rsq":
            wf = w * math.sqrt(HD) / 16.0
        else:
            wf = w
        if norm == "none":
            wf = np.ones_like(w)
        if rope == "half":
            t = fn.rope_half(t, shp, cos, sin)
        elif rope == "mm":
            rot = fn.linear(t, W.fp16(f"{wn}_R", rot_matrix()), shp)
            t = fn.add(fn.mul(t, cos, shp), fn.mul(rot, sin, shp), shp)
        elif rope == "mmf":
            # out = n*(w*cos) + linear(n, R diag w)*sin    (n = normalised, weight folded)
            cw = fn.mul(cos, W.fp16(f"{wn}_wc", wf), cs_shape)
            rot = fn.linear(t, W.fp16(f"{wn}_R", rot_matrix(wf)), shp)
            t = fn.add(fn.mul(t, cw, shp), fn.mul(rot, sin, shp), shp)
        finish(t, out)
    tv = heads(lv)
    finish(tv, "o1_v")
    for o in ("o0_k", "o1_v", "o2_q"):
        fn.output(o)
    return QKV_OUT


def qkv_joint(fn, W, norms, c=1 / 16, fold=True, rope="half", layout="late", norm=True):
    """fused [wv; wk; wq] linear, k and q normalised + roped together as one [.., 64, 128] tensor.
    fold: the 1/16 pre-scale of the sum of squares is folded into the wk/wq LUT palettes (exact, power of 2)."""
    xm = fn.mul(fn.layer_norm("a_x", [-1], 1e-6, [1, C, H]), "f_s1", [1, C, H])
    add_lut(W, "wvkq", ["wv", "wk", "wq"], {"wk": c, "wq": c} if fold else None)
    v, kq = split_n(fn, fn.linear(xm, "wvkq", [1, C, 3 * H]), -1, [H, 2 * H], [[1, C, H], [1, C, 2 * H]])
    J = [1, C, 2 * NH, HD]
    JT = [1, 2 * NH, C, HD]
    t = fn.reshape(kq, J)
    if layout == "early":
        t = fn.transpose(t, [0, 2, 1, 3], JT)
        shp, cs = JT, [1, 1, C, HD]
        cos, sin = fn.reshape("d_cos", cs), fn.reshape("e_sin", cs)
        wshape = [1, 2 * NH, 1, HD]
    else:
        shp, cos, sin = J, "d_cos", "e_sin"
        wshape = [2 * NH, HD]
    if norm:
        x = t if fold or c == 1 else fn.mul(t, fn.scalar(c), shp)
        ss = reduce(fn, "reduce_sum_square", x, shp[:-1] + [1])
        r = rsqrt(fn, ss, shp[:-1] + [1], 1e-6 * HD * c * c)
        t = fn.mul(t, r, shp)
        wf = np.concatenate([np.tile(norms["nk"], (NH, 1)), np.tile(norms["nq"], (NH, 1))]) * math.sqrt(HD)
        if not fold:
            wf = wf * c
        t = fn.mul(t, W.fp16("nkq", wf.reshape(wshape)), shp)
    if rope == "half":
        t = fn.rope_half(t, shp, cos, sin)
    elif rope == "mm":
        rot = fn.linear(t, W.fp16("R", rot_matrix()), shp)
        t = fn.add(fn.mul(t, cos, shp), fn.mul(rot, sin, shp), shp)
    if layout != "early":
        t = fn.transpose(t, [0, 2, 1, 3], JT)
    ax, ss_ = fn.int1(1), fn.ints([NH, NH])
    fn.line(f'{fn_ty(ST)} o0_k, {fn_ty(ST)} o2_q = split(axis = {ax}, split_sizes = {ss_}, x = {t})[name = string("o0_k")];')
    fn.transpose(fn.reshape(v, S4), [0, 2, 1, 3], ST, name="o1_v")
    for o in ("o0_k", "o1_v", "o2_q"):
        fn.output(o)
    return QKV_OUT


JOINT_VARIANTS = {
    "j_pre":   dict(fold=False),
    "j_c1":    dict(fold=False, c=1.0),
    "j_fold":  dict(),
    "j_fold_e": dict(layout="early"),
    "j_fold_mm": dict(rope="mm"),
    "j_norope": dict(rope="none"),
    "j_nonorm": dict(norm=False),
    "j_bare":  dict(norm=False, rope="none"),
}


# ------------------------------------------------------------------------------------------------ p1_post variants
POST_IN = [("a_x", [1, C, H]), ("b_o", [1, C, H]), ("g_g1", [1, 1, H]), ("h_s2", [1, 1, H]), ("i_g2", [1, 1, H])]
POST_OUT = [("o_x", [1, C, H])]
POST_VARIANTS = {
    "p_base":    dict(),
    "p_lin":     dict(gate=False, ln=False, silu=False, res=False),
    "p_noln":    dict(ln=False),
    "p_nosilu":  dict(silu=False),
    "p_nogate":  dict(gate=False),
    "p_nores":   dict(res=False, gate=False),
    "p_fusedgu": dict(gu="fused"),
    "p_fgu_noln": dict(gu="fused", ln=False),
    "p_fgu_nores": dict(gu="fused", res=False, gate=False),
    "p_wo":      dict(mode="wo"),
    "p_ffn":     dict(mode="ffn"),
    "p_ffn_f":   dict(mode="ffn", gu="fused"),
}
POST_WO_IN = [("a_x", [1, C, H]), ("b_o", [1, C, H]), ("g_g1", [1, 1, H])]
POST_FFN_IN = [("a_x", [1, C, H]), ("h_s2", [1, 1, H]), ("i_g2", [1, 1, H])]


def post_variant(fn, W, gate=True, ln=True, silu=True, res=True, gu="sep", mode="all"):
    if mode != "ffn":
        add_lut(W, "wo", ["wo"])
    if mode != "wo":
        add_lut(W, "wd", ["wd"])
    if mode == "wo":
        o = fn.mul(fn.linear("b_o", "wo", [1, C, H]), "g_g1", [1, C, H])
        fn.add("a_x", o, [1, C, H], name="o_x")
        fn.output("o_x")
        return POST_OUT
    if mode == "ffn":
        x1 = "a_x"
    else:
        o = fn.linear("b_o", "wo", [1, C, H])
        if gate:
            o = fn.mul(o, "g_g1", [1, C, H])
        x1 = fn.add("a_x", o, [1, C, H]) if res else o
    xm = fn.mul(fn.layer_norm(x1, [-1], 1e-6, [1, C, H]), "h_s2", [1, C, H]) if ln else x1
    if gu == "fused":
        add_lut(W, "wgu", ["wg", "wu"])
        gt, up = split_n(fn, fn.linear(xm, "wgu", [1, C, 2 * F]), -1, [F, F], [[1, C, F]] * 2)
    else:
        for nm in ("wg", "wu"):
            add_lut(W, nm, [nm])
        gt = fn.linear(xm, "wg", [1, C, F])
        up = fn.linear(xm, "wu", [1, C, F])
    a = fn.silu(gt, [1, C, F]) if silu else gt
    m = fn.linear(fn.mul(a, up, [1, C, F]), "wd", [1, C, H])
    if gate:
        m = fn.mul(m, "i_g2", [1, C, H])
    if res:
        fn.add(x1, m, [1, C, H], name="o_x")
    else:
        fn.line(f'{fn_ty([1, C, H])} o_x = reshape(shape = {fn.ints([1, C, H])}, x = {m})[name = string("o_x")];')
    fn.output("o_x")
    return POST_OUT


# ------------------------------------------------------------------------------------------------ build / run
def build(name):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    W = Weights(4, 8)
    if name.startswith("j_"):
        fn = Fn("p0_qkv", QKV_IN, W)
        outs = qkv_joint(fn, W, pack_norms(), **JOINT_VARIANTS[name])
        ins = QKV_IN
    elif name.startswith("q_"):
        fn = Fn("p0_qkv", QKV_IN, W)
        outs = qkv_variant(fn, W, pack_norms(), **QKV_VARIANTS[name])
        ins = QKV_IN
    else:
        mode = POST_VARIANTS[name].get("mode", "all")
        ins = {"all": POST_IN, "wo": POST_WO_IN, "ffn": POST_FFN_IN}[mode]
        fn = Fn("p1_post", ins, W)
        outs = post_variant(fn, W, **POST_VARIANTS[name])
    open(os.path.join(d, "v.mil"), "w").write(program_text([fn]))
    open(os.path.join(d, "v.bin"), "wb").write(W.blob.finish())
    e = {"name": name, "mil": "v.mil", "bin": "v.bin",
         "procs": [{"name": fn.name, "inputs": [[n, s] for n, s in ins], "outputs": [[n, s] for n, s in outs]}]}
    json.dump(e, open(os.path.join(d, "entry.json"), "w"))
    return e


def load(name):
    from ane import Program
    if name == "pack":
        man = json.load(open(os.path.join(PACK, "manifest.json")))
        return Program(man["programs"][f"dit_b{BLOCK:02d}"], PACK)
    d = os.path.join(OUT, name)
    return Program(json.load(open(os.path.join(d, "entry.json"))), d)


def inputs(seed=0):
    rng = np.random.default_rng(seed)
    mod = np.load(os.path.join(PACK, "mod_table.npy"))[1]
    x = rng.standard_normal((1, C, H)).astype(np.float32) * 8
    x[..., rng.choice(H, 16, replace=False)] *= 300  # residual-stream outlier channels (|x| up to ~5000)
    ang = rng.uniform(0, 2 * np.pi, (C, 64))
    cos = np.concatenate([np.cos(ang)] * 2, 1).reshape(1, C, 1, HD)
    sin = np.concatenate([np.sin(ang)] * 2, 1).reshape(1, C, 1, HD)
    return {
        "a_x": x, "d_cos": cos, "e_sin": sin, "f_s1": (1 + mod[:H]).reshape(1, 1, H),
        "b_o": rng.standard_normal((1, C, H)).astype(np.float32) * 2,
        "g_g1": np.tanh(mod[H:2 * H]).reshape(1, 1, H), "h_s2": (1 + mod[2 * H:3 * H]).reshape(1, 1, H),
        "i_g2": np.tanh(mod[3 * H:]).reshape(1, 1, H),
    }


def procname(name):
    return "p0_qkv" if name[:2] in ("q_", "j_") else "p1_post"


def run_outputs(p, proc, inp):
    for (pr, n), v in p.views.items():
        if pr == proc and n in inp and not n.startswith("o"):
            v[...] = inp[n].astype(np.float16).reshape(v.shape)
    p.eval(proc)
    return {n: np.array(v, np.float32) for (pr, n), v in p.views.items() if pr == proc and n.startswith("o")}


def to_heads(a):
    return a if a.ndim == 4 else a.reshape(1, C, NH, HD).transpose(0, 2, 1, 3)


def all_names():
    return list(QKV_VARIANTS) + list(JOINT_VARIANTS) + list(POST_VARIANTS)


if __name__ == "__main__":
    cmd = sys.argv[1]
    names = sys.argv[2:] or all_names()
    if cmd == "build":
        for n in names:
            t0 = time.time(); build(n); print(f"built {n} {time.time() - t0:.1f}s", flush=True)
    elif cmd == "compile":
        for n in names:
            t0 = time.time()
            try:
                p = load(n); print(f"{n}: {time.time() - t0:.1f}s cached={p.cached}", flush=True)
                p.eval(procname(n) if n != "pack" else "p0_qkv"); p.close()
            except Exception as ex:  # noqa
                print(f"{n}: FAILED {str(ex)[:400]}", flush=True)
    elif cmd == "time":
        reps = int(os.environ.get("EW_REPS", "7"))
        res = {}
        for n in names:
            procs = ["p0_qkv", "p1_post"] if n == "pack" else [procname(n)]
            try:
                p = load(n)
            except Exception as ex:  # noqa
                print(f"{n}: load failed {str(ex)[:200]}"); continue
            for pr in procs:
                for _ in range(6):
                    p.eval(pr)
                best = 1e9
                for r in range(reps):
                    t0 = time.perf_counter()
                    for c in range(24):
                        p.eval(pr)
                    best = min(best, time.perf_counter() - t0)
                key = n if n != "pack" else f"pack/{pr}"
                res[key] = best * 1e3
                print(f"{key:14s} {best * 1e3:7.2f} ms / 24 chunks  ({best / 24 * 1e3:.3f} ms/eval)", flush=True)
            p.close()
        json.dump(res, open(os.path.join(OUT, f"time_{int(time.time())}.json"), "w"), indent=1)
    elif cmd == "check":
        inp = inputs()
        ref = {}
        for basename in ("q_base", "p_base"):
            p = load(basename); ref[basename] = run_outputs(p, procname(basename), inp); p.close()
        pk = load("pack")
        for pr, bn in (("p0_qkv", "q_base"), ("p1_post", "p_base")):
            o = run_outputs(pk, pr, inp)
            for k in o:
                print(f"pack/{pr} vs {bn} {k}: maxabs {np.abs(o[k] - ref[bn][k]).max():.3g}")
        pk.close()
        for n in names:
            bn = "q_base" if procname(n) == "p0_qkv" else "p_base"
            try:
                p = load(n)
            except Exception as ex:  # noqa
                print(f"{n}: load failed"); continue
            o = run_outputs(p, procname(n), inp); p.close()
            msg = []
            for k, v in o.items():
                a, b = to_heads(v).ravel().astype(np.float64), to_heads(ref[bn][k]).ravel().astype(np.float64)
                cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)
                msg.append(f"{k} cos {cos:.6f} maxabs {np.abs(a - b).max():.3g} (ref max {np.abs(b).max():.3g})"
                           + (" NaN" if not np.isfinite(a).all() else ""))
            print(f"{n:12s} " + " | ".join(msg), flush=True)
