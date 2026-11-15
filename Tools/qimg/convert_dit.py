"""Convert the Qwen-Image-2.1-Turbo DiT GGUF into direct-ANE programs.

Layout (all token work in chunks of C rows, default 128 — the fastest matmul shape and a small per-program scratch):
  txt_in        : text projection (zero-centred RMSNorm, Linear, GELU, Linear)      [1, Lp, 4096] -> [1, Lp, 4096]
  img_in        : latent projection                                                  [1, C, 64]    -> [1, C, 4096]
  dit_bNN       : per block, two procedures sharing the LUT weights
                  p0_qkv : LN * (1 + scale1) -> q, k, v (per-head RMSNorm, RoPE)      -> q/k/v [1, 32, C, 128]
                  p1_post: attention output -> out proj, tanh-gated residual, LN, SwiGLU, gated residual
  attn_cC_tT    : weight-free attention of one query chunk against T keys (+ additive mask), shared by all blocks
  final         : LN * (1 + scale_out) -> proj_out                                   [1, C, 4096] -> [1, C, 64]
The text prefix runs once (t = 0 modulation, causal mask); its per-block K/V are reused by every denoising step.
The fixed 8-step Turbo schedule lets the timestep MLP + modulation be precomputed into tables.

  python convert_dit.py --bits 4 --sizes 256,512,768,1024 --lp 256 --chunk 128 [--blocks 0,1]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GGUF, DIT_GGUF, MODELS, SIGMAS  # noqa: E402
from mil import Weights, Fn, program_text, ty  # noqa: E402

H, NH, HD, NL, F = 4096, 32, 128, 32, 12288
PX = "model.diffusion_model."
# de-interleave each head: complex pairs (2i, 2i+1) -> rotate-half layout (i, i + 64)
HEAD_PERM = np.concatenate([np.arange(0, HD, 2), np.arange(1, HD, 2)])
ROW_PERM = np.concatenate([h * HD + HEAD_PERM for h in range(NH)])


def save_program(outdir, name, fns, W, procs):
    open(os.path.join(outdir, name + ".mil"), "w").write(program_text(fns))
    binname = None
    if W is not None and W.blob.count:
        binname = name + ".bin"
        open(os.path.join(outdir, binname), "wb").write(W.blob.finish())
    return {"name": name, "mil": name + ".mil", "bin": binname, "procs": procs,
            "weight_bytes": W.stats["bytes"] if W is not None else 0}


def proc(fn, ins, outs):
    return {"name": fn.name, "inputs": ins, "outputs": outs}


# ------------------------------------------------------------------------------------------------ blocks
# FAST (default): one fused [wk; wv; wq] linear + split, per-head RMSNorm via reduce_sum_square/rsqrt (norm weights
# carry sqrt(HD)/16), fused [wg; wu] FFN linear + split. Same inputs/outputs as the legacy programs; on the M4 ANE
# p0_qkv 2.23 -> 1.23 ms and p1_post 5.42 -> 4.08 ms per 128-token chunk (Tools/bench/ew_exp.py).
FAST = os.environ.get("QIMG_DIT_LEGACY", "0") != "1"
RMS_PRESCALE = 1 / 16


def qkv_fn_fast(fn, C):
    n = _nsub(C); c = C // n
    s4, st = [1, c, NH, HD], [1, NH, c, HD]
    res = {"o0_k": [], "o1_v": [], "o2_q": []}
    for ax, cs, sn in zip(_pieces(fn, "a_x", 1, [1, C, H], n), _pieces(fn, "d_cos", 1, [1, C, 1, HD], n),
                          _pieces(fn, "e_sin", 1, [1, C, 1, HD], n)):
        xm = fn.mul(fn.layer_norm(ax, [-1], 1e-6, [1, c, H]), "f_s1", [1, c, H])
        lk, lv, lq = fn.split(fn.linear(xm, "wkvq", [1, c, 3 * H]), -1, [H, H, H], [[1, c, H]] * 3)
        for t, nw, out in ((lk, "nk", "o0_k"), (lq, "nq", "o2_q")):
            t = fn.rms_norm_rsq(fn.reshape(t, s4), s4, weight=nw, prescale=RMS_PRESCALE)
            res[out].append(fn.transpose(fn.rope_half(t, s4, cs, sn), [0, 2, 1, 3], st, name=out if n == 1 else None))
        res["o1_v"].append(fn.transpose(fn.reshape(lv, s4), [0, 2, 1, 3], st, name="o1_v" if n == 1 else None))
    for o in ("o0_k", "o1_v", "o2_q"):
        if n > 1:
            fn.concat(res[o], 2, [1, NH, C, HD], name=o)
        fn.output(o)


def post_fn_fast(fn, C):
    n = _nsub(C); c = C // n
    outs = []
    for ax, bo in zip(_pieces(fn, "a_x", 1, [1, C, H], n), _pieces(fn, "b_o", 1, [1, C, H], n)):
        o = fn.mul(fn.linear(bo, "wo", [1, c, H]), "g_g1", [1, c, H])
        x1 = fn.add(ax, o, [1, c, H])
        xm = fn.mul(fn.layer_norm(x1, [-1], 1e-6, [1, c, H]), "h_s2", [1, c, H])
        gt, up = fn.split(fn.linear(xm, "wgu", [1, c, 2 * F]), -1, [F, F], [[1, c, F]] * 2)
        m = fn.mul(fn.linear(fn.mul(fn.silu(gt, [1, c, F]), up, [1, c, F]), "wd", [1, c, H]), "i_g2", [1, c, H])
        outs.append(fn.add(x1, m, [1, c, H], name="o_x" if n == 1 else None))
    if n > 1:
        fn.concat(outs, 1, [1, C, H], name="o_x")
    fn.output("o_x")


# SUB: token rows per sub-chunk inside a procedure. The chunk's rows are split along the sequence axis and each piece
# runs the whole procedure body separately (outputs concatenated): same I/O, bit-identical results, but on the M4 ANE
# 64-row pieces run p1_post ~1.9x and p0_qkv ~1.6x faster than one 128-row body (the 128-row FFN intermediates
# [128, 12288] seem to fall off the fast on-chip path). 0 = no split. See Tools/bench/layout_conv.py (exp/layout-conv).
SUB = int(os.environ.get("QIMG_DIT_SUB", "64"))


def _pieces(fn, x, axis, shape, n):
    if n == 1:
        return [x]
    part = list(shape); part[axis] //= n
    ax, ns = fn.int1(axis), fn.int1(n)
    names = [fn._v("p") for _ in range(n)]
    decl = ", ".join(f"{ty(part)} {nm}" for nm in names)
    fn.line(f'{decl} = split(axis = {ax}, num_splits = {ns}, x = {x})[name = string("{names[0]}")];')
    return names


def _nsub(C):
    return C // SUB if SUB and C > SUB and C % SUB == 0 else 1


def qkv_fn(fn, C):
    n = _nsub(C); c = C // n
    s4, st = [1, c, NH, HD], [1, NH, c, HD]
    res = {"o0_k": [], "o1_v": [], "o2_q": []}
    for ax, cs, sn in zip(_pieces(fn, "a_x", 1, [1, C, H], n), _pieces(fn, "d_cos", 1, [1, C, 1, HD], n),
                          _pieces(fn, "e_sin", 1, [1, C, 1, HD], n)):
        xm = fn.mul(fn.layer_norm(ax, [-1], 1e-6, [1, c, H]), "f_s1", [1, c, H])
        for w, nw, out, rope in (("wk", "nk", "o0_k", True), ("wq", "nq", "o2_q", True), ("wv", None, "o1_v", False)):
            t = fn.reshape(fn.linear(xm, w, [1, c, H]), s4)
            if nw:
                t = fn.rms_norm(t, s4, weight=nw)
            if rope:
                t = fn.rope_half(t, s4, cs, sn)
            res[out].append(fn.transpose(t, [0, 2, 1, 3], st, name=out if n == 1 else None))
    for o in ("o0_k", "o1_v", "o2_q"):
        if n > 1:
            fn.concat(res[o], 2, [1, NH, C, HD], name=o)
        fn.output(o)


def post_fn(fn, C):
    n = _nsub(C); c = C // n
    outs = []
    for ax, bo in zip(_pieces(fn, "a_x", 1, [1, C, H], n), _pieces(fn, "b_o", 1, [1, C, H], n)):
        o = fn.mul(fn.linear(bo, "wo", [1, c, H]), "g_g1", [1, c, H])
        x1 = fn.add(ax, o, [1, c, H])
        xm = fn.mul(fn.layer_norm(x1, [-1], 1e-6, [1, c, H]), "h_s2", [1, c, H])
        gt = fn.linear(xm, "wg", [1, c, F])
        up = fn.linear(xm, "wu", [1, c, F])
        m = fn.mul(fn.linear(fn.mul(fn.silu(gt, [1, c, F]), up, [1, c, F]), "wd", [1, c, H]), "i_g2", [1, c, H])
        outs.append(fn.add(x1, m, [1, c, H], name="o_x" if n == 1 else None))
    if n > 1:
        fn.concat(outs, 1, [1, C, H], name="o_x")
    fn.output("o_x")


QKV_IN = lambda C: [("a_x", [1, C, H]), ("d_cos", [1, C, 1, HD]), ("e_sin", [1, C, 1, HD]), ("f_s1", [1, 1, H])]  # noqa: E731
QKV_OUT = lambda C: [("o0_k", [1, NH, C, HD]), ("o1_v", [1, NH, C, HD]), ("o2_q", [1, NH, C, HD])]  # noqa: E731
POST_IN = lambda C: [("a_x", [1, C, H]), ("b_o", [1, C, H]), ("g_g1", [1, 1, H]), ("h_s2", [1, 1, H]), ("i_g2", [1, 1, H])]  # noqa: E731
POST_OUT = lambda C: [("o_x", [1, C, H])]  # noqa: E731


def norm_weights(g, p):
    nq = g.get(p + "attn.norm_q.weight")[HEAD_PERM]
    nk = g.get(p + "attn.norm_k.weight")[HEAD_PERM]
    if FAST:  # rms_norm_rsq: weight * sqrt(HD) * prescale; q also carries the 1/sqrt(HD) attention scale
        return nq * RMS_PRESCALE, nk * math.sqrt(HD) * RMS_PRESCALE
    return nq / math.sqrt(HD), nk


def build_block_fast(g, b, C, bits, group, outdir, keep_deq=False, quant=None):
    W = Weights(bits, group)
    p = f"{PX}transformer_blocks.{b}."
    deq = {}
    if quant:
        z = np.load(os.path.join(quant, f"blk{b:02d}.npz"))
        for nm, parts in (("wkvq", ("wk", "wv", "wq")), ("wo", ("wo",)), ("wg", ("wg",)), ("wu", ("wu",)), ("wd", ("wd",))):
            idx = b"".join(z[q + "_idx"].tobytes() for q in parts)
            lut = np.concatenate([z[q + "_lut"] for q in parts])
            shape = (sum(int(z[q + "_shape"][0]) for q in parts), int(z[parts[0] + "_shape"][1]))
            W.lut_pre(nm, idx, lut, shape, bits, group)
    else:
        kvq = W.lut("wkvq", np.concatenate([g.get(p + "attn.to_k.weight")[ROW_PERM], g.get(p + "attn.to_v.weight"),
                                            g.get(p + "attn.to_q.weight")[ROW_PERM]]))
        deq["wk"], deq["wv"], deq["wq"] = kvq[:H], kvq[H:2 * H], kvq[2 * H:]
        deq["wo"] = W.lut("wo", g.get(p + "attn.to_out.0.weight"))
        gu = g.get(p + "img_mlp.gate_up.weight")
        deq["wg"], deq["wu"] = W.lut("wg", gu[:F]), W.lut("wu", gu[F:])
        deq["wd"] = W.lut("wd", g.get(p + "img_mlp.out.weight"))
    nq, nk = norm_weights(g, p)
    W.fp16("nq", nq)
    W.fp16("nk", nk)
    f0 = Fn("p0_qkv", QKV_IN(C), W); qkv_fn_fast(f0, C)
    # p1_post: separate wg / wu linears are faster than the fused [wg; wu] once rows are split in 64-row pieces
    # (68 vs 73 ms per 720p block on the M4). post_fn_fast (fused) is kept for reference.
    f1 = Fn("p1_post", POST_IN(C), W); post_fn(f1, C)
    e = save_program(outdir, f"dit_b{b:02d}", [f0, f1], W,
                     [proc(f0, QKV_IN(C), QKV_OUT(C)), proc(f1, POST_IN(C), POST_OUT(C))])
    return e, (deq if keep_deq and not quant else None)


def build_block(g, b, C, bits, group, outdir, keep_deq=False, quant=None):
    if FAST:
        return build_block_fast(g, b, C, bits, group, outdir, keep_deq, quant)
    W = Weights(bits, group)
    p = f"{PX}transformer_blocks.{b}."
    deq = {}
    if quant:  # GPTQ-LUT indices/palettes (already in the converted row order)
        z = np.load(os.path.join(quant, f"blk{b:02d}.npz"))
        for nm in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
            W.lut_pre(nm, z[nm + "_idx"].tobytes(), z[nm + "_lut"], z[nm + "_shape"], bits, group)
        W.fp16("nq", g.get(p + "attn.norm_q.weight")[HEAD_PERM] / math.sqrt(HD))
        W.fp16("nk", g.get(p + "attn.norm_k.weight")[HEAD_PERM])
        f0 = Fn("p0_qkv", QKV_IN(C), W); qkv_fn(f0, C)
        f1 = Fn("p1_post", POST_IN(C), W); post_fn(f1, C)
        return save_program(outdir, f"dit_b{b:02d}", [f0, f1], W,
                            [proc(f0, QKV_IN(C), QKV_OUT(C)), proc(f1, POST_IN(C), POST_OUT(C))]), None
    deq["wq"] = W.lut("wq", g.get(p + "attn.to_q.weight")[ROW_PERM])
    deq["wk"] = W.lut("wk", g.get(p + "attn.to_k.weight")[ROW_PERM])
    deq["wv"] = W.lut("wv", g.get(p + "attn.to_v.weight"))
    deq["wo"] = W.lut("wo", g.get(p + "attn.to_out.0.weight"))
    gu = g.get(p + "img_mlp.gate_up.weight")
    deq["wg"] = W.lut("wg", gu[:F])
    deq["wu"] = W.lut("wu", gu[F:])
    del gu
    deq["wd"] = W.lut("wd", g.get(p + "img_mlp.out.weight"))
    W.fp16("nq", g.get(p + "attn.norm_q.weight")[HEAD_PERM] / math.sqrt(HD))  # 1/sqrt(d) folded in
    W.fp16("nk", g.get(p + "attn.norm_k.weight")[HEAD_PERM])
    f0 = Fn("p0_qkv", QKV_IN(C), W); qkv_fn(f0, C)
    f1 = Fn("p1_post", POST_IN(C), W); post_fn(f1, C)
    e = save_program(outdir, f"dit_b{b:02d}", [f0, f1], W,
                     [proc(f0, QKV_IN(C), QKV_OUT(C)), proc(f1, POST_IN(C), POST_OUT(C))])
    return e, (deq if keep_deq else None)


def build_io(g, C, Lp, outdir):
    entries = []
    # txt_in
    W = Weights(8, 8)
    W.fp16("w_norm", g.get(PX + "txt_in.text_norm.weight") + 1.0)
    W.lut("w_in", g.get(PX + "txt_in.in_layer.weight"))
    W.lut("w_out", g.get(PX + "txt_in.out_layer.weight"))
    ins, outs = [("a_e", [1, Lp, H])], [("o_x", [1, Lp, H])]
    fn = Fn("p0_main", ins, W)
    t = fn.linear(fn.rms_norm("a_e", [1, Lp, H], weight="w_norm", eps=1e-6), "w_in", [1, Lp, H])
    fn.linear(fn.gelu_tanh(t, [1, Lp, H]), "w_out", [1, Lp, H], name="o_x"); fn.output("o_x")
    entries.append(save_program(outdir, "txt_in", [fn], W, [proc(fn, ins, outs)]))
    # img_in
    W = Weights(8, 8)
    W.fp16("w_in", g.get(PX + "img_in.weight"))
    ins, outs = [("a_z", [1, C, 64])], [("o_x", [1, C, H])]
    fn = Fn("p0_main", ins, W)
    fn.linear("a_z", "w_in", [1, C, H], name="o_x"); fn.output("o_x")
    entries.append(save_program(outdir, "img_in", [fn], W, [proc(fn, ins, outs)]))
    # final
    W = Weights(8, 8)
    W.fp16("w_out", g.get(PX + "proj_out.weight"))
    ins, outs = [("a_x", [1, C, H]), ("k_so", [1, 1, H])], [("o_v", [1, C, 64])]
    fn = Fn("p0_main", ins, W)
    lo = fn.mul(fn.layer_norm("a_x", [-1], 1e-6, [1, C, H]), "k_so", [1, C, H])
    fn.linear(lo, "w_out", [1, C, 64], name="o_v"); fn.output("o_v")
    entries.append(save_program(outdir, "final", [fn], W, [proc(fn, ins, outs)]))
    return entries


def attn_program(C, T, outdir, mask=True):
    """mask=False: every key is valid (image attention compiled for the exact text + image length)."""
    ins = [("a_q", [1, NH, C, HD]), ("b_k", [1, NH, T, HD]), ("c_v", [1, NH, T, HD])]
    if mask:
        ins.append(("j_mask", [1, 1, C, T]))
    outs = [("o_o", [1, C, H])]
    fn = Fn("p0_attn", ins, Weights())
    sc = fn.matmul("a_q", "b_k", [1, NH, C, T], ty_=True)
    if mask:
        sc = fn.add(sc, "j_mask", [1, NH, C, T])
    o = fn.matmul(fn.softmax(sc, [1, NH, C, T]), "c_v", [1, NH, C, HD])
    fn.reshape(fn.transpose(o, [0, 2, 1, 3], [1, C, NH, HD]), [1, C, H], name="o_o")
    fn.output("o_o")
    return save_program(outdir, f"attn_c{C}_t{T}" + ("" if mask else "_nm"), [fn], None, [proc(fn, ins, outs)])


def timestep_tables(g):
    """Modulation rows for every schedule sigma plus t = 0 (row 0), in fp32."""
    def get(n):
        return g.get(PX + n).astype(np.float64)
    l1 = get("time_text_embed.timestep_embedder.linear_1.weight")
    l2 = get("time_text_embed.timestep_embedder.linear_2.weight")
    mw = get("modulation.1.weight")
    nw = get("norm_out.linear.weight")
    silu = lambda v: v / (1 + np.exp(-v))  # noqa: E731
    rows_mod, rows_so = [], []
    ts = [0.0] + SIGMAS[:-1]
    half = 128
    freqs = np.exp(-math.log(10000) * np.arange(half) / half)
    for t in ts:
        a = 1000.0 * t * freqs
        e = np.concatenate([np.cos(a), np.sin(a)])
        temb = silu(e @ l1.T) @ l2.T
        rows_mod.append(silu(temb) @ mw.T)
        rows_so.append(silu(temb) @ nw.T)
    return {"t": ts, "mod": np.array(rows_mod, np.float32), "scale_out": np.array(rows_so, np.float32)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--sizes", default="256,512,768,1024")
    ap.add_argument("--lp", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--blocks", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quant", default=None, help="GPTQ-LUT dir (models/quant/dit_gptqN) instead of plain k-means")
    ap.add_argument("--sub", type=int, default=SUB, help="rows per sub-chunk inside the block procedures (0 = off)")
    a = ap.parse_args()
    SUB = a.sub
    sizes = [int(s) for s in a.sizes.split(",")]
    out = a.out or os.path.join(MODELS, "ane", f"dit_lut{a.bits}")
    os.makedirs(out, exist_ok=True)
    g = GGUF(DIT_GGUF)
    tab = timestep_tables(g)
    np.save(os.path.join(out, "mod_table.npy"), tab["mod"])
    np.save(os.path.join(out, "scale_out_table.npy"), tab["scale_out"])
    mpath = os.path.join(out, "manifest.json")
    man = json.load(open(mpath)) if os.path.exists(mpath) else {"programs": {}}
    man.update({"kind": "dit", "bits": a.bits, "group": a.group, "sizes": sizes, "lp": a.lp, "chunk": a.chunk,
                "sigmas": SIGMAS, "t_rows": tab["t"], "attn": {}})
    for e in build_io(g, a.chunk, a.lp, out):
        man["programs"][e["name"]] = e
    for T in sorted({a.lp} | {a.lp + (s // 16) ** 2 for s in sizes}):
        e = attn_program(a.chunk, T, out)
        man["programs"][e["name"]] = e
        man["attn"][str(T)] = e["name"]
    json.dump(man, open(mpath, "w"), indent=1)
    blocks = range(NL) if a.blocks is None else [int(x) for x in a.blocks.split(",")]
    for b in blocks:
        t0 = time.time()
        e, _ = build_block(g, b, a.chunk, a.bits, a.group, out, quant=a.quant)
        man["programs"][e["name"]] = e
        json.dump(man, open(mpath, "w"), indent=1)
        print(f"block {b}: {e['weight_bytes'] / 1e6:.0f} MB in {time.time() - t0:.1f}s", flush=True)
