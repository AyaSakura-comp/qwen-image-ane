"""Experiment: fuse the weight-free image attention into p1_post of a DiT block (one eval per chunk instead of two).

Programs built for block 0 of the phone pack (same weight blob dit_b00.bin, MIL edited from dit_b00.mil):
  attn_exact     : current engine attention, T = L + S = 3140 keys, no mask (compiled per prompt length)
  attn_nm_TB     : same at the bucket length TB = Lp + Sp = 3328 without mask (timing only, isolates the length cost)
  attn_mask_TB   : bucket length + additive key mask [1, 1, 1, TB] (text slots >= L and padded image rows masked)
  attn_tm_TB     : bucket + mask, K/V given token-major [1, TB, 4096] (transposed inside the program)
  fused_exact    : attention (T exact) + wo + gate + LN + SwiGLU in ONE procedure
  fused_mask_TB  : the same at the precompilable bucket length with the key mask
  fused_tm_TB    : bucket + mask + token-major K/V (zero-copy: qkv writes K/V straight into the shared surface)
  twoproc_TB     : weight-free attention as a second procedure p0_attn inside the block program + p1_post
  qkv_tm         : p0_qkv with K/V emitted token-major [1, C, 4096] (no transpose) for offset binding
Modes: build (compile + numerics), time (run under Tools/bench/ane_lock.sh), mem (wired memory per program).
  python Tools/bench/fuse_attn_post.py build|time|mem
"""
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN = "/Volumes/Transcend/Developer/qwen-image-ane"
sys.path.insert(0, os.path.join(WT, "Tools/qimg"))
from ane import Program, SurfacePool  # noqa: E402
from mil import Fn, HEADER  # noqa: E402

PACK = os.path.join(MAIN, "models/ane_phone/dit_lut4")
OUT = os.path.join(WT, "out/progs")
os.makedirs(OUT, exist_ok=True)
C, NH, HD, H, F = 128, 32, 128, 4096, 12288
L, LP, S = 80, 256, 3060
SP = (S + C - 1) // C * C
T = L + S          # exact keys (3140)
TB = LP + SP       # bucket keys (3328): text slots padded to Lp, image rows padded to whole chunks
NCH = SP // C
NEG = -10000.0
BIN = os.path.join(PACK, "dit_b00.bin")
man = json.load(open(os.path.join(PACK, "manifest.json")))
SRC = open(os.path.join(PACK, "dit_b00.mil")).read()


def fn_text(src, name):
    i = src.index(f"    func {name}<ios18>")
    j = src.index("    } -> (", i)
    return src[i:src.index("\n", j) + 1]


def weight_decls(names):
    out = []
    for line in fn_text(SRC, "p1_post").splitlines():
        m = re.match(r"\s*tensor<[^>]*>\s+(\w+)\s*=", line)
        if m and m.group(1) in names and "BLOBFILE" in line:
            out.append(line.strip())
    assert len(out) == len(names), names
    return out


class WD:
    def __init__(self, decl):
        self.decl = decl


def attn_body(fn, Tk, mask, tm):
    q, k, v = "a_q", "b_k", "c_v"
    if tm:
        k = fn.transpose(fn.reshape(k, [1, Tk, NH, HD]), [0, 2, 1, 3], [1, NH, Tk, HD])
        v = fn.transpose(fn.reshape(v, [1, Tk, NH, HD]), [0, 2, 1, 3], [1, NH, Tk, HD])
    sc = fn.matmul(q, k, [1, NH, C, Tk], ty_=True)
    if mask:
        sc = fn.add(sc, "j_mask", [1, NH, C, Tk])
    o = fn.matmul(fn.softmax(sc, [1, NH, C, Tk]), v, [1, NH, C, HD])
    return fn.transpose(o, [0, 2, 1, 3], [1, C, NH, HD])


def post_body(fn, x, o):
    o = fn.mul(fn.linear(o, "wo", [1, C, H]), "g_g1", [1, C, H])
    x1 = fn.add(x, o, [1, C, H])
    xm = fn.mul(fn.layer_norm(x1, [-1], 1e-6, [1, C, H]), "h_s2", [1, C, H])
    gt = fn.linear(xm, "wg", [1, C, F])
    up = fn.linear(xm, "wu", [1, C, F])
    m = fn.mul(fn.linear(fn.mul(fn.silu(gt, [1, C, F]), up, [1, C, F]), "wd", [1, C, H]), "i_g2", [1, C, H])
    fn.add(x1, m, [1, C, H], name="o_x")
    fn.output("o_x")


def kv_shape(Tk, tm):
    return [1, Tk, H] if tm else [1, NH, Tk, HD]


def attn_ins(Tk, mask, tm):
    ins = [("a_q", [1, NH, C, HD]), ("b_k", kv_shape(Tk, tm)), ("c_v", kv_shape(Tk, tm))]
    return ins + ([("j_mask", [1, 1, 1, Tk])] if mask else [])


def entry(name, fns, procs, weights):
    open(os.path.join(OUT, name + ".mil"), "w").write(HEADER + "".join(fns) + "}\n")
    return {"name": name, "mil": name + ".mil", "bin": BIN if weights else None, "procs": procs}


def p(name, ins, outs):
    return {"name": name, "inputs": [list(x) for x in ins], "outputs": [list(x) for x in outs]}


def mk_attn(name, Tk, mask, tm):
    ins = attn_ins(Tk, mask, tm)
    fn = Fn("p0_attn", ins, WD([]))
    fn.reshape(attn_body(fn, Tk, mask, tm), [1, C, H], name="o_o")
    fn.output("o_o")
    return entry(name, [fn.text()], [p("p0_attn", ins, [("o_o", [1, C, H])])], False)


POST_X = [("g_g1", [1, 1, H]), ("h_s2", [1, 1, H]), ("i_g2", [1, 1, H])]


def mk_fused(name, Tk, mask, tm):
    a = attn_ins(Tk, mask, tm)
    ins = a[:3] + [("d_x", [1, C, H])] + POST_X + a[3:]
    fn = Fn("p0_fused", ins, WD(weight_decls(["wo", "wg", "wu", "wd"])))
    o = fn.reshape(attn_body(fn, Tk, mask, tm), [1, C, H])
    post_body(fn, "d_x", o)
    return entry(name, [fn.text()], [p("p0_fused", ins, [("o_x", [1, C, H])])], True)


def mk_twoproc(name, Tk):
    ins = attn_ins(Tk, True, False)
    fn = Fn("p0_attn", ins, WD([]))
    fn.reshape(attn_body(fn, Tk, True, False), [1, C, H], name="o_o")
    fn.output("o_o")
    pe = man["programs"]["dit_b00"]["procs"][1]
    return entry(name, [fn.text(), fn_text(SRC, "p1_post")],
                 [p("p0_attn", ins, [("o_o", [1, C, H])]), pe], True)


def mk_qkv_tm(name):
    t = fn_text(SRC, "p0_qkv")
    for o in ("o0_k", "o1_v"):
        m = re.search(rf"        tensor<fp16, \[1, 32, 128, 128\]> {o} = transpose\(perm = (\w+), x = (\w+)\)\[name = string\(\"{o}\"\)\];", t)
        t = t.replace(m.group(0), f'        tensor<int32, [3]> sh_{o} = const()[name = string("sh_{o}"), val = tensor<int32, [3]>([1, {C}, {H}])];\n'
                                  f'        tensor<fp16, [1, {C}, {H}]> {o} = reshape(shape = sh_{o}, x = {m.group(2)})[name = string("{o}")];')
    pe = dict(man["programs"]["dit_b00"]["procs"][0])
    pe = {"name": "p0_qkv", "inputs": pe["inputs"],
          "outputs": [["o0_k", [1, C, H]], ["o1_v", [1, C, H]], ["o2_q", [1, NH, C, HD]]]}
    return entry(name, [t], [pe], True)


def entries():
    return {
        "attn_exact": mk_attn("fap_attn_exact", T, False, False),
        "attn_nm_TB": mk_attn(f"fap_attn_nm_{TB}", TB, False, False),
        "attn_mask_TB": mk_attn(f"fap_attn_mask_{TB}", TB, True, False),
        "attn_tm_TB": mk_attn(f"fap_attn_tm_{TB}", TB, True, True),
        "fused_exact": mk_fused("fap_fused_exact", T, False, False),
        "fused_mask_TB": mk_fused(f"fap_fused_mask_{TB}", TB, True, False),
        "fused_tm_TB": mk_fused(f"fap_fused_tm_{TB}", TB, True, True),
        "twoproc_TB": mk_twoproc(f"fap_twoproc_{TB}", TB),
        "qkv_tm": mk_qkv_tm("fap_qkv_tm"),
    }


def entries2():
    """bucket-length / mask-cost sweep of the fused procedure (timing only except where a mask is present)."""
    E = {f"fused_nm_{TB}": mk_fused(f"fap_fused_nm_{TB}", TB, False, False)}
    for tb in (3200, 3264, 3456, 3584):
        E[f"fused_mask_{tb}"] = mk_fused(f"fap_fused_mask_{tb}", tb, True, False)
    E["fused_nm_3200"] = mk_fused("fap_fused_nm_3200", 3200, False, False)
    E["fused_mask_3140"] = mk_fused("fap_fused_mask_3140", T, True, False)
    return E


def run_mem2():
    """Does every resident fused program wire its own scratch? Load 4 distinct fused programs together."""
    E = entries2()
    keep = []
    for k in ("fused_mask_3200", "fused_mask_3264", "fused_mask_3456", "fused_mask_3584"):
        w0 = wired(); pr = Program(E[k], OUT); w1 = wired(); pr.eval("p0_fused"); w2 = wired(); keep.append(pr)
        print(f"{k}: load +{w1 - w0:.0f} MB, first eval +{w2 - w1:.0f} MB (programs resident: {len(keep)})", flush=True)


def load(e):
    t0 = time.time()
    pr = Program(e, OUT)
    print(f"  {e['name']}: {'cached' if pr.cached else 'compiled'} in {time.time() - t0:.1f}s", flush=True)
    return pr


def base_block():
    e = dict(man["programs"]["dit_b00"])
    pr = Program(e, PACK)
    mod = np.fromfile(os.path.join(PACK, "mod_table.f32"), np.float32).reshape(-1, 4 * H)[1]
    pr.set("p0_qkv", "f_s1", 1 + mod[:H])
    return pr, mod


def set_post(pr, proc, mod):
    pr.set(proc, "g_g1", np.tanh(mod[H:2 * H]))
    pr.set(proc, "h_s2", 1 + mod[2 * H:3 * H])
    pr.set(proc, "i_g2", np.tanh(mod[3 * H:]))


def cos_sin(rng, n):
    a = rng.uniform(0, 2 * np.pi, (n, 64))
    c = np.concatenate([np.cos(a), np.cos(a)], 1).astype(np.float16)
    s = np.concatenate([np.sin(a), np.sin(a)], 1).astype(np.float16)
    return c, s


def make_data(base):
    """Realistic q/k/v from the real p0_qkv of block 0 on random residual rows."""
    rng = np.random.default_rng(0)
    xt = rng.normal(0, 1, (C, H)).astype(np.float16)
    x = rng.normal(0, 1, (SP, H)).astype(np.float16)
    ct, st = cos_sin(rng, C)
    ci, si = cos_sin(rng, SP)

    def qkv(xc, c, s):
        base.set("p0_qkv", "a_x", xc.reshape(1, C, H)); base.set("p0_qkv", "d_cos", c.reshape(1, C, 1, HD))
        base.set("p0_qkv", "e_sin", s.reshape(1, C, 1, HD)); base.eval("p0_qkv")
        return [base["p0_qkv", n][0].copy() for n in ("o0_k", "o1_v", "o2_q")]
    kt, vt, _ = qkv(xt, ct, st)
    K = np.zeros((NH, SP, HD), np.float16); V = K.copy(); Q = np.zeros((NCH, NH, C, HD), np.float16)
    for c in range(NCH):
        k, v, q = qkv(x[c * C:(c + 1) * C], ci[c * C:(c + 1) * C], si[c * C:(c + 1) * C])
        K[:, c * C:(c + 1) * C] = k; V[:, c * C:(c + 1) * C] = v; Q[c] = q
    return dict(xt=xt, x=x, ct=ct, st=st, ci=ci, si=si, kt=kt[:, :L], vt=vt[:, :L], K=K, V=V, Q=Q)


def kv_exact(d):
    return (np.concatenate([d["kt"], d["K"][:, :S]], 1), np.concatenate([d["vt"], d["V"][:, :S]], 1))


def kv_bucket(d, rng):
    """[Lp text slots | Sp image rows]; unused slots hold garbage to prove the mask works."""
    K = rng.normal(0, 3, (NH, TB, HD)).astype(np.float16); V = rng.normal(0, 3, (NH, TB, HD)).astype(np.float16)
    K[:, :L] = d["kt"]; V[:, :L] = d["vt"]
    K[:, LP:LP + S] = d["K"][:, :S]; V[:, LP:LP + S] = d["V"][:, :S]
    m = np.full(TB, NEG, np.float16); m[:L] = 0; m[LP:LP + S] = 0
    return K, V, m


def cmp(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    return f"cos {np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b):.6f} maxabs {np.abs(a - b).max():.4g} (ref max {np.abs(b).max():.4g})"


def to_tm(kv):  # [NH, Tk, HD] -> [1, Tk, H]
    return kv.transpose(1, 0, 2).reshape(1, -1, H)


def run_build():
    E = entries()
    base, mod = base_block()
    set_post(base, "p1_post", mod)
    d = make_data(base)
    np.savez(os.path.join(WT, "out/data.npz"), **d)
    P = {k: load(e) for k, e in E.items()}
    rng = np.random.default_rng(1)
    Ke, Ve = kv_exact(d)
    Kb, Vb, mb = kv_bucket(d, rng)
    # reference: engine path (attention T exact -> copy -> p1_post)
    a = P["attn_exact"]; a.set("p0_attn", "b_k", Ke[None]); a.set("p0_attn", "c_v", Ve[None])
    ref = np.zeros((SP, H), np.float16); att = np.zeros((NCH, C, H), np.float16)
    for c in range(NCH):
        a.set("p0_attn", "a_q", d["Q"][c][None]); a.eval("p0_attn"); att[c] = a["p0_attn", "o_o"][0]
        base.set("p1_post", "a_x", d["x"][c * C:(c + 1) * C][None]); base.set("p1_post", "b_o", att[c][None])
        base.eval("p1_post"); ref[c * C:(c + 1) * C] = base["p1_post", "o_x"][0]
    # fp32 attention reference for chunk 3 (context for fp16 error)
    q = d["Q"][3].astype(np.float32); s = q @ Ke.astype(np.float32).transpose(0, 2, 1)
    s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
    o32 = (s @ Ve.astype(np.float32)).transpose(1, 0, 2).reshape(C, H)
    print("attn_exact (ANE fp16) vs fp32 numpy, chunk 3:", cmp(att[3], o32))
    res = {}
    for k in ("attn_nm_TB", "attn_mask_TB", "attn_tm_TB"):
        pr = P[k]; tm = "tm" in k
        pr.set("p0_attn", "b_k", to_tm(Kb) if tm else Kb[None]); pr.set("p0_attn", "c_v", to_tm(Vb) if tm else Vb[None])
        if "nm" not in k:
            pr.set("p0_attn", "j_mask", mb.reshape(1, 1, 1, TB))
        o = np.zeros_like(att)
        for c in range(NCH):
            pr.set("p0_attn", "a_q", d["Q"][c][None]); pr.eval("p0_attn"); o[c] = pr["p0_attn", "o_o"][0]
        print(f"{k:14s} attention vs attn_exact: {cmp(o, att)}" + ("  (no mask: expected wrong)" if "nm" in k else ""))
    for k in ("fused_exact", "fused_mask_TB", "fused_tm_TB"):
        pr = P[k]; set_post(pr, "p0_fused", mod); tm = "tm" in k
        if k == "fused_exact":
            pr.set("p0_fused", "b_k", Ke[None]); pr.set("p0_fused", "c_v", Ve[None])
        else:
            pr.set("p0_fused", "b_k", to_tm(Kb) if tm else Kb[None]); pr.set("p0_fused", "c_v", to_tm(Vb) if tm else Vb[None])
            pr.set("p0_fused", "j_mask", mb.reshape(1, 1, 1, TB))
        o = np.zeros_like(ref)
        for c in range(NCH):
            pr.set("p0_fused", "a_q", d["Q"][c][None]); pr.set("p0_fused", "d_x", d["x"][c * C:(c + 1) * C][None])
            pr.eval("p0_fused"); o[c * C:(c + 1) * C] = pr["p0_fused", "o_x"][0]
        res[k] = o
        print(f"{k:14s} block output vs baseline: {cmp(o, ref)}  (delta x: {cmp(o - d['x'], ref - d['x'])})")
    pr = P["twoproc_TB"]; set_post(pr, "p1_post", mod)
    pool = SurfacePool(); pr.bind(pool, "p0_attn", "o_o", key="ao"); pr.bind(pool, "p1_post", "b_o", key="ao")
    pr.set("p0_attn", "b_k", Kb[None]); pr.set("p0_attn", "c_v", Vb[None]); pr.set("p0_attn", "j_mask", mb.reshape(1, 1, 1, TB))
    o = np.zeros_like(ref)
    for c in range(NCH):
        pr.set("p0_attn", "a_q", d["Q"][c][None]); pr.eval("p0_attn")
        pr.set("p1_post", "a_x", d["x"][c * C:(c + 1) * C][None]); pr.eval("p1_post"); o[c * C:(c + 1) * C] = pr["p1_post", "o_x"][0]
    print(f"twoproc_TB     block output vs baseline: {cmp(o, ref)}")
    # (c) zero-copy pipeline: qkv_tm writes K/V/Q straight into shared surfaces at chunk offsets, fused_tm reads them
    o = zero_copy_block(P["qkv_tm"], P["fused_tm_TB"], d, mod, check=True)
    print(f"zero-copy qkv_tm+fused_tm full block vs baseline: {cmp(o, ref)}  (startOffset of _ANEIOSurfaceObject is ignored by eval -> wrong)")


class ZeroCopy:
    """Whole block without CPU copies: X (residual, ping-pong), Q, K, V, cos, sin live in pool surfaces; every
    chunk's tensors are bound by byte offset and the bindings are snapshotted as per-chunk requests."""

    def __init__(self, qkv, fused, mod, kt_tm, vt_tm, mask, ci, si):
        self.qkv, self.fused = qkv, fused
        pool = self.pool = SurfacePool()
        rowH, qb = H * 2, NH * C * HD * 2
        for pr, proc, n in ((qkv, "p0_qkv", "a_x"), (qkv, "p0_qkv", "o0_k"), (qkv, "p0_qkv", "o2_q"), (qkv, "p0_qkv", "d_cos"),
                            (fused, "p0_fused", "b_k"), (fused, "p0_fused", "d_x"), (fused, "p0_fused", "a_q")):
            nb, lay = pr.layout_bytes(proc, n)
            shp = pr.slots[(proc, n)][3]
            assert nb == int(np.prod(shp)) * 2, (n, lay)  # contiguous: offsets are plain byte counts
        qkv.set("p0_qkv", "f_s1", 1 + mod[:H]); set_post(fused, "p0_fused", mod)
        Kv = fused.bind(pool, "p0_fused", "b_k", key="K"); Vv = fused.bind(pool, "p0_fused", "c_v", key="V")
        Kv[0, :L] = kt_tm[0]; Vv[0, :L] = vt_tm[0]
        fused.set("p0_fused", "j_mask", mask.reshape(1, 1, 1, TB))
        cs = pool.get("cos", SP * HD * 2)[1]; sn = pool.get("sin", SP * HD * 2)[1]
        import ctypes
        for ptr, arr in ((cs, ci), (sn, si)):
            ctypes.memmove(ptr, np.ascontiguousarray(arr).ctypes.data, arr.nbytes)
        self.qi, self.fi = [], []
        for c in range(NCH):
            xo = c * C * rowH
            qkv.bind_offset(pool, "p0_qkv", "a_x", "X0", SP * rowH, xo)
            qkv.bind_offset(pool, "p0_qkv", "d_cos", "cos", SP * HD * 2, c * C * HD * 2)
            qkv.bind_offset(pool, "p0_qkv", "e_sin", "sin", SP * HD * 2, c * C * HD * 2)
            qkv.bind_offset(pool, "p0_qkv", "o0_k", "K", TB * rowH, (LP + c * C) * rowH)
            qkv.bind_offset(pool, "p0_qkv", "o1_v", "V", TB * rowH, (LP + c * C) * rowH)
            qkv.bind_offset(pool, "p0_qkv", "o2_q", "Q", NCH * qb, c * qb)
            self.qi.append(qkv.snapshot("p0_qkv"))
            fused.bind_offset(pool, "p0_fused", "a_q", "Q", NCH * qb, c * qb)
            fused.bind_offset(pool, "p0_fused", "d_x", "X0", SP * rowH, xo)
            fused.bind_offset(pool, "p0_fused", "o_x", "X1", SP * rowH, xo)
            self.fi.append(fused.snapshot("p0_fused"))
        self.X0 = np.ctypeslib.as_array(ctypes.cast(pool.get("X0", 0)[1], ctypes.POINTER(ctypes.c_uint16)), shape=(SP * H,)).view(np.float16).reshape(SP, H)
        self.X1 = np.ctypeslib.as_array(ctypes.cast(pool.get("X1", 0)[1], ctypes.POINTER(ctypes.c_uint16)), shape=(SP * H,)).view(np.float16).reshape(SP, H)

    def block(self):
        for c in range(NCH):
            self.qkv.eval_snapshot("p0_qkv", self.qi[c])
        for c in range(NCH):
            self.fused.eval_snapshot("p0_fused", self.fi[c])


def zero_copy_block(qkv, fused, d, mod, check=False):
    m = np.full(TB, NEG, np.float16); m[:L] = 0; m[LP:LP + S] = 0
    z = ZeroCopy(qkv, fused, mod, to_tm(d["kt"]), to_tm(d["vt"]), m, d["ci"], d["si"])
    z.X0[...] = d["x"]
    z.block()
    return z.X1.copy()


def wired():
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    for ln in vm.splitlines():
        if ln.startswith("Pages wired down"):
            return int(ln.split(":")[1].strip().rstrip(".")) * 16384 / 1e6


def run_mem():
    E = entries()
    E["pack_block"] = dict(man["programs"]["dit_b00"])
    for k in ("attn_exact", "attn_mask_TB", "pack_block", "fused_exact", "fused_mask_TB", "fused_tm_TB", "twoproc_TB", "qkv_tm"):
        e = E[k]
        for rep in range(2):
            w0 = wired(); pr = Program(e, PACK if k == "pack_block" else OUT); w1 = wired()
            for pp in e["procs"]:
                pr.eval(pp["name"])
            w2 = wired()
            print(f"{k:14s} rep {rep}: load +{w1 - w0:6.0f} MB, first eval +{w2 - w1:6.0f} MB", flush=True)
            pr.close(); del pr; time.sleep(1.5)


def run_time(reps=5):
    E = entries()
    base, mod = base_block(); set_post(base, "p1_post", mod)
    d = dict(np.load(os.path.join(WT, "out/data.npz")))
    P = {k: Program(e, OUT) for k, e in E.items()}
    for k in ("fused_exact", "fused_mask_TB", "fused_tm_TB"):
        set_post(P[k], "p0_fused", mod)
    set_post(P["twoproc_TB"], "p1_post", mod)
    rng = np.random.default_rng(1)
    Ke, Ve = kv_exact(d); Kb, Vb, mb = kv_bucket(d, rng)
    for k, pr in P.items():
        if k.startswith("attn") or k.startswith("fused") or k.startswith("twoproc"):
            proc = "p0_fused" if k.startswith("fused") else "p0_attn"
            tm = "tm" in k
            if "exact" in k:
                pr.set(proc, "b_k", Ke[None]); pr.set(proc, "c_v", Ve[None])
            else:
                pr.set(proc, "b_k", to_tm(Kb) if tm else Kb[None]); pr.set(proc, "c_v", to_tm(Vb) if tm else Vb[None])
                if "nm" not in k:
                    pr.set(proc, "j_mask", mb.reshape(1, 1, 1, TB))
    X = d["x"].copy(); Q = d["Q"]
    a, post = P["attn_exact"], base

    def t_loop(body):
        best = 1e9
        for _ in range(reps):
            t0 = time.perf_counter()
            for c in range(NCH):
                body(c)
            best = min(best, time.perf_counter() - t0)
        return best * 1e3

    R = {}
    for k in ("attn_exact", "attn_nm_TB", "attn_mask_TB", "attn_tm_TB"):
        R[k + " (eval)"] = t_loop(lambda c, pr=P[k]: pr.eval("p0_attn"))
    R["post (eval)"] = t_loop(lambda c: post.eval("p1_post"))
    R["attn_exact+post (eval)"] = t_loop(lambda c: (a.eval("p0_attn"), post.eval("p1_post")))

    def base_copy(c):
        a["p0_attn", "a_q"][...] = Q[c]; a.eval("p0_attn")
        post["p1_post", "a_x"][0] = X[c * C:(c + 1) * C]; post["p1_post", "b_o"][...] = a["p0_attn", "o_o"]
        post.eval("p1_post"); X[c * C:(c + 1) * C] = post["p1_post", "o_x"][0]
    R["baseline attn+copy+post (copies)"] = t_loop(base_copy)
    for k in ("fused_exact", "fused_mask_TB", "fused_tm_TB"):
        pr = P[k]
        R[k + " (eval)"] = t_loop(lambda c, pr=pr: pr.eval("p0_fused"))

        def fc(c, pr=pr):
            pr["p0_fused", "a_q"][...] = Q[c]; pr["p0_fused", "d_x"][0] = X[c * C:(c + 1) * C]
            pr.eval("p0_fused"); X[c * C:(c + 1) * C] = pr["p0_fused", "o_x"][0]
        R[k + " (copies)"] = t_loop(fc)
    tp = P["twoproc_TB"]; pool = SurfacePool()
    tp.bind(pool, "p0_attn", "o_o", key="ao"); tp.bind(pool, "p1_post", "b_o", key="ao")
    R["twoproc_TB (eval)"] = t_loop(lambda c: (tp.eval("p0_attn"), tp.eval("p1_post")))

    def tpc(c):
        tp["p0_attn", "a_q"][...] = Q[c]; tp.eval("p0_attn"); tp["p1_post", "a_x"][0] = X[c * C:(c + 1) * C]
        tp.eval("p1_post"); X[c * C:(c + 1) * C] = tp["p1_post", "o_x"][0]
    R["twoproc_TB (copies, o bound)"] = t_loop(tpc)
    # separate programs, attention output surface bound straight into p1_post (no fusion, no o copy)
    pool2 = SurfacePool(); a.bind(pool2, "p0_attn", "o_o", key="ao"); post.bind(pool2, "p1_post", "b_o", key="ao")

    def sbc(c):
        a["p0_attn", "a_q"][...] = Q[c]; a.eval("p0_attn"); post["p1_post", "a_x"][0] = X[c * C:(c + 1) * C]
        post.eval("p1_post"); X[c * C:(c + 1) * C] = post["p1_post", "o_x"][0]
    R["sep progs, o bound (copies)"] = t_loop(sbc)
    # full block: engine-like baseline (qkv + K/V/q memcpy + attn + post) vs zero-copy qkv_tm + fused_tm
    Kf, Vf = a["p0_attn", "b_k"], a["p0_attn", "c_v"]

    def full_base():
        qs = np.zeros((NCH, NH, C, HD), np.float16)
        for c in range(NCH):
            base["p0_qkv", "a_x"][0] = X[c * C:(c + 1) * C]
            base["p0_qkv", "d_cos"][...] = d["ci"][c * C:(c + 1) * C].reshape(1, C, 1, HD)
            base["p0_qkv", "e_sin"][...] = d["si"][c * C:(c + 1) * C].reshape(1, C, 1, HD)
            base.eval("p0_qkv")
            nr = min(C, S - c * C)
            Kf[0, :, L + c * C:L + c * C + nr] = base["p0_qkv", "o0_k"][0, :, :nr]
            Vf[0, :, L + c * C:L + c * C + nr] = base["p0_qkv", "o1_v"][0, :, :nr]
            qs[c] = base["p0_qkv", "o2_q"][0]
        for c in range(NCH):
            a["p0_attn", "a_q"][...] = qs[c]; a.eval("p0_attn")
            post["p1_post", "a_x"][0] = X[c * C:(c + 1) * C]
            post.eval("p1_post"); X[c * C:(c + 1) * C] = post["p1_post", "o_x"][0]
    best = 1e9
    for _ in range(reps):
        X[...] = d["x"]; t0 = time.perf_counter(); full_base(); best = min(best, time.perf_counter() - t0)
    R["FULL block baseline (qkv+attn+post, copies, o bound)"] = best * 1e3
    def full_fused(pr, k0):
        Kx, Vx = pr["p0_fused", "b_k"], pr["p0_fused", "c_v"]
        qs = np.zeros((NCH, NH, C, HD), np.float16)
        for c in range(NCH):
            base["p0_qkv", "a_x"][0] = X[c * C:(c + 1) * C]
            base["p0_qkv", "d_cos"][...] = d["ci"][c * C:(c + 1) * C].reshape(1, C, 1, HD)
            base["p0_qkv", "e_sin"][...] = d["si"][c * C:(c + 1) * C].reshape(1, C, 1, HD)
            base.eval("p0_qkv")
            nr = min(C, S - c * C)
            Kx[0, :, k0 + c * C:k0 + c * C + nr] = base["p0_qkv", "o0_k"][0, :, :nr]
            Vx[0, :, k0 + c * C:k0 + c * C + nr] = base["p0_qkv", "o1_v"][0, :, :nr]
            qs[c] = base["p0_qkv", "o2_q"][0]
        for c in range(NCH):
            pr["p0_fused", "a_q"][...] = qs[c]; pr["p0_fused", "d_x"][0] = X[c * C:(c + 1) * C]
            pr.eval("p0_fused"); X[c * C:(c + 1) * C] = pr["p0_fused", "o_x"][0]
    for k, k0 in (("fused_exact", L), ("fused_mask_TB", LP)):
        best = 1e9
        for _ in range(reps):
            X[...] = d["x"]; t0 = time.perf_counter(); full_fused(P[k], k0); best = min(best, time.perf_counter() - t0)
        R[f"FULL block qkv + {k} (copies)"] = best * 1e3
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        for c in range(NCH):
            P["qkv_tm"].eval("p0_qkv")
        best = min(best, time.perf_counter() - t0)
    R["  qkv_tm only (eval)"] = best * 1e3
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        for c in range(NCH):
            base.eval("p0_qkv")
        best = min(best, time.perf_counter() - t0)
    R["  pack p0_qkv only (eval)"] = best * 1e3
    for k, v in R.items():
        print(f"{k:55s} {v:7.1f} ms / block (24 chunks)  -> x32 {v * 32 / 1e3:5.2f} s/step")


def run_time2(reps=5):
    """Bucket sweep + the integrated path qkv_tm (token-major K/V, one contiguous memcpy per chunk) + fused_tm."""
    E = entries2()
    base, mod = base_block(); set_post(base, "p1_post", mod)
    d = dict(np.load(os.path.join(WT, "out/data.npz")))
    R = {}
    P = {k: Program(e, OUT) for k, e in E.items()}
    for k, pr in P.items():
        set_post(pr, "p0_fused", mod)
        tb = pr.slots[("p0_fused", "b_k")][3][2]
        K = np.zeros((1, NH, tb, HD), np.float16); K[0, :, :L] = d["kt"]; K[0, :, L:L + S] = d["K"][:, :S]
        V = np.zeros((1, NH, tb, HD), np.float16); V[0, :, :L] = d["vt"]; V[0, :, L:L + S] = d["V"][:, :S]
        pr.set("p0_fused", "b_k", K); pr.set("p0_fused", "c_v", V)
        if ("p0_fused", "j_mask") in pr.slots:
            m = np.full(tb, NEG, np.float16); m[:T] = 0; pr.set("p0_fused", "j_mask", m.reshape(1, 1, 1, tb))
        best = 1e9
        for _ in range(reps):
            t0 = time.perf_counter()
            for c in range(NCH):
                pr.eval("p0_fused")
            best = min(best, time.perf_counter() - t0)
        R[k + " (eval)"] = best * 1e3
        pr.close()
    E1 = entries()
    a = Program(E1["attn_exact"], OUT); best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        for c in range(NCH):
            a.eval("p0_attn"); base.eval("p1_post")
        best = min(best, time.perf_counter() - t0)
    R["baseline attn_exact + post (eval)"] = best * 1e3
    a.close()
    # integrated path: qkv_tm -> contiguous K/V copy into the shared token-major bucket -> fused_tm (copies of x/q)
    qkv, fu = Program(E1["qkv_tm"], OUT), Program(E1["fused_tm_TB"], OUT)
    qkv.set("p0_qkv", "f_s1", 1 + mod[:H]); set_post(fu, "p0_fused", mod)
    m = np.full(TB, NEG, np.float16); m[:L] = 0; m[LP:LP + S] = 0; fu.set("p0_fused", "j_mask", m.reshape(1, 1, 1, TB))
    Kt, Vt = fu["p0_fused", "b_k"], fu["p0_fused", "c_v"]
    Kt[0, :L] = to_tm(d["kt"])[0]; Vt[0, :L] = to_tm(d["vt"])[0]
    X = d["x"].copy()

    def full():
        qs = np.zeros((NCH, NH, C, HD), np.float16)
        for c in range(NCH):
            qkv["p0_qkv", "a_x"][0] = X[c * C:(c + 1) * C]
            qkv["p0_qkv", "d_cos"][...] = d["ci"][c * C:(c + 1) * C].reshape(1, C, 1, HD)
            qkv["p0_qkv", "e_sin"][...] = d["si"][c * C:(c + 1) * C].reshape(1, C, 1, HD)
            qkv.eval("p0_qkv")
            Kt[0, LP + c * C:LP + (c + 1) * C] = qkv["p0_qkv", "o0_k"][0]
            Vt[0, LP + c * C:LP + (c + 1) * C] = qkv["p0_qkv", "o1_v"][0]
            qs[c] = qkv["p0_qkv", "o2_q"][0]
        for c in range(NCH):
            fu["p0_fused", "a_q"][...] = qs[c]; fu["p0_fused", "d_x"][0] = X[c * C:(c + 1) * C]
            fu.eval("p0_fused"); X[c * C:(c + 1) * C] = fu["p0_fused", "o_x"][0]
    best = 1e9
    for _ in range(reps):
        X[...] = d["x"]; t0 = time.perf_counter(); full(); best = min(best, time.perf_counter() - t0)
    R["FULL block qkv_tm + fused_tm_TB (copies)"] = best * 1e3
    np.save(os.path.join(WT, "out/full_tm_out.npy"), X)
    for k, v in R.items():
        print(f"{k:55s} {v:7.1f} ms / block (24 chunks)  -> x32 {v * 32 / 1e3:5.2f} s/step")


def run_check2():
    """compile entries2, check the masked buckets + qkv_tm numerics."""
    E = entries2()
    for k, e in E.items():
        load(e).close()
    base, mod = base_block(); set_post(base, "p1_post", mod)
    d = dict(np.load(os.path.join(WT, "out/data.npz")))
    qkv = Program(entries()["qkv_tm"], OUT); qkv.set("p0_qkv", "f_s1", 1 + mod[:H])
    for c in (0, 7):
        qkv.set("p0_qkv", "a_x", d["x"][c * C:(c + 1) * C][None])
        qkv.set("p0_qkv", "d_cos", d["ci"][c * C:(c + 1) * C].reshape(1, C, 1, HD))
        qkv.set("p0_qkv", "e_sin", d["si"][c * C:(c + 1) * C].reshape(1, C, 1, HD)); qkv.eval("p0_qkv")
        print(f"qkv_tm chunk {c}: K {cmp(qkv['p0_qkv', 'o0_k'][0], to_tm(d['K'][:, c * C:(c + 1) * C])[0])}  "
              f"V {cmp(qkv['p0_qkv', 'o1_v'][0], to_tm(d['V'][:, c * C:(c + 1) * C])[0])}  Q {cmp(qkv['p0_qkv', 'o2_q'][0], d['Q'][c])}")


def run_time4(rounds=8):
    """Interleaved rounds (noise check): baseline attn_exact+p1_post vs fused variants, eval only."""
    E, E2 = entries(), entries2()
    base, mod = base_block(); set_post(base, "p1_post", mod)
    d = dict(np.load(os.path.join(WT, "out/data.npz")))
    a = Program(E["attn_exact"], OUT); Ke, Ve = kv_exact(d); a.set("p0_attn", "b_k", Ke[None]); a.set("p0_attn", "c_v", Ve[None])
    a.set("p0_attn", "a_q", d["Q"][0][None])
    V = {"fused_mask_3328": Program(E["fused_mask_TB"], OUT), "fused_mask_3200": Program(E2["fused_mask_3200"], OUT),
         "fused_nm_3328": Program(E2["fused_nm_3328"], OUT), "fused_exact": Program(E["fused_exact"], OUT)}
    for k, pr in V.items():
        set_post(pr, "p0_fused", mod); tb = pr.slots[("p0_fused", "b_k")][3][2]
        K = np.zeros((1, NH, tb, HD), np.float16); K[0, :, :T] = Ke
        Vv = np.zeros((1, NH, tb, HD), np.float16); Vv[0, :, :T] = Ve
        pr.set("p0_fused", "b_k", K); pr.set("p0_fused", "c_v", Vv); pr.set("p0_fused", "a_q", d["Q"][0][None])
        pr.set("p0_fused", "d_x", d["x"][:C][None])
        if ("p0_fused", "j_mask") in pr.slots:
            m = np.full(tb, NEG, np.float16); m[:T] = 0; pr.set("p0_fused", "j_mask", m.reshape(1, 1, 1, tb))
    base.set("p1_post", "a_x", d["x"][:C][None])
    runs = {"baseline": lambda: (a.eval("p0_attn"), base.eval("p1_post"))}
    for k, pr in V.items():
        runs[k] = lambda pr=pr: pr.eval("p0_fused")
    res = {k: [] for k in runs}
    for r in range(rounds):
        for k, f in runs.items():
            best = 1e9
            for _ in range(3):
                t0 = time.perf_counter()
                for c in range(NCH):
                    f()
                best = min(best, time.perf_counter() - t0)
            res[k].append(best * 1e3)
        print(f"round {r}: " + "  ".join(f"{k} {v[-1]:.1f}" for k, v in res.items()), flush=True)
    for k, v in res.items():
        print(f"{k:18s} median {np.median(v):6.1f}  min {min(v):6.1f}  max {max(v):6.1f} ms/block")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "build"
    {"build": run_build, "time": run_time, "mem": run_mem, "time2": run_time2, "check2": run_check2, "mem2": run_mem2, "time4": run_time4}[mode]()
