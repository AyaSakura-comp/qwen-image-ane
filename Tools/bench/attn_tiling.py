"""Attention tiling sweep for the 720p image attention (3072 queries x T=3140 keys x 32 heads x 128).

Each config builds one weight-free ANE program and times all evals needed for ONE block's full attention
(3072/C query chunks x 32/H head groups), then checks numerics against the baseline program
(C=128, 32 heads, softmax) on realistic inputs (per-head RMS-normalised q/k with the real norm weights,
1/sqrt(128) folded into q, clustered so the attention is peaky like a real image model).

  python Tools/bench/attn_tiling.py [--compile-only] [--check] cfg [cfg ...]
cfg: kind:key=val,...   kinds:
  base    C,H,T          plain matmul -> softmax -> matmul (H heads per eval)
  flash   C,H,T,KB       key axis split in KB blocks, per-block max/exp/sum/PV, exact combine
  mmonly  C,H,T          matmul -> matmul (no softmax, timing only)
  exp     C,H,T          matmul -> exp -> matmul (no normalisation, timing only)
  pad     C,H,T,TP       T keys padded to TP with an additive mask input [1,1,1,TP]
  softT   C,H,T          scores as [T,C], softmax over axis 2 (transposed layout)
  multi   C,H,T          one program, 32/H procedures, each slices its heads from shared full q/k/v surfaces
"""
import argparse, os, sys, time, tempfile
import numpy as np

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, "Tools/qimg"))
from mil import Weights, Fn, program_text  # noqa
from ane import Program, SurfacePool  # noqa

NH, HD, NQ, T0 = 32, 128, 3072, 3140
OUT = os.path.join(WT, "out")


def parse(cfg):
    kind, _, rest = cfg.partition(":")
    kv = dict(C=128, H=32, T=T0, KB=1, TP=0, A=160)
    for it in filter(None, rest.split(",")):
        k, v = it.split("=")
        kv[k] = int(v)
    return kind, kv


def splitn(fn, x, axis, sizes, shapes):
    ax = fn.int1(axis)
    ss = fn.ints(sizes)
    names = [fn._v("p") for _ in sizes]
    lhs = ", ".join(f"{_ty(s)} {n}" for n, s in zip(names, shapes))
    fn.line(f'{lhs} = split(axis = {ax}, split_sizes = {ss}, x = {x})[name = string("{names[0]}")];')
    return names


def _ty(s):
    from mil import ty
    return ty(s)


def reduce(fn, op, x, shape_out, axis=-1):
    ax = fn.ints([axis]); kd = fn.boolc(True)
    return fn.op(shape_out, f"{op}(axes = {ax}, keep_dims = {kd}, x = {x})")


def attn_body(fn, q, k, v, kind, C, H, T, KB=1, mask=None, A=160):
    """returns o [1,H,C,HD]"""
    if kind == "aug":  # v augmented to [T, A] with a ones column at HD: row sums come out of the PV matmul
        s = fn.matmul(q, k, [1, H, C, T], ty_=True)
        m = reduce(fn, "reduce_max", s, [1, H, C, 1])
        e = fn.op([1, H, C, T], f"exp(x = {fn.op([1, H, C, T], f'sub(x = {s}, y = {m})')})")
        oa = fn.matmul(e, v, [1, H, C, A])
        o, L, _ = splitn(fn, oa, 3, [HD, 1, A - HD - 1], [[1, H, C, HD], [1, H, C, 1], [1, H, C, A - HD - 1]])
        return fn.op([1, H, C, HD], f"real_div(x = {o}, y = {L})")
    if kind == "flashmm" and KB > 1:
        tb = [T // KB + (1 if i < T % KB else 0) for i in range(KB)]
        ks = splitn(fn, k, 2, tb, [[1, H, t, HD] for t in tb])
        vs = splitn(fn, v, 2, tb, [[1, H, t, HD] for t in tb])
        ms, ls, os_ = [], [], []
        for i, t in enumerate(tb):
            s = fn.matmul(q, ks[i], [1, H, C, t], ty_=True)
            m = reduce(fn, "reduce_max", s, [1, H, C, 1])
            e = fn.op([1, H, C, t], f"exp(x = {fn.op([1, H, C, t], f'sub(x = {s}, y = {m})')})")
            ones = fn.op([1, H, t, 1], f"fill(shape = {fn.ints([1, H, t, 1])}, value = {fn.scalar(1.0)})")
            ls.append(fn.matmul(e, ones, [1, H, C, 1]))
            os_.append(fn.matmul(e, vs[i], [1, H, C, HD]))
            ms.append(m)
        mc = fn.concat(ms, 3, [1, H, C, KB])
        M = reduce(fn, "reduce_max", mc, [1, H, C, 1])
        w = fn.op([1, H, C, KB], f"exp(x = {fn.op([1, H, C, KB], f'sub(x = {mc}, y = {M})')})")
        lc = fn.concat(ls, 3, [1, H, C, KB])
        L = reduce(fn, "reduce_sum", fn.mul(w, lc, [1, H, C, KB]), [1, H, C, 1])
        wsp = splitn(fn, w, 3, [1] * KB, [[1, H, C, 1]] * KB)
        acc = fn.mul(os_[0], wsp[0], [1, H, C, HD])
        for i in range(1, KB):
            acc = fn.add(acc, fn.mul(os_[i], wsp[i], [1, H, C, HD]), [1, H, C, HD])
        return fn.op([1, H, C, HD], f"real_div(x = {acc}, y = {L})")
    if kind == "softT":
        st = fn.matmul(k, q, [1, H, T, C], ty_=True)
        st = fn.softmax(st, [1, H, T, C], axis=2)
        return fn.matmul(st, v, [1, H, C, HD], tx=True)
    if kind == "flash" and KB > 1:
        tb = [T // KB + (1 if i < T % KB else 0) for i in range(KB)]
        ks = splitn(fn, k, 2, tb, [[1, H, t, HD] for t in tb])
        vs = splitn(fn, v, 2, tb, [[1, H, t, HD] for t in tb])
        ms, ls, os_ = [], [], []
        for i, t in enumerate(tb):
            s = fn.matmul(q, ks[i], [1, H, C, t], ty_=True)
            m = reduce(fn, "reduce_max", s, [1, H, C, 1])
            e = fn.op([1, H, C, t], f"exp(x = {fn.op([1, H, C, t], f'sub(x = {s}, y = {m})')})")
            ls.append(reduce(fn, "reduce_sum", e, [1, H, C, 1]))
            os_.append(fn.matmul(e, vs[i], [1, H, C, HD]))
            ms.append(m)
        mc = fn.concat(ms, 3, [1, H, C, KB])
        M = reduce(fn, "reduce_max", mc, [1, H, C, 1])
        w = fn.op([1, H, C, KB], f"exp(x = {fn.op([1, H, C, KB], f'sub(x = {mc}, y = {M})')})")
        lc = fn.concat(ls, 3, [1, H, C, KB])
        L = reduce(fn, "reduce_sum", fn.mul(w, lc, [1, H, C, KB]), [1, H, C, 1])
        wsp = splitn(fn, w, 3, [1] * KB, [[1, H, C, 1]] * KB)
        acc = fn.mul(os_[0], wsp[0], [1, H, C, HD])
        for i in range(1, KB):
            acc = fn.add(acc, fn.mul(os_[i], wsp[i], [1, H, C, HD]), [1, H, C, HD])
        return fn.op([1, H, C, HD], f"real_div(x = {acc}, y = {L})")
    if kind == "pv":  # q input reused as [1,H,C,T] probabilities: second matmul only
        return fn.matmul(q, v, [1, H, C, HD])
    s = fn.matmul(q, k, [1, H, C, T], ty_=True)
    if kind == "qkmax":  # first matmul + row max only (tiny output)
        m = reduce(fn, "reduce_max", s, [1, H, C, 1])
        return fn.op([1, H, C, HD], f"tile(reps = {fn.ints([1, 1, 1, HD])}, x = {m})")
    if mask is not None:
        s = fn.add(s, mask, [1, H, C, T])
    if kind in ("expdiv", "manual", "manualmm", "expdivmm"):
        if kind.startswith("manual"):
            m = reduce(fn, "reduce_max", s, [1, H, C, 1])
            s = fn.op([1, H, C, T], f"sub(x = {s}, y = {m})")
        e = fn.op([1, H, C, T], f"exp(x = {s})")
        o = fn.matmul(e, v, [1, H, C, HD])
        if kind.endswith("mm"):
            ones = fn.op([1, H, T, 1], f"fill(shape = {fn.ints([1, H, T, 1])}, value = {fn.scalar(1.0)})")
            L = fn.matmul(e, ones, [1, H, C, 1])
        else:
            L = reduce(fn, "reduce_sum", e, [1, H, C, 1])
        return fn.op([1, H, C, HD], f"real_div(x = {o}, y = {L})")
    if kind == "mmonly":
        a = s
    elif kind == "exp":
        a = fn.op([1, H, C, T], f"exp(x = {s})")
    else:
        a = fn.softmax(s, [1, H, C, T])
    return fn.matmul(a, v, [1, H, C, HD])


def build(cfg, compile_tag=""):
    kind, p = parse(cfg)
    C, H, T, KB, TP = p["C"], p["H"], p["T"], p["KB"], p["TP"]
    Tk = TP if kind == "pad" else T
    d = tempfile.mkdtemp(dir=OUT)
    if kind == "multi":
        G = NH // H
        fns, procs = [], []
        for g in range(G):
            ins = [("a_q", [1, NH, C, HD]), ("b_k", [1, NH, Tk, HD]), ("c_v", [1, NH, Tk, HD])]
            fn = Fn(f"p{g:02d}_attn", ins, Weights())
            sl = lambda x, L: splitn(fn, x, 1, [h for h in [g * H, H, NH - (g + 1) * H] if h], [[1, h, L, HD] for h in [g * H, H, NH - (g + 1) * H] if h])[1 if g else 0]  # noqa
            q, k, v = sl("a_q", C), sl("b_k", Tk), sl("c_v", Tk)
            o = attn_body(fn, q, k, v, "base", C, H, Tk)
            fn.reshape(fn.transpose(o, [0, 2, 1, 3], [1, C, H, HD]), [1, C, H * HD], name="o_o"); fn.output("o_o")
            fns.append(fn)
            procs.append({"name": fn.name, "inputs": ins, "outputs": [("o_o", [1, C, H * HD])]})
        open(os.path.join(d, "a.mil"), "w").write(program_text(fns))
        return Program({"name": "a", "mil": "a.mil", "bin": None, "procs": procs}, d), kind, p
    ins = [("a_q", [1, H, C, Tk if kind == "pv" else HD]), ("b_k", [1, H, Tk, HD]), ("c_v", [1, H, Tk, p["A"] if kind == "aug" else HD])]
    if kind == "pad":
        ins.append(("d_m", [1, 1, 1, Tk]))
    if kind == "swift":  # MIL emitted by DiT.swift attentionMIL(C:T:KB:) (out/milgen: swiftc of that function + a main printing it)
        import subprocess
        open(os.path.join(d, "a.mil"), "w").write(subprocess.check_output([os.path.join(OUT, "milgen"), str(C), str(Tk), str(KB)]).decode())
        return Program({"name": "a", "mil": "a.mil", "bin": None,
                        "procs": [{"name": "p0_attn", "inputs": ins, "outputs": [("o_o", [1, C, H * HD])]}]}, d), kind, p
    fn = Fn("p0_attn", ins, Weights())
    o = attn_body(fn, "a_q", "b_k", "c_v", kind, C, H, Tk, KB, mask="d_m" if kind == "pad" else None, A=p["A"])
    fn.reshape(fn.transpose(o, [0, 2, 1, 3], [1, C, H, HD]), [1, C, H * HD], name="o_o"); fn.output("o_o")
    open(os.path.join(d, "a.mil"), "w").write(program_text([fn]))
    return Program({"name": "a", "mil": "a.mil", "bin": None,
                    "procs": [{"name": "p0_attn", "inputs": ins, "outputs": [("o_o", [1, C, H * HD])]}]}, d), kind, p


def make_data(seed=0, blk=31, clu=float(os.environ.get("CLU", "1.2"))):
    rng = np.random.default_rng(seed)
    nw = np.load(os.path.join(OUT, "normw.npz"))
    perm = np.concatenate([np.arange(0, HD, 2), np.arange(1, HD, 2)])
    wq, wk = nw[f"{blk}_norm_q"][perm], nw[f"{blk}_norm_k"][perm]
    ncl = 48
    cen = rng.standard_normal((NH, ncl, HD)).astype(np.float32)

    def rms(x):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
    gq = rng.integers(0, ncl, (NH, NQ)); gk = rng.integers(0, ncl, (NH, T0))
    hi = np.arange(NH)[:, None]
    q = rms(rng.standard_normal((NH, NQ, HD)).astype(np.float32) + clu * cen[hi, gq]) * wq / np.sqrt(HD)
    k = rms(rng.standard_normal((NH, T0, HD)).astype(np.float32) + clu * cen[hi, gk]) * wk
    v = rng.standard_normal((NH, T0, HD)).astype(np.float32) * 2.0
    return q.astype(np.float16), k.astype(np.float16), v.astype(np.float16)


def run(prog, kind, p, q, k, v, timing, reps):
    """Evaluate the whole 3072-query attention; returns (out [3072,4096] fp32, best seconds)."""
    C, H, T, TP = p["C"], p["H"], p["T"], p["TP"]
    G, NC = NH // H, NQ // C
    out = np.zeros((NQ, NH * HD), np.float32)
    if kind == "multi":
        pool = SurfacePool()
        for g in range(G):
            for n in ("a_q", "b_k", "c_v"):
                prog.bind(pool, f"p{g:02d}_attn", n, key=n)
        prog.set("p00_attn", "b_k", k[None]); prog.set("p00_attn", "c_v", v[None])
        for c in range(NC):
            prog.set("p00_attn", "a_q", q[None, :, c * C:(c + 1) * C])
            for g in range(G):
                prog.eval(f"p{g:02d}_attn")
                out[c * C:(c + 1) * C, g * H * HD:(g + 1) * H * HD] = prog[(f"p{g:02d}_attn", "o_o")][0]
        best = None
        if timing:
            prog.eval("p00_attn")
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                for c in range(NC):
                    for g in range(G):
                        prog.eval(f"p{g:02d}_attn")
                ts.append(time.perf_counter() - t0)
            best = min(ts)
        return out, best
    Tk = TP if kind == "pad" else T
    if kind == "pad":
        m = np.zeros((1, 1, 1, Tk), np.float16); m[..., T:] = -30000.0
        prog.set("p0_attn", "d_m", m)
    kk = np.zeros((H, Tk, HD), np.float16); vv = np.zeros((H, Tk, p["A"] if kind == "aug" else HD), np.float16)
    if kind == "aug":
        vv[:, :, HD] = 1.0
    for g in range(G):
        n = min(T, T0)
        kk[:, :n] = k[g * H:(g + 1) * H, :n]; vv[:, :n, :HD] = v[g * H:(g + 1) * H, :n]
        prog.set("p0_attn", "b_k", kk[None]); prog.set("p0_attn", "c_v", vv[None])
        for c in range(NC):
            if kind != "pv":
                prog.set("p0_attn", "a_q", q[None, g * H:(g + 1) * H, c * C:(c + 1) * C])
            prog.eval("p0_attn")
            out[c * C:(c + 1) * C, g * H * HD:(g + 1) * H * HD] = prog[("p0_attn", "o_o")][0]
    best = None
    if timing:
        prog.eval("p0_attn")
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            for _ in range(NC * G):
                prog.eval("p0_attn")
            ts.append(time.perf_counter() - t0)
        best = min(ts)
    return out, best


def cos(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cfgs", nargs="+")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    q = k = v = None
    ref = None
    if a.check and not a.compile_only:
        q, k, v = make_data()
        rp = os.path.join(OUT, f"ref_base_{os.environ.get('CLU', '1.2')}.npy")
        if os.path.exists(rp):
            ref = np.load(rp)
    for cfg in a.cfgs:
        try:
            prog, kind, p = build(cfg)
        except Exception as e:
            print(f"{cfg:34s} COMPILE FAIL {str(e)[:300]}", flush=True); continue
        if a.compile_only:
            print(f"{cfg:34s} compiled ({prog.seconds:.1f}s cached={prog.cached})", flush=True); prog.close(); continue
        if q is None:
            q = np.zeros((NH, NQ, HD), np.float16); k = np.zeros((NH, T0, HD), np.float16); v = k
        try:
            o, t = run(prog, kind, p, q, k, v, True, a.reps)
        except Exception as e:
            print(f"{cfg:34s} RUN FAIL {str(e)[:300]}", flush=True); prog.close(); continue
        fl = 4 * NH * NQ * p["T"] * HD
        msg = f"{cfg:34s} {t*1e3:7.1f} ms/block  {fl/t/1e12:5.2f} TFLOPS  evals={NQ//p['C']*NH//p['H']}"
        if a.check:
            if cfg == "base:C=128,H=32,T=3140" and ref is None:
                ref = o; np.save(rp, o)
            if ref is not None:
                msg += f"  cos={cos(o, ref):.6f} maxabs={np.abs(o - ref).max():.4f}"
            if not hasattr(sys.modules[__name__], "_ex"):
                # exact fp32 reference for the first 128 queries, all heads
                qq, kk_, vv_ = q[:, :128].astype(np.float32), k.astype(np.float32), v.astype(np.float32)
                s = qq @ kk_.transpose(0, 2, 1); s -= s.max(-1, keepdims=True); e = np.exp(s)
                _ex = ((e / e.sum(-1, keepdims=True)) @ vv_).transpose(1, 0, 2).reshape(128, -1)
                sys.modules[__name__]._ex = _ex
                pm = (e / e.sum(-1, keepdims=True)).max(-1)
                print(f"  [data] score max {float((qq @ kk_.transpose(0,2,1)).max()):.1f}, median top-prob {np.median(pm):.3f}", flush=True)
            msg += f"  cos32={cos(o[:128], sys.modules[__name__]._ex):.6f}"
        print(msg, flush=True)
        prog.close()
