"""attn-ops: time / check alternative MIL attention formulations (Tools/bench/attn_variants.py).
Compiles outside the lock, then takes the shared ANE bench lock (same file as ane_lock.sh) only for timing/eval.
  time : python Tools/bench/attn_ops_bench.py --variants base,kT,... [--T 3140] [--reps 5]
  check: python Tools/bench/attn_ops_bench.py --variants ... --data out/qkv_s6_b00.npz,...  (T from the data)
Timing = 24 evals (one block at 720p) per rep, best of reps, variants interleaved per rep.
"""
import argparse, fcntl, os, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attn_variants as av  # noqa

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCK = "/Volumes/Transcend/Developer/qwen-image-ane/out/.ane_bench.lock"
ap = argparse.ArgumentParser()
ap.add_argument("--variants", default=",".join(av.VARIANTS))
ap.add_argument("--T", type=int, default=3140)
ap.add_argument("--C", type=int, default=128)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--chunks", type=int, default=24)
ap.add_argument("--data", default="")
ap.add_argument("--check_chunks", default="0,7,15,23")
a = ap.parse_args()
vs = a.variants.split(",")
C = a.C
d = tempfile.mkdtemp(dir=os.path.join(WT, "out"))


def compile_all(T):
    progs = {}
    for v in vs:
        t0 = time.time()
        try:
            progs[v] = av.build(v, C, T, d)
            print(f"  compiled {v:18s} T={T} in {time.time() - t0:5.1f}s", flush=True)
        except Exception as e:
            print(f"  {v:18s} COMPILE FAIL: {str(e)[:300]}", flush=True)
    return progs


def lock():
    f = open(LOCK, "w"); t0 = time.time()
    fcntl.flock(f, fcntl.LOCK_EX)
    if time.time() - t0 > 1:
        print(f"[lock] waited {time.time() - t0:.0f}s", flush=True)
    return f


if not a.data:
    T = a.T
    progs = compile_all(T)
    rng = np.random.default_rng(0)
    def rms(x): return x / np.sqrt((x.astype(np.float32) ** 2).mean(-1, keepdims=True))
    q = (rms(rng.standard_normal((32, C, 128))) * 0.18 / np.sqrt(128) * 11.3).astype(np.float16)
    k = (rms(rng.standard_normal((32, T, 128))) * 1.8).astype(np.float16)
    v = rng.standard_normal((32, T, 128)).astype(np.float16)
    for p in progs.values():
        av.feed(p, q, k, v)
    lk = lock()
    for p in progs.values():
        try:
            p.eval(p.proc); p.eval(p.proc)
        except Exception as e:
            print(f"  {p.variant}: EVAL FAIL {e}"); p.bad = True
    progs = {n: p for n, p in progs.items() if not getattr(p, "bad", False)}
    res = {n: [] for n in progs}
    for r in range(a.reps):
        for n, p in progs.items():
            t0 = time.perf_counter()
            for c in range(a.chunks):
                p.eval(p.proc)
            res[n].append(time.perf_counter() - t0)
    lk.close()
    base = min(res["base"]) if "base" in res else None
    fl = 4 * 32 * C * T * 128 * a.chunks
    for n, t in res.items():
        b = min(t)
        rel = f"  x{base / b:4.2f} vs base" if base else ""
        print(f"{n:18s} {b * 1e3:7.1f} ms/block (24 chunks)  med {np.median(t) * 1e3:7.1f}  {fl / b / 1e12:5.2f} TFLOPS"
              f"  -> attn {b * 32:5.2f} s/step{rel}", flush=True)
else:
    files = a.data.split(",")
    datas = [np.load(f) for f in files]
    T = datas[0]["k"].shape[1]
    progs = {n: p for n, p in compile_all(T).items() if n != "ktrans"}
    chunks = [int(c) for c in a.check_chunks.split(",")]
    refs = {(f, c): av.reference(z["q"][c], z["k"], z["v"]) for f, z in zip(files, datas) for c in chunks}
    lk = lock()
    for f, z in zip(files, datas):
        q, k, v = z["q"], z["k"], z["v"]
        stats = {n: [] for n in progs}
        smax, mmin = 0.0, 1e9
        for c in chunks:
            ref, sm, mm = refs[(f, c)]
            smax = max(smax, sm); mmin = min(mmin, mm)
            outs = {}
            for n, p in progs.items():
                av.feed(p, q[c], k, v); p.eval("p0_attn"); outs[n] = av.result(p)
            ok = np.abs(q[c].astype(np.float32)).sum((0, 2)) > 0  # drop zero (padding) query rows
            ref = ref[ok]
            for n, o in outs.items():
                o = o[ok]
                b = outs.get("base", ref)[ok] if "base" in outs else ref
                cs = lambda x, y: float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))
                stats[n].append((cs(o, b), np.abs(o - b).max(), cs(o, ref), np.abs(o - ref).max(), np.isfinite(o).all()))
        print(f"{os.path.basename(f)}: max |score| {smax:.1f}, min row-max {mmin:.2f}, |v| max {np.abs(v.astype(np.float32)).max():.1f}")
        for n, s in stats.items():
            s = np.array(s, dtype=np.float64)
            print(f"  {n:18s} vs base: cos {s[:, 0].min():.6f} maxabs {s[:, 1].max():.4f} | vs fp32: cos {s[:, 2].min():.6f} "
                  f"maxabs {s[:, 3].max():.4f}  finite {bool(s[:, 4].all())}")
    lk.close()
