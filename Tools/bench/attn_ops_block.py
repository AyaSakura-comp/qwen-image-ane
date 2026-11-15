"""attn-ops integration check: one DiT block at 720p, baseline attention vs K-pre-transposed attention ("kT") fed by a
tiny K-transpose program (once per block) whose output surface IS the attention's b_k input (shared IOSurface, as
DiTRunner.bindAll would do with equal names).  Times like bench_block.py (qkv x24, then attn x24 + post x24, plus
ktrans x1 for the new path) and checks the bound path against the baseline program on realistic q/k/v.
  python Tools/bench/attn_ops_block.py [--variant kT_o4|kT] [--data out/qkv_s6_b19.npz] [--reps 5]
"""
import argparse, fcntl, json, os, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attn_variants as av  # noqa
from ane import Program, SurfacePool  # noqa

MAIN = "/Volumes/Transcend/Developer/qwen-image-ane"
WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--pack", default=os.path.join(MAIN, "models/ane_phone/dit_lut4"))
ap.add_argument("--variant", default="kT")
ap.add_argument("--data", default=os.path.join(WT, "out/qkv_s6_b19.npz"))
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--T", type=int, default=3140)
a = ap.parse_args()
C, NH, HD = 128, 32, 128
d = tempfile.mkdtemp(dir=os.path.join(WT, "out"))


def progs(T):
    base = av.build("base", C, T, d)
    new = av.build(a.variant, C, T, d)
    kt = av.build("ktrans", C, T, d)
    pool = SurfacePool()
    kt.bind(pool, "p0_ktrans", "b_k", key="kT")
    new.bind(pool, "p0_attn", "b_k", key="kT")
    print("ktrans out layout", kt.layout_bytes("p0_ktrans", "b_k"), " attn b_k layout", new.layout_bytes("p0_attn", "b_k"))
    return base, new, kt, pool


def lock():
    f = open(os.path.join(MAIN, "out/.ane_bench.lock"), "w"); t0 = time.time()
    fcntl.flock(f, fcntl.LOCK_EX)
    if time.time() - t0 > 1:
        print(f"[lock] waited {time.time() - t0:.0f}s", flush=True)
    return f


# ---- correctness through the shared surface (realistic data, its own T)
z = np.load(a.data)
q, k, v = z["q"], z["k"], z["v"]
base, new, kt, pool = progs(k.shape[1])
lk = lock()
base.set("p0_attn", "b_k", k[None]); base.set("p0_attn", "c_v", v[None])
kt.set("p0_ktrans", "a_k", k[None]); kt.eval("p0_ktrans")
new.set("p0_attn", "c_v", v[None])
worst = (1.0, 0.0)
for c in (0, 7, 15, 22):
    base.set("p0_attn", "a_q", q[c][None]); base.eval("p0_attn")
    new.set("p0_attn", "a_q", q[c][None]); new.eval("p0_attn")
    ob = av.result(base); on = av.result(new)
    cs = float((ob * on).sum() / np.sqrt((ob * ob).sum() * (on * on).sum()))
    worst = (min(worst[0], cs), max(worst[1], float(np.abs(ob - on).max())))
lk.close()
print(f"{os.path.basename(a.data)}: {a.variant} via ktrans surface vs base: cos {worst[0]:.7f} maxabs {worst[1]:.5f}")
for p in (base, new, kt):
    p.close()
pool.close()

# ---- block timing at T (720p)
T = a.T
man = json.load(open(os.path.join(a.pack, "manifest.json")))
blk = Program(man["programs"]["dit_b00"], a.pack)
base, new, kt, pool = progs(T)
rng = np.random.default_rng(0)
for p in (base, new):
    p.set("p0_attn", "a_q", (rng.standard_normal((1, NH, C, HD)) * 0.05).astype(np.float16))
    p.set("p0_attn", "c_v", rng.standard_normal((1, NH, T, HD)).astype(np.float16))
base.set("p0_attn", "b_k", rng.standard_normal((1, NH, T, HD)).astype(np.float16))
kt.set("p0_ktrans", "a_k", rng.standard_normal((1, NH, T, HD)).astype(np.float16))
lk = lock()
for p, pr in ((blk, "p0_qkv"), (blk, "p1_post"), (base, "p0_attn"), (new, "p0_attn"), (kt, "p0_ktrans")):
    p.eval(pr); p.eval(pr)
res = {k_: [] for k_ in ("qkv", "attn_base", "attn_new", "ktrans", "post")}
for r in range(a.reps):
    t = dict.fromkeys(res, 0.0)
    for c in range(24):
        t0 = time.perf_counter(); blk.eval("p0_qkv"); t["qkv"] += time.perf_counter() - t0
    t0 = time.perf_counter(); kt.eval("p0_ktrans"); t["ktrans"] += time.perf_counter() - t0
    for c in range(24):
        t0 = time.perf_counter(); base.eval("p0_attn"); t["attn_base"] += time.perf_counter() - t0
        t0 = time.perf_counter(); blk.eval("p1_post"); t["post"] += time.perf_counter() - t0
        t0 = time.perf_counter(); new.eval("p0_attn"); t["attn_new"] += time.perf_counter() - t0
    for k_ in t:
        res[k_].append(t[k_])
lk.close()
b = {k_: min(v_) * 1e3 for k_, v_ in res.items()}
tb = b["qkv"] + b["attn_base"] + b["post"]
tn = b["qkv"] + b["attn_new"] + b["ktrans"] + b["post"]
print(f"qkv {b['qkv']:.1f}  post {b['post']:.1f}  attn base {b['attn_base']:.1f}  attn {a.variant} {b['attn_new']:.1f} + ktrans {b['ktrans']:.2f} ms")
print(f"block: base {tb:.1f} ms ({tb * 32 / 1e3:.2f} s/step)  new {tn:.1f} ms ({tn * 32 / 1e3:.2f} s/step)  saves {(tb - tn) * 32 / 1e3:.2f} s/step")
