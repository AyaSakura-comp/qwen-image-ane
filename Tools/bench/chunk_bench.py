"""Time + memory of one block program built by chunk_build.py, processing all 3072 tokens of a 720p step.
  python Tools/bench/chunk_bench.py <variant_dir> [--reps 5] [--ref <ref.npz>] [--save-ref <ref.npz>] [--attn]
Memory: process phys_footprint / wired_size (proc_pid_rusage) and system wired pages (vm_stat) before load,
after load, after the first eval of each procedure. Correctness: outputs over all 3072 tokens vs a reference npz."""
import argparse, ctypes, json, os, re, subprocess, sys, tempfile, time
import numpy as np
WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, "Tools/qimg"))
from ane import Program  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--ref", default=None)
ap.add_argument("--save-ref", default=None)
ap.add_argument("--attn", type=int, default=0, help="interleave a weight-free attention program with this query chunk "
                "(-1 = same as Cp), evaluated Cp/chunk times per post chunk, like DiTRunner")
ap.add_argument("--json", default=None)
a = ap.parse_args()
S_REAL, SD, H, NH, HD, F = 3060, 4096, 4096, 32, 128, 12288  # 720p image tokens; data rows

libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
def rusage(pid=None):
    buf = (ctypes.c_uint64 * 64)()
    if libproc.proc_pid_rusage(pid or os.getpid(), 2, buf) != 0:
        return None
    u = list(buf[2:])  # skip 16-byte uuid
    return {"wired": u[5], "resident": u[6], "footprint": u[7]}
def sys_wired():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    ps = int(re.search(r"page size of (\d+)", out).group(1))
    return int(re.search(r"Pages wired down:\s+(\d+)", out).group(1)) * ps
def aned_pid():
    r = subprocess.run(["pgrep", "-x", "aned"], capture_output=True, text=True).stdout.split()
    return int(r[0]) if r else None
AP = aned_pid()
mem = []
def snap(tag):
    r = rusage(); ar = rusage(AP) if AP else None
    mem.append({"tag": tag, **{k: v / 2**20 for k, v in r.items()}, "sys_wired": sys_wired() / 2**20,
                "aned_fp": (ar["footprint"] / 2**20) if ar else None})

man = json.load(open(os.path.join(a.dir, "manifest.json")))
Cq, Cp = man["cq"], man["cp"]
Sq, Sp = -(-S_REAL // Cq) * Cq, -(-S_REAL // Cp) * Cp  # padded token counts (whole chunks)
snap("start")
t0 = time.time()
blk = Program(man["programs"]["dit_b00"], a.dir)
load_s = time.time() - t0
snap("loaded")

rng = np.random.default_rng(0)
x = (rng.standard_normal((SD, H)) * 8).astype(np.float16)
x[:, :16] *= 40  # a few large residual channels like the real stream
ang = rng.uniform(0, 6.28, (SD, HD)).astype(np.float32)
cos, sin = np.cos(ang).astype(np.float16), np.sin(ang).astype(np.float16)
s1 = (1 + 0.3 * rng.standard_normal(H)).astype(np.float16)
bo = rng.standard_normal((SD, H)).astype(np.float16)
g1 = (0.2 * rng.standard_normal(H)).astype(np.float16)
s2 = (1 + 0.3 * rng.standard_normal(H)).astype(np.float16)
g2 = (0.2 * rng.standard_normal(H)).astype(np.float16)

def run_qkv(c0, C):
    blk.set("p0_qkv", "a_x", x[c0:c0 + C][None]); blk.set("p0_qkv", "d_cos", cos[c0:c0 + C][None, :, None])
    blk.set("p0_qkv", "e_sin", sin[c0:c0 + C][None, :, None]); blk.set("p0_qkv", "f_s1", s1[None, None])
def run_post(c0, C):
    blk.set("p1_post", "a_x", x[c0:c0 + C][None]); blk.set("p1_post", "b_o", bo[c0:c0 + C][None])
    blk.set("p1_post", "g_g1", g1[None, None]); blk.set("p1_post", "h_s2", s2[None, None]); blk.set("p1_post", "i_g2", g2[None, None])

# correctness pass (also the first evals -> memory snapshots)
K = np.zeros((Sq, NH, HD), np.float16); V = K.copy(); Q = K.copy(); X = np.zeros((Sp, H), np.float16)
for c0 in range(0, Sq, Cq):
    run_qkv(c0, Cq)
    if c0 == 0: snap("before first p0 eval")
    blk.eval("p0_qkv")
    if c0 == 0: snap("after first p0 eval")
    K[c0:c0 + Cq] = blk["p0_qkv", "o0_k"][0].transpose(1, 0, 2)
    V[c0:c0 + Cq] = blk["p0_qkv", "o1_v"][0].transpose(1, 0, 2)
    Q[c0:c0 + Cq] = blk["p0_qkv", "o2_q"][0].transpose(1, 0, 2)
for c0 in range(0, Sp, Cp):
    run_post(c0, Cp)
    if c0 == 0: snap("before first p1 eval")
    blk.eval("p1_post")
    if c0 == 0: snap("after first p1 eval")
    X[c0:c0 + Cp] = blk["p1_post", "o_x"][0]
out = {"k": K[:S_REAL], "v": V[:S_REAL], "q": Q[:S_REAL], "x": X[:S_REAL]}
if a.save_ref:
    np.savez(a.save_ref, **out)
cmp = {}
if a.ref:
    ref = np.load(a.ref)
    for k in out:
        r, o = ref[k].astype(np.float32).ravel(), out[k].astype(np.float32).ravel()
        cmp[k] = {"cos": float(r @ o / (np.linalg.norm(r) * np.linalg.norm(o) + 1e-30)), "maxabs": float(np.abs(r - o).max()),
                  "exact_frac": float((r == o).mean()), "ref_absmax": float(np.abs(r).max())}

attn = None
CA = Cp if a.attn < 0 else a.attn
if a.attn:
    T, C = 3140, CA
    d = tempfile.mkdtemp(dir=os.path.join(WT, "out"))
    sys.path.insert(0, os.path.join(WT, "Tools/qimg"))
    import convert_dit as cd
    e = cd.attn_program(C, T, d, mask=False)
    attn = Program(e, d)

res = {"qkv": [], "post": [], "attn": []}
for r in range(a.reps):
    t = time.perf_counter()
    for c0 in range(0, Sq, Cq): blk.eval("p0_qkv")
    res["qkv"].append(time.perf_counter() - t)
    ta = tp = 0.0; na = 0
    for c0 in range(0, Sp, Cp):
        if attn:  # attention query chunks covering tokens up to min(c0 + Cp, S_REAL)
            t = time.perf_counter()
            while na * CA < min(c0 + Cp, S_REAL): attn.eval("p0_attn"); na += 1
            ta += time.perf_counter() - t
        t = time.perf_counter(); blk.eval("p1_post"); tp += time.perf_counter() - t
    res["post"].append(tp); res["attn"].append(ta)
best = {k: min(v) * 1e3 for k, v in res.items()}
snap("after timing")
blk.close()
snap("after close")
rep = {"cq": Cq, "cp": Cp, "attn_c": CA if a.attn else 0, "evals": [Sq // Cq, Sp // Cp], "load_s": load_s, "cached": blk.cached, "ms": best,
       "ms_med": {k: float(np.median(v)) * 1e3 for k, v in res.items()}, "mem": mem, "cmp": cmp}
print(json.dumps(rep, indent=1))
if a.json:
    json.dump(rep, open(a.json, "w"), indent=1)
