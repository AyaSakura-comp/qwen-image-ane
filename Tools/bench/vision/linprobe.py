# LN + linear precision on the ANE vs float64 (bias variants, contraction split, output pre-scale x s). Arg: layer.
# Vision-encoder experiment probe (exp/vision-enc); run from <repo>/out with ref npz files from ref_vision.py.
import sys, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "../Tools/qimg")
import warnings; warnings.filterwarnings("ignore")
import ane, ref_vision as rv
from mil import Weights, Fn, program_text
from convert_vision import fold_ln, ln
C, D = 64, 1152
z = np.load("ref_384x256.npz"); g = rv.VisionWeights().g
L = int(sys.argv[1]); p = f"v.blk.{L}."
x = z[f"h{L-1}"][:C].astype(np.float16)
w, b = fold_ln(g.get(p+"attn_qkv.weight"), g.get(p+"attn_qkv.bias"), g.get(p+"ln1.weight"), g.get(p+"ln1.bias"))
w16 = w.astype(np.float16).astype(np.float64); b16 = b.astype(np.float16).astype(np.float64)
x64 = x.astype(np.float64)
lnx = (x64 - x64.mean(-1, keepdims=True)) / np.sqrt(x64.var(-1, keepdims=True) + 1e-6)
ref = lnx @ w16.T + b16
ref_nob = lnx @ w16.T
def mk(nm, body, outs):
    W = Weights(8); W.fp16("w", w); W.fp16("b", b)
    f = Fn("p0", [("a_x", [1, C, D])], W); body(f)
    for o in outs: f.output(o)
    open(f"probe/{nm}.mil", "w").write(program_text([f])); open(f"probe/{nm}.bin", "wb").write(W.blob.finish())
    pr = ane.Program({"name": nm, "mil": nm + ".mil", "bin": nm + ".bin", "procs": [{"name": "p0", "inputs": [("a_x", [1, C, D])], "outputs": [(o, [1, C, 3 * D]) for o in outs]}]}, "probe")
    pr.set("p0", "a_x", x[None]); pr.eval("p0")
    return [pr["p0", o][0].astype(np.float64) for o in outs]
y1, = mk("lin_b", lambda f: f.linear_b(ln(f, "a_x", [1, C, D]), "w", "b", [1, C, 3 * D], name="o"), ["o"])
y2, = mk("lin_nob", lambda f: f.linear(ln(f, "a_x", [1, C, D]), "w", [1, C, 3 * D], name="o"), ["o"])
for nm, y, r in [("linear+bias", y1, ref), ("linear", y2, ref_nob)]:
    for part, sl in [("q", slice(0, D)), ("k", slice(D, 2*D)), ("v", slice(2*D, 3*D))]:
        e = y[:, sl] - r[:, sl]
        print(f"{nm:12s} {part}: cos {rv.cos_sim(y[:, sl], r[:, sl]):.9f} max {np.abs(e).max():.4f} |r| max {np.abs(r[:, sl]).max():.2f} rms {np.sqrt((r[:, sl]**2).mean()):.3f}  fp16-round cos {rv.cos_sim(r[:, sl].astype(np.float16), r[:, sl]):.9f}")
y3, = mk("lin_add", lambda f: f.add(f.linear(ln(f, "a_x", [1, C, D]), "w", [1, C, 3 * D]), "b", [1, C, 3 * D], name="o"), ["o"])
# matmul with transposed weight constant
def mm(f):
    t = f.matmul(ln(f, "a_x", [1, C, D]), "w", [1, C, 3 * D], ty_=True)
    f.add(t, "b", [1, C, 3 * D], name="o")
y4, = mk("lin_mm", mm, ["o"])
for nm, y in [("linear,add b", y3), ("matmul,add b", y4)]:
    for part, sl in [("q", slice(0, D)), ("k", slice(D, 2*D)), ("v", slice(2*D, 3*D))]:
        print(f"{nm:12s} {part}: cos {rv.cos_sim(y[:, sl], ref[:, sl]):.9f} max {np.abs(y[:, sl]-ref[:, sl]).max():.4f}")
ref2 = lnx.astype(np.float16).astype(np.float64) @ w16.T + b16
print("max |lnx|", np.abs(lnx).max())
for part, sl in [("q", slice(0, D)), ("k", slice(D, 2*D)), ("v", slice(2*D, 3*D))]:
    print(f"vs fp16(lnx) ref {part}: cos {rv.cos_sim(y1[:, sl], ref2[:, sl]):.9f} max {np.abs(y1[:, sl]-ref2[:, sl]).max():.4f};  ref2 vs ref cos {rv.cos_sim(ref2[:, sl], ref[:, sl]):.9f}")
def mk2(nm, nsplit):
    W = Weights(8)
    ks = D // nsplit
    for j in range(nsplit): W.fp16(f"w{j}", w[:, j*ks:(j+1)*ks])
    W.fp16("b", b)
    f = Fn("p0", [("a_x", [1, C, D])], W)
    parts = f.split(ln(f, "a_x", [1, C, D]), -1, [ks] * nsplit, [[1, C, ks]] * nsplit)
    acc = f.linear(parts[0], "w0", [1, C, 3 * D])
    for j in range(1, nsplit): acc = f.add(acc, f.linear(parts[j], f"w{j}", [1, C, 3 * D]), [1, C, 3 * D])
    f.add(acc, "b", [1, C, 3 * D], name="o"); f.output("o")
    open(f"probe/{nm}.mil", "w").write(program_text([f])); open(f"probe/{nm}.bin", "wb").write(W.blob.finish())
    pr = ane.Program({"name": nm, "mil": nm + ".mil", "bin": nm + ".bin", "procs": [{"name": "p0", "inputs": [("a_x", [1, C, D])], "outputs": [("o", [1, C, 3 * D])]}]}, "probe")
    pr.set("p0", "a_x", x[None]); pr.eval("p0"); return pr["p0", "o"][0].astype(np.float64)
for ns in (2, 4, 9):
    y = mk2(f"lin_s{ns}", ns)
    print(ns, " ".join(f"{part}: cos {rv.cos_sim(y[:, sl], ref2[:, sl]):.9f}" for part, sl in [("q", slice(0, D)), ("k", slice(D, 2*D)), ("v", slice(2*D, 3*D))]))
def mk3(nm, s):
    W = Weights(8); W.fp16("w", w * s); W.fp16("b", b * s)
    f = Fn("p0", [("a_x", [1, C, D])], W)
    t = f.linear_b(ln(f, "a_x", [1, C, D]), "w", "b", [1, C, 3 * D])
    f.mul(t, f.scalar(1.0 / s), [1, C, 3 * D], name="o"); f.output("o")
    open(f"probe/{nm}.mil", "w").write(program_text([f])); open(f"probe/{nm}.bin", "wb").write(W.blob.finish())
    pr = ane.Program({"name": nm, "mil": nm + ".mil", "bin": nm + ".bin", "procs": [{"name": "p0", "inputs": [("a_x", [1, C, D])], "outputs": [("o", [1, C, 3 * D])]}]}, "probe")
    pr.set("p0", "a_x", x[None]); pr.eval("p0"); return pr["p0", "o"][0].astype(np.float64)
w16s = {}
for s in (1, 8, 64, 512):
    y = mk3(f"lin_x{s}", s)
    r = lnx.astype(np.float16).astype(np.float64) @ (w * s).astype(np.float16).astype(np.float64).T / s + (b * s).astype(np.float16).astype(np.float64) / s
    print("scale", s, " ".join(f"{part}: cos {rv.cos_sim(y[:, sl], r[:, sl]):.9f}" for part, sl in [("q", slice(0, D)), ("k", slice(D, 2*D)), ("v", slice(2*D, 3*D))]))
print("frac |w*x| < 6.1e-5:", (np.abs(w[None, :, :] * lnx[:4, None, :]) < 6.1e-5).mean())
