# ANE gelu op (both modes) vs explicit exp / erf forms on real fc1 activations (probe/u.npy from linprobe/ffn probe).
# Vision-encoder experiment probe (exp/vision-enc); run from <repo>/out with ref npz files from ref_vision.py.
import sys, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "../Tools/qimg")
import warnings; warnings.filterwarnings("ignore")
import ane, ref_vision as rv
from mil import Weights, Fn, program_text
from convert_vision import gelu
C, K = 64, 4304
rng = np.random.default_rng(0)
x = np.zeros((C, K), np.float16); u = np.load("probe/u.npy"); x[:, :u.shape[1]] = u

xf = torch.from_numpy(x.astype(np.float32))
refs = {"tanh": F.gelu(xf, approximate="tanh").numpy(), "erf": F.gelu(xf).numpy()}
s = [1, C, K]
def v_builtin_tanh(f): return gelu(f, "a_x", s, exact=False)
def v_builtin_exact(f): return gelu(f, "a_x", s, exact=True)
def v_sig(f):
    t = f.clip("a_x", -10.0, 10.0, s)
    t2 = f.mul(t, t, s)
    a = f.mul(t, f.add(f.mul(t2, f.scalar(2 * 0.7978845608 * 0.044715), s), f.scalar(2 * 0.7978845608), s), s)
    return f.mul("a_x", f.op(s, f"sigmoid(x = {a})"), s)
def v_tanh(f):
    t = f.clip("a_x", -10.0, 10.0, s)
    t2 = f.mul(t, t, s)
    a = f.mul(t, f.add(f.mul(t2, f.scalar(0.7978845608 * 0.044715), s), f.scalar(0.7978845608), s), s)
    th = f.op(s, f"tanh(x = {a})")
    return f.mul(f.mul("a_x", f.scalar(0.5), s), f.add(th, f.scalar(1.0), s), s)
def v_erf(f):
    e = f.op(s, f"erf(x = {f.mul('a_x', f.scalar(0.7071067811865476), s)})")
    return f.mul(f.mul("a_x", f.scalar(0.5), s), f.add(e, f.scalar(1.0), s), s)
def v_exp(f):
    t = f.clip("a_x", -10.0, 10.0, s)
    t2 = f.mul(t, t, s)
    a = f.mul(t, f.add(f.mul(t2, f.scalar(-2 * 0.7978845608 * 0.044715), s), f.scalar(-2 * 0.7978845608), s), s)
    a = f.clip(a, -11.0, 11.0, s)
    e = f.op(s, f"exp(x = {a})")
    return f.op(s, f"real_div(x = a_x, y = {f.add(e, f.scalar(1.0), s)})")
def v_exp2(f):  # same, multiply by reciprocal
    t = f.clip("a_x", -10.0, 10.0, s)
    t2 = f.mul(t, t, s)
    a = f.mul(t, f.add(f.mul(t2, f.scalar(-2 * 0.7978845608 * 0.044715), s), f.scalar(-2 * 0.7978845608), s), s)
    a = f.clip(a, -11.0, 11.0, s)
    e = f.op(s, f"exp(x = {a})")
    r = f.op(s, f"inverse(epsilon = {f.scalar(1e-7)}, x = {f.add(e, f.scalar(1.0), s)})")
    return f.mul("a_x", r, s)
os.makedirs("probe", exist_ok=True)
for nm, b, rk in [("g_exp", v_exp, "tanh"), ("g_exp2", v_exp2, "tanh"), ("g_tanh_builtin", v_builtin_tanh, "tanh"), ("g_sig", v_sig, "tanh"), ("g_tanh", v_tanh, "tanh"),
                  ("g_exact_builtin", v_builtin_exact, "erf"), ("g_erf", v_erf, "erf"), ("g_sig_vs_erf", v_sig, "erf")]:
    W = Weights(8); W.fp16("dummy", np.zeros(64, np.float16))
    f = Fn("p0", [("a_x", s)], W); o = b(f); f.op(s, f"mul(x = {o}, y = {f.scalar(1.0)})", name="o"); f.output("o")
    open(f"probe/{nm}.mil", "w").write(program_text([f])); open(f"probe/{nm}.bin", "wb").write(W.blob.finish())
    try:
        p = ane.Program({"name": nm, "mil": nm + ".mil", "bin": nm + ".bin", "procs": [{"name": "p0", "inputs": [("a_x", s)], "outputs": [("o", s)]}]}, "probe")
    except Exception as e:
        print(nm, "FAILED", str(e)[:200]); continue
    p.set("p0", "a_x", x[None]); p.eval("p0"); y = p["p0", "o"][0].astype(np.float32)
    r = refs[rk]
    r16 = r.astype(np.float16).astype(np.float32)
    print(f"{nm:16s} vs {rk}: cos {rv.cos_sim(y, r):.8f} max {np.abs(y - r).max():.4f}  (fp16-rounded ref cos {rv.cos_sim(r16, r):.8f})  big {y[0,:8]}")
