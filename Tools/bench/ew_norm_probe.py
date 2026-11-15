"""Weight-free probe: numerical range of RMSNorm formulations on the ANE (fp16) vs float64."""
import os, sys, json
import numpy as np
WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, "Tools/qimg")); sys.path.insert(0, os.path.join(WT, "Tools/bench"))
from mil import Weights, Fn, program_text
from ane import Program
import ew_exp as E
C, S = 128, [1, 128, 32, 128]
d = os.path.join(WT, "out/probe"); W = Weights()
fn = Fn("p0", [("a_x", S)], W)
outs = []
def rsq(c, name):
    t = fn.mul("a_x", fn.scalar(c), S) if c != 1 else "a_x"
    ss = E.reduce(fn, "reduce_sum_square", t, [1, 128, 32, 1])
    r = E.rsqrt(fn, ss, [1, 128, 32, 1], 1e-6 * 128 * c * c)
    fn.mul(fn.mul("a_x", r, S), fn.scalar(np.sqrt(128) * c), S, name=name); outs.append(name)
rsq(1.0, "o_rsq1"); rsq(1 / 16, "o_rsq16"); rsq(1 / 64, "o_rsq64")
# reduce_l2_norm
if os.environ.get("L2R"):
  n = E.reduce(fn, "reduce_l2_norm", "a_x", [1, 128, 32, 1])
  r = E.inverse(fn, n, [1, 128, 32, 1], 1e-12)
  fn.mul(fn.mul("a_x", r, S), fn.scalar(np.sqrt(128)), S, name="o_l2r"); outs.append("o_l2r")
fn.mul(fn.rms_norm("a_x", S), fn.scalar(1.0), S, name="o_cat"); outs.append("o_cat")
for o in sorted(outs): fn.output(o)
open(os.path.join(d, "p.mil"), "w").write(program_text([fn]))
outs_sorted = sorted(outs)
p = Program({"name": "probe", "mil": "p.mil", "bin": None, "procs": [{"name": "p0", "inputs": [["a_x", S]], "outputs": [[o, S] for o in outs_sorted]}]}, d)
rng = np.random.default_rng(0)
base = rng.standard_normal(S)
base[..., 5] *= 20  # an outlier dim per head
for scale in [1e-3, 1e-2, 0.1, 1, 4, 16, 64, 256, 1024, 4096]:
    x = (base * scale).astype(np.float16).astype(np.float64)
    ref = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
    p.views[("p0", "a_x")][...] = x.astype(np.float16)
    p.eval("p0")
    row = []
    for o in outs:
        y = np.array(p.views[("p0", o)], np.float64)
        err = np.abs(y - ref).max() if np.isfinite(y).all() else float("inf")
        row.append(f"{o[2:]} {err:.3g}")
    print(f"rms~{np.sqrt((x*x).mean()):9.3g}: " + "  ".join(row))
