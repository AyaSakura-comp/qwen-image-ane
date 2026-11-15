"""Numerics of a rebuilt block program vs the shipped pack block (same inputs). python ew_check_block.py <dir> [block]"""
import json, os, sys
import numpy as np
WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WT, "Tools/qimg")); sys.path.insert(0, os.path.join(WT, "Tools/bench"))
import ew_exp as E
from ane import Program
d = sys.argv[1]; b = int(sys.argv[2]) if len(sys.argv) > 2 else 0
E.BLOCK = b
new = Program(json.load(open(os.path.join(d, "manifest.json")))["programs"][f"dit_b{b:02d}"], d)
ref = E.load("pack")
print("compiled; cached", new.cached)
for seed in (0, 1):
    inp = E.inputs(seed)
    for pr in ("p0_qkv", "p1_post"):
        a, r = E.run_outputs(new, pr, inp), E.run_outputs(ref, pr, inp)
        for k in a:
            x, y = a[k].ravel().astype(np.float64), r[k].ravel().astype(np.float64)
            print(f"seed {seed} {pr} {k}: cos {x @ y / np.linalg.norm(x) / np.linalg.norm(y):.7f} maxabs {np.abs(x - y).max():.3g} "
                  f"(ref max {np.abs(y).max():.3g}) finite {np.isfinite(x).all()}")
