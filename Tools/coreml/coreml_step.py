"""Full DiT denoise step on CoreML: 32 block models (real GPTQ-LUT4 weights of every block), chained.

  python Tools/coreml/coreml_step.py build [--attn tiled] [-j 4]     # build + compile all 32 (.mlpackage -> .mlmodelc)
  python Tools/coreml/coreml_step.py run   [--attn tiled] [--steps 3] [--units ne]
Load time of the first run after building includes the ANE compile (aned); later runs only load.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coreml_dit_block as cb  # noqa: E402

PY = sys.executable
COMP = os.path.join(cb.OUT, "compiled")


def mlmodelc(b, attn):
    return os.path.join(COMP, f"blk{b:02d}_{attn}.mlmodelc")


def build_one(b, attn):
    import shutil
    if not os.path.exists(cb.pkg_path(b, attn)):
        subprocess.run([PY, cb.__file__, "build", "--block", str(b), "--attn", attn], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not os.path.exists(mlmodelc(b, attn)):
        t0 = time.time()
        out = subprocess.run(["xcrun", "coremlcompiler", "compile", cb.pkg_path(b, attn), COMP],
                             check=True, capture_output=True, text=True)
        print(f"block {b}: coremlc {time.time() - t0:.1f}s", flush=True)
    return b


def build(attn, jobs):
    os.makedirs(COMP, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(lambda b: build_one(b, attn), range(32)))
    print(f"built 32 blocks in {time.time() - t0:.0f}s")


def run(attn, steps, units):
    import coremltools as ct
    cu = getattr(ct.ComputeUnit, cb.UNITS[units])
    t0 = time.time()
    models, loads = [], []
    for b in range(32):
        t1 = time.time()
        models.append(ct.models.CompiledMLModel(mlmodelc(b, attn), compute_units=cu))
        loads.append(time.time() - t1)
    load = time.time() - t0
    inp = cb.inputs()
    x0 = inp["x"]
    res = []
    for s in range(steps + 1):          # step 0 = warm-up (first predict of every model)
        x = x0
        t1 = time.perf_counter()
        for m in models:
            inp["x"] = x
            x = m.predict(inp)["out"]
        res.append(time.perf_counter() - t1)
    print(json.dumps({"attn": attn, "units": units, "load_all_s": round(load, 1),
                      "load_first_block_s": round(loads[0], 2), "load_max_s": round(max(loads), 2),
                      "warmup_step_s": round(res[0], 2), "steps_s": [round(r, 2) for r in res[1:]],
                      "finite": bool(np.isfinite(x.astype(np.float32)).all())}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--attn", default="tiled")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--units", default="ne")
    ap.add_argument("-j", type=int, default=4)
    a = ap.parse_args()
    build(a.attn, a.j) if a.cmd == "build" else run(a.attn, a.steps, a.units)
