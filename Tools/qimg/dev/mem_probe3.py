import os, sys, time, subprocess, json, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mil import Weights, Fn, program_text
from ane import Program
from common import ROOT
def wired():
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    for l in vm.splitlines():
        if l.startswith("Pages wired down"): return int(l.split(":")[1].strip().rstrip(".")) * 16384 / 1e6
H, F, S = 4096, 12288, int(sys.argv[2]) if len(sys.argv) > 2 else 64
mode = sys.argv[1]
rng = np.random.default_rng(int(time.time()))
d = tempfile.mkdtemp(dir=os.path.join(ROOT, "out"))
W = Weights(4, 8)
for n, shp in [("wg", (F, H)), ("wu", (F, H)), ("wd", (H, F))]:
    w = (rng.standard_normal(shp) * 0.02).astype(np.float32)
    if mode == "fp16": W.fp16(n, w)
    else: W.lut(n, w, bits=int(mode[3:]))
NF = int(os.environ.get("NF", "1"))
fns, procs = [], []
for k in range(NF):
    Sk = S * (k + 1)
    fn = Fn(f"p{k}_main", [("a_x", [1, Sk, H])], W)
    g = fn.linear("a_x", "wg", [1, Sk, F]); u = fn.linear("a_x", "wu", [1, Sk, F])
    fn.linear(fn.mul(fn.silu(g, [1, Sk, F]), u, [1, Sk, F]), "wd", [1, Sk, H], name="o_y"); fn.output("o_y")
    fns.append(fn); procs.append({"name": f"p{k}_main", "inputs": [["a_x", [1, Sk, H]]], "outputs": [["o_y", [1, Sk, H]]]})
open(os.path.join(d, "p.mil"), "w").write(program_text(fns)); open(os.path.join(d, "p.bin"), "wb").write(W.blob.finish())
e = {"name": "p", "mil": "p.mil", "bin": "p.bin", "procs": procs}
ws = []
for _ in range(3):
    w0 = wired(); p = Program(e, d); w1 = wired(); [p.eval(f"p{k}_main") for k in range(NF)]; w2 = wired()
    t0 = time.time(); [p.eval("p0_main") for _ in range(10)]; dt = (time.time() - t0) / 10
    ws.append((w1 - w0, w2 - w1)); p.close(); time.sleep(0.5)
print(f"NF={NF} {mode} S={S}: blob {W.stats['bytes']/1e6:.0f} MB  (load, first eval) wired deltas MB: {[(round(a), round(b)) for a, b in ws]}  eval {dt*1000:.2f} ms")
