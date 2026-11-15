"""Roofline probe programs for the ANE (run with the app's --probe on the iPhone, or bench_roof.py on the Mac).
Each program's first input has shape[1] = 1024, so the app probe runs 3 evals per timing (3072 / 1024).
  ffn_fp16_S{S}: x[1,S,4096] @ W[4096->4096] fp16 weights, 4 chained linears (weights 128 MB)  -> compute/weight BW
  ffn_lut4_S{S}: same with LUT4 weights (32 MB)
  mm_S{S}: weight-free batched matmul [1,32,S,128] x [1,32,128,2048] (attention-score shaped)
  add: [1,1024,4096] x 8 elementwise adds (pure activation bandwidth)
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/Volumes/Transcend/Developer/qwen-image-ane/Tools/qimg")
from mil import Weights, Fn, program_text
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
H = 4096
progs, flops = {}, {}
rng = np.random.default_rng(0)
def save(name, fns, W, procs, fl):
    open(os.path.join(OUT, name + ".mil"), "w").write(program_text(fns))
    blob = W.blob.finish()
    binn = None
    if W.blob.count:
        open(os.path.join(OUT, name + ".bin"), "wb").write(blob); binn = name + ".bin"
    progs[name] = {"name": name, "mil": name + ".mil", "bin": binn, "procs": procs}
    flops[name] = fl
for kind in ("fp16", "lut4"):
    W = Weights(4, 8)
    for i in range(4):
        w = (rng.standard_normal((H, H)) * 0.02).astype(np.float32)
        if kind == "fp16": W.fp16(f"w{i}", w)
        else: W.lut(f"w{i}", w)
    fns, procs = [], []
    for j, S in enumerate((1024, 512, 256, 128)):
        # first proc must have shape[1]=1024 for the probe's eval count; others: same eval count (probe uses shape[1] of input 0 per proc)
        f = Fn(f"p{j}_s{S}", [("a_x", [1, S, H])], W)
        x = "a_x"
        for i in range(4):
            x = f.linear(x, f"w{i}", [1, S, H], name="o_x" if i == 3 else None)
        f.output("o_x"); fns.append(f)
        procs.append({"name": f"p{j}_s{S}", "inputs": [["a_x", [1, S, H]]], "outputs": [["o_x", [1, S, H]]]})
    save(f"ffn_{kind}", fns, W, procs, {S: 2 * S * H * H * 4 for S in (1024, 512, 256, 128)})
# weight-free matmul (attention scores shape), S query rows x 2048 keys
W = Weights()
fns, procs = [], []
for j, S in enumerate((1024, 512, 256, 128)):
    f = Fn(f"p{j}_s{S}", [("a_q", [1, 32, S, 128]), ("b_k", [1, 32, 2048, 128])], W)
    f.matmul("a_q", "b_k", [1, 32, S, 2048], ty_=True, name="o_s"); f.output("o_s"); fns.append(f)
    procs.append({"name": f"p{j}_s{S}", "inputs": [["a_q", [1, S, 128, 32][:0] or [1, 32, S, 128]], ["b_k", [1, 32, 2048, 128]]], "outputs": [["o_s", [1, 32, S, 2048]]]})
save("mm", fns, W, procs, {S: 2 * 32 * S * 2048 * 128 for S in (1024, 512, 256, 128)})
# activation bandwidth: 8 chained adds of [1,1024,4096] with a second input
W = Weights()
f = Fn("p0_add", [("a_x", [1, 1024, H]), ("b_y", [1, 1024, H])], W)
x = "a_x"
for i in range(8):
    x = f.add(x, "b_y", [1, 1024, H], name="o_x" if i == 7 else None)
f.output("o_x")
save("add", [f], W, [{"name": "p0_add", "inputs": [["a_x", [1, 1024, H]], ["b_y", [1, 1024, H]]], "outputs": [["o_x", [1, 1024, H]]]}],
     {1024: 0})
json.dump({"kind": "probe", "programs": progs}, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
json.dump({k: {str(s): v for s, v in d.items()} for k, d in flops.items()}, open(os.path.join(OUT, "flops.json"), "w"), indent=1)
print(sorted(progs))
