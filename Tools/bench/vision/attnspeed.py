# Attention speed vs head dim / rows / key blocks on random data (T from argv).
# Vision-encoder experiment probe (exp/vision-enc); run from <repo>/out with ref npz files from ref_vision.py.
import sys, os, time, numpy as np
sys.path.insert(0, "../Tools/qimg")
import warnings; warnings.filterwarnings("ignore")
import ane
from convert_vision import attention_mil
T = int(sys.argv[1]) if len(sys.argv) > 1 else 3128
os.makedirs("probe", exist_ok=True)
rng = np.random.default_rng(0)
for hd, CA, KB in [(72, 256, 4), (72, 512, 4), (72, 128, 4), (80, 256, 4), (96, 256, 4), (128, 256, 4), (64, 256, 4), (72, 256, 2), (72, 256, 8)]:
    nm = f"sp_h{hd}_c{CA}_kb{KB}_t{T}"
    open(f"probe/{nm}.mil", "w").write(attention_mil(CA, T, KB, 16, hd))
    e = {"name": nm, "mil": nm + ".mil", "bin": None, "procs": [{"name": "p0_attn", "inputs": [("a_q", [1, 16, CA, hd]), ("b_k", [1, 16, T, hd]), ("c_v", [1, 16, T, hd])], "outputs": [("o_o", [1, CA, 16 * hd])]}]}
    p = ane.Program(e, "probe")
    p.set("p0_attn", "a_q", (rng.standard_normal((1, 16, CA, hd)) * 0.3).astype(np.float16))
    p.set("p0_attn", "b_k", (rng.standard_normal((1, 16, T, hd)) * 0.3).astype(np.float16))
    p.set("p0_attn", "c_v", rng.standard_normal((1, 16, T, hd)).astype(np.float16))
    p.eval("p0_attn")
    n = 20; t0 = time.time()
    for _ in range(n): p.eval("p0_attn")
    dt = (time.time() - t0) / n
    rows = ((T + CA - 1) // CA) * CA
    print(f"hd {hd:3d} CA {CA:3d} KB {KB}: {dt*1e3:6.2f} ms/eval -> {dt * rows / CA * 1e3:6.1f} ms/layer ({4 * T * T * 16 * 72 / (dt * rows / CA) / 1e12:.2f} TFLOPS useful)")
    p.close()
