# Teacher-forced per-layer ANE accuracy (each layer fed the fp32 reference input).
# Vision-encoder experiment probe (exp/vision-enc); run from <repo>/out with ref npz files from ref_vision.py.
import sys, json, os, numpy as np
sys.path.insert(0, "../Tools/qimg")
import warnings; warnings.filterwarnings("ignore")
import ref_vision as rv, ane
from convert_vision import attention_entry
pack = sys.argv[1]; refp = sys.argv[2]; gh, gw = int(sys.argv[3]), int(sys.argv[4])
man = json.load(open(pack + "/manifest.json")); C = man["chunk"]
z = np.load(refp); N = gh * gw
cos, sin = rv.rope_tables(gh, gw)
os.makedirs(pack + "/runtime", exist_ok=True)
at = ane.Program(attention_entry(C, N, 1, pack + "/runtime"), pack + "/runtime")
Np = ((N + C - 1) // C) * C
cs = np.zeros((Np, 72), np.float32); sn = cs.copy(); cs[:N] = cos; sn[:N] = sin
def layer(pl, xin):
    x = np.zeros((Np, 1152), np.float32); x[:N] = xin
    K = np.zeros((16, N, 72), np.float16); V = K.copy(); Q = np.zeros((16, Np, 72), np.float16)
    for r in range(0, Np, C):
        pl.set("p0_qkv", "a_x", x[r:r+C][None]); pl.set("p0_qkv", "d_cos", cs[r:r+C, None][None]); pl.set("p0_qkv", "e_sin", sn[r:r+C, None][None])
        pl.eval("p0_qkv"); n = min(C, N - r)
        K[:, r:r+n] = pl["p0_qkv", "o0_k"][0, :, :n]; V[:, r:r+n] = pl["p0_qkv", "o1_v"][0, :, :n]; Q[:, r:r+n] = pl["p0_qkv", "o2_q"][0, :, :n]
    at.set("p0_attn", "b_k", K[None]); at.set("p0_attn", "c_v", V[None])
    O = np.zeros((Np, 1152), np.float32)
    for r in range(0, Np, C):
        at.set("p0_attn", "a_q", Q[:, r:r+C][None]); at.eval("p0_attn"); O[r:r+C] = at["p0_attn", "o_o"][0]
    Y = np.zeros((Np, 1152), np.float32)
    for r in range(0, Np, C):
        pl.set("p1_post", "a_x", x[r:r+C][None]); pl.set("p1_post", "b_o", O[r:r+C][None]); pl.eval("p1_post"); Y[r:r+C] = pl["p1_post", "o_x"][0]
    return Y[:N]
for i in range(27):
    pl = ane.Program(man["programs"][f"vis_l{i:02d}"], pack)
    y = layer(pl, z[f"h{i-1}"]); ref = z[f"h{i}"]
    dref = ref - z[f"h{i-1}"]; dy = y - z[f"h{i-1}"]
    print(f"layer {i:2d} out cos {rv.cos_sim(y, ref):.7f}  delta cos {rv.cos_sim(dy, dref):.6f}  maxabs {np.abs(y-ref).max():.3f}")
    pl.close()
