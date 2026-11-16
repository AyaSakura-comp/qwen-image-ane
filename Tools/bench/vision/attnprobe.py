# Attention variants (rows CA, key blocks KB, ones-column V) on real layer-L q/k/v at 1088x736: accuracy + ms/layer.
# Vision-encoder experiment probe (exp/vision-enc); run from <repo>/out with ref npz files from ref_vision.py.
import sys, os, json, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "../Tools/qimg")
import warnings; warnings.filterwarnings("ignore")
import ane, ref_vision as rv
from convert_vision import attention_mil
from mil import HEADER, ty
pack = "vision_c256_f16"; man = json.load(open(pack + "/manifest.json"))
z = np.load("ref_1088x736.npz"); gh, gw = 46, 68; N = gh * gw
L = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cos, sin = rv.rope_tables(gh, gw)
pl = ane.Program(man["programs"][f"vis_l{L:02d}"], pack)
C = 256; Np = ((N + C - 1) // C) * C
x = np.zeros((Np, 1152), np.float32); x[:N] = z[f"h{L-1}"]
cs = np.zeros((Np, 72), np.float32); sn = cs.copy(); cs[:N] = cos; sn[:N] = sin
K = np.zeros((16, N, 72), np.float16); V = K.copy(); Q = np.zeros((16, Np, 72), np.float16)
for r in range(0, Np, C):
    pl.set("p0_qkv", "a_x", x[r:r+C][None]); pl.set("p0_qkv", "d_cos", cs[r:r+C, None][None]); pl.set("p0_qkv", "e_sin", sn[r:r+C, None][None])
    pl.eval("p0_qkv"); n = min(C, N - r)
    K[:, r:r+n] = pl["p0_qkv", "o0_k"][0, :, :n]; V[:, r:r+n] = pl["p0_qkv", "o1_v"][0, :, :n]; Q[:, r:r+n] = pl["p0_qkv", "o2_q"][0, :, :n]
qa, ka, va = (torch.from_numpy(t[:, :N].astype(np.float64)) for t in (Q, K, V))
ref = F.scaled_dot_product_attention(qa[None], ka[None], va[None], scale=1.0)[0].transpose(0, 1).reshape(N, 1152).numpy()
os.makedirs("probe", exist_ok=True)
def run(nm, mil, CA, vw=None, n=10):
    open(f"probe/{nm}.mil", "w").write(mil)
    W_ = vw or 72
    e = {"name": nm, "mil": nm + ".mil", "bin": None, "procs": [{"name": "p0_attn", "inputs": [("a_q", [1, 16, CA, 72]), ("b_k", [1, 16, N, 72]), ("c_v", [1, 16, N, W_])], "outputs": [("o_o", [1, CA, 1152])]}]}
    p = ane.Program(e, "probe")
    Vp = V
    if vw:
        Vp = np.zeros((16, N, vw), np.float16); Vp[..., :72] = V; Vp[..., 72] = 1
    p.set("p0_attn", "b_k", K[None]); p.set("p0_attn", "c_v", Vp[None])
    Na = ((N + CA - 1) // CA) * CA
    Qp = np.zeros((16, Na, 72), np.float16); Qp[:, :N] = Q[:, :N]
    O = np.zeros((Na, 1152), np.float32)
    for r in range(0, Na, CA):
        p.set("p0_attn", "a_q", Qp[:, r:r+CA][None]); p.eval("p0_attn"); O[r:r+CA] = p["p0_attn", "o_o"][0]
    t0 = time.time()
    for _ in range(n): p.eval("p0_attn")
    t = (time.time() - t0) / n * Na / CA
    print(f"{nm:28s} cos {rv.cos_sim(O[:N], ref):.8f} max {np.abs(O[:N]-ref).max():.4f}  {t*1e3:.1f} ms/layer")
    p.close()
for CA, KB, vw in [(256, 4, None), (256, 4, 80), (512, 4, 80), (256, 2, 80), (256, 8, 80), (256, 4, 96), (512, 8, 80)]:
    run(f"b_c{CA}_kb{KB}_v{vw}", attention_mil(CA, N, KB, vw=vw), CA, vw)
