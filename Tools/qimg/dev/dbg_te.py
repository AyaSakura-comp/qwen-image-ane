import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_ane, ref
from run_ane import Stage
from common import encode_prompt_ids
ids, drop = encode_prompt_ids("a cute corgi wearing a red scarf sitting in a snowy park, photo")
L = len(ids)
with torch.no_grad():
    _, outs = ref.text_encoder(ids, return_all=True)
st = Stage("te_lut4"); S = st.man["lp"]
progs = st.load(sorted(st.man["programs"].keys()))
h = np.zeros((1, S, 4096), np.float32); h[0, :L] = run_ane.embed_rows(ids)
c, s = run_ane.rope_neox(L, 5e6, S)
m = np.tile(np.triu(np.full((S, S), -1e4, np.float32), 1), (4, 1)).reshape(1, 1, 4 * S, S)
cur = h
for i, p in enumerate(progs):
    p.set("p0_prefill", "d_cos", c); p.set("p0_prefill", "e_sin", s); p.set("p0_prefill", "j_mask", m)
    p.set("p0_prefill", "a_h", cur); p.eval("p0_prefill")
    cur = p["p0_prefill", "o_h"].astype(np.float32).copy()
    r = outs[i].numpy()
    y = cur[0, :L]
    cos = [(y[t] * r[t]).sum() / np.linalg.norm(y[t]) / np.linalg.norm(r[t]) for t in range(L)]
    print(i, "tok0 |y| %.0f |r| %.0f" % (np.abs(y[0]).max(), np.abs(r[0]).max()), "cos tok0 %.3f min %.3f mean %.3f" % (cos[0], min(cos[1:]), np.mean(cos[1:])))
