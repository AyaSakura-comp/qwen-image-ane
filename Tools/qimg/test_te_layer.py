import os, sys, tempfile, numpy as np, torch, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_te as ct, ref, run_ane
from common import GGUF, TE_GGUF, ROOT, encode_prompt_ids
from ane import Program
i = int(sys.argv[1]) if len(sys.argv) > 1 else 0
S = 64
g = GGUF(TE_GGUF)
out = tempfile.mkdtemp(prefix="te_test_", dir=os.path.join(ROOT, "out"))
e, deq = ct.build_layer(g, i, S, 4, 8, out, keep_deq=True)
p = Program(e, out)
ids, drop = encode_prompt_ids("a cute corgi wearing a red scarf sitting in a snowy park, photo")
L = len(ids)
x = np.zeros((1, S, 4096), np.float32); x[0, :L] = run_ane.embed_rows(ids) * (1 if i == 0 else 30)
c, s = run_ane.rope_neox(L, 5e6, S)
m = np.tile(np.triu(np.full((S, S), -1e4, np.float32), 1), (4, 1)).reshape(1, 1, 4 * S, S)
p.set("p0_prefill", "a_h", x); p.set("p0_prefill", "d_cos", c); p.set("p0_prefill", "e_sin", s); p.set("p0_prefill", "j_mask", m)
p.eval("p0_prefill")
y = p["p0_prefill", "o_h"][0, :L].astype(np.float32)
# torch reference with the LUT weights
h = torch.from_numpy(x[0, :L])
W = {k: torch.from_numpy(v.astype(np.float32)) for k, v in deq.items()}
pf = f"blk.{i}."
G = lambda n: torch.from_numpy(g.get(pf + n))
pos = torch.arange(L)
with torch.no_grad():
    xn = ref.rms(h, G("attn_norm.weight"))
    q = (xn @ W["wq"].T).view(L, 32, 128); k = (xn @ W["wk"].T).view(L, 8, 128); v = (xn @ W["wv"].T).view(L, 8, 128)
    q = ref.rms(q, G("attn_q_norm.weight")); k = ref.rms(k, G("attn_k_norm.weight"))
    q = ref.rope_neox(q, pos, 5e6, 128); k = ref.rope_neox(k, pos, 5e6, 128)
    k = k.repeat_interleave(4, 1); v = v.repeat_interleave(4, 1)
    sc = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(128) + torch.full((L, L), float("-inf")).triu(1)
    o = torch.einsum("hqk,khd->qhd", sc.softmax(-1), v).reshape(L, 4096)
    h1 = h + o @ W["wo"].T
    xn2 = ref.rms(h1, G("ffn_norm.weight"))
    r = h1 + (torch.nn.functional.silu(xn2 @ W["wg"].T) * (xn2 @ W["wu"].T)) @ W["wd"].T
r = r.numpy()
print("rel err", np.abs(y - r).mean() / np.abs(r - x[0, :L]).mean(), "max|y|", np.abs(y).max(), "max|r|", np.abs(r).max())
d = y - x[0, :L]; dr = r - x[0, :L]
print("delta cos per token", [round(float((d[t]*dr[t]).sum()/np.linalg.norm(d[t])/np.linalg.norm(dr[t])),3) for t in range(0, L, 4)])
