"""Simulate the ANE text encoder in torch: exact system-prefix K/V + LUT-quantised weights for user tokens."""
import sys, os, math, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.')
import ref
from lut import kmeans_lut
from common import GGUF, TE_GGUF, encode_prompt_ids
T_ = torch.from_numpy

def run(ids, drop, bits=None, prefix_exact=True):
    g = GGUF(TE_GGUF)
    L = len(ids)
    emb = g.get("token_embd.weight")
    h = T_(emb[np.array(ids)]).float(); del emb
    pos = torch.arange(L)
    mask = torch.full((L, L), float("-inf")).triu(1)
    for i in range(36):
        p = f"blk.{i}."
        Wx = {n: g.get(p + n + ".weight") for n in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]}
        Wq = {n: (kmeans_lut(w, bits, 8)[2] if bits else w) for n, w in Wx.items()}
        def layer(h, W, kv_prefix=None, p0=0):
            n = h.shape[0]
            x = ref.rms(h, T_(g.get(p + "attn_norm.weight")))
            q = (x @ T_(W["attn_q"]).T).view(n, 32, 128); k = (x @ T_(W["attn_k"]).T).view(n, 8, 128); v = (x @ T_(W["attn_v"]).T).view(n, 8, 128)
            q = ref.rms(q, T_(g.get(p + "attn_q_norm.weight"))); k = ref.rms(k, T_(g.get(p + "attn_k_norm.weight")))
            pp = torch.arange(p0, p0 + n)
            q = ref.rope_neox(q, pp, 5e6, 128); k = ref.rope_neox(k, pp, 5e6, 128)
            if kv_prefix is not None:
                k = torch.cat([kv_prefix[0], k]); v = torch.cat([kv_prefix[1], v])
            kk = k.repeat_interleave(4, 1); vv = v.repeat_interleave(4, 1)
            T = kk.shape[0]
            m = torch.full((n, T), float("-inf")).triu(1 + p0)
            s = torch.einsum("qhd,khd->hqk", q, kk) / math.sqrt(128) + m
            o = torch.einsum("hqk,khd->qhd", s.softmax(-1), vv).reshape(n, 4096)
            h = h + o @ T_(W["attn_output"]).T
            x = ref.rms(h, T_(g.get(p + "ffn_norm.weight")))
            a = F.silu(x @ T_(W["ffn_gate"]).T) * (x @ T_(W["ffn_up"]).T)
            return h + a @ T_(W["ffn_down"]).T, (k[: p0 + n], v[: p0 + n])
        if prefix_exact:
            hp, kvp = layer(h[:drop], {n: w for n, w in Wx.items()})
            hu, _ = layer(h[drop:], Wq, kv_prefix=kvp, p0=drop)
            h = torch.cat([hp, hu])
        else:
            h, _ = layer(h, Wq)
    return h[drop:]

if __name__ == "__main__":
    prompt = "a cute corgi wearing a red scarf sitting in a snowy park, photo"
    ids, drop = encode_prompt_ids(prompt)
    import glob
    r = np.load(sorted(glob.glob("../../out/te_*.npy"))[0])
    with torch.no_grad():
        for bits, pe in [(4, True), (6, True), (8, True), (4, False)]:
            e = run(ids, drop, bits, pe).numpy()
            cos = [(e[t] * r[t]).sum() / np.linalg.norm(e[t]) / np.linalg.norm(r[t]) for t in range(len(r))]
            print(f"lut{bits} prefix_exact={pe}: cos mean {np.mean(cos):.4f} min {np.min(cos):.4f}", flush=True)
