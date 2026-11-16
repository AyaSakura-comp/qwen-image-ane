# fp32 torch simulation with every activation rounded to fp16: the accuracy floor of an ideal fp16 engine.
# Vision-encoder experiment probe (exp/vision-enc); run from <repo>/out with ref npz files from ref_vision.py.
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "../Tools/qimg")
import warnings; warnings.filterwarnings("ignore")
import ref_vision as rv
z = np.load(sys.argv[1]); gh, gw = int(sys.argv[2]), int(sys.argv[3])
W = rv.VisionWeights()
r16 = lambda t: t.half().float()
cos, sin = (torch.from_numpy(t) for t in rv.rope_tables(gh, gw))
D, NH, HD = 1152, 16, 72
def block(i, x, mode):
    p = f"v.blk.{i}."
    G = lambda n: W.get(p + n)
    N = x.shape[0]
    h = r16(F.layer_norm(r16(x), (D,), eps=1e-6))
    w = G("attn_qkv.weight") * G("ln1.weight")[None]; b = G("attn_qkv.weight") @ G("ln1.bias") + G("attn_qkv.bias")
    qkv = r16(h @ r16(w).T + r16(b))
    q, k, v = qkv.view(N, 3, NH, HD).unbind(1)
    q = r16(q / np.sqrt(HD))
    q, k = r16(rv.rope_apply(q, r16(cos)[:, None], r16(sin)[:, None])), r16(rv.rope_apply(k, r16(cos)[:, None], r16(sin)[:, None]))
    s = r16(torch.einsum("qhd,khd->hqk", q, k))
    e = r16(torch.exp(s - s.max(-1, keepdim=True).values))
    if mode == "attn32": e = torch.exp(s - s.max(-1, keepdim=True).values)
    o = r16(r16(torch.einsum("hqk,khd->qhd", e, v)) / r16(e.sum(-1).T[..., None])).reshape(N, D)
    x1 = r16(x + r16(o @ r16(G("attn_out.weight")).T + r16(G("attn_out.bias"))))
    h = r16(F.layer_norm(x1, (D,), eps=1e-6))
    w1 = G("ffn_up.weight") * G("ln2.weight")[None]; b1 = G("ffn_up.weight") @ G("ln2.bias") + G("ffn_up.bias")
    u = r16(F.gelu(r16(h @ r16(w1).T + r16(b1)), approximate="tanh"))
    return r16(x1 + r16(u @ r16(G("ffn_down.weight")).T + r16(G("ffn_down.bias"))))
for mode in ["fp16", "attn32"]:
    x = torch.from_numpy(z["h-1"])
    for i in range(27):
        x = block(i, x, mode)
        if i in (8, 16, 24, 26): print(mode, "layer", i, "cos %.7f" % rv.cos_sim(x.numpy(), z[f"h{i}"]))
    print(mode, "main cos %.6f" % rv.cos_sim(rv.merger(W, x).numpy(), z["embeds"]))
