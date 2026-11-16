"""Convert the Qwen3-VL-8B text decoder (GGUF) into direct-ANE programs: one causal prefill program per layer.

Output of the last program is the last decoder layer's hidden state before the final norm (what Qwen-Image reads).
GQA (32 q heads / 8 kv heads) is done by folding each group of 4 q heads into the row axis: q [1,8,4S,128].
  python convert_te.py --bits 4 --lp 256 [--layers 0,1]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GGUF, TE_GGUF, MODELS  # noqa: E402
from mil import Weights, Fn, program_text  # noqa: E402

H, NQ, NKV, HD, NL, F = 4096, 32, 8, 128, 36, 12288
PRE = 1.0  # residual pre-scale before RMSNorm (ANE layer_norm handles the 13k attention-sink values directly)


def layer_fn(fn, S, P):
    """User tokens only (S rows at positions P..P+S-1); the fixed system prompt's K/V (P tokens) are constants."""
    s4q, s4k = [1, S, NQ, HD], [1, S, NKV, HD]
    h = "a_h"
    hs = fn.mul(h, fn.scalar(PRE), [1, S, H])
    x = fn.rms_norm(hs, [1, S, H], weight="n_att", eps=1e-6 * PRE ** 2)
    q = fn.rms_norm(fn.reshape(fn.linear(x, "wq", [1, S, NQ * HD]), s4q), s4q, weight="n_q")
    k = fn.rms_norm(fn.reshape(fn.linear(x, "wk", [1, S, NKV * HD]), s4k), s4k, weight="n_k")
    v = fn.reshape(fn.linear(x, "wv", [1, S, NKV * HD]), s4k)
    q = fn.transpose(fn.rope_half(q, s4q, "d_cos", "e_sin"), [0, 2, 1, 3], [1, NQ, S, HD])
    q = fn.reshape(q, [1, NKV, 4 * S, HD])
    k = fn.transpose(fn.rope_half(k, s4k, "d_cos", "e_sin"), [0, 2, 1, 3], [1, NKV, S, HD])
    v = fn.transpose(v, [0, 2, 1, 3], [1, NKV, S, HD])
    T = P + S
    k = fn.concat(["pk", k], 2, [1, NKV, T, HD])
    v = fn.concat(["pv", v], 2, [1, NKV, T, HD])
    sc = fn.add(fn.matmul(q, k, [1, NKV, 4 * S, T], ty_=True), "j_mask", [1, NKV, 4 * S, T])
    o = fn.matmul(fn.softmax(sc, [1, NKV, 4 * S, T]), v, [1, NKV, 4 * S, HD])
    o = fn.reshape(fn.transpose(fn.reshape(o, [1, NQ, S, HD]), [0, 2, 1, 3], s4q), [1, S, H])
    h1 = fn.add(h, fn.linear(o, "wo", [1, S, H]), [1, S, H])
    x2 = fn.rms_norm(fn.mul(h1, fn.scalar(PRE), [1, S, H]), [1, S, H], weight="n_ffn", eps=1e-6 * PRE ** 2)
    a = fn.mul(fn.silu(fn.linear(x2, "wg", [1, S, F]), [1, S, F]), fn.linear(x2, "wu", [1, S, F]), [1, S, F])
    fn.add(h1, fn.linear(a, "wd", [1, S, H]), [1, S, H], name="o_h")
    fn.output("o_h")


def layer_fn_chunk(fn, S, P, TC):
    """Chunked prefill for long prompts (image edits: ~800 tokens with the vision tokens): S rows of a chunk attend to
    the baked system K/V (P), the K/V of earlier chunks passed in (b_kc / c_vc, TC rows, unused rows masked) and
    themselves (causal); the chunk's own K/V (after RoPE) are returned for the next chunks. cos/sin carry the
    interleaved M-RoPE angles of each row, so vision tokens get their 3D positions."""
    s4q, s4k = [1, S, NQ, HD], [1, S, NKV, HD]
    h = "a_h"
    x = fn.rms_norm(h, [1, S, H], weight="n_att", eps=1e-6)
    q = fn.rms_norm(fn.reshape(fn.linear(x, "wq", [1, S, NQ * HD]), s4q), s4q, weight="n_q")
    k = fn.rms_norm(fn.reshape(fn.linear(x, "wk", [1, S, NKV * HD]), s4k), s4k, weight="n_k")
    v = fn.reshape(fn.linear(x, "wv", [1, S, NKV * HD]), s4k)
    q = fn.transpose(fn.rope_half(q, s4q, "d_cos", "e_sin"), [0, 2, 1, 3], [1, NQ, S, HD])
    q = fn.reshape(q, [1, NKV, 4 * S, HD])
    k = fn.transpose(fn.rope_half(k, s4k, "d_cos", "e_sin"), [0, 2, 1, 3], [1, NKV, S, HD], name="o_k")
    v = fn.transpose(v, [0, 2, 1, 3], [1, NKV, S, HD], name="o_v")
    T = P + TC + S
    kk = fn.concat(["pk", "b_kc", k], 2, [1, NKV, T, HD])
    vv = fn.concat(["pv", "c_vc", v], 2, [1, NKV, T, HD])
    sc = fn.add(fn.matmul(q, kk, [1, NKV, 4 * S, T], ty_=True), "j_mask", [1, NKV, 4 * S, T])
    o = fn.matmul(fn.softmax(sc, [1, NKV, 4 * S, T]), vv, [1, NKV, 4 * S, HD])
    o = fn.reshape(fn.transpose(fn.reshape(o, [1, NQ, S, HD]), [0, 2, 1, 3], s4q), [1, S, H])
    h1 = fn.add(h, fn.linear(o, "wo", [1, S, H]), [1, S, H])
    x2 = fn.rms_norm(h1, [1, S, H], weight="n_ffn", eps=1e-6)
    a = fn.mul(fn.silu(fn.linear(x2, "wg", [1, S, F]), [1, S, F]), fn.linear(x2, "wu", [1, S, F]), [1, S, F])
    fn.add(h1, fn.linear(a, "wd", [1, S, H]), [1, S, H], name="o_h")
    for o_ in ("o_h", "o_k", "o_v"):
        fn.output(o_)


CHUNK_TC = int(os.environ.get("QIMG_TE_TC", "1280"))   # max cached rows for chunked prefill (0 = T2I-only programs)


def system_prefix_kv(g, ids):
    """Exact (fp32, GGUF weights) per-layer K/V of the fixed system-prompt tokens: list of (k, v) [8, P, 128]."""
    import torch
    import ref
    T_ = torch.from_numpy
    P = len(ids)
    emb = g.get("token_embd.weight")
    h = T_(emb[np.array(ids)]).float()
    del emb
    pos = torch.arange(P)
    mask = torch.full((P, P), float("-inf")).triu(1)
    out = []
    with torch.no_grad():
        for i in range(NL):
            p = f"blk.{i}."
            G = lambda n: T_(g.get(p + n))  # noqa: E731
            x = ref.rms(h, G("attn_norm.weight"))
            q = (x @ G("attn_q.weight").T).view(P, NQ, HD)
            k = (x @ G("attn_k.weight").T).view(P, NKV, HD)
            v = (x @ G("attn_v.weight").T).view(P, NKV, HD)
            q = ref.rope_neox(ref.rms(q, G("attn_q_norm.weight")), pos, 5e6, HD)
            k = ref.rope_neox(ref.rms(k, G("attn_k_norm.weight")), pos, 5e6, HD)
            out.append((k.permute(1, 0, 2).numpy().copy(), v.permute(1, 0, 2).numpy().copy()))
            kk, vv = k.repeat_interleave(4, 1), v.repeat_interleave(4, 1)
            s = torch.einsum("qhd,khd->hqk", q, kk) / np.sqrt(HD) + mask
            o = torch.einsum("hqk,khd->qhd", s.softmax(-1), vv).reshape(P, H)
            h = h + o @ G("attn_output.weight").T
            x = ref.rms(h, G("ffn_norm.weight"))
            h = h + (torch.nn.functional.silu(x @ G("ffn_gate.weight").T) * (x @ G("ffn_up.weight").T)) @ G("ffn_down.weight").T
    return out


def build_layer(g, i, S, bits, group, outdir, prefix_kv, keep_deq=False, quant=None):
    W = Weights(bits, group)
    p = f"blk.{i}."
    deq = {}
    z = np.load(os.path.join(quant, f"blk{i:02d}.npz")) if quant else None
    for n, t in [("wq", "attn_q"), ("wk", "attn_k"), ("wv", "attn_v"), ("wo", "attn_output"),
                 ("wg", "ffn_gate"), ("wu", "ffn_up"), ("wd", "ffn_down")]:
        if z is not None:
            W.lut_pre(n, z[n + "_idx"].tobytes(), z[n + "_lut"], z[n + "_shape"], bits, group)
        else:
            deq[n] = W.lut(n, g.get(p + t + ".weight"))
    W.fp16("n_att", g.get(p + "attn_norm.weight"))
    W.fp16("n_ffn", g.get(p + "ffn_norm.weight"))
    W.fp16("n_q", g.get(p + "attn_q_norm.weight") / np.sqrt(HD))  # 1/sqrt(d) folded into the q norm
    W.fp16("n_k", g.get(p + "attn_k_norm.weight"))
    pk, pv = prefix_kv[i]
    P = pk.shape[1]
    W.fp16("pk", pk[None]); W.fp16("pv", pv[None])
    ins = [("a_h", [1, S, H]), ("d_cos", [1, S, 1, HD]), ("e_sin", [1, S, 1, HD]), ("j_mask", [1, 1, 4 * S, P + S])]
    outs = [("o_h", [1, S, H])]
    fn = Fn("p0_prefill", ins, W)
    layer_fn(fn, S, P)
    fns, procs = [fn], [{"name": "p0_prefill", "S": S, "inputs": ins, "outputs": outs}]
    if CHUNK_TC:
        SC, TC = 256, CHUNK_TC
        ins2 = [("a_h", [1, SC, H]), ("b_kc", [1, NKV, TC, HD]), ("c_vc", [1, NKV, TC, HD]), ("d_cos", [1, SC, 1, HD]),
                ("e_sin", [1, SC, 1, HD]), ("j_mask", [1, 1, 4 * SC, P + TC + SC])]
        outs2 = [("o_h", [1, SC, H]), ("o_k", [1, NKV, SC, HD]), ("o_v", [1, NKV, SC, HD])]
        f2 = Fn("p1_chunk", ins2, W)
        layer_fn_chunk(f2, SC, P, TC)
        fns.append(f2)
        procs.append({"name": "p1_chunk", "S": SC, "TC": TC, "inputs": ins2, "outputs": outs2})
    name = f"te_l{i:02d}"
    base = os.path.join(outdir, name)
    open(base + ".mil", "w").write(program_text(fns))
    open(base + ".bin", "wb").write(W.blob.finish())
    entry = {"name": name, "mil": name + ".mil", "bin": name + ".bin", "procs": procs, "weight_bytes": W.stats["bytes"]}
    return entry, (deq if keep_deq else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lp", type=int, default=256, help="max user tokens (after the fixed system prompt)")
    ap.add_argument("--layers", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quant", default=None, help="GPTQ-LUT dir (models/quant/te_gptqN) instead of plain k-means")
    a = ap.parse_args()
    out = a.out or os.path.join(MODELS, "ane", f"te_lut{a.bits}")
    os.makedirs(out, exist_ok=True)
    g = GGUF(TE_GGUF)
    from common import tokenizer, SYS_ONLY
    sys_ids = tokenizer().encode(SYS_ONLY, add_special_tokens=False).ids
    t0 = time.time()
    pkv = system_prefix_kv(g, sys_ids)
    print(f"system prefix K/V ({len(sys_ids)} tokens) in {time.time() - t0:.1f}s", flush=True)
    mpath = os.path.join(out, "manifest.json")
    man = json.load(open(mpath)) if os.path.exists(mpath) else {"programs": {}}
    man.update({"kind": "te", "bits": a.bits, "group": a.group, "lp": a.lp, "rope_theta": 5e6, "prefix_ids": sys_ids})
    layers = range(NL) if a.layers is None else [int(x) for x in a.layers.split(",")]
    for i in layers:
        t0 = time.time()
        e, _ = build_layer(g, i, a.lp, a.bits, a.group, out, pkv, quant=a.quant)
        man["programs"][e["name"]] = e
        json.dump(man, open(mpath, "w"), indent=1)
        print(f"layer {i}: {e['weight_bytes'] / 1e6:.0f} MB in {time.time() - t0:.1f}s", flush=True)
