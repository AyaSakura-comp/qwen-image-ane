"""GPTQ-LUT quantisation of the Qwen3-VL-8B text decoder, calibrated on user-token activations.

Layer by layer (inputs propagated through the already-quantised layers; the fixed system prompt stays exact, as on
the ANE). Saves models/quant/te_lut{bits}/blk{i}.npz with packed indices + palettes, then evaluates the cosine of the
final embeddings against the fp32 reference on held-out prompts.
  python te_gptq.py --bits 4
"""
import argparse
import hashlib
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref  # noqa: E402
from common import GGUF, TE_GGUF, MODELS, ROOT, tokenizer, SYS_ONLY, T2I_TEMPLATE  # noqa: E402
from gptq_lut import gptq_lut, dequant  # noqa: E402

H, NQ, NKV, HD, NL = 4096, 32, 8, 128, 36
T_ = torch.from_numpy

CALIB = """a photo of a cat sleeping on a windowsill in the afternoon sun
anime girl with twin tails and a school uniform standing under cherry blossoms, detailed illustration
a futuristic city skyline at night with neon signs and flying cars, cinematic lighting
a bowl of ramen with a soft-boiled egg, chashu pork and green onions, food photography
watercolor painting of a lighthouse on a rocky coast during a storm
a cute chibi fox character holding a lantern, flat vector art, pastel colors
portrait of an elderly man with a white beard, dramatic rembrandt lighting, oil painting
一隻穿著和服的橘貓坐在京都的寺廟前，水彩風格
可愛的兔耳少女在圖書館看書，日系動漫插畫，柔和光線
赛博朋克风格的上海外滩夜景，霓虹灯，雨夜
a minimalist poster with the text "SUMMER SALE 50% OFF" in bold red letters on a white background
a cozy wooden cabin in a snowy forest with warm light coming from the windows
macro photograph of a dragonfly on a leaf with morning dew drops
a knight in shining armor riding a white horse through a misty valley, fantasy art
an isometric illustration of a tiny coffee shop with plants and a chalkboard menu
a girl with long black hair and fox ears wearing a red hoodie, anime style, sitting on a rooftop at sunset
a vintage car parked on a street in Havana, bright colors, film photography
a dragon made of clouds flying over mountains at dawn
a infographic about the water cycle with arrows, labels and clouds, clean flat design
close-up of a smiling woman with freckles, natural light, 85mm lens, shallow depth of field
a group of penguins wearing scarves ice skating on a frozen lake, children's book illustration
a bento box with rice balls shaped like bears, octopus sausages and tamagoyaki
ancient chinese ink painting of mountains, a small boat and a fisherman on the river
a magical girl transformation scene with sparkles and ribbons, anime key visual
steampunk airship docked at a floating island, highly detailed digital art
a white rabbit wearing a waistcoat and holding a pocket watch, victorian illustration
an astronaut playing guitar on the moon with earth in the background
a street food stall in Taipei night market with steam and colorful signs
a cat girl maid serving tea in a cafe, cute anime illustration, soft colors
a gothic cathedral interior with stained glass windows and light rays
a pixel art landscape of a village with a windmill and a river
logo design for a bakery called "Sakura Bread" with a cherry blossom and a croissant
an underwater coral reef with tropical fish and sea turtles, vivid colors
a samurai standing in a bamboo forest during heavy rain, cinematic
a cute robot watering flowers in a greenhouse, 3d render, soft lighting
a bunny girl idol singing on a stage with colorful spotlights, anime style
a fluffy shiba inu puppy in a basket of autumn leaves
a detailed map of a fantasy kingdom with castles, forests and rivers, parchment style
a girl in a yellow raincoat jumping in puddles, studio ghibli style
a still life of fruits and a wine glass on a wooden table, classical painting""".strip().split("\n")
EVAL = ["a cute corgi wearing a red scarf sitting in a snowy park, photo",
        "anime illustration, a cheerful bunny girl with long silver hair, fluffy white rabbit ears and big red eyes, wearing an oversized pastel pink hoodie with a carrot pattern, holding a cup of tea, sitting by a sunny window with cherry blossoms outside, soft lighting, highly detailed, vibrant colors, 2D anime style"]


def user_ids(tok, prompt):
    ids = tok.encode(T2I_TEMPLATE.format(prompt), add_special_tokens=False).ids
    P = len(tok.encode(SYS_ONLY, add_special_tokens=False).ids)
    return ids[:P], ids[P:]


def attn(q, k, v, P):
    """q [n,32,128] user rows at positions P.., k/v [P+n, 8, 128] incl. prefix; causal over user rows."""
    n = q.shape[0]
    kk, vv = k.repeat_interleave(4, 1), v.repeat_interleave(4, 1)
    T = kk.shape[0]
    m = torch.full((n, T), float("-inf")).triu(1 + P)
    s = torch.einsum("qhd,khd->hqk", q, kk) / math.sqrt(HD) + m
    return torch.einsum("hqk,khd->qhd", s.softmax(-1), vv).reshape(n, H)


def layer_fwd(g, p, h, Wd, pk, pv, P, collect=None):
    """User rows h [n, H] through layer with weights dict Wd (torch). Returns new h; collect(name, X) gets inputs."""
    n = h.shape[0]
    G = lambda nm: T_(g.get(p + nm))  # noqa: E731
    x = ref.rms(h, G("attn_norm.weight"))
    if collect: collect("x_attn", x)
    pos = torch.arange(P, P + n)
    q = ref.rope_neox(ref.rms((x @ Wd["wq"].T).view(n, NQ, HD), G("attn_q_norm.weight")), pos, 5e6, HD)
    k = ref.rope_neox(ref.rms((x @ Wd["wk"].T).view(n, NKV, HD), G("attn_k_norm.weight")), pos, 5e6, HD)
    v = (x @ Wd["wv"].T).view(n, NKV, HD)
    o = attn(q, torch.cat([pk, k]), torch.cat([pv, v]), P)
    if collect: collect("x_o", o)
    h1 = h + o @ Wd["wo"].T
    x2 = ref.rms(h1, G("ffn_norm.weight"))
    if collect: collect("x_ffn", x2)
    a = F.silu(x2 @ Wd["wg"].T) * (x2 @ Wd["wu"].T)
    if collect: collect("x_down", a)
    return h1 + a @ Wd["wd"].T


NAMES = [("wq", "attn_q", "x_attn"), ("wk", "attn_k", "x_attn"), ("wv", "attn_v", "x_attn"), ("wo", "attn_output", "x_o"),
         ("wg", "ffn_gate", "x_ffn"), ("wu", "ffn_up", "x_ffn"), ("wd", "ffn_down", "x_down")]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--layers", type=int, default=NL)
    a = ap.parse_args()
    out = os.path.join(MODELS, "quant", f"te_gptq{a.bits}")
    os.makedirs(out, exist_ok=True)
    tok = tokenizer()
    g = GGUF(TE_GGUF)
    emb = g.get("token_embd.weight")
    pre, _ = user_ids(tok, "x")
    P = len(pre)
    calib = [user_ids(tok, s)[1] for s in CALIB]
    evals = [user_ids(tok, s)[1] for s in EVAL]
    hp = T_(emb[np.array(pre)]).float()
    hs = [T_(emb[np.array(u)]).float() for u in calib]
    he = [T_(emb[np.array(u)]).float() for u in evals]
    del emb
    print(f"calibration: {len(calib)} prompts, {sum(len(u) for u in calib)} user tokens; prefix {P}", flush=True)
    for i in range(a.layers):
        t0 = time.time()
        p = f"blk.{i}."
        Wf = {n: T_(g.get(p + t + ".weight")) for n, t, _ in NAMES}
        # exact prefix rows (fp weights), as baked into the ANE programs
        G = lambda nm: T_(g.get(p + nm))  # noqa: E731
        x = ref.rms(hp, G("attn_norm.weight"))
        pos = torch.arange(P)
        q = ref.rope_neox(ref.rms((x @ Wf["wq"].T).view(P, NQ, HD), G("attn_q_norm.weight")), pos, 5e6, HD)
        pk = ref.rope_neox(ref.rms((x @ Wf["wk"].T).view(P, NKV, HD), G("attn_k_norm.weight")), pos, 5e6, HD)
        pv = (x @ Wf["wv"].T).view(P, NKV, HD)
        kk, vv = pk.repeat_interleave(4, 1), pv.repeat_interleave(4, 1)
        s = torch.einsum("qhd,khd->hqk", q, kk) / math.sqrt(HD) + torch.full((P, P), float("-inf")).triu(1)
        hp1 = hp + torch.einsum("hqk,khd->qhd", s.softmax(-1), vv).reshape(P, H) @ Wf["wo"].T
        xf = ref.rms(hp1, G("ffn_norm.weight"))
        hp_next = hp1 + (F.silu(xf @ Wf["wg"].T) * (xf @ Wf["wu"].T)) @ Wf["wd"].T
        # GPTQ in data-flow order: q/k/v, then o, then gate/up, then down (each stage sees quantised predecessors)
        Wq = dict(Wf)
        saved = {}
        fpath = os.path.join(out, f"blk{i:02d}.npz")
        if os.path.exists(fpath):  # resume
            z = np.load(fpath)
            for nm, _, _ in NAMES:
                Wq[nm] = T_(dequant(z[nm + "_idx"].tobytes(), z[nm + "_lut"], z[nm + "_shape"], a.bits, 8))
            hs = [layer_fwd(g, p, h, Wq, pk, pv, P) for h in hs]
            he = [layer_fwd(g, p, h, Wq, pk, pv, P) for h in he]
            hp = hp_next
            print(f"layer {i}: resumed", flush=True)
            continue
        for stage in (["wq", "wk", "wv"], ["wo"], ["wg", "wu"], ["wd"]):
            inp = {nm: inp_name for nm, _, inp_name in NAMES}[stage[0]]
            Hs = None
            def collect(name, X):
                nonlocal Hs
                if name == inp:
                    Xd = X.double()
                    Hs = Xd.T @ Xd if Hs is None else Hs + Xd.T @ Xd
            for h in hs:
                layer_fwd(g, p, h, Wq, pk, pv, P, collect)
            for nm in stage:
                packed, pal, deq = gptq_lut(Wf[nm].numpy(), Hs, a.bits, 8)
                Wq[nm] = T_(deq)
                saved[nm + "_idx"] = np.frombuffer(packed, np.uint8)
                saved[nm + "_lut"] = pal
                saved[nm + "_shape"] = np.array(Wf[nm].shape)
        np.savez(os.path.join(out, f"blk{i:02d}.npz"), **saved)
        hs = [layer_fwd(g, p, h, Wq, pk, pv, P) for h in hs]
        he = [layer_fwd(g, p, h, Wq, pk, pv, P) for h in he]
        hp = hp_next
        print(f"layer {i}: {time.time() - t0:.1f}s", flush=True)
    # evaluate against fp32 reference embeddings
    for prompt, e in zip(EVAL, he):
        path = os.path.join(ROOT, "out", f"te_{hashlib.sha1(prompt.encode()).hexdigest()[:10]}.npy")
        if not os.path.exists(path):
            continue
        r = np.load(path)
        e = e.numpy()
        cos = [(e[t] * r[t]).sum() / np.linalg.norm(e[t]) / np.linalg.norm(r[t]) for t in range(len(r))]
        print(f"EVAL '{prompt[:30]}…': cos mean {np.mean(cos):.4f} min {np.min(cos):.4f}", flush=True)


if __name__ == "__main__":
    main()
