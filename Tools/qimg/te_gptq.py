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
import gptq_lut as GL  # noqa: E402
from gptq_lut import gptq_lut, dequant  # noqa: E402

H, NQ, NKV, HD, NL = 4096, 32, 8, 128, 36
DEV = GL.DEV
T_ = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEV)  # noqa: E731


def rope_neox(x, pos, theta, dim):
    inv = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    f = T_((pos.cpu().numpy()[:, None] * inv[None]).astype(np.float32))
    cos, sin = torch.cos(f), torch.sin(f)
    cos = torch.cat([cos, cos], -1)[:, None]
    sin = torch.cat([sin, sin], -1)[:, None]
    x1, x2 = x[..., : dim // 2], x[..., dim // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin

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
    m = torch.full((n, T), float("-inf"), device=DEV).triu(1 + P)
    s = torch.einsum("qhd,khd->hqk", q, kk) / math.sqrt(HD) + m
    return torch.einsum("hqk,khd->qhd", s.softmax(-1), vv).reshape(n, H)


def layer_fwd(norms, h, Wd, pk, pv, P):
    """User rows h [n, H] through layer with weights dict Wd (torch) and cached norms (na, nq, nk, nf)."""
    na, nq, nk, nf = norms
    n = h.shape[0]
    x = ref.rms(h, na)
    pos = torch.arange(P, P + n)
    q = rope_neox(ref.rms((x @ Wd["wq"].T).view(n, NQ, HD), nq), pos, 5e6, HD)
    k = rope_neox(ref.rms((x @ Wd["wk"].T).view(n, NKV, HD), nk), pos, 5e6, HD)
    v = (x @ Wd["wv"].T).view(n, NKV, HD)
    o = attn(q, torch.cat([pk, k]), torch.cat([pv, v]), P)
    h1 = h + o @ Wd["wo"].T
    x2 = ref.rms(h1, nf)
    a = F.silu(x2 @ Wd["wg"].T) * (x2 @ Wd["wu"].T)
    return h1 + a @ Wd["wd"].T


NAMES = [("wq", "attn_q", "x_attn"), ("wk", "attn_k", "x_attn"), ("wv", "attn_v", "x_attn"), ("wo", "attn_output", "x_o"),
         ("wg", "ffn_gate", "x_ffn"), ("wu", "ffn_up", "x_ffn"), ("wd", "ffn_down", "x_down")]


@torch.no_grad()
def main():
    import gc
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
        Wf = {n: g.get(p + t + ".weight") for n, t, _ in NAMES}
        na = T_(g.get(p + "attn_norm.weight"))
        nq = T_(g.get(p + "attn_q_norm.weight"))
        nk = T_(g.get(p + "attn_k_norm.weight"))
        nf = T_(g.get(p + "ffn_norm.weight"))
        norms = (na, nq, nk, nf)
        # exact prefix rows (fp weights), as baked into the ANE programs
        x = ref.rms(hp, na)
        pos = torch.arange(P)
        q = rope_neox(ref.rms((x @ T_(Wf["wq"]).T).view(P, NQ, HD), nq), pos, 5e6, HD)
        pk = rope_neox(ref.rms((x @ T_(Wf["wk"]).T).view(P, NKV, HD), nk), pos, 5e6, HD)
        pv = (x @ T_(Wf["wv"]).T).view(P, NKV, HD)
        kk, vv = pk.repeat_interleave(4, 1), pv.repeat_interleave(4, 1)
        s = torch.einsum("qhd,khd->hqk", q, kk) / math.sqrt(HD) + torch.full((P, P), float("-inf"), device=DEV).triu(1)
        hp1 = hp + torch.einsum("hqk,khd->qhd", s.softmax(-1), vv).reshape(P, H) @ T_(Wf["wo"]).T
        xf = ref.rms(hp1, nf)
        hp_next = hp1 + (F.silu(xf @ T_(Wf["wg"]).T) * (xf @ T_(Wf["wu"]).T)) @ T_(Wf["wd"]).T
        fpath = os.path.join(out, f"blk{i:02d}.npz")
        if os.path.exists(fpath):  # resume
            z = np.load(fpath)
            Wq = {nm: T_(dequant(z[nm + "_idx"].tobytes(), z[nm + "_lut"], z[nm + "_shape"], a.bits, 8)) for nm, _, _ in NAMES}
            hs = [layer_fwd(norms, h, Wq, pk, pv, P) for h in hs]
            he = [layer_fwd(norms, h, Wq, pk, pv, P) for h in he]
            hp = hp_next
            del Wf, Wq
            if DEV.type == "mps":
                torch.mps.empty_cache()
            print(f"layer {i}: resumed ({time.time() - t0:.1f}s)", flush=True)
            continue

        saved = {}
        errs = {}
        Wq = {}

        def prepare_woodbury(X_cat, percdamp=0.01):
            t_c = time.time()
            X_cat = torch.nan_to_num(X_cat.float(), nan=0.0, posinf=0.0, neginf=0.0)
            n, K = X_cat.shape
            diag = (X_cat * X_cat).sum(0)
            dead = ~(diag > 0)
            if dead.any():
                X_cat = X_cat.clone()
                X_cat[:, dead] = 0.0
            Xd = X_cat.cpu().double()
            G_xx = Xd @ Xd.T  # [n, n] float64 on CPU (981x981 -> 3ms!)
            base = max(float(diag.cpu().double().mean().item()), 1e-12)
            Hinv_cpu = None
            for pd in (percdamp, percdamp * 10, percdamp * 100, 1.0):
                try:
                    lam = pd * base
                    A = G_xx.clone()
                    A.diagonal().add_(lam)
                    LA, info = torch.linalg.cholesky_ex(A)
                    if int(info) != 0:
                        continue
                    V = torch.linalg.solve_triangular(LA, Xd, upper=False)  # [n, K] float64
                    Vf = V.float().to(DEV)
                    del V, LA, A
                    Hi = -(Vf.T @ Vf)
                    del Vf
                    Hi.mul_(1.0 / lam)
                    Hi.diagonal().add_(1.0 / lam)
                    Hi = 0.5 * (Hi + Hi.T)
                    U, info2 = torch.linalg.cholesky_ex(Hi, upper=True)
                    del Hi
                    if int(info2) != 0 or not torch.isfinite(U).all():
                        del U
                        continue
                    Hinv_cpu = U.cpu().numpy().astype(np.float32)
                    del U
                    break
                except Exception:
                    continue
            del Xd, G_xx
            if Hinv_cpu is None:
                Hinv_cpu = np.eye(K, dtype=np.float32)
            GL.sync()
            if DEV.type == "mps":
                torch.mps.empty_cache()
            GL.prof("cholesky", t_c)
            return Hinv_cpu, diag, dead

        def quant_stage(names, X_cat):
            prep = prepare_woodbury(X_cat)
            XT = X_cat.T.contiguous()
            del X_cat
            for nm in names:
                w0 = Wf.pop(nm)
                packed, pal, deq = gptq_lut(w0, bits=a.bits, group=8, blocksize=64, prepared=prep)
                rel = float(np.sqrt(((deq - w0) ** 2).mean() / (w0 ** 2).mean()))
                w0_t = T_(w0)
                ref_norm = float(torch.linalg.norm(w0_t @ XT).clamp(min=1e-12))
                out_e = float(torch.linalg.norm((T_(deq) - w0_t) @ XT)) / ref_norm if np.isfinite(rel) else float("inf")
                if not np.isfinite(out_e) or rel > 0.30 or out_e > 0.18:
                    from lut import kmeans_lut
                    pk_km, pl_km, dq_km = kmeans_lut(w0, a.bits, 8)
                    out_km = float(torch.linalg.norm((T_(dq_km) - w0_t) @ XT)) / ref_norm
                    if out_km < out_e:
                        rel_fb = float(np.sqrt(((dq_km - w0) ** 2).mean() / (w0 ** 2).mean()))
                        print(f"  layer {i} {nm}: GPTQ out_err {out_e:.3f} (rel {rel:.2f}) -> k-means {out_km:.3f} (rel {rel_fb:.3f})", flush=True)
                        packed, pal, deq, rel = pk_km, pl_km, dq_km, rel_fb
                del w0_t
                Wq[nm] = T_(deq)
                errs[nm] = round(rel, 3)
                saved[nm + "_idx"] = np.frombuffer(packed, np.uint8)
                saved[nm + "_lut"] = pal
                saved[nm + "_shape"] = np.array(w0.shape)
            del XT, prep

        # Stage 1: q/k/v share x_attn
        xs = [ref.rms(h, na) for h in hs]
        quant_stage(["wq", "wk", "wv"], torch.cat(xs, 0))
        # Stage 2: wo sees attention outputs from quantised q/k/v
        os_ = []
        for x_u in xs:
            nu = x_u.shape[0]
            pos_u = torch.arange(P, P + nu)
            qu = rope_neox(ref.rms((x_u @ Wq["wq"].T).view(nu, NQ, HD), nq), pos_u, 5e6, HD)
            ku = rope_neox(ref.rms((x_u @ Wq["wk"].T).view(nu, NKV, HD), nk), pos_u, 5e6, HD)
            vu = (x_u @ Wq["wv"].T).view(nu, NKV, HD)
            os_.append(attn(qu, torch.cat([pk, ku]), torch.cat([pv, vu]), P))
        del xs
        quant_stage(["wo"], torch.cat(os_, 0))
        # Stage 3: gate/up share x_ffn
        h1s = [h + o @ Wq["wo"].T for h, o in zip(hs, os_)]
        del os_
        x2s = [ref.rms(h1, nf) for h1 in h1s]
        quant_stage(["wg", "wu"], torch.cat(x2s, 0))
        # Stage 4: down sees SwiGLU activations from quantised gate/up
        as_ = [F.silu(x2 @ Wq["wg"].T) * (x2 @ Wq["wu"].T) for x2 in x2s]
        del x2s
        quant_stage(["wd"], torch.cat(as_, 0))

        tmp = fpath[:-4] + ".tmp.npz"
        np.savez(tmp, **saved)
        os.replace(tmp, fpath)
        hs = [h1 + a_u @ Wq["wd"].T for h1, a_u in zip(h1s, as_)]
        del h1s, as_
        he = [layer_fwd(norms, h, Wq, pk, pv, P) for h in he]
        hp = hp_next
        del Wf, Wq, saved
        gc.collect()
        if DEV.type == "mps":
            torch.mps.empty_cache()
        print(f"layer {i}: {time.time() - t0:.1f}s  rel {errs}  gptq {dict((k, round(v, 1)) for k, v in GL.PROF.items())}", flush=True)
        GL.PROF.clear()
    # evaluate against fp32 reference embeddings
    for prompt, e in zip(EVAL, he):
        path = os.path.join(ROOT, "out", f"te_{hashlib.sha1(prompt.encode()).hexdigest()[:10]}.npy")
        if not os.path.exists(path):
            continue
        r = np.load(path)
        e = e.cpu().numpy()
        cos = [(e[t] * r[t]).sum() / np.linalg.norm(e[t]) / np.linalg.norm(r[t]) for t in range(len(r))]
        print(f"EVAL '{prompt[:30]}…': cos mean {np.mean(cos):.4f} min {np.min(cos):.4f}", flush=True)


if __name__ == "__main__":
    main()
