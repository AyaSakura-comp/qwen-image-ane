"""GPTQ with LUT palettes: calibration-aware rounding for `constexpr_lut_to_dense` weights.

The palette of each group of G output rows comes from importance-weighted 1-D k-means (weights = E[x_j^2] of the
input column), then columns are quantised one by one with the GPTQ error feedback (inverse-Hessian updates of the
not-yet-quantised columns), so the *output* error ||(W - Q) X|| is minimised instead of the weight error.
"""
import math

import numpy as np
import torch

from lut import pack_bits


def weighted_kmeans_palette(W, colw, bits, group, iters=30):
    """W [N, K] torch float32, colw [K] >= 0. Returns sorted palettes [N/G, E]."""
    N, K = W.shape
    E = 1 << bits
    G = N // group
    x = W.reshape(G, group * K)
    w = colw.repeat(group).unsqueeze(0).expand(G, -1)  # same column weights for every row of the group
    xs, order = torch.sort(x, dim=1)
    ws = torch.gather(w, 1, order).double() + 1e-12
    cw = torch.cat([torch.zeros(G, 1, dtype=torch.float64), ws.cumsum(1)], 1)
    cwx = torch.cat([torch.zeros(G, 1, dtype=torch.float64), (ws * xs.double()).cumsum(1)], 1)
    # init: weighted quantiles
    tot = cw[:, -1:]
    qs = (torch.arange(E, dtype=torch.float64) + 0.5) / E * tot
    pos = torch.searchsorted(cw[:, 1:].contiguous(), qs.contiguous()).clamp(max=group * K - 1)
    c = torch.gather(xs, 1, pos)
    for _ in range(iters):
        bnd = 0.5 * (c[:, 1:] + c[:, :-1])
        hi = torch.searchsorted(xs, bnd.contiguous())
        lo = torch.cat([torch.zeros(G, 1, dtype=torch.long), hi], 1)
        hi = torch.cat([hi, torch.full((G, 1), group * K, dtype=torch.long)], 1)
        sw = cw.gather(1, hi) - cw.gather(1, lo)
        sx = cwx.gather(1, hi) - cwx.gather(1, lo)
        newc = torch.where(sw > 1e-30, (sx / sw.clamp(min=1e-30)).float(), c)
        c, _ = torch.sort(newc, dim=1)
    return c.half().float()  # stored as fp16


def nearest(vals, pal):
    """vals [G, M], pal [G, E] sorted -> (quantised values, indices)."""
    E = pal.shape[1]
    bnd = 0.5 * (pal[:, 1:] + pal[:, :-1])
    idx = torch.searchsorted(bnd.contiguous(), vals.contiguous(), right=True).clamp(max=E - 1)
    return torch.gather(pal, 1, idx), idx


@torch.no_grad()
def gptq_lut(W, H, bits=4, group=8, blocksize=128, percdamp=0.01):
    """W [N, K] float32 (numpy or torch), H [K, K] = sum x x^T over calibration rows (torch float64/32).
    Returns (packed indices bytes, fp16 palette [N/G, E], dequantised float32 [N, K])."""
    W = torch.as_tensor(W, dtype=torch.float32).clone()
    H = torch.as_tensor(H, dtype=torch.float64).clone()
    N, K = W.shape
    G = N // group
    diag = torch.diag(H).clone()
    dead = diag <= 0
    H[dead, dead] = 1
    W[:, dead] = 0
    pal = weighted_kmeans_palette(W, diag.float().clamp(min=0) + 1e-8 * diag.mean().float(), bits, group)
    H = torch.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0)
    H = 0.5 * (H + H.T)
    base = torch.mean(torch.diag(H)).clamp(min=1e-12)
    Hinv = None
    for pd in (percdamp, percdamp * 10, percdamp * 100, 1.0):
        try:
            Hd = H + pd * base * torch.eye(K, dtype=torch.float64)
            L = torch.linalg.cholesky(Hd)
            Hi = torch.cholesky_inverse(L)
            Hinv = torch.linalg.cholesky(0.5 * (Hi + Hi.T), upper=True).float()
            break
        except Exception:
            continue
    if Hinv is None:  # give up on error feedback for this matrix: plain (weighted k-means) rounding
        Hinv = torch.eye(K, dtype=torch.float32)
    Q = torch.zeros_like(W)
    IDX = torch.zeros(N, K, dtype=torch.uint8)
    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        W1 = W[:, i1:i2].clone()
        Err = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            q, idx = nearest(w.view(G, group), pal)
            q = q.view(N)
            Q[:, i1 + i] = q
            IDX[:, i1 + i] = idx.view(N).to(torch.uint8)
            e = (w - q) / Hi[i, i]
            W1[:, i:] -= e.unsqueeze(1) * Hi[i, i:].unsqueeze(0)
            Err[:, i] = e
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    packed = pack_bits(IDX.view(G, group * K).view(-1).numpy(), bits)
    return packed, pal.numpy().astype(np.float16), Q.numpy()


def unpack_bits(packed, bits, n):
    b = np.frombuffer(packed, np.uint8)
    if bits == 4:
        out = np.empty(b.size * 2, np.uint8); out[0::2] = b & 15; out[1::2] = b >> 4
        return out[:n]
    if bits == 8:
        return b[:n].copy()
    bitsarr = np.unpackbits(b, bitorder="little")[: n * bits].reshape(n, bits)
    return (bitsarr * (1 << np.arange(bits))).sum(1).astype(np.uint8)


def dequant(packed, pal, shape, bits, group):
    N, K = int(shape[0]), int(shape[1])
    idx = unpack_bits(packed, bits, N * K).reshape(N // group, group * K)
    return np.take_along_axis(pal.astype(np.float32), idx.astype(np.int64), 1).reshape(N, K)


def out_err(W, Q, X):
    """relative output error ||(W-Q) X^T|| / ||W X^T|| for activations X [n, K]."""
    W = torch.as_tensor(W, dtype=torch.float32); Q = torch.as_tensor(Q, dtype=torch.float32)
    X = torch.as_tensor(X, dtype=torch.float32)
    return float(torch.linalg.norm((W - Q) @ X.T) / torch.linalg.norm(W @ X.T))


if __name__ == "__main__":
    import time
    from lut import kmeans_lut
    torch.manual_seed(0)
    K, N, n = 1024, 512, 4096
    # correlated activations with outlier channels
    X = torch.randn(n, K) @ (torch.randn(K, K) * 0.1 + torch.eye(K))
    X[:, :8] *= 30
    W = torch.randn(N, K) * 0.02
    H = (X.double().T @ X.double())
    for bits in (4, 6):
        _, _, d0 = kmeans_lut(W.numpy(), bits, 8)
        t0 = time.time(); _, _, d1 = gptq_lut(W, H, bits, 8)
        print(f"lut{bits}: plain k-means out err {out_err(W, d0, X):.4f}   gptq-lut {out_err(W, d1, X):.4f}  ({time.time()-t0:.1f}s)")
