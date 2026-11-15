"""GPTQ with LUT palettes: calibration-aware rounding for `constexpr_lut_to_dense` weights.

The palette of each group of G output rows comes from importance-weighted 1-D k-means (weights = E[x_j^2] of the
input column), then columns are quantised one by one with the GPTQ error feedback (inverse-Hessian updates of the
not-yet-quantised columns), so the *output* error ||(W - Q) X|| is minimised instead of the weight error.
"""
import math
import os
import time

import numpy as np
import torch

DEV = torch.device(os.environ.get("QDEV", "mps" if torch.backends.mps.is_available() else "cpu"))
PROF = {}


def prof(k, t0):
    PROF[k] = PROF.get(k, 0.0) + time.time() - t0
    return time.time()


def sync():
    if DEV.type == "mps":
        torch.mps.synchronize()

from lut import pack_bits


def weighted_kmeans_palette(W, colw, bits, group, iters=30):
    """W [N, K] torch float32, colw [K] >= 0. Returns sorted palettes [N/G, E] (on W's device; fp32 sums on MPS)."""
    N, K = W.shape
    E = 1 << bits
    G = N // group
    dt = torch.float32 if W.device.type == "mps" else torch.float64
    x = W.reshape(G, group * K)
    w = colw.to(W.device).repeat(group).unsqueeze(0).expand(G, -1)  # same column weights for every row of the group
    xs, order = torch.sort(x, dim=1)
    ws = torch.gather(w, 1, order).to(dt)
    ws = ws / ws.mean(1, keepdim=True).clamp(min=1e-30) + 1e-6
    z = torch.zeros(G, 1, dtype=dt, device=W.device)
    cw = torch.cat([z, ws.cumsum(1)], 1)
    cwx = torch.cat([z, (ws * xs.to(dt)).cumsum(1)], 1)
    # init: weighted quantiles
    tot = cw[:, -1:]
    qs = (torch.arange(E, dtype=dt, device=W.device) + 0.5) / E * tot
    pos = torch.searchsorted(cw[:, 1:].contiguous(), qs.contiguous()).clamp(max=group * K - 1)
    c = torch.gather(xs, 1, pos)
    for _ in range(iters):
        bnd = 0.5 * (c[:, 1:] + c[:, :-1])
        hi = torch.searchsorted(xs, bnd.contiguous())
        lo = torch.cat([torch.zeros(G, 1, dtype=torch.long, device=W.device), hi], 1)
        hi = torch.cat([hi, torch.full((G, 1), group * K, dtype=torch.long, device=W.device)], 1)
        sw = cw.gather(1, hi) - cw.gather(1, lo)
        sx = cwx.gather(1, hi) - cwx.gather(1, lo)
        newc = torch.where(sw > 1e-12, (sx / sw.clamp(min=1e-12)).float(), c)
        c, _ = torch.sort(newc, dim=1)
    return c.half().float()  # stored as fp16


def nearest(vals, pal):
    """vals [G, M], pal [G, E] sorted -> (quantised values, indices)."""
    E = pal.shape[1]
    bnd = 0.5 * (pal[:, 1:] + pal[:, :-1])
    idx = torch.searchsorted(bnd.contiguous(), vals.contiguous(), right=True).clamp(max=E - 1)
    return torch.gather(pal, 1, idx), idx


@torch.no_grad()
def prepare_hessian(H, percdamp=0.01):
    """Precompute (Hinv_cpu [K, K] float32, diag [K] float32 on DEV, dead [K] bool on DEV) once per stage Hessian."""
    t0 = time.time()
    H = torch.as_tensor(H, dtype=torch.float32, device=DEV).clone()
    K = H.shape[0]
    H.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    diag = H.diagonal().clone()
    dead = ~(diag > 0)
    if dead.any():
        idx = dead.nonzero(as_tuple=True)[0]
        H[idx, idx] = 1.0
    H = 0.5 * (H + H.T)
    base = float(H.diagonal().mean().clamp(min=1e-12))
    Hinv_cpu = None
    for pd in (percdamp, percdamp * 10, percdamp * 100, 1.0):
        try:
            Hd = H.clone()
            Hd.diagonal().add_(pd * base)
            L, info = torch.linalg.cholesky_ex(Hd)
            del Hd
            if int(info) != 0:
                del L
                continue
            Hi = torch.cholesky_inverse(L)
            del L
            Hi = 0.5 * (Hi + Hi.T)
            U, info = torch.linalg.cholesky_ex(Hi, upper=True)
            del Hi
            if int(info) != 0 or not torch.isfinite(U).all():
                del U
                continue
            Hinv_cpu = U.cpu().numpy().astype(np.float32)
            del U
            break
        except Exception:
            continue
    del H
    if Hinv_cpu is None:
        Hinv_cpu = np.eye(K, dtype=np.float32)
    sync()
    if DEV.type == "mps":
        torch.mps.empty_cache()
    prof("cholesky", t0)
    return Hinv_cpu, diag, dead


@torch.no_grad()
def gptq_lut(W, H=None, bits=4, group=8, blocksize=128, percdamp=0.01, prepared=None):
    """W [N, K] float32 (numpy or torch), H [K, K] = sum x x^T over calibration rows (or pass `prepared` from prepare_hessian).
    Returns (packed indices bytes, fp16 palette [N/G, E], dequantised float32 [N, K])."""
    if prepared is None:
        Hinv_cpu, diag, dead = prepare_hessian(H, percdamp)
    else:
        Hinv_cpu, diag, dead = prepared
    t0 = time.time()
    W = torch.as_tensor(W, dtype=torch.float32, device=DEV).clone()
    N, K = W.shape
    G = N // group
    if dead.any():
        W[:, dead] = 0
    pal = weighted_kmeans_palette(W, diag.clamp(min=0) + 1e-8 * diag.mean(), bits, group)
    if not torch.isfinite(pal).all():  # never let a broken palette through: fall back to unweighted k-means
        pal = weighted_kmeans_palette(W, torch.ones_like(diag), bits, group)
    Pn = pal.cpu().numpy().astype(np.float32)
    Wn = W.cpu().numpy()
    del W, pal
    sync()
    if DEV.type == "mps":
        torch.mps.empty_cache()
    t0 = prof("palette", t0)
    if HAVE_NUMBA:
        Wt = torch.from_numpy(Wn)
        Ht = torch.from_numpy(Hinv_cpu)
        Qn = np.empty((N, K), np.float32); In = np.empty((N, K), np.uint8)
        for i1 in range(0, K, blocksize):
            i2 = min(i1 + blocksize, K)
            W1 = Wn[:, i1:i2].copy()
            E1 = np.empty_like(W1)
            _gptq_block(W1, np.ascontiguousarray(Hinv_cpu[i1:i2, i1:i2]), Pn, group, Qn[:, i1:i2], In[:, i1:i2], E1)
            if i2 < K:   # lazy update of the remaining columns: one AMX sgemm on CPU (no GPU sync)
                Wt[:, i2:].addmm_(torch.from_numpy(E1), Ht[i1:i2, i2:], alpha=-1.0)
        t0 = prof("columns", t0)
        packed = pack_bits(In.reshape(G, group * K).reshape(-1), bits)
        prof("pack", t0)
        return packed, Pn.astype(np.float16), Qn
    W = torch.from_numpy(Wn).to(DEV)
    Hinv = torch.from_numpy(Hinv_cpu).to(DEV)
    pal_t = torch.from_numpy(Pn).to(DEV)
    Q = torch.zeros_like(W)
    IDX = torch.zeros(N, K, dtype=torch.uint8, device=DEV)
    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        W1 = W[:, i1:i2].clone()
        Err = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        Q1, I1 = nearest_block_gptq(W1, Err, Hi, pal_t, G, group)
        Q[:, i1:i2] = Q1
        IDX[:, i1:i2] = I1
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    sync(); t0 = prof("columns", t0)
    packed = pack_bits(IDX.view(G, group * K).reshape(-1).cpu().numpy(), bits)
    out = Q.cpu().numpy()
    prof("pack", t0)
    return packed, Pn.astype(np.float16), out


try:
    import numba

    @numba.njit(parallel=True, fastmath=True, cache=True)
    def _gptq_block(W1, Hi, pal, group, Q1, I1, E1):
        """GPTQ sweep over one column block, rows in parallel (each row's recurrence is independent).
        W1 [N, B] (modified), Hi [B, B] block of the upper Cholesky of H^-1, pal [N/group, E] sorted."""
        N, B = W1.shape
        E = pal.shape[1]
        for r in numba.prange(N):
            g = r // group
            for i in range(B):
                w = W1[r, i]
                lo, hi = 0, E - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if w >= 0.5 * (pal[g, mid] + pal[g, mid + 1]):
                        lo = mid + 1
                    else:
                        hi = mid
                q = pal[g, lo]
                Q1[r, i] = q
                I1[r, i] = lo
                e = (w - q) / Hi[i, i]
                E1[r, i] = e
                for j in range(i + 1, B):
                    W1[r, j] -= e * Hi[i, j]
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False


def nearest_block_gptq(W1, Err, Hi, pal, G, group):
    """GPTQ inner loop over one column block (in place on W1/Err)."""
    N, B = W1.shape
    E = pal.shape[1]
    bnd = 0.5 * (pal[:, 1:] + pal[:, :-1]).contiguous()  # [G, E-1]
    Q1 = torch.empty_like(W1)
    I1 = torch.empty(N, B, dtype=torch.uint8, device=W1.device)
    d = torch.diagonal(Hi).clone()
    for i in range(B):
        w = W1[:, i]
        idx = torch.searchsorted(bnd, w.view(G, group).contiguous(), right=True).clamp_(max=E - 1)
        q = torch.gather(pal, 1, idx).view(N)
        Q1[:, i] = q
        I1[:, i] = idx.view(N).to(torch.uint8)
        e = (w - q) / d[i]
        W1[:, i:] -= e.unsqueeze(1) * Hi[i, i:].unsqueeze(0)
        Err[:, i] = e
    return Q1, I1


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
