"""Grouped-row LUT palettisation (1-D k-means per group of G consecutive output rows), torch-vectorised.

Produces the `constexpr_lut_to_dense` payload: indices packed LSB-first in row-major [N, K] order and an fp16
palette of shape [N/G, 2^bits].
"""
import numpy as np
import torch


def kmeans_lut(w, bits=4, group=8, iters=40, chunk=256, init="quantile"):
    """w: float array [N, K]. Returns (packed uint8 indices, fp16 lut [N/G, E], dequantised float32 [N, K]).
    init="quantile" puts the initial centroids at equal-count quantiles (density ~ p), which Lloyd iterations barely
    move away from in 1-D: the tails stay under-covered (8-bit, Gaussian: 1.5% rel. error vs 0.8% for a plain uniform
    quantiser). init="cuberoot" starts from the MSE-optimal companding density ~ p^(1/3) (Panter-Dite), estimated
    from the sorted samples: 8-bit Gaussian 0.75%, real Qwen3-VL vision weights 2-5x lower error than "quantile"."""
    N, K = w.shape
    assert N % group == 0, (N, group)
    E = 1 << bits
    G = N // group
    wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).view(G, group * K)
    idx_all = torch.empty(G, group * K, dtype=torch.uint8)
    lut_all = torch.empty(G, E, dtype=torch.float32)
    n = group * K
    for g0 in range(0, G, chunk):
        x = wt[g0:g0 + chunk]
        B = x.shape[0]
        xs, _ = torch.sort(x, dim=1)
        pre = torch.cat([torch.zeros(B, 1, dtype=torch.float64), xs.double().cumsum(1)], 1)
        q = (torch.arange(E, dtype=torch.float64) * 2 + 1) / (2 * E)
        pos = (q * n).long().clamp(max=n - 1)
        if init == "cuberoot":
            w8 = 8
            ii = torch.arange(n)
            gap = (xs[:, (ii + w8).clamp(max=n - 1)] - xs[:, (ii - w8).clamp(min=0)]).double().clamp(min=1e-30)
            dF = gap.pow(2.0 / 3.0)   # p^(1/3) dx with p ~ 1 / (n * local gap)
            F = dF.cumsum(1)
            F = F / F[:, -1:]
            pos = torch.searchsorted(F.contiguous(), q[None].expand(B, E).contiguous()).clamp(max=n - 1)
            c = xs.gather(1, pos)
        else:
            c = xs[:, pos].clone()  # quantile init [B, E]
        for _ in range(iters):
            bnd = 0.5 * (c[:, 1:] + c[:, :-1])  # [B, E-1]
            hi = torch.searchsorted(xs, bnd.contiguous())  # number of values < boundary
            lo = torch.cat([torch.zeros(B, 1, dtype=torch.long), hi], 1)
            hi = torch.cat([hi, torch.full((B, 1), n, dtype=torch.long)], 1)
            cnt = (hi - lo)
            s = pre.gather(1, hi) - pre.gather(1, lo)
            newc = torch.where(cnt > 0, (s / cnt.clamp(min=1)).float(), c)
            c, _ = torch.sort(newc, dim=1)
        c = c.half().float()  # palette is stored in fp16: assign against the stored values
        bnd = 0.5 * (c[:, 1:] + c[:, :-1])
        idx = torch.searchsorted(bnd.contiguous(), x.contiguous(), right=True)  # [B, n] in 0..E-1
        idx_all[g0:g0 + B] = idx.to(torch.uint8)
        lut_all[g0:g0 + B] = c
    deq = lut_all.gather(1, idx_all.long()).view(N, K).numpy()
    packed = pack_bits(idx_all.view(-1).numpy(), bits)
    return packed, lut_all.numpy().astype(np.float16), deq


def pack_bits(idx, bits):
    """Pack integer indices LSB-first into bytes."""
    idx = idx.astype(np.uint8)
    if bits == 8:
        return idx.tobytes()
    if bits == 4:
        return (idx[0::2] | (idx[1::2] << 4)).astype(np.uint8).tobytes()
    if bits == 2:
        return (idx[0::4] | (idx[1::4] << 2) | (idx[2::4] << 4) | (idx[3::4] << 6)).astype(np.uint8).tobytes()
    # generic (3, 5, 6 bits)
    n = idx.size
    bitsarr = ((idx[:, None] >> np.arange(bits, dtype=np.uint8)) & 1).astype(np.uint8).reshape(-1)
    pad = (-bitsarr.size) % 8
    bitsarr = np.concatenate([bitsarr, np.zeros(pad, np.uint8)])
    return np.packbits(bitsarr.reshape(-1, 8), axis=1, bitorder="little").reshape(-1).tobytes()


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(0)
    w = rng.standard_normal((4096, 4096)).astype(np.float32) * 0.02
    t0 = time.time()
    p, l, d = kmeans_lut(w, 4, 8)
    print("4096x4096 lut4:", time.time() - t0, "s  rel err", np.abs(d - w).mean() / np.abs(w).mean(), len(p))
