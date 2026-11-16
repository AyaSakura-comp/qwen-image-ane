"""Compare edit outputs: PSNR (whole image, inside/outside the edit region) + side-by-side sheet.
  python cmp_edit.py input.png sdcpp.png ours.png [more.png ...] --box x0,y0,x1,y1 --out sheet.jpg
"""
import argparse
import math

import numpy as np
from PIL import Image, ImageDraw


def load(p, size=None):
    im = Image.open(p).convert("RGB")
    if size and im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im).astype(np.float64) / 255.0


def psnr(a, b, m=None):
    d = (a - b) ** 2
    mse = d[m].mean() if m is not None else d.mean()
    return 10 * math.log10(1.0 / max(mse, 1e-12))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--box", default=None, help="edit region x0,y0,x1,y1 (excluded from the 'outside' PSNR)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ims = [load(p) for p in a.images]
    H, W = ims[0].shape[:2]
    ims = [load(p, (W, H)) for p in a.images]
    m = np.ones((H, W), bool)
    if a.box:
        x0, y0, x1, y1 = map(int, a.box.split(","))
        m[y0:y1, x0:x1] = False
    ref = ims[1]
    for p, im in zip(a.images, ims):
        print(f"{p}: vs {a.images[1]} PSNR {psnr(im, ref):.2f} dB (outside box {psnr(im, ref, m):.2f}, inside "
              f"{psnr(im, ref, ~m) if a.box else float('nan'):.2f}); vs input outside box {psnr(im, ims[0], m):.2f} dB")
    if a.out:
        sheet = Image.new("RGB", (W * len(ims), H + 24), "white")
        d = ImageDraw.Draw(sheet)
        for i, (p, im) in enumerate(zip(a.images, ims)):
            sheet.paste(Image.fromarray((im * 255).round().astype(np.uint8)), (i * W, 24))
            d.text((i * W + 6, 5), p.split("/")[-1], fill="black")
        sheet.save(a.out, quality=90)
