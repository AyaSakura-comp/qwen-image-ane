"""Validate the fp32 VAEEncoder reference: encode an image, decode with the fp32 VAEDecoder, report PSNR.
  python test_vae_enc_ref.py <image.png> [--out out/]  -> saves <out>/enc_ref_<name>.npy (mu [64,h,w]) + recon png
"""
import argparse, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "out"))
ap.add_argument("--width", type=int); ap.add_argument("--height", type=int)
ap.add_argument("--no-decode", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
x = ref.load_image(a.image, a.width, a.height)
H, W = x.shape[2:]
name = f"{os.path.splitext(os.path.basename(a.image))[0]}_{W}x{H}"
with torch.no_grad():
    t0 = time.time()
    enc = ref.VAEEncoder()
    mu = enc(x)
    print(f"encode {time.time()-t0:.1f}s mu {tuple(mu.shape)} |mu| max {mu.abs().max():.2f} stats {enc.stats}")
    np.save(os.path.join(a.out, f"enc_ref_{name}.npy"), mu[0].numpy())
    mean, std = ref.vae_stats()
    z = (mu - torch.from_numpy(mean).view(1, 64, 1, 1)) / torch.from_numpy(std).view(1, 64, 1, 1)
    print(f"normalised latents: mean {z.mean():.3f} std {z.std():.3f}")
    if not a.no_decode:
        del enc
        img = ref.VAEDecoder()(mu)
        mse = ((img[:, :3] - x[:, :3]) ** 2).mean() / 4  # [-1,1] -> [0,1]
        print(f"recon PSNR {10*np.log10(1/float(mse)):.2f} dB, alpha mean {img[:,3].mean():.3f}")
        ref.save_png(img, os.path.join(a.out, f"enc_ref_recon_{name}.png"))
