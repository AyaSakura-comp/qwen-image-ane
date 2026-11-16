# Qwen-Image-2.1(-Turbo) editing: exact conditioning spec

Source of truth: stable-diffusion.cpp @ 532d2c1 (`/Volumes/Transcend/Developer/sdcpp/src`):
`src/conditioning/conditioner.hpp` (VERSION_QWEN_IMAGE_2_1 branch, `expand_vision_marker`, `encode_prompt`,
slot tagging at the end of `get_learned_condition`), `src/model/te/llm.hpp` (Qwen3-VL vision tower, M-RoPE positions,
DeepStack), `src/model/diffusion/qwen_image_2_1.hpp` (layout / masks / modulation / prefix cache),
`src/model/vae/wan_vae.hpp` (encoder), `src/pipeline/image.cpp` (reference resize), `src/model/diffusion/model.hpp`
(`qwen` ref-image preset). fp32 PyTorch reimplementation: `Tools/qimg/ref_edit.py` (validated below).

Summary in one sentence: the reference image is seen twice — by Qwen3-VL as vision tokens inside the user turn (only
to condition the text tokens that follow; the LLM outputs at the vision positions are thrown away), and by the DiT as
VAE-latent tokens that **replace those vision slots** inside the text prefix, which is processed once with t = 0 and
cached; the target image tokens then attend to the cached prefix every step exactly like T2I attends to the text.

## 1. Reference image preprocessing (`pipeline/image.cpp`, preset `qwen`, `vlm_use_vae_input = true`)
- Load as RGBA (RGB gets alpha = 1), values in [0, 1].
- One size for both VAE and VLM: keep the reference aspect, match the **target pixel count**:
  `vw = sqrt((W*H*rw) / rh)` (the `(W*H*rw)/rh` part is C++ integer division), `vh = vw*rh/rw`,
  then `vw = round(vw/32)*32`, `vh = round(vh/32)*32` (round half away from zero).
- Resize = `sd::ops::interpolate` default **nearest**: `src = dst*src_size/dst_size` (floor). No resize if already equal.
  (sd-cli additionally runs an `image_preprocess` pass; it was identity for our 768x512 input.)
- Examples: target 768x512 + 768x512 ref -> 768x512. Target **1088x720 + 1088x720 ref -> 1088x736** (720/32 = 22.5
  rounds up; the reference is stretched 2%). 720x1088 -> 736x1088. 1024x1024 -> 1024x1024. 4032x3024 photo @1088x720
  -> 1024x768. Choosing a target that is a multiple of 32 (e.g. 1088x704) makes ref = target exactly.

## 2. Vision tower (Qwen3-VL-8B, `mmproj-Qwen3VL-8B-F16.gguf`, llama.cpp names)
- Input to the VLM: RGB composited over white with alpha, `x = 2*rgb - 1` (= mean/std 0.5).
- Patch 16, `temporal_patch_size` 2 with the frame duplicated => `conv2d(x, v.patch_embd.weight + v.patch_embd.weight.1,
  stride 16) + v.patch_embd.bias` -> grid gh = H/16, gw = W/16, 1152 channels.
- Token order: 2x2 merge blocks in raster order, raster (ih, iw) inside each block: token n <-> patch
  `(2*bh+ih, 2*bw+iw)` with n = ((bh*gw/2 + bw)*4 + ih*2 + iw).
- + learned position table `v.position_embd.weight` [2304 = 48x48, 1152], bilinear with align-corners:
  `h_pos = 47*h/(gh-1)`, `w_pos = 47*w/(gw-1)`, floor/ceil (clamped at 47), weights (1-dh)(1-dw) etc.
- 27 pre-LN blocks (LayerNorm eps 1e-6 with bias): `qkv` fused (3x1152, bias; q|k|v thirds, head-major), 16 heads x 72,
  **2D RoPE**, rotate-half (NeoX) over the 72 dims: 36 angles, angle j applies to pair (j, j+36);
  angles 0-17 = patch_row * f_i, 18-35 = patch_col * f_i with f_i = 10000^(-2i/36). Full bidirectional attention over
  all patches (no windows), scale 1/sqrt(72). MLP 1152 -> 4304 -> 1152 with **tanh-GELU**.
- DeepStack: after blocks **8, 16, 24** (0-based, block output): `z = reshape(x, [N/4, 4608])` (4 consecutive tokens = one
  2x2 block) -> LayerNorm(4608) `v.deepstack.K.norm` -> fc1 4608->4608 -> **erf-GELU** -> fc2 4608->4096.
- Final merger: LayerNorm(1152) `v.post_ln` per patch -> reshape [N/4, 4608] -> `mm.0` -> erf-GELU -> `mm.2` (4096).
- Vision tokens V = (H/32)*(W/32): 768x512 -> 384 (16x24); 1088x736 -> 782 (23x34); 1024x1024 -> 1024.

## 3. Text encoder (Qwen3-VL-8B LLM, same GGUF / same 36 layers as T2I)
Template (identical system prompt and drop count as our T2I `common.T2I_TEMPLATE`):
```
<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n<image1><|vision_start|>[V x <|image_pad|>]<|vision_end|>{instruction}<|im_end|>\n<|im_start|>assistant\n
```
- `<image1>` is plain text (tokens `<`,`image`,`1`,`>`); more images would be `" <image2><|vision_start|>..."`.
  ids: 151652 vision_start, 151655 image_pad, 151653 vision_end. Empty instruction -> " ".
- Token counts: system 14 (dropped, same as T2I), then 8 fixed tokens
  `<|im_start|> user \n < image 1 > <|vision_start|>`, V slots, `<|vision_end|>`, n instruction tokens, 5 tail tokens.
  LLM length = 28 + V + n. Example "Change the circled teacup into a small white kitten" = 12 tokens (sd.cpp log agrees).
- Input embeddings: token embeddings, with the V `<|image_pad|>` rows **replaced** by the vision merger output.
- Positions (M-RoPE, `LLMRunner::build_position_ids`): text before the image p = i. Image starting at sequence index
  `s` with merged grid (gh', gw') = (H/32, W/32): token r*gw'+c gets (t, h, w) = (s, s+r, s+c). Text after the image
  continues at `s + max(gh', gw')` (+1 per token). E.g. 768x512: s = 22, grid 16x24, `<|vision_end|>` at 46.
- RoPE type = **interleaved M-RoPE** (ggml IMROPE, sections [24, 20, 20], theta 5e6, head 128, NeoX rotate-half):
  frequency j (0..63, `inv_j = 5e6^(-2j/128)`) uses the **h** position if `j%3==1 && j<60`, **w** if `j%3==2 && j<60`,
  else **t**; pair (j, j+64). For pure-text tokens t=h=w, so it reduces exactly to the T2I 1D RoPE.
- Attention: causal over the whole sequence (vision tokens too).
- **DeepStack**: after decoder layer 0, 1, 2 (outputs), add DeepStack feature k (from vision block 8/16/24) to the
  hidden states at the V vision positions.
- Output: hidden state after layer 36 (**no final norm**, `out_layers={36}`), drop the first 14 tokens ->
  context `[14 + V + n, 4096]` (vision rows included but unused by the DiT; only their K/V mattered inside the LLM).
- The 8 tokens before the image are constant (positions 14..21) -> their K/V can be baked like the system prompt.

## 4. VAE encoder (`AutoencoderKLQwenImage21`, `models/vae`, encoder.* weights; sd.cpp: WanVAE wan2_2-style, 2D convs)
- Input: RGBA in [-1, 1] (`2*x-1`, alpha channel too, = +1 for opaque), [1, 4, H, W].
- `conv_in` 3x3 4->96; 5 down blocks (dims 96->96->192->384->768->768), each: `x0 = x`; 2 residual blocks
  (RMS_norm (F.normalize * sqrt(C) * gamma, eps 1e-12) -> SiLU -> conv3x3 -> RMS -> SiLU -> conv3x3, 1x1 conv shortcut
  when C changes); blocks 0-3 then downsample: pad (0,1,0,1) zeros + conv3x3 stride 2 (`downsampler.resample.1`; the
  `time_conv` weights are NOT used for a single frame); `x += AvgDown(x0)`.
- AvgDown (diffusers AvgDown3D, single frame, temporal factor ft = [1, 2, 2, 2, 1], spatial fs = [2, 2, 2, 2, 1]):
  front-pad ft-1 **zero frames**, view `[C, ft, fs, fs]` sub-elements, group consecutive `C*ft*fs*fs/C_out` and mean.
  Consequence for ft = 2 (blocks 1-3, C_out = 2C): **even output channels are 0, odd channel 2c+1 = avg_pool2x2(x0)[c]**.
  Block 0: avg_pool2x2 per channel; block 4: identity.
- mid: res, single-head spatial self-attention (RMS norm, 1x1 qkv, 768 ch, over all h*w tokens), res.
- `norm_out` RMS -> SiLU -> `conv_out` 3x3 768->128 -> `quant_conv` 1x1 128->128 -> **mu = channels 0..63** (no sampling).
- DiT latent = `(mu - latents_mean) / latents_std` (config.json, 64 values) -> tokens row-major `[h*w, 64]`, h = H/16.
  768x512 -> 32x48 = 1536 tokens; 1088x736 -> 46x68 = 3128.
- sd.cpp scales every conv by 1/128 internally (fp16 range); numerically a no-op.

## 5. DiT (`qwen_image_2_1.hpp`)
Sequence = **prefix** (text tokens with the vision slots replaced by reference-latent tokens) + **target**:
- `txt_in` (RMS zero-centred norm, Linear, tanh-GELU, Linear) is applied to the whole context; the slot rows are dropped
  and replaced by `img_in(ref_latent_tokens)` (same `img_in` Linear 64->4096 as the noisy latent). Requirement:
  `4*V == h_ref*w_ref` (true because VAE and VLM see the same resized image).
- Segments for one reference (context row indices after the 14-token drop): txt = ctx[0:8] | ref image (h_ref*w_ref
  tokens, replacing ctx[8:8+V]) | txt = ctx[8+V : 14+V+n] (`<|vision_end|>`, instruction, 5 tail tokens) || target
  (H/16 * W/16). Prefix length P = 8 + 4V + 1 + n + 5 = 14 + 4V + n (768x512, n=12: 1562 — sd.cpp logs
  "cached prefix 1 (1562 tokens, f16)").
- RoPE ids (frame, h, w), axes [16, 56, 56], theta 10000, interleaved pairs (same as T2I): `position` starts at 0;
  text token -> (p, p, p), p += 1; image (ref or target) of h x w -> frame = p, row `y - (h - h//2)`, col `x - (w - w//2)`,
  then p += max(h, w). Target uses the p after the whole prefix.
  768x512: txt 0..7, ref frame 8 (rows -16..15, cols -24..23), `<|vision_end|>` at 56, ..., target frame 74.
- Modulation: `time = [t, 0]` -> two embeddings; **prefix tokens (text and reference image) use the t = 0 modulation**
  (all 4 chunks: scale1/gate1/scale2/gate2), target tokens use the step's t (= sigma*1000 inside the sinusoid, as T2I).
  norm_out / proj_out only for the target tokens (prefix rows sliced off).
- Attention masks (prefix pass): a text query attends causally (keys 0..itself); a reference-image query attends to
  all earlier tokens plus the whole reference image (bidirectional inside the image), not to later text. Target queries
  attend to everything (prefix + target), no mask.
- Hence the prefix never sees the target or t: run it **once** (all 32 blocks, t = 0) and cache per-layer K/V (sd.cpp
  "prefix cache", stored f16). Each denoise step = target tokens only, keys = [cached prefix K/V ; own K/V] — exactly
  our T2I engine with a longer text prefix. Reference tokens are not recomputed per step.
- No CFG (Turbo, cfg 1), sampler Euler, same 8 sigmas as T2I; noise is the only RNG use.

## 6. Masks / annotations
- The Qwen-Image-2.1 path has **no mask input**: circles / strokes / arrows are just pixels drawn into the reference image
  (seen by the VLM and in the ref latents). Validation: a red ellipse around the teacup + "Change the circled teacup into
  a small white kitten" edits only the cup and the circle disappears from the output.
- sd-cli `--mask` is the generic img2img latent blend (`denoised = denoised*m + init_latent*(1-m)` every step) and only
  makes sense together with `-i init`; it is not model conditioning. The app could optionally do the same blend to
  guarantee untouched pixels outside the user's region (our own feature, not part of the model).

## 7. Sizes for a 1088x720 edit (one reference, instruction of n tokens; n = 12 in brackets)
| item | value |
|---|---|
| reference resized | 1088x736 (nearest) |
| vision patches / merged tokens | 68x46 = 3128 / 34x23 = **782** |
| LLM sequence | 28 + 782 + n = 810 + n [822] (vs ~30-60 for T2I) |
| LLM M-RoPE | image at s = 22: t = 22, h = 22..44, w = 22..55; text after starts at 56 |
| context to DiT | 14 + 782 + n [808] rows (782 slots) |
| ref latent | 46x68 = **3128** tokens, 64 ch |
| DiT prefix P | 14 + 3128 + n = 3142 + n [**3154**] tokens, t = 0, computed once |
| target | 45x68 = **3060** tokens |
| attention keys per step | P + 3060 = 6202 + n [**6214**] (T2I: ~3100) |
| DiT RoPE | txt 0..7; ref frame 8, rows -23..22, cols -34..33; next text at 76; target frame 82 + n [94], rows -23..21, cols -34..33 |
| VAE encoder input | 1088x736 RGBA -> 64 x 46 x 68 |

Cost consequences for the ANE port: one extra "prefix step" (~3150 tokens through the 32 blocks with the masked
prefix attention, ~1x a T2I step), per-step attention keys double (~6200), p0/p1 per step unchanged (target only).
Text encoder: ~820 tokens instead of <256 -> the 256-token TE programs need chunked prefill (earlier-chunk K/V as input)
and an M-RoPE cos/sin table + 3 DeepStack adds (between layer programs, on CPU). New networks: vision tower
(27 x 1152-wide blocks, ~4 TFLOP at 3128 patches) and the VAE encoder (tiling: run down path in tiles, mid attention
global at 1/16 res).

Other sizes (same 12-token instruction): 720x1088 -> ref 736x1088, same counts transposed (P 3154, total 6214);
1024x1024 -> V 1024, LLM 1064, P 4122, target 4096, total 8218; 1088x704 -> ref = target, V 748, LLM 788, P 3018,
target 2992, total 6010.

Value ranges seen (768x512 test, fp32): LLM context text rows |x| <= 330 (vision rows <= 502; row 0 = `<|im_start|>`
after the drop, 180 — the 13k attention sink is token 0 of the system prompt, dropped as in T2I); vision merger output
|x| <= 6.9; DeepStack <= 3.5; normalised ref latents std 1.07, |x| <= 4.8 — all fp16-safe.

## 8. Validation (768x512 target, 8 steps, seed 42, Turbo sigmas, cfg 1)
Input: `out/m4_720_fast.png` resized to 768x512, red ellipse around the teacup, instruction
"Change the circled teacup into a small white kitten". sd-cli (Metal, flash attention) vs `ref_edit.py gen --rng philox`
(fp32 CPU; `philox_randn` reproduces sd.cpp's default `--rng cuda` noise bit-for-bit, seed 42 -> 0.1940, 2.1614, ...;
noise laid out as sd.cpp's [W, H, 64] latent).
- sd.cpp log confirms the spec: same 14/22/24/12/5-token splits, ref "resize 512x768 to 512x768",
  "cached prefix 1 (1562 tokens, f16)" = our layout (txt 8 + ref 1536 + txt 18; total 3098).
- Final image, ours vs sd.cpp: **PSNR 49.3 dB** (55.5 dB outside the edited box, 37.5 dB inside) — the same picture
  (kitten in place of the cup, red circle removed, rest of the image kept; outside-box PSNR vs the input 32.8 dB for both).
  Sheet (input | sd.cpp | ref_edit.py | ref_edit.py without DeepStack): `testdata/edit_768x512_in_sdcpp_ref_nodeep.jpg`.
- VAE encoder alone: encode->decode round trip of the 768x512 source 37.2 dB PSNR; normalised latent std 1.07.
- Sensitivity: dropping DeepStack (`QIMG_EDIT_ABLATE=nodeep`) changes the context text rows after the image only
  slightly (cosine 0.94-0.996) and the final image to 45.9 dB vs sd.cpp (inside box 33.6 dB, vs 37.5 dB with it) — still
  the same kitten. So the end-to-end check resolves DeepStack-sized errors, but only just: the vision path mostly acts
  through the DiT's ref-latent tokens and the instruction text; the VLM features are a second-order input for this
  kind of edit. Implement DeepStack anyway (3 CPU adds), but it is not the place to spend precision.
- Timing for reference: sd-cli 768x512 edit = 63.5 s conditioning (vision + LLM, mostly weight staging), 125 s for
  8 steps (15.6 s/step, T2I 768x512 would be ~half the keys), 9.4 s VAE decode. ref_edit.py: vision 1.6 s, LLM 35 s,
  VAE encode 3 s, prefix 41 s, ~50 s/step (fp32 CPU, per-layer Q4 dequant).

Files: `Tools/qimg/ref_edit.py` (reference; `cond` / `gen` / `vaerec`), `Tools/qimg/dev/cmp_edit.py` (PSNR + sheet).
`Tools/qimg/common.py`: MODELS now falls back to the main checkout's models/ when run from a git worktree.
