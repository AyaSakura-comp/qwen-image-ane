# Brief: image editing (Qwen-Image-2.1-Turbo "Edit") fully on the ANE — read fully before starting

Repo: /Volumes/Transcend/Developer/qwen-image-ane (git, branch main; GitHub AyaSakura-comp/qwen-image-ane, private).
Read README.md and Tools/bench/AGENT_BRIEF.md (rules about worktrees, the ANE lock, memory) first; the same rules apply.

## Goal
The iOS app (App/) gets an editor: the user picks a photo (or a generated image), draws circles / strokes on it,
types an instruction ("change the circled cup into a cat"), and Qwen-Image-2.1-Turbo edits it — every network on the
Apple Neural Engine via our direct-ANE runtime (Sources/ANERuntime, Tools/qimg/mil.py + ane.py for prototyping).
Qwen-Image-2.1 is a unified generation + editing model: local edits can be specified by circles / painted annotations
drawn on the image (or a mask). Turbo edits in 8 steps, cfg 1, same sigmas as generation.

## What exists
- Text-to-image pipeline on the ANE: text encoder (Qwen3-VL-8B LLM part, 36 layer programs, Tools/qimg/convert_te.py,
  Sources/QwenImageCore/TextEncoder.swift), DiT (convert_dit.py, DiT.swift: chunked blocks p0_qkv/p1_post +
  runtime-compiled attention), VAE decoder (convert_vae.py, VAE.swift, 512-px tiles).
- fp32 PyTorch reference of T2I straight from the GGUFs: Tools/qimg/ref.py (text_encoder, DiT, VAEDecoder classes).
- Model files in /Volumes/Transcend/Developer/qwen-image-ane/models/: qwen-image-2.1-turbo-Q4_K_M.gguf (DiT),
  Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf (LLM), vae/diffusion_pytorch_model.safetensors (+config.json),
  mmproj-Qwen3VL-8B-F16.gguf (Qwen3-VL vision encoder; being downloaded, 1.2 GB — wait for it if needed).
- Ground truth implementation of editing: stable-diffusion.cpp at /Volumes/Transcend/Developer/sdcpp/src
  (src/model/diffusion/qwen_image_2_1.hpp, src/model/integrations/qwen_image.cpp, src/pipeline/diffusion_engine.cpp,
  conditioning code for Qwen3-VL vision + prompt template, VAE encoder), built with Metal at
  /Volumes/Transcend/Developer/sdcpp/src/build/bin/sd-cli. Edit command:
  sd-cli --diffusion-model <dit gguf> --llm <llm gguf> --llm_vision <mmproj> --vae <vae> -r input.png -p "instruction"
     --steps 8 --cfg-scale 1.0 --sampling-method euler --sigmas "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"
     -W <w> -H <h> --diffusion-fa --seed 42 -o out.png
  (sd-cli on the GPU needs ~9 GB: run it under Tools/bench/ane_lock.sh and never concurrently with other heavy jobs.)
- Target sizes on the phone: 720p-class (1088x720 / 720x1088 / 1024x1024); edit quality is said to drop below 2048,
  so measure what we get at ~1 MP.

## Rules
Same as AGENT_BRIEF.md: own git worktree under /Volumes/Transcend/Developer/qia-wt/<topic>, branch exp/<topic>;
heavy runs (ANE timing, sd-cli, fp32 torch over the 8B LLM) under Tools/bench/ane_lock.sh; never modify models/ or the
main checkout; commit on your branch; final report <= 400 words with exact facts the integrator needs.
