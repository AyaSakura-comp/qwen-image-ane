"""Shared paths, GGUF access and model constants for Qwen-Image-2.1-Turbo."""
import os
import json
import numpy as np
import gguf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.environ.get("QIMG_MODELS") or os.path.join(ROOT, "models")
if not os.path.isdir(MODELS):  # git worktree: models/ only lives in the main checkout
    try:
        import subprocess
        _common = subprocess.run(["git", "-C", ROOT, "rev-parse", "--git-common-dir"], capture_output=True, text=True).stdout.strip()
        _m = os.path.join(os.path.dirname(os.path.abspath(os.path.join(ROOT, _common))), "models")
        if os.path.isdir(_m):
            MODELS = _m
    except OSError:
        pass
DIT_GGUF = os.path.join(MODELS, "qwen-image-2.1-turbo-Q4_K_M.gguf")
TE_GGUF = os.path.join(MODELS, "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf")
VAE_ST = os.path.join(MODELS, "vae", "diffusion_pytorch_model.safetensors")
TOKENIZER_JSON = os.path.join(MODELS, "processor", "tokenizer.json")

# Turbo schedule (model_index.json sample_sigmas) + terminal 0.
SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]
SYS_PROMPT = "Comprehend and analyze the provided prompt."
T2I_TEMPLATE = (f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")
SYS_ONLY = f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"

LATENTS_MEAN = None
LATENTS_STD = None


def vae_stats():
    cfg = json.load(open(os.path.join(MODELS, "vae", "config.json")))
    return np.array(cfg["latents_mean"], np.float32), np.array(cfg["latents_std"], np.float32)


class GGUF:
    """Lazy GGUF tensor access with numpy dequantisation. Arrays come back as (rows=out, cols=in)."""

    def __init__(self, path):
        self.r = gguf.GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}

    def names(self):
        return list(self.t.keys())

    def type(self, name):
        return self.t[name].tensor_type.name

    def get(self, name, dtype=np.float32):
        t = self.t[name]
        w = gguf.quants.dequantize(t.data, t.tensor_type)
        return np.ascontiguousarray(w.astype(dtype, copy=False))

    def field(self, key):
        f = self.r.fields[key]
        if f.types[0] == gguf.GGUFValueType.STRING:
            return bytes(f.parts[f.data[0]]).decode()
        return f.parts[f.data[0]].tolist()


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(TOKENIZER_JSON)


def encode_prompt_ids(prompt):
    """Token ids of the T2I template and the number of leading system tokens to drop."""
    tok = tokenizer()
    if not prompt:
        prompt = " "
    ids = tok.encode(T2I_TEMPLATE.format(prompt), add_special_tokens=False).ids
    drop = len(tok.encode(SYS_ONLY, add_special_tokens=False).ids)
    return ids, drop
