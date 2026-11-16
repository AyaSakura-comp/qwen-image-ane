#!/bin/bash
# Stage the model files that ship INSIDE the iOS app (AppModels/, a folder resource of the QwenImageANE target).
#   Tools/make_app_bundle.sh [pack (default models/ane_phone)] [--with-weights]
# Default: everything except the program weight files (*.bin of the ANE programs) — manifests, MIL, tokenizer,
# Q4_K embeddings, modulation tables. The weights are pushed in batches by Tools/push_models.sh, compiled once and
# deleted, so the phone keeps ~1x the weights; weights inside the app bundle could never be deleted after compiling
# (2x the storage). --with-weights bundles them too (app works without the Mac push; needs ~2x the pack on the device).
# Manifests + MIL of other packs (models/ane, older stages) are added as stale_* dirs so the app's --purge can remove
# their compiled programs from aned's cache.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PACK=${1:-$ROOT/models/ane_phone}; WITH=0; [ "$2" = "--with-weights" ] && WITH=1
OUT=$ROOT/AppModels
rm -rf "$OUT"; mkdir -p "$OUT"
cp "$PACK/qimage.json" "$OUT/"
STAGES=$(python3 -c "import json;c=json.load(open('$PACK/qimage.json'));print(' '.join(sorted({c[k] for k in ('te','dit','vae','vae_enc','vision','te_edit') if k in c})))")
for d in $STAGES; do
  mkdir -p "$OUT/$d"
  progbins=$(python3 -c "import json;m=json.load(open('$PACK/$d/manifest.json'));print(' '.join(e['bin'] for e in m['programs'].values() if e.get('bin')))")
  for f in $(ls "$PACK/$d"); do
    case " $progbins " in *" $f "*) [ $WITH = 1 ] || continue;; esac
    case "$f" in *.npy|._*) continue;; esac
    cp "$PACK/$d/$f" "$OUT/$d/$f"
  done
done
# stale stages: only manifest + MIL (for --purge)
for s in $ROOT/models/ane/te_lut8 $ROOT/models/ane/dit_lut8 $ROOT/models/ane/vae_lut8 $PACK/dit_lut4 $PACK/te_lut4; do
  [ -f "$s/manifest.json" ] || continue
  n=stale_$(basename "$(dirname "$s")")_$(basename "$s"); mkdir -p "$OUT/$n"
  cp "$s/manifest.json" "$OUT/$n/"; cp "$s"/*.mil "$OUT/$n/" 2>/dev/null || true
done
# Gemma 4 E2B (prompt enhancer): the GGUF is read at runtime (embeddings), so shipping it costs no extra copy
G=${GEMMA_DIR:-/Volumes/Transcend/Developer/models}
if [ -f "$G/gemma-4-e2b/gemma-4-E2B_q4_0-it.gguf" ] && [ "${NO_GEMMA:-0}" != 1 ]; then
  mkdir -p "$OUT/gemma/assistant"
  cp "$G/gemma-4-e2b/gemma-4-E2B_q4_0-it.gguf" "$OUT/gemma/"
  cp "$G/gemma-4-e2b-assistant/config.json" "$G/gemma-4-e2b-assistant/model.safetensors" "$OUT/gemma/assistant/" 2>/dev/null || true
fi
find "$OUT" -name '._*' -delete
date +%s > "$OUT/bundle_id.txt"
[ $WITH = 1 ] && touch "$OUT/with_weights"
du -sh "$OUT" "$OUT"/*
