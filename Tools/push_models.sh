#!/bin/bash
# Push the model pack to the QwenImageANE app on a connected iPhone and precompile it there, stage by stage and in
# weight batches: each batch of .bin files is pushed, compiled once into aned's cache by the app (--prepare), then
# deleted on the phone, so the phone keeps only compiled programs (~1x the weight size) and the peak extra storage
# stays ~2 batches.
#   Tools/push_models.sh [pack-dir (default models/ane_phone)] [device-udid] [batch-MB (default 900)]
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PACK=${1:-$ROOT/models/ane_phone}
DEV=${2:-$(xcrun devicectl list devices 2>/dev/null | awk '/physical/ && /(connected|available)/ {for(i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-[0-9A-F]{16}$/) print $i}' | head -1)}
BATCH_MB=${3:-900}
BID=dev.ayasakura.qwenimage
CP="xcrun devicectl device copy to --device $DEV --domain-type appDataContainer --domain-identifier $BID"
prepare() {
  xcrun devicectl device process launch --console --terminate-existing --device $DEV $BID -- --prepare --exit-after 2>&1 \
    | grep -a "QIMG_PREPARED\|after prepare\|ERROR" || true
}
cd "$PACK"
dot_clean -m "$PACK" 2>/dev/null || true
STAGES=$(python3 -c "import json;c=json.load(open('qimage.json'));print(' '.join([c[k] for k in ('vae','vae_enc','vision','te','dit') if k in c]))")
for d in $STAGES; do grep -q ane_hashes "$d/manifest.json" || { echo "run: qimg --models $PACK --hashes  first ($d)"; exit 1; }; done
$CP --source qimage.json --destination Documents/models/qimage.json >/dev/null
for d in $STAGES; do
  echo "== $d ($(du -sh $d | cut -f1))"
  # everything except the weight files first (manifest, MIL, tables, tokenizer, embeddings)
  for f in $(ls $d | grep -v '\.bin$'); do $CP --source $d/$f --destination Documents/models/$d/$f >/dev/null; done
  bins=$(ls $d | grep '\.bin$' || true); batch=(); sz=0
  for f in $bins ""; do
    if [ -n "$f" ]; then batch+=("$f"); sz=$(( sz + $(stat -f %z $d/$f) / 1048576 )); fi
    if { [ -z "$f" ] && [ ${#batch[@]} -gt 0 ]; } || [ $sz -ge $BATCH_MB ]; then
      t=$(date +%s)
      for b in "${batch[@]}"; do $CP --source $d/$b --destination Documents/models/$d/$b >/dev/null; done
      echo "   pushed ${#batch[@]} files (${sz} MB) in $(( $(date +%s) - t ))s; precompiling…"
      prepare
      batch=(); sz=0
    fi
  done
done
xcrun devicectl device process launch --console --terminate-existing --device $DEV $BID -- --status --exit-after 2>&1 | grep -a "QIMG_CACHE\|storage"
