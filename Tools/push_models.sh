#!/bin/bash
# Push the model pack to the QwenImageANE app on a connected iPhone and precompile it there, stage by stage:
# each stage's weights are pushed, compiled once into aned's cache by the app (--prepare), then deleted on the
# phone, so the phone keeps only compiled programs and the peak storage stays ~one stage.
#   Tools/push_models.sh [pack-dir (default models/ane)] [device-udid]
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PACK=${1:-$ROOT/models/ane}
DEV=${2:-$(xcrun devicectl list devices 2>/dev/null | awk '/physical/ && /connected/ {for(i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-[0-9A-F]{16}$/) print $i}' | head -1)}
BID=dev.ayasakura.qwenimage
CP="xcrun devicectl device copy to --device $DEV --domain-type appDataContainer --domain-identifier $BID"
cd "$PACK"
dot_clean -m "$PACK" 2>/dev/null || true
read TE DIT VAE < <(python3 -c "import json;c=json.load(open('qimage.json'));print(c['te'],c['dit'],c['vae'])")
grep -q ane_hashes "$TE/manifest.json" || { echo "run: qimg --models $PACK --hashes  first"; exit 1; }
$CP --source qimage.json --destination Documents/models/qimage.json >/dev/null
for d in $VAE $TE $DIT; do
  echo "== push $d ($(du -sh $d | cut -f1))"; t=$(date +%s)
  $CP --source $d --destination Documents/models/$d >/dev/null
  echo "   pushed in $(( $(date +%s) - t ))s; precompiling on the phone…"
  xcrun devicectl device process launch --console --terminate-existing --device $DEV $BID -- --prepare --exit-after 2>&1 \
    | grep -a "QIMG_PREPARED\|after prepare\|ERROR" || true
done
xcrun devicectl device process launch --console --terminate-existing --device $DEV $BID -- --status --exit-after 2>&1 | grep -a "QIMG_CACHE\|storage"
