#!/bin/bash
# Push converted models to the QwenImageANE app's Documents/models on a connected iPhone.
#   Tools/push_models.sh [device-udid]
set -e
DEV=${1:-$(xcrun devicectl list devices 2>/dev/null | awk '/physical/ && /connected/ {for(i=1;i<=NF;i++) if ($i ~ /^[0-9A-F]{8}-[0-9A-F]{16}$/) print $i}' | head -1)}
cd "$(dirname "$0")/../models/ane"
CP="xcrun devicectl device copy to --device $DEV --domain-type appDataContainer --domain-identifier dev.ayasakura.qwenimage"
$CP --source qimage.json --destination Documents/models/qimage.json
for d in vae_lut8 te_lut8 dit_lut8; do
  echo "== $d $(du -sh $d | cut -f1)"; t=$(date +%s)
  $CP --source $d --destination Documents/models/$d >/dev/null
  echo "   done in $(( $(date +%s) - t ))s"
done
