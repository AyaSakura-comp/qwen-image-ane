#!/bin/bash
# Install the app (network or USB), purge the stale text-encoder cache, push the edit stages + new TE weights in
# batches and precompile them on the phone, then run one edit as a test.
D=00008120-001261A43400C01E; B=dev.ayasakura.qwenimage; R=/Volumes/Transcend/Developer/qwen-image-ane
cd $R
until xcrun devicectl device install app --device $D build/device/Build/Products/Release-iphoneos/QwenImageANE.app > out/install_edit.log 2>&1; do sleep 120; done
echo "installed $(date)"
L() { xcrun devicectl device process launch --console --terminate-existing --device $D $B -- "$@" 2>&1; }
until L --purge-stale --exit-after > out/purge_stale.log; ! grep -q "Locked\|failed to launch" out/purge_stale.log; do sleep 90; done
grep -a QIMG_PURGED out/purge_stale.log
Tools/push_models.sh models/ane_phone $D 900 > out/push_edit.log 2>&1
grep -a "==\|PREPARED\|CACHE" out/push_edit.log | tail -20
