#!/bin/bash
# After the edit stages were pushed: install the current build, precompile on the phone (when unlocked), purge the
# stale caches and run one timed edit (Documents/edit_in.png).
D=00008120-001261A43400C01E; B=dev.ayasakura.qwenimage; R=/Volumes/Transcend/Developer/qwen-image-ane
cd $R
until xcrun devicectl device install app --device $D build/device/Build/Products/Release-iphoneos/QwenImageANE.app > out/install_edit2.log 2>&1; do sleep 120; done
echo "installed $(date)"
L() { xcrun devicectl device process launch --console --terminate-existing --device $D $B -- "$@" 2>&1; }
until L --prepare --exit-after > out/phone_edit_prepare.log; ! grep -q "Locked\|failed to launch" out/phone_edit_prepare.log; do sleep 90; done
grep -a "PREPARED\|after prepare" out/phone_edit_prepare.log
L --purge-stale --exit-after | grep -a "QIMG_PURGED"
xcrun devicectl device copy to --device $D --domain-type appDataContainer --domain-identifier $B --source out/edittest/in_1088x736.png --destination Documents/edit_in.png >/dev/null 2>&1
L --auto-edit --seed 1 --prompt "Change the circled teacup into a small white kitten" --exit-after > out/phone_edit_run.log
grep -a "QIMG_EDIT\|ERROR\|\] " out/phone_edit_run.log | tail -12
