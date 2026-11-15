#!/bin/bash
# Waits for the iPhone screen to be unlocked (launch succeeds), then runs the roofline probe and a profiled 720p run.
D=00008120-001261A43400C01E; R=/Volumes/Transcend/Developer/qwen-image-ane
cd $R
launch() { xcrun devicectl device process launch --console --terminate-existing --device $D dev.ayasakura.qwenimage -- "$@" 2>&1; }
while true; do
  launch --probe --exit-after > out/phone_roof.log
  grep -q "Locked\|failed to launch" out/phone_roof.log || break
  sleep 90
done
echo "ran $(date)"; grep -a "QIMG_PROBE" out/phone_roof.log
launch --auto-generate --no-enhance --profile --size 1088x720 --seed 42 --exit-after > out/phone_prof.log
grep -a "QIMG" out/phone_prof.log | grep -E "generate|STATUS"
