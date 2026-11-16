#!/bin/bash
# Background-timeout test: start a 720p generation, push the app to the background (open Settings),
# watch the app log, then bring the app back and wait for the image.
D=00008120-001261A43400C01E; B=dev.ayasakura.qwenimage; S=${1:-/tmp}
L() { xcrun devicectl device copy from --device $D --domain-type appDataContainer --domain-identifier $B --source Documents/qimg-log.txt --destination $S/bglog.txt >/dev/null 2>&1; }
until xcrun devicectl device process launch --terminate-existing --device $D $B -- --auto-generate --size 1088x720 --seed 5 > $S/bg_launch.txt 2>&1; do sleep 60; done
T0=$(date +%s); echo "started $(date)"
sleep 20
xcrun devicectl device process launch --device $D com.apple.Preferences >/dev/null 2>&1 && echo "app backgrounded at +$(( $(date +%s)-T0 ))s"
for i in $(seq 1 12); do sleep 20; L; if tail -40 $S/bglog.txt | grep -q "QIMG_STATUS done"; then echo "finished in background at +$(( $(date +%s)-T0 ))s"; break; fi; done
tail -60 $S/bglog.txt | grep -E "generate|background task|interrupted|resuming|STATUS|step [0-9]/8|Cancel|ERROR" | tail -12
if ! tail -40 $S/bglog.txt | grep -q "QIMG_STATUS done"; then
  echo "bringing the app back at +$(( $(date +%s)-T0 ))s"
  xcrun devicectl device process launch --device $D $B >/dev/null 2>&1
  for i in $(seq 1 12); do sleep 15; L; tail -40 $S/bglog.txt | grep -q "QIMG_STATUS done" && break; done
  tail -60 $S/bglog.txt | grep -E "background task|interrupted|resuming|STATUS|Cancel|ERROR" | tail -8
fi
