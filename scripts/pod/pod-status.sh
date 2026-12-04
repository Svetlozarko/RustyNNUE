#!/bin/bash
# One status line for the PC's watcher: "DONE <sha256> <bytes>" once the run has finished,
# then the latest datagen progress (or final summary) line.
W=/root/gen/work
if [ -f $W/DONE ]; then echo "DONE $(cat $W/gen1_pod.bin.sha256) $(stat -c %s $W/gen1_pod.bin)"; fi
grep -E '^\[DATAGEN\] ([0-9]+/|(stopped|done):)' $W/datagen.log | tail -n 1 | cut -c1-200
