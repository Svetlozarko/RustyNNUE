#!/bin/bash
# Run gen1 datagen on the pod until <games> are done or the wall clock reaches <deadline-epoch>
# (then STOP: datagen finishes its current games and writes them). Afterwards the file's SHA-256
# goes to gen1_pod.bin.sha256 and DONE appears, for the watcher on the PC.
# Usage: pod-run.sh <games> <seed> <deadline-epoch> [datagen options ...]
# Extra arguments go to datagen as they are (for example book=UHO_Lichess_4852_v1.epd
# rplies=0-4 dfrc=10); without them it plays the built-in openings, as for gen1.
set -u
W=/root/gen/work
cd $W
rm -f STOP DONE
echo "$(date '+%F %T') start: $1 games, seed $2, deadline $(date -d @"$3" '+%F %T'), options: ${*:4}" >> run.log
GAMES=$1; SEED=$2; DEADLINE=$3; shift 3
./rusty datagen "$GAMES" 5000 "$(nproc)" out=$W/gen1_pod.bin seed="$SEED" format=v4 "$@" > datagen.log 2> datagen.err &
pid=$!
echo $pid > datagen.pid
while kill -0 $pid 2>/dev/null; do
  if [ "$(date +%s)" -ge "$DEADLINE" ] && [ ! -f STOP ]; then
    echo "$(date '+%F %T') deadline reached: STOP" >> run.log
    touch STOP
  fi
  sleep 10
done
wait $pid
echo "$(date '+%F %T') datagen exited with code $?" >> run.log
rm -f STOP
sha256sum gen1_pod.bin | cut -d' ' -f1 > gen1_pod.bin.sha256
touch DONE
echo "$(date '+%F %T') DONE" >> run.log
