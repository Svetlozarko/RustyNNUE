#!/bin/bash
# Touch STOP once the pod's datagen has reported at least <games> games (progress lines come
# every 1000 games; datagen then finishes its in-flight games and writes them).
# Usage: pod-stopat.sh <games>
N=$1
W=/root/gen/work
while sleep 15; do
  [ -f $W/DONE ] && exit 0
  n=$(grep -oE '^\[DATAGEN\] [0-9]+/' $W/datagen.log | tail -n 1 | tr -dc 0-9)
  if [ -n "$n" ] && [ "$n" -ge "$N" ]; then
    echo "$(date '+%F %T') $n games reached (target $N): STOP" >> $W/run.log
    touch $W/STOP
    exit 0
  fi
done
