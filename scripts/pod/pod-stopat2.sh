#!/bin/bash
# Runs on pod 1: stop both pods (their STOP files) once their datagen game counts add up to
# <games>. Progress lines come every 1000 games, so the counts are lower bounds and the total
# never falls short. Usage: pod-stopat2.sh <games> <pod2-host> <pod2-port>
N=$1
H2=$2
P2=$3
W=/root/gen/work
S2=(ssh -q -n -i /root/.ssh/relay -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -p "$P2" "root@$H2")
cnt_local() { grep -oE '^\[DATAGEN\] [0-9]+/' $W/datagen.log | tail -n 1 | tr -dc 0-9; }
cnt_pod2() { "${S2[@]}" "grep -oE '^\[DATAGEN\] [0-9]+/' $W/datagen.log | tail -n 1 | tr -dc 0-9" 2>/dev/null; }
while sleep 20; do
  [ -f $W/DONE ] && exit 0
  a=$(cnt_local)
  b=$(cnt_pod2)
  a=${a:-0}
  b=${b:-0}
  if [ $((a + b)) -ge "$N" ]; then
    echo "$(date '+%F %T') pod1 $a + pod2 $b = $((a + b)) games (target $N): STOP both" >> $W/run.log
    for i in 1 2 3 4 5 6 7 8 9 10; do
      if "${S2[@]}" "touch $W/STOP && echo \"\$(date '+%F %T') STOP from pod 1 at pod1 $a + pod2 $b games\" >> $W/run.log"; then
        break
      fi
      sleep 10
    done
    touch $W/STOP
    exit 0
  fi
done
