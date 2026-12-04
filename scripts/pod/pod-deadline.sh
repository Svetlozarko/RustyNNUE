#!/bin/bash
# Hard deadline on top of the game-count triggers: touch STOP at <epoch> unless the run is done.
# Usage: pod-deadline.sh <epoch>
T=$1
now=$(date +%s)
[ "$T" -gt "$now" ] && sleep $((T - now))
if [ ! -f /root/gen/work/DONE ]; then
  touch /root/gen/work/STOP
  echo "$(date '+%F %T') hard deadline reached: STOP" >> /root/gen/work/run.log
fi
