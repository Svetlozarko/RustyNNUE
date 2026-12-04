#!/bin/bash
# SPSA tuning of one parameter group on a pod (scripts/spsa.py, OpenBench's algorithm). Needs the
# engine built by pod-setup.sh (work/rusty), the net (work/brain.bin), the opening book
# (work/UHO_Lichess_4852_v1.epd) and spsa.py next to this script in /root/gen. Builds fastchess
# from source the first time (git and build-essential, as pod-setup.sh installs).
#
# Usage: pod-spsa.sh <group> <iterations> <pairs> <tc> [nodes]
#   pod-spsa.sh pruning 2000 8 8+0.08          clock games (OpenBench's STC setting)
#   pod-spsa.sh pruning 2000 8 60+1 25000      fixed nodes per move (the clock is a safety net)
#
# The state is saved to work/spsa_<group>.json after every iteration: the same command continues
# an interrupted run. Clock games run one per physical core (minus one); fixed-node games one per
# vCPU (minus one), since their result does not depend on speed. Start it detached:
#   setsid -f bash /root/gen/pod-spsa.sh pruning 2000 8 8+0.08
# and read the progress in work/spsa_<group>.log (a line every 10 iterations).
set -u
G=/root/gen
W=$G/work
GROUP=$1
ITERS=$2
PAIRS=$3
TC=$4
NODES=${5:-0}
cd $W
if [ ! -x $G/fastchess/fastchess ]; then
  command -v git >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git >/dev/null; }
  git clone -q --depth 1 https://github.com/Disservin/fastchess $G/fastchess
  make -C $G/fastchess -j"$(nproc)" >/dev/null 2>&1 || { echo "fastchess build failed" >> $W/spsa_$GROUP.log; exit 1; }
fi
if [ "$NODES" -gt 0 ]; then CONC=$(($(nproc) - 1)); else CONC=$(($(nproc) / 2 - 1)); fi
echo "$(date '+%F %T') start: group $GROUP, $ITERS iterations of $PAIRS pairs, tc $TC, nodes $NODES, concurrency $CONC" >> $W/spsa_$GROUP.log
python3 $G/spsa.py --engine $W/rusty --net $W/brain.bin --book $W/UHO_Lichess_4852_v1.epd \
  --fastchess $G/fastchess/fastchess --group "$GROUP" --iterations "$ITERS" --pairs "$PAIRS" \
  --concurrency "$CONC" --tc "$TC" --nodes "$NODES" --hash 16 --state $W/spsa_$GROUP.json \
  >> $W/spsa_$GROUP.log 2>&1
echo "$(date '+%F %T') spsa exited with code $?" >> $W/spsa_$GROUP.log
