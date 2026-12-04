#!/usr/bin/env bash
# Interleaved A/B speed comparison with `speedtest` (laptop timing noise is +-5 %, so single runs
# prove nothing): runs A, B, A, B, ... N times each (one speedtest pass per run, same arguments),
# then prints the median, best and spread of each and the median ratio B / A. The node
# signatures must agree for a pure speed change; the script says so when they differ.
#
#   scripts/speedab.sh <binary-A> <binary-B> [N=5] [speedtest options, e.g. nodes=200000 net=x.bin]
#
# Runs in the current directory (a brain.bin there is the evaluator unless net= is given).
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,9p' "$0"; exit 1; }
A=$1; B=$2; shift 2
N=5
if [ $# -gt 0 ] && [[ $1 =~ ^[0-9]+$ ]]; then N=$1; shift; fi
OPTS=("$@")

run() { "$1" speedtest runs=1 "${OPTS[@]}" | grep 'speedtest pass' | sed -E 's/.*nodes ([0-9]+) time .* nps ([0-9]+).*/\1 \2/'; }
NA=(); NB=(); SA=""; SB=""
for i in $(seq 1 "$N"); do
  read -r sa na < <(run "$A"); read -r sb nb < <(run "$B")
  NA+=("$na"); NB+=("$nb"); SA=$sa; SB=$sb
  echo "round $i: A $na nps | B $nb nps"
done
stats() { printf '%s\n' "$@" | sort -n | awk '{v[NR]=$1} END {m=(NR%2)?v[(NR+1)/2]:(v[NR/2]+v[NR/2+1])/2; printf "median %.0f best %.0f spread %.1f %%", m, v[NR], (v[NR]-v[1])*100/m}'; }
med() { printf '%s\n' "$@" | sort -n | awk '{v[NR]=$1} END {print (NR%2)?v[(NR+1)/2]:(v[NR/2]+v[NR/2+1])/2}'; }
echo "A ($A): $(stats "${NA[@]}") | signature $SA"
echo "B ($B): $(stats "${NB[@]}") | signature $SB"
awk -v a="$(med "${NA[@]}")" -v b="$(med "${NB[@]}")" 'BEGIN {printf "median B / A = %.4f (%+.1f %%)\n", b/a, (b/a-1)*100}'
if [ "$SA" != "$SB" ]; then echo "node signatures differ ($SA vs $SB): not a pure speed change"; fi
