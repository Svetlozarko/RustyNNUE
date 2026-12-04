#!/usr/bin/env bash
# SPRT runner for RustyNNUE on fastchess.
#
#   scripts/sprt.sh <mode> <new-binary> <base-binary> [extra fastchess -engine options for NEW]
#
# Modes (bounds are normalized Elo, alpha = beta = 0.05):
#   stc     8+0.08,  1 thread,  Hash 16   SPRT [0, 2]        gainer, short time control
#   ltc     40+0.4,  1 thread,  Hash 64   SPRT [0.5, 2.5]    gainer, long time control
#   ablate  8+0.08,  1 thread,  Hash 16   SPRT [-1.75, 0.25] non-regression / simplification
#   smp     5+0.05,  4 threads, Hash 64   SPRT [0, 2]        Lazy SMP changes
#   smp-ablate  as smp,                   SPRT [-1.75, 0.25] Lazy SMP non-regression
#
# Extra arguments are appended to the NEW engine only, e.g. an ablation of the same binary:
#   scripts/sprt.sh ablate ./rusty ./rusty option.cuckoo=0
# A network gauntlet gives each side its own net (BASE_OPTS holds the base engine's options):
#   BASE_OPTS="option.EvalFile=nets/gen3.bin" scripts/sprt.sh stc ./rusty ./rusty option.EvalFile=nets/gen4.bin
# or, equivalently, with NEW_NET / BASE_NET:
#   NEW_NET=nets/gen4.bin BASE_NET=nets/gen3.bin scripts/sprt.sh stc ./rusty ./rusty
# Windows: run from Git Bash (binaries rusty.exe), or use scripts/sprt.ps1 in PowerShell.
#
# Environment:
#   FASTCHESS    fastchess binary            (default: fastchess on PATH)
#   BOOK         EPD opening book            (default: UHO_Lichess_4852_v1.epd)
#   CONCURRENCY  parallel games              (default: physical cores - 1, smp mode: cores / 4)
#   ROUNDS       maximum rounds (2 games)    (default: 40000)
#   PGN          PGN output file             (default: sprt_<mode>_<time>.pgn)
#   BASE_OPTS    extra -engine options for the BASE engine (space separated)
#   NEW_NET      EvalFile of the NEW engine      BASE_NET   EvalFile of the BASE engine
set -euo pipefail

usage() { sed -n '2,31p' "$0"; exit 1; }
[ $# -ge 3 ] || usage
MODE=$1; NEW=$2; BASE=$3; shift 3
EXTRA=("$@")
read -r -a BASE_EXTRA <<< "${BASE_OPTS:-}"
if [ -n "${NEW_NET:-}" ]; then EXTRA+=("option.EvalFile=$NEW_NET"); fi
if [ -n "${BASE_NET:-}" ]; then BASE_EXTRA+=("option.EvalFile=$BASE_NET"); fi

FASTCHESS=${FASTCHESS:-fastchess}
BOOK=${BOOK:-UHO_Lichess_4852_v1.epd}
ROUNDS=${ROUNDS:-40000}
# Physical cores (two games on the hyperthreads of one core run slower and with noisy timing):
# lscpu on Linux, else half the logical CPUs (Git Bash on Windows, SMT assumed).
LOGICAL=$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 2)
CORES=$(lscpu -p=Core,Socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)
if [ -z "$CORES" ] || [ "$CORES" -le 0 ]; then CORES=$(( LOGICAL / 2 > 0 ? LOGICAL / 2 : 1 )); fi
THREADS=1
case "$MODE" in
  stc)    TC=8+0.08; HASH=16; ELO0=0;     ELO1=2 ;;
  ltc)    TC=40+0.4; HASH=64; ELO0=0.5;   ELO1=2.5 ;;
  ablate) TC=8+0.08; HASH=16; ELO0=-1.75; ELO1=0.25 ;;
  smp)    TC=5+0.05; HASH=64; ELO0=0;     ELO1=2; THREADS=4 ;;
  smp-ablate) TC=5+0.05; HASH=64; ELO0=-1.75; ELO1=0.25; THREADS=4 ;;
  *) usage ;;
esac
if [ "$THREADS" -gt 1 ]; then
  CONCURRENCY=${CONCURRENCY:-$(( CORES / THREADS > 0 ? CORES / THREADS : 1 ))}
else
  CONCURRENCY=${CONCURRENCY:-$(( CORES > 1 ? CORES - 1 : 1 ))}
fi
PGN=${PGN:-sprt_${MODE}_$(date +%Y%m%d_%H%M%S).pgn}

for f in "$NEW" "$BASE"; do [ -x "$f" ] || { echo "not executable: $f" >&2; exit 1; }; done
[ -f "$BOOK" ] || { echo "opening book not found: $BOOK (set BOOK=...)" >&2; exit 1; }

# Record both bench signatures (as OpenBench does) before any game is played.
echo "bench new : $("$NEW" bench | grep -E 'Nodes searched')"
echo "bench base: $("$BASE" bench | grep -E 'Nodes searched')"
echo "mode $MODE: tc $TC, threads $THREADS, hash $HASH, SPRT [$ELO0, $ELO1], concurrency $CONCURRENCY"

exec "$FASTCHESS" \
  -engine cmd="$NEW" name=new args=--tune "${EXTRA[@]}" \
  -engine cmd="$BASE" name=base args=--tune "${BASE_EXTRA[@]}" \
  -each proto=uci tc="$TC" option.Threads="$THREADS" option.Hash="$HASH" option.OwnBook=false \
  -openings file="$BOOK" format=epd order=random \
  -rounds "$ROUNDS" -games 2 -repeat -recover \
  -concurrency "$CONCURRENCY" \
  -draw movenumber=40 movecount=8 score=10 \
  -resign movecount=3 score=600 \
  -sprt elo0="$ELO0" elo1="$ELO1" alpha=0.05 beta=0.05 model=normalized \
  -ratinginterval 50 \
  -pgnout file="$PGN"
