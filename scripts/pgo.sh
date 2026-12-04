#!/usr/bin/env bash
# Optional profile-guided optimisation (PGO) build. The plain `cargo build --release` needs none
# of this; PGO only reorders / inlines code, so node counts stay identical (the script checks the
# bench signature of the PGO binary against a plain build with the same flags).
#
#   scripts/pgo.sh [network.bin ...]
#
# 1. Instrumented build              -> target/pgo-gen
# 2. Profile run, in an empty directory:
#      `bench` (classical evaluation), then `speedtest` with every network given on the command
#      line; without one, a deterministic random net of the default architecture (HalfKA 2x1024,
#      CReLU) made with `randnet`.
# 3. Optimised build                 -> target/pgo/release/rusty(.exe)
#
# Requires llvm-profdata from the Rust toolchain: `rustup component add llvm-tools-preview`.
# Environment:
#   RUSTFLAGS_BASE  codegen flags of both builds   (default: -C target-cpu=native)
#   FEATURES        cargo features, e.g. net512    (default: none)
#   PGO_NODES       speedtest nodes per position   (default: 100000)
# Works in Git Bash on Windows (paths are converted with cygpath) and on Linux.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
BASE_FLAGS=${RUSTFLAGS_BASE:--C target-cpu=native}
NODES=${PGO_NODES:-100000}
FEAT=()
if [ -n "${FEATURES:-}" ]; then FEAT=(--features "$FEATURES"); fi
native_path() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi; }

HOST=$(rustc -vV | sed -n 's/^host: //p')
PROFDATA="$(rustc --print sysroot)/lib/rustlib/$HOST/bin/llvm-profdata"
if [ ! -x "$PROFDATA" ] && [ ! -x "$PROFDATA.exe" ]; then
  echo "llvm-profdata not found ($PROFDATA): run 'rustup component add llvm-tools-preview'" >&2
  exit 1
fi

PROF="$ROOT/target/pgo-profiles"
rm -rf "$PROF"
mkdir -p "$PROF"
PROF_N=$(native_path "$PROF")
EXE=""
case "$HOST" in *windows*) EXE=.exe ;; esac

echo "== 1/3 instrumented build"
RUSTFLAGS="$BASE_FLAGS -Cprofile-generate=$PROF_N" cargo build --release --target-dir target/pgo-gen "${FEAT[@]}"
GEN="$ROOT/target/pgo-gen/release/rusty$EXE"

echo "== 2/3 profile run"
WORK=$(mktemp -d)
NETS=("$@")
(
  cd "$WORK"
  "$GEN" bench > /dev/null
  if [ ${#NETS[@]} -eq 0 ]; then
    "$GEN" randnet pgo_default.bin > /dev/null
    NETS=("$WORK/pgo_default.bin")
  fi
  for n in "${NETS[@]}"; do
    case "$n" in /*) p="$n" ;; *) p="$ROOT/$n" ;; esac
    echo "   speedtest net=$n"
    "$GEN" speedtest nodes="$NODES" runs=1 net="$(native_path "$p")" | grep -E "signature"
  done
)
rm -rf "$WORK"
"$PROFDATA" merge -o "$PROF/merged.profdata" "$PROF"

echo "== 3/3 optimised build"
RUSTFLAGS="$BASE_FLAGS -Cprofile-use=$PROF_N/merged.profdata" cargo build --release --target-dir target/pgo "${FEAT[@]}"
OUT="$ROOT/target/pgo/release/rusty$EXE"

echo "== bench signature check (classical, empty directory)"
RUSTFLAGS="$BASE_FLAGS" cargo build --release --target-dir target/pgo-ref "${FEAT[@]}"
REF="$ROOT/target/pgo-ref/release/rusty$EXE"
CHK=$(mktemp -d)
A=$(cd "$CHK" && "$REF" bench | grep 'Nodes searched')
B=$(cd "$CHK" && "$OUT" bench | grep 'Nodes searched')
rm -rf "$CHK"
echo "plain: $A"
echo "pgo  : $B"
if [ "$A" != "$B" ]; then echo "bench signatures differ: do not use this binary" >&2; exit 1; fi
echo "PGO binary: $OUT"
