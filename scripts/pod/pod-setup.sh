#!/bin/bash
# Build rusty on a RunPod CPU pod (Ubuntu, root) and fetch the 5-man Syzygy tablebases listed in
# syzygy-names.txt. Usage: pod-setup.sh <wdl-base-url> <dtz-base-url> [features]
set -euo pipefail
G=/root/gen
W=$G/work
TB_WDL=$1
TB_DTZ=$2
FEATURES=${3:-}
mkdir -p $W/syzygy $G/src
log() { echo "$(date +%H:%M:%S) $*"; }

log "cpu: $(nproc) x$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
# Tablebases in the background, 8 downloads at a time.
(
  cd $W/syzygy
  grep '\.rtbw$' $G/syzygy-names.txt > $G/tb-wdl.txt
  grep '\.rtbz$' $G/syzygy-names.txt > $G/tb-dtz.txt
  if xargs -a $G/tb-wdl.txt -P 8 -I{} wget -q -O {} "$TB_WDL/{}" &&
     xargs -a $G/tb-dtz.txt -P 8 -I{} wget -q -O {} "$TB_DTZ/{}"; then
    echo ok > $G/syzygy.done
  else
    echo fail > $G/syzygy.done
  fi
) &

if ! command -v cc >/dev/null 2>&1; then
  log "installing build-essential"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential >/dev/null
fi
if [ ! -x ~/.cargo/bin/cargo ]; then
  log "installing rust"
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null 2>&1
fi
. ~/.cargo/env
log "$(rustc --version)"
rm -rf $G/src/* && tar -xzf $G/rusty-src.tar.gz -C $G/src
cd $G/src
log "building (features: ${FEATURES:-default})"
if [ -n "$FEATURES" ]; then
  RUSTFLAGS="-C target-cpu=native" cargo build --release --features "$FEATURES" 2>&1 | tail -2
else
  RUSTFLAGS="-C target-cpu=native" cargo build --release 2>&1 | tail -2
fi
cp target/release/rusty $W/rusty
log "built"
wait
log "syzygy: $(cat $G/syzygy.done), $(ls $W/syzygy | wc -l) files, $(du -sm $W/syzygy | cut -f1) MB"
