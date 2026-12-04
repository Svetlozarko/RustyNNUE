#!/bin/bash
# Check a pod's copy: tablebase checksums against the PC's list, then the bench signature.
cd /root/gen/work/syzygy
if sha256sum -c --quiet /root/gen/syzygy-local.sha256; then echo "tablebases: all $(ls | wc -l) match"; else echo "tablebases: MISMATCH"; fi
cd /root/gen/work
s=$(date +%s.%N)
./rusty bench 2>&1 | grep -E "Nodes searched"
echo "bench seconds: $(echo "$(date +%s.%N) - $s" | bc)"
echo verify-done
