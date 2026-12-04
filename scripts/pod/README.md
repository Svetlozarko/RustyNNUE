# Datagen on RunPod CPU pods

Scripts used for gen1 on 2026-11-26: two 32-vCPU "cpu5c" pods (AMD EPYC 9575F, $1.12/hour each)
played 461 132 games (272 215 in 3.3 hours and 188 917 in 2.2 hours) at about 23 games/s each
while the laptop played the rest; one pod does in an hour what the 5800H does in a day. The
whole night, including two pods on a throttled host that were terminated at once, cost about $7.

## Costs and limits seen

- 32-vCPU 5 GHz compute-optimised pod: $1.12/hour, about 85 000 games an hour at 5000 nodes:
  about $13 per million games.
- A new account may run at most 64 vCPUs of CPU pods at once (two 32-vCPU pods); more needs a
  paid usage tier.
- Hosts vary: two of four pods in EUR-IS-1 landed on a host throttled to 600-1500 MHz (single
  thread bench 55 k instead of 1.8 M nodes/s). Check every new pod before using it (step 3).

## Steps

1. **SSH key** (once): `ssh-keygen -t ed25519 -f %USERPROFILE%\.ssh\runpod_rusty -N "" -C runpod-rusty`.
2. **Deploy** in the console: CPU, 5 GHz, Compute-Optimized, 32 vCPU, template Ubuntu 20.04
   (`runpod/base`), overrides: container disk 20 GB, TCP port 22 exposed, environment variable
   `PUBLIC_KEY` = the contents of `runpod_rusty.pub`. The Connect tab shows `SSH <ip>:<port>`.
3. **Check the host** before copying anything: `grep MHz /proc/cpuinfo` should show about 3-5 GHz
   once loaded, and `./rusty bench` about 1.8 M nodes/s. Terminate and redeploy a slow pod
   (`bash pod-finish.sh` on the pod terminates it through its own RunPod key).
4. **First pod**: copy the source (`git archive --format=tar.gz -o rusty-src.tar.gz HEAD`), the
   scripts, `syzygy-names.txt` (`ls syzygy`) and `syzygy-local.sha256` to `/root/gen/`, the net
   to `/root/gen/work/brain.bin`, then
   `bash pod-setup.sh https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz`
   (installs Rust, builds with `-C target-cpu=native`, downloads the 5-man tables) and
   `bash pod-verify.sh` (tablebase checksums against the PC's, bench signature).
5. **More pods of the same CPU**: copy `work/rusty`, `work/brain.bin`, `work/syzygy` and the
   scripts from the first pod (a key made on the first pod, its public half appended to the new
   pod's `authorized_keys`): 1 GB in about 10 s inside the data centre. Check the binary and net
   SHA-256 and the bench signature on the new pod.
6. **Run**: `setsid -f bash pod-run.sh <games> <seed> <deadline-epoch>` on each pod, with its own
   seed (the PC runner uses 101 and up, pods used 9001 and 9002). `pod-stopat2.sh <total> <host2>
   <port2>` on the first pod stops both pods once their counts add up to `<total>`;
   `pod-deadline.sh <epoch>` is a hard stop that caps the cost.
7. **Collect** on the PC: one `pod-watch.ps1` per pod (Task Scheduler, so it survives the app
   and a reboot) downloads `work/gen1_pod.bin`, checks the SHA-256, copies the logs and
   terminates the pod. Then `rusty datamerge` the laptop's file and the pods' files into one.

## Notes

- `pkill -f <pattern>` over SSH matches the remote shell's own command line when the pattern
  appears in it; use `pkill -x <name>` or a bracket pattern (`"[p]od-verify"`).
- Windows OpenSSH (`ssh.exe`, `scp.exe`) needs Windows paths for local files; from Git Bash call
  it with `MSYS_NO_PATHCONV=1`.
- The container disk is erased when a pod stops: download before stopping, and keep enough
  balance for the downloads (RunPod stops pods at a zero balance).

## SPSA on a pod

`pod-spsa.sh` tunes one parameter group with `scripts/spsa.py` (copy `spsa.py` next to it in
`/root/gen`, the book `UHO_Lichess_4852_v1.epd` to `/root/gen/work`). After steps 1-5 above:

    setsid -f bash /root/gen/pod-spsa.sh pruning 2000 8 8+0.08

2000 iterations of 8 game pairs at 8+0.08 are 32 000 games: about 13 hours ($15) on one 32-vCPU
pod at 15 games at a time. With fixed nodes (`pod-spsa.sh pruning 2000 8 60+1 25000`) the pod
plays 31 games at a time and several times faster, but tunes strength per node: confirm the
result with a clock-based SPRT. The state file `work/spsa_<group>.json` is rewritten after every
iteration; download it (and the log) before the pod stops, and run `py scripts/spsa.py --state
spsa_<group>.json --report` on the PC for the tuned values as `setoption` lines.

## gen2 and later generations

The scripts keep the gen1 file names on the pod (`work/gen1_pod.bin`); only the net and the names
on the PC change. Copy the new net (`nets\net2.bin`) to `/root/gen/work/brain.bin` and check the
bench with it on every pod (net2: 848 312 nodes with the 6.9 defaults), give every pod a fresh seed (for example 9101,
9102, ...), download with `pod-watch.ps1 -Out data\gen2_pod1.bin` (one watcher per pod, each
with its own `-Out` and `-Tag`), then `rusty datamerge` the pod files (and the laptop's, if it
played too) into `data\gen2.bin`. Two pods play about 170 000 games an hour: one million gen2
games take about 6 hours and $13.
