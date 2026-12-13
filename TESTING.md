# RustyNNUE 6.9 (in progress): testing, tuning, data and network workflow

All commands use the binary name `rusty` (`rusty.exe` on Windows). Every engine command works
both inside the UCI loop (`echo "datainfo x.bin" | rusty`) and as a one-shot command line
(`rusty datainfo x.bin`). Measurements quoted below were taken on the target machine, a
Ryzen 7 5800H (Zen 3, 8 cores / 16 threads, AVX2 + BMI2, 32 GB RAM, Windows 10, Balanced power
plan, on AC power), with native builds unless stated otherwise. Speed comparisons follow one
protocol: `speedtest` (16 positions x 200 000 nodes, Hash 16, one thread), binaries run
interleaved A, B, A, B, ... 5 to 9 times, medians reported; the laptop's run-to-run noise is
about +-5 %, so smaller differences are reported as noise.

## 1. Build

| Build | Command | Kernels / sliders |
|---|---|---|
| Portable | `cargo build --release` | AVX2 picked at run time, magic sliders |
| Native | `RUSTFLAGS="-C target-cpu=native" cargo build --release` | AVX2 inlined, PEXT sliders on BMI2 |
| FT width | `... --features net512` / `net768` / `net1536` (default 1024) | as above |
| Magic sliders | `... --features no_pext` | magic even with BMI2 |
| PGO (optional) | `scripts/pgo.sh [nets...]` (Git Bash / Linux) or `scripts\pgo.ps1 -Nets a.bin,b.bin` | native + profile-guided |

The banner names the build, e.g. `RustyNNUE 6.8.1 (AVX2 kernels, PEXT sliders)`. At most one of
`net512`, `net768`, `net1536` may be set. Network files of different FT widths reject each
other with a message that names the feature to build with.

### Profile-guided optimisation

Needs `llvm-profdata` from the Rust toolchain (`rustup component add llvm-tools-preview`); the
plain build needs none of this. The scripts build an instrumented binary (`target/pgo-gen`),
profile `bench` (classical) plus `speedtest` with every network given (default: a `randnet` of
the default architecture), build the optimised binary (`target/pgo/release/rusty`) and check
that its bench signature equals a plain build with the same flags. Profile with the networks
you will run: on 6.4 code a profile without a threat net gave threats +10.5 %, with one +14.0 %.

| speedtest median vs plain native build | classical | HalfKA 1024 | threats 1024 |
|---|---|---|---|
| PGO on 6.4 code (profile: bench + random HalfKA net) | +8.8 .. +13.3 % | +13.6 % (trained) | +10.2 % (trained) |
| PGO on 6.5 code (profile: bench + trained HalfKA and threats nets) | +3.7 % | +6.7 % | +0.9 % (noise) |

6.5's hand-optimised kernels left PGO less to find. Compiler options (6.4 code, 5 interleaved
runs, classical / HalfKA / threats): `-C target-cpu=znver3` = `native` on this CPU (+3.9 / -1.0 /
-0.7 %), `lto = "thin"` (+2.8 / +0.1 / -0.5 %), no LTO (+3.8 / -2.0 / -0.7 %), `panic = "abort"`
(+2.8 / +1.0 / +0.4 %): all inside the noise, so the release profile stays fat LTO, one codegen
unit, unwinding panics (`lto = true` is fat LTO).

### Speed measurement tools

| Command | Purpose |
|---|---|
| `speedtest [nodes=N] [hash=MB] [runs=K] [net=file\|classical]` | single-threaded fixed-node search of 16 positions, fresh hash and context per position, only the searches timed; checks that every pass searches the same nodes; prints median / best / spread |
| `scripts/speedab.sh A B [N] [speedtest options]` / `scripts\speedab.ps1 A B -N 7 ...` | interleaved A / B runs, medians, ratio, signature check |
| `tools/winprof` (optional, Windows) | sampling profiler without admin rights, see section 9 |

## 2. Verification matrix

```sh
cargo clippy --release --all-targets -- -D warnings                                   # portable
RUSTFLAGS="-C target-cpu=native" cargo clippy --release --all-targets -- -D warnings  # native
cargo clippy --release --all-targets --features net512 -- -D warnings                 # (+ native, net768, net1536, native no_pext)
cargo test --release                                                                  # portable
RUSTFLAGS="-C target-cpu=native" cargo test --release
cargo test --release --features net512                                                # (+ native net768, net1536, native no_pext)
cargo test -- --skip perft_known_counts --skip qat --skip blocks_train --skip trainer_checkpoint --skip threat_net_search --skip datagen --skip rescore --skip chess960_perft --skip extra_accumulator --skip threat_indexing --skip snapshots --skip trainer_determinism --skip pipeline_end_to_end --skip bench_signatures --skip loss_exponent
RUSTFLAGS="-C target-cpu=native" cargo build --release && ./target/release/rusty bench
```

The debug run skips the slow tests: the perft suites, the QAT tests (including the 6.7
`ft_clip` training test) and the trainer runs (checkpoint resume, extra blocks, the 6.7 epoch
snapshots, the 6.8 thread-determinism, loss-exponent and end-to-end pipeline tests: they
quantise the whole FT, 70 MB of threat tables, per optimizer step), the bench-signature guard,
the search-heavy datagen / rescore /
threat-net searches, the multi-architecture lazy-replay test and the 16-mask threat-index
bijection. Everything else, including every parity and kernel test, runs with debug assertions
on. The two Syzygy tests need the 3-5 man WDL + DTZ tables: `$RUSTY_SYZYGY`, else
`<crate>/syzygy`. `cargo test --release -- --ignored bench_extra_update_costs --nocapture` prints
the per-move cost of the threat / pawn-pair accumulator update (profiling aid).

Verified 6.8 results: 116 / 116 release tests (plus the ignored profiling aid) in the portable,
native, net512, native net768, native net1536 and native no_pext builds; 94 / 94 in debug (22
slow tests skipped); clippy with `-D warnings` clean in the same seven builds and for
`tools/winprof`; the twelve bench signatures below identical in portable, native and native
no_pext builds and identical to 6.4 - 6.7 (the release tests also check classical and the seven
random 2x1024 nets in-process, `bench_signatures_match_6_7`). New in 6.8: trainer kernels against
scalar references (bit for bit, AVX2 in native builds); the trainer's integer output equal to the
engine's on 11 architectures at every FT width; identical training at 1, 3 and 8 threads and
finite training at the extremes; the end-to-end pipeline (datagen -> datainfo / datacalib ->
datafilter -> datashuffle -> rescore -> train with wsd / loss_pow / wdl_scale / snapshots ->
checkpoint continue -> raw export / import -> the engine's EvalFile and import_raw); corrupt and
truncated inputs; one test per 6.8 option (B2, C3, C5, C7).

Verified 6.7 results: 106 / 106 release tests (plus the ignored profiling aid) in the portable,
native, net512, native net768, native net1536 and native no_pext builds; 90 / 90 in debug (16
slow tests skipped, including the B3 / C4 training runs); clippy with `-D warnings` clean in
portable, native, net512 (portable and native), native net768, native net1536 and native no_pext
builds, and for `tools/winprof`; the bench signatures of all twelve test evaluators below are
identical in portable, native and native no_pext builds and identical to 6.4, 6.5 and 6.6 (also
checked after every 6.7 commit). New in 6.7: one test per item (A8, A1, A5, B3 x 2, C4 x 2: the
pure helper at default and non-default values, defaults reproducing 6.6, and sound searches or
trained nets with the item on; see section 10). New in 6.6: one test per candidate (S1 S2 S3
S4 N1 T3: the pure function at default and non-default values, defaults reproducing 6.5, a sound
search with the item on). New in 6.5: the nnz lookup table and first-maximum
selection against scalar references and the i16 gravity range; the search scope of threat
features (drops exactly the threats onto kings, equal to the full set outside check); reduced
threat sets (header round trip and rejection); the published Chess960 perft suite (24 positions,
depths 1-4, shakmaty to depth 3); legal-move sets equal to shakmaty's along 60 random DFRC games
with make / unmake / hash checks; Chess960 FEN and UCI notation. Extended: the threat-index
bijection for all 16 reduction masks, brute-force threat / pawn deltas for reduced layouts and
Chess960 starts, QAT exactness and raw export / import for reduced sets, the lazy multi-ply
replay and the threat-net search for reduced sets and Chess960, the HalfKA incremental update
through Chess960 castles, the Lazy SMP helper scheme 2, DFRC starts with castling rights.

**CI** (`.github/workflows/ci.yml`, Linux and Windows): clippy with `-D warnings` for portable /
native x default / net512 / net768 / net1536 / no_pext, the release tests for every feature set
(the two Syzygy tests are skipped unless the runner sets `RUSTY_SYZYGY`), and the classical bench
signature against `scripts/bench_signature.txt` (641 323 since the 6.9 defaults). Update that file in the same commit as
any change that alters the bench.

The bench signature depends on the evaluator in the working directory: classical without a
`brain.bin`, NNUE with one; each network has its own signature. Portable, native and `no_pext`
builds give identical node counts.

| Bench (`rusty bench`, depth 12) | 6.4 | 6.5, 6.6, 6.7, 6.8 | 6.9 defaults (2026-11-28) |
|---|---|---|---|
| Classical | 611 987 | 611 987 | 641 323 |
| Trained 2x1024 CReLU (734k positions; also as v4 file) | 506 609 | 506 609 | (net not kept) |
| Trained threats / threats + pawns + dual | 435 928 / 580 841 | 435 928 / 580 841 | (nets not kept) |
| net1 / net2 (`nets\`, 2x1024 pairwise) | | 566 250 / 622 422 (6.9-dev before the switch) | 623 708 / 848 312 |
| Random test nets: HalfKA, SCReLU, dual, pawns, threats, threats + pawns, threats + pawns + dual + pcq | 1 887 103, 1 130 919, 1 332 037, 2 029 583, 1 991 446, 1 850 143, 1 533 134 | identical | 2 787 057, 1 839 331, 1 556 514, 2 265 486, 3 042 990, 1 676 254, 2 792 108 |

Every 6.5 speed change and D1 of 6.7 are bench-identical: all twelve signatures above were
checked after each change. No release from 6.5 to 6.8 changes a search default: every 6.6 / 6.7
addition is either off by default or a switch whose default (on) is the old behaviour, and 6.8
changes only the training / data pipeline. 6.9 is the first to change them: on 2026-11-28
seventeen clock-tested candidates became the defaults (D4-D7, D11-D16, D20, D22-D26, T1; marked
**on** in the 6.9 candidate table), after their combined test against the 6.8.1 values at
8+0.08 scored +13.8 +- 7.0 Elo (SPRT [0, 5] accepted after 3 654 games). The guards that keep
checks and recaptures grow the trees: the net2 bench rises 36 %.

## 3. Commands

### Search and tools

| Command | Purpose |
|---|---|
| `bench [depth] [net=<file>]` | OpenBench bench (`Nodes searched:` / `Nodes/second:`), default depth 12; `net=` benches that network file instead of the default network (command line only) |
| `speedtest ...` | see section 1 |
| `smpbench [depth] [threads...] [hash=MB] [from=D] [fens=file]` | Lazy SMP scaling, see section 7 (default `14 1 4 8 16`, from depth - 2, 256 MB, six built-in middlegames) |
| `spsa [group]` | OpenBench SPSA lines (`name, int, default, min, max, step, 0.002`), paste-ready |
| `trainbench [arch options] [batch=N] [batches=N] [warmup=N] [positions=N] [data=file] [seed=N] [threads=N] [lr=F]` | (6.8) trainer throughput without disk I/O: a fresh random net, in-memory records (the first `positions` of `data=`, else deterministic random playouts labelled by the classical eval), `warmup` untimed and `batches` timed steps; prints positions/s (overall and median batch), the share of each optimizer phase and a digest of the final weights (equal digests = bit-identical nets). Defaults: batch 16384, 8 batches, 2 warmup, 65 536 positions, one thread per physical core |
| `datacalib <file...> [max=N] [filters]` | (6.8, B2) fits K so that sigmoid(score / K) best matches the game results (least squares; undamped scores, |score| < 3000 or the `score_cap=` filter; at most `max` records, default 10 M) and prints the table of mean result against score bins next to sigmoid(s / 400) and sigmoid(s / K). Use K as `train wdl_scale=K` |
| `netscale <in.bin> <out.bin> <K>` | (6.8.1) stores the output scale K in a net file (header word 15, bits 16..31; K = 0 clears it, otherwise [10, 10000]); the engine then reports cp x K / 400. For nets trained with `wdl_scale=K` by 6.8, which did not store K (6.8.1 training stores it itself); `out` may equal `in` |
| `randnet <out.bin> [arch options] [xscale=f]` | deterministic random net of any architecture (`xscale=0` zeroes the extra blocks: same search tree as the HalfKA net, a fair cost measurement) |
| `genopenings <out.epd> [count=2000] [book=] [min_plies=2] [max_plies=6] [extra_min=4] [extra_max=8] [margin=40] [probe_nodes=300] [max_cp=50] [nodes=20000] [seed=1] [threads=N]` | (6.9) balanced, human-like openings for rating gauntlets: one of the 44 ECO seed lines (or a weighted Polyglot book walk of min..max plies with `book=`) plus `extra` plausible plies, each a random pick among the moves a `probe_nodes` search scores within `margin` cp of the best; kept when new, not in check, not a dead draw and within +-`max_cp` at `nodes`. The file depends only on the settings. 2 000 positions take about 4 minutes on 16 threads |
| `netavg <out.bin> <in1.bin> <in2.bin> [...]` | (6.9) checkpoint averaging: the element-wise mean of nets of one architecture and output scale K (for example the last epoch snapshots of a run), saved as a new net; test it against the best snapshot at fixed nodes |
| `perft <d>`, `d` / `eval` | as before |

### UCI options added in 6.5

| Option | Default | Meaning |
|---|---|---|
| `UCI_Chess960` | false | castling in king-takes-rook notation (`e1h1`) for `position ... moves`, `bestmove`, `ponder` and PVs; Shredder-FEN castling field in `d`; no book probing |
| `ThreadSpread` | false | every search thread gets an *ideal processor* on its own physical core first (Windows scheduler hint, not a pin; no-op elsewhere). Use for a single engine instance with Threads > 1; leave off when several instances run at once (SPRT concurrency): they would all prefer the same cores |
| `smp_skip` | 1 | Lazy SMP helper depths: 0 every helper iterates every depth, 1 the 6.4 skip blocks, 2 odd helpers search one ply deeper (no skipping) |

Chess960 FENs may use KQkq (X-FEN: the outermost rook on that side), Shredder letters (`HAha`)
or X-FEN letters. Standard positions keep `KQkq` output unless `UCI_Chess960` is on.

### Data generation: `datagen <games> <soft_nodes> [threads] [options] [resume]`

| Option | Default | Meaning |
|---|---|---|
| `out=<file>` | next free `training_data_genN.bin` | output file |
| `resume` | off | append to `out` (or the newest `training_data_genN.bin`); a torn final record is cut first, the duplicate table is re-seeded from the file |
| `hard=<n>` | 4 x soft | hard node limit per move |
| `hash=<MB>` | 16 | TT per worker thread |
| `flush=<s>` | 30 | complete games reach the disk at least this often (also every 1 MB) |
| `book=<epd>` | `openings.epd` if present, else 44 built-in ECO lines + random plies | opening book; any size, read by offset index, every line used once before any repeats, order fixed by `seed` |
| `rplies=<lo>-<hi>` | EPD 0-2, ECO seed 2-5, start position 8-10 | random plies on top of each opening |
| `dfrc=<pct>` | 0 | share of games from Double-FRC starts **with all four Chess960 castling rights** (new in 6.5) |
| `seed=<n>` | clock | opening / randomisation seed |
| `min_ply=<n>` / `score_cap=<cp>` / `dedup=<MB>` / `format=v3\|v4` | 0 / 3000 / 64 / v3 | write-time filters and record format |
| `adj_win=<cp>` / `adj_win_plies=<n>` | 1000 / 4 | win adjudication: \|score\| >= adj_win for adj_win_plies consecutive plies (0 plies: never; the run counts \|score\|, the last sign decides) (6.6) |
| `adj_draw=<cp>` / `adj_draw_plies=<n>` / `adj_draw_ply=<n>` | 10 / 8 / 80 | draw adjudication from game ply adj_draw_ply: \|score\| <= adj_draw for adj_draw_plies plies (0 plies: never) (6.6) |
| `adj=on\|off` | on | off disables both adjudication rules (Syzygy, mate, repetition, 50-move and max-plies endings stay) (6.6) |
| `open_max=<cp>` | 300 | a game starts only if the opening probe scores within +-open_max (6.6) |
| `div_plies=<n>` / `div_pct=<p>` / `div_margin=<cp>` | 8 / 20 / 40 | early diversification: in the first div_plies plies, with probability div_pct %, a random move that loses at most div_margin in a verification search replaces the search move (6.6) |
| `max_eval_gap=<cp>` | 0 (off) | (6.8, C3) a position is not written when \|search score - static eval\| exceeds the gap (tactical positions the static eval cannot see); counted as `gap` in the progress line. Negative values are an error |

Always skipped: positions in check, positions whose best move is a capture or any promotion,
mate / TB scores. Graceful stop: create `STOP`; `datagen ... out=<file> resume` continues (pass
the same options again: they are not stored in the data file). The second progress line of a
run prints the adjudication / opening / diversification settings. With the defaults a
single-thread, fixed-seed run is byte-identical to 6.5.

### Rescoring and data tools

`rescore <in> <out> <nodes> [threads] [hash=MB]` (deterministic, resumable), `datainfo`,
`datamerge`, `datashuffle`, `export_text` as in 6.4; `datacalib` new in 6.8 (above).
`datafilter <in> <out> [score_cap= min_hm= max_hm= min_pieces= max_pieces= skip_check= min_ply=]
[dedup=MB] [max_eval_gap=cp [net=file|classical]]`: 6.8 adds the C3 eval-gap filter (static evals
of each chunk in parallel, with the engine's evaluator or `net=`; rejections counted separately),
and unknown or invalid options now stop the command instead of being ignored.

### Training: `train [epochs] [lambda] [fresh|resume|continue] [lr] [options]`

As in 6.4, plus the architecture option `tdrop=` for fresh nets (section 5) and the 6.7 / 6.8
options below. Checkpoints record `tdrop`, the schedule, and `ft_clip` / `save_epochs` /
`snap_dir` / `wdl_scale` / `loss_pow` when they are not the default (older checkpoints continue
at the defaults). `threads=` is never stored: a continued run uses its own invocation's. The start
word is recognised wherever it stands; unknown words and bad numbers are errors.

| Option | Default | Meaning |
|---|---|---|
| `ft_clip=<f>` | 1.98 | (6.7, B3) clip of every FT weight row, real and factor rows alike, and of the FT bias; must lie in [0.1, 3.89] (3.89 = the quantised FT limit 992 / 255), anything else is an error. The folded weight (row + factor row) is clamped to 992 / 255 by quantisation identically in the trainer's integer cache and in the engine, so QAT stays exact at any value. Note that with the default the folded weight already reaches 3.96 (clamped to 3.89): a larger clip mainly lets one row grow without help from its factor row. No file-format change |
| `save_epochs=0\|1` | 0 | (6.7, C4) also save the net after every epoch as `<stem of out>_epNN.bin` (the same f32 file format as `out`; the engine quantises at load) |
| `snap_dir=<dir>` | directory of `out` | (6.7, C4) where the snapshots go; created when missing |
| `wdl_scale=<K>` | 0 (off) | (6.8, B2) the score part of the target becomes sigmoid(score / K): scores are multiplied by 400 / K before the sigmoid, so the net's cp follow the data's own win-probability curve (fit K with `datacalib`). 0 or [10, 10000]; the cp statistics of validation compare against the scaled score. (6.8.1) Every net the run saves (best, latest, snapshots) stores K, and the engine multiplies the net's cp by K / 400, so its evals are back in the data's cp scale: the scale of the search margins, the time management and the datagen / fastchess adjudication thresholds. Without that, a net trained on classical data (K about 117) reported evals about 2-3x too large and lost to the classical eval (see CHANGES 6.8 -> 6.8.1) |
| `sched=wsd` / `decay_frac=<f>` | cosine / 0.2 | (6.8, C5) warmup-stable-decay: linear warm-up over `warmup=` steps, the peak learning rate until the last `decay_frac` of the remaining steps, then a linear decay that reaches `lr_min` at the final step. `decay_frac` in (0, 1] |
| `loss_pow=<p>` | 2 | (6.8, C5) loss \|sigmoid(z) - target\|^p in training and validation (gradient p \|d\|^(p-1) sign(d)); p in (1, 4]; 2 is the 6.7 squared error bit for bit |
| `threads=<n>` | one per physical core | (6.8) trainer threads; results are identical for every count within a block of 16 threads (see section 6) |

Every epoch also prints (6.8, C7) `[TRAIN] epoch N validation | buckets b loss (n), ... | opening /
middlegame / endgame loss (n) | result mse, outcome accuracy`: the validation loss per output stack
and per game phase (non-pawn material N/B 1, R 2, Q 4, capped at 24: opening >= 20, endgame <= 6),
the squared error of the predicted win probability against the game result alone, and the share of
results whose class (loss < 1/3 < draw < 2/3 < win) the prediction picks.

Main options: `buckets= threats= pawns= act= tdrop=`, `lambda_end=`, `lr= lr_min=
warmup= sched= step_every= step_gamma=`, `batch= buffer= block=`, `wd_ft= wd_x= wd_dense=`,
`clip=`, `data=` (directory or `a,b,c`), `decay=`, load-time filters, `val=`, `ckpt= ckpt_mins=`,
`seed=`, `out= latest=`, `max_buffers=`, `ft_clip=`, `save_epochs= snap_dir=`, `wdl_scale=`,
`loss_pow=`, `decay_frac=`, `threads=`.

## 4. Training data formats

Header (16 bytes): `"RNNUEDAT"` | u32 version | u32 record size (32). v3 (default) and v4
(`format=v4`, adds the game ply in bytes 29..31) as in 6.4; readers accept v4, v3, v2 and
headerless legacy files; a trailing partial record is never read. Records carry no castling
rights (Chess960 positions are stored like any other).

## 5. Network v5

### Architecture (single definition: `NetArch` in `src/nnue.rs`)

```
HalfKAv2_hm (24 576, i16 rows) --+
                                 +--> acc = clamp(halfka + extra, 0, 255) per perspective
threats (<= 71 898, i8 rows) ----+        (extra = threats + pawn pairs, one i16 accumulator)
pawn pairs (3 072, i8 rows) -----+
pairwise c[i] * c[i + H/2] >> 9, stm first -> L1 (H -> 32) -> act -> L2 (32 or 64 -> 32) -> CReLU
-> L3 (32 -> 1) ; + PSQT skip (HalfKA only) ; up to 16 output stacks
```

Activations, output stacks, quantisation, tensor order, raw interchange and the feature indexing
are as documented for 6.4 (`act=crelu|screlu|dual`, `buckets=pc|pp|pcq|pcs`, FT / bias i16 at
QA 255, extra rows i8 at limits 127 / 96 / 64, dense i8 at QW 64, shifts 9 / 6).

Output scale (6.8.1): bits 16..31 of header word 15 hold K x 4 (0 = none), the `wdl_scale` of
the training run. It is not part of the architecture check; the engine's cp are
`cp * K / 400` (truncated toward zero, then clamped), applied after the 400-per-logit
conversion. Nets without K evaluate exactly as in 6.8 (all bench signatures unchanged). Raw
interchange files carry weights only: give an imported net its K with `netscale`. 6.8 and older
binaries reject a net with K set (as unknown threat-layout bits).

### Reduced threat sets (`tdrop=`, new in 6.5)

`tdrop=kt,ka,pp,def` (any combination; `full` = the 6.4 set, `all` = every category) removes whole
categories of threat features from a new network:

| Category | Removes | Features left with only this category removed |
|---|---|---|
| `kt` | threats onto kings (never active in an evaluated position, see below) | 65 234 |
| `ka` | the king as attacker | (with kt) 57 122 |
| `pp` | pawn attacks pawn | (with kt) 65 024 |
| `def` | same-colour pairs (a piece defending its own piece) | (with kt) 32 582 |

Counts: full 71 898, kt 65 234, kt,ka 57 122, kt,pp 65 024, kt,def 32 582, kt,ka,pp 56 912,
all 28 456. The remaining slots keep the 6.4 indexing rule (compact, nested attacker class,
attacker square, target class, ascending targets). The mask is stored in header word 15 bits
8..11 next to the indexing version (low byte, 1): full-set files are byte-identical to 6.4 and
load in both versions; 6.4 rejects a reduced net with a header-word message; unknown bits and
`tdrop` without `threats=1` are rejected. `train`, `randnet`, `import_raw` and checkpoints accept
`tdrop=`; `export_raw` writes the reduced row count.

### Search scope of threat features (exact, every network)

A threat onto a king is never active in a position the search evaluates: the search never
evaluates a position in check, and the king of the side that just moved is never attacked in a
legal position. The incremental search path therefore skips those pairs (`FeatureScope::Search`:
move deltas, root and lazy refreshes), 10.3 % of all delta pairs, without changing a single
evaluation of any network (all bench signatures identical). The trainer and `refresh_from_board`
(the `eval` command) keep the full feature set, so QAT parity is unchanged; both scopes agree on
every position that is not in check (tested).

### Measured comparison of the threat sets (identical data, not a strength result)

2 099 843 positions (classical-eval self-play, 5000 nodes, gen1 + gen2), 42 343 held out,
lambda 1.0, 8 epochs, batch 4096, lr 1e-3, warm-up 100, seed 1, 2x1024 CReLU:

| Architecture | Val. loss | vs full | cp RMSE | NPS cost vs HalfKA (1024 / 512) |
|---|---|---|---|---|
| HalfKA only | 0.000914 | +18.1 % | 74.1 | - |
| threats, full | 0.000774 | - | 69.8 | -34.9 % / -34.0 % |
| threats kt,ka | 0.000784 | +1.3 % | 69.9 | -33.1 % / -32.2 % |
| threats kt,ka,pp | 0.000800 | +3.4 % | 70.5 | -33.3 % / - |
| threats kt,def | 0.000850 | +9.8 % | 72.4 | -24.4 % / -23.6 % |
| threats all four | 0.000857 | +10.7 % | 72.5 | -23.4 % / -22.1 % |

Every variant still overfits this data (train loss far below validation), the labels come from a
weak engine, and validation loss is not Elo. `kt` alone is the full set minus features that are
never active: same information, measured cost equal to full within noise. The NPS costs were
measured with zeroed extra weights (`randnet ... xscale=0`), so the search tree equals the HalfKA
net's and the difference is purely the threat machinery (section 6).

### Memory footprint of the extra rows (i8, one row = FT width bytes)

| Set | 1024 | 512 |
|---|---|---|
| full | 70.2 MB | 35.1 MB |
| kt,ka | 55.8 MB | 27.9 MB |
| kt,def | 31.8 MB | 15.9 MB |
| all four | 27.8 MB | 13.9 MB |

The HalfKA rows add 48 MB (1024) / 24 MB (512). Measured on a trained threats net: 3.0 M search
nodes touch 49 928 distinct threat rows (48.8 MB), 15 M nodes 61 249 (59.8 MB), with about 16 rows
per evaluation and 6.7 rows per perspective update; the working set is the whole table, far
beyond the 16 MB L3. Reordering rows cannot cluster both directions of a move's pairs (moving
piece's own attacks are already contiguous per attacker square), so no row layout change was
made.

## 6. Speed reference (5800H, one thread, `speedtest`, medians)

| Evaluator | 6.4 | 6.5 | change |
|---|---|---|---|
| classical | 2.04 M | 2.08 M | +1.9 % (noise) |
| HalfKA 1024, trained | 0.880 M | 1.119 M | +27.2 % |
| threats 1024, trained | 0.550 M | 0.728 M | +32.4 % |
| threats + pawns + dual 1024, trained | 0.507 M | 0.689 M | +35.9 % |
| pawn pairs 1024, trained | 0.757 M | 1.005 M | +32.7 % |
| HalfKA 512, random | 1.173 M | 1.400 M | +19.3 % |
| threats 512, random (zero extra weights) | 0.735 M | 0.904 M | +23.0 % |

Threat cost (identical trees): 1024 HalfKA 1.108 M -> threats 0.722 M (-34.9 %; 6.4: -39 %);
512 1.371 M -> 0.904 M (-34.0 %; 6.4: -42 %). Absolute per-node threat cost fell from 0.87 us
(6.4) to 0.50 us. Pure speed gains by change (trained nets, medians of 5-9 interleaved runs;
HalfKA / threats unless noted):

| Change | Gain |
|---|---|
| branchless lookup-table nnz extraction | +14.7 % / +8.6 % |
| register-tiled AVX2 accumulator kernels (HalfKA and threat rows) | +10.8 % / +15.6 % |
| lazy threat deltas (no make-time precompute and row prefetch; 32 % of precomputed deltas were never used) | threats +6.9 %, threats + pawns + dual +7.7 %, pawns +4.0 % |
| threats onto kings skipped in the search (exact) | threats +2.8 %, threats + pawns + dual +2.3 % |
| AVX2 first-maximum move selection | classical +1.5 % (8 of 9 paired runs), at the noise floor |
| i16 history / correction tables (half the per-thread footprint) | within noise at 1 and 16 threads |
| prefetching HalfKA rows of quiet moves too (tried, reverted) | +0.3 % / +0.1 % |
| 6.7 D1: search parameters by reference instead of a per-node copy | +2.2 % classical, +2.3 % HalfKA, -0.3 % threats (7 interleaved rounds against 6.6, spreads 5-12 %: at the noise floor) |

Hash size, normal 4 KB pages, HalfKA net: 16 MB 1.134 M, 256 MB 1.126 M (-0.7 %), 1024 MB 1.096 M
(-3.4 %). Windows large pages (section 8) target that TLB cost; they could not be measured here
because the development account lacks the "Lock pages in memory" privilege.

### Trainer throughput (6.8, `trainbench`, batch 16384, medians of 5 interleaved rounds)

| Workload (2x1024) | 6.7 | 6.8 | change | spreads 6.7 / 6.8 |
|---|---|---|---|---|
| synthetic positions (random playouts), HalfKA | 137.2 k | 189.4 k | +38.1 % | 8.0 / 14.4 % |
| synthetic positions, threats | 56.2 k | 77.6 k | +38.1 % | 3.6 / 1.7 % |
| real self-play data (first 262 144 of 734 k positions), HalfKA | 161.2 k | 191.7 k | +18.9 % | 20.4 / 9.0 % |
| same data, threats | 73.7 k | 89.8 k | +21.8 % | 3.9 / 3.3 % |

6.7 is the 6.7 trainer with only the `trainbench` timers added; every pair trains bit-identical
weights (equal digests). Where the time goes in 6.8 (synthetic, 6 batches): HalfKA forward + backward 43 %, sparse gradients 29 %, Adam 15 %, requantise 10 %, everything else 4 %; threats forward + backward 24 %, sparse gradients 38 %, Adam 24 %, requantise 11 %, the rest 4 %. The sparse gradient and Adam phases stream 4 KB rows of 100 MB (HalfKA) and 290 MB (threats) tables, so they are bound by memory bandwidth.

What changed, with its share of the gain:

- **One thread per physical core** (`train_threads`, `physical_cores`). Every phase ran slower on
  16 threads than on 8 (synthetic HalfKA 137 k vs 184 k pos/s, threats 58 k vs 68 k): two
  hyperthreads of one core evict each other's L1 / L2 working sets (per-worker head gradients,
  4 KB gradient and weight rows).
- **16 extra-row shards instead of 256.** A position's ~70 threat features then meet in fewer
  shards, so its 4 KB gradient rows are streamed fewer times (8 threads, threats: 256 shards
  68 k, 64 shards 72 k, 16 shards 77 k pos/s). HalfKA keeps 64 shards (32 / 64 / 256 / 512: 158
  / 204 / 175 / 150 k). Splitting crowded shards by column blocks (4 KB-strided slices alias in
  L1 / L2) or by interleaved rows (every part re-reads the same gradient rows) was slower and
  was dropped.
- **Next-row prefetch** in the QAT forward pass: +3.5 % HalfKA, +3.8 % threats (inside the
  spreads), and a compact per-sample bucket array for the PSQT pass (it read a 3 KB
  `TrainSample` per feature occurrence).

Determinism: phase-1 work is cut into `train_slots(threads)` chunks (16 per block of 16 threads)
and every parallel sum (head gradients, validation statistics, the gradient-norm clip) is
combined in a fixed order, so the same seed gives bit-identical nets on 1 to 16 threads
(16 slots is also the 6.7 partition of a 16-thread machine, so 6.7 nets are reproduced). The
scalar Adam step now performs exactly the AVX2 lane operations, so portable and native builds
train identical nets. A portable build trains about 3x slower (65 k vs 201 k pos/s): the
trainer's kernels are compile-time AVX2, so train with a native build.

## 7. Lazy SMP

`smpbench` prints, per thread count and depth, medians over the positions of: `ttd` (the main
thread's time-to-depth speed-up), `any` (speed-up of the first thread of any id to finish that
depth: the result the vote can already use), `nodes` (all threads' nodes when the main thread
completes the depth, relative to one thread: the search overhead), `main` (the main thread's own
nodes relative to one thread: below 1 when helpers save it work) and the NPS scaling.

40 middlegames from generated data (`fens=`), trained 2x1024 HalfKA net, Hash 256, 6.5 defaults:

| Threads | NPS scaling | ttd d18 / d19 / d20 | any d18 / d19 / d20 | nodes d20 | main d20 |
|---|---|---|---|---|---|
| 2 | 1.79x | 1.19 / 1.27 / 1.15 | 1.65 / 1.31 / 1.32 | 1.58x | 0.84x |
| 4 | 3.15x | 1.49 / 1.36 / 1.42 | 1.70 / 1.74 / 2.08 | 2.24x | 0.65x |
| 8 | 4.89x | 1.32 / 1.32 / 1.36 | 2.56 / 1.91 / 2.00 | 3.56x | 0.54x |
| 16 | 6.25x | 1.15 / 1.29 / 1.32 | 1.67 / 1.79 / 1.95 | 4.63x | 0.37x |

6.4 binary on its own smpbench setup the same day (6 bench positions, depth 18): NPS scaling
1.18 / 2.22 / 4.02 / 6.04x and time-to-depth 0.71 / 0.87 / 1.24 / 1.22x at 2 / 4 / 8 / 16
threads; 6.5 on the same six positions: 1.19 / 2.28 / 3.74 / 6.26x and 0.80 / 0.90 / 1.48 /
1.09x. The 6.4 TESTING.md figures (3.21 / 4.69 / 6.87x at 4 / 8 / 16) were taken in a cooler
state: SMP numbers on this laptop move by +-20 % with clocks and scheduling.

Diagnosis (evidence):

- **NPS scaling is at the hardware limit.** N independent single-thread processes reach
  2.68x / 4.11x / 5.58x aggregate NPS at 4 / 8 / 16, Lazy SMP 3.2-3.4x / 4.9-5.6x / 6.1-6.7x:
  each of 8 threads runs at about half the single-thread speed (all-core clocks, shared L3 and
  memory for 48-118 MB of weights). Padding every worker context and the shared counters to
  their own 128-byte blocks changed 16-thread NPS by +1 % (noise): no false sharing; the shared
  node counter is written once per 1024 nodes.
- **The Windows scheduler sometimes packs threads onto one core's two hyperthreads.** Two
  concurrent single-thread processes: 1.92 M nps unpinned, 2.26 M on two cores, 1.32 M on SMT
  siblings; two Lazy SMP threads measured 1.19-1.36x one thread in packed runs. `ThreadSpread`
  (ideal processors on separate cores) gave 1.69-1.72x; otherwise unchanged. Off by default.
- **Helpers halve the main thread's work** (main 0.54x at 8 threads) while each thread runs at
  about half speed, so the main thread's time-to-depth improves only ~1.3x; the first thread to
  finish a depth is 1.9-2.6x faster at 8 threads.
- **Helper depth schemes** (40 positions, 8 threads, two passes, d17-19): skip blocks (1) ttd
  0.97-1.17x any 1.49-1.75x; every depth (0) ttd 1.11-1.20x any 1.35-1.42x; one ply deeper (2)
  ttd 0.99-1.18x any 1.25-1.55x. No scheme is consistently better within the noise; the default
  stays 1. The TT is not the bottleneck at Hash 256 (25 M entries vs 5-20 M nodes per search).

Time-to-depth is not Elo: judge SMP changes with `scripts/sprt.sh smp` / `smp-ablate`.

## 8. Large pages

Windows: from 32 MB the TT first enables `SeLockMemoryPrivilege` and allocates with
`VirtualAlloc(MEM_LARGE_PAGES)` (raw kernel32 / advapi32 calls, rounded to
`GetLargePageMinimum`); without the privilege it falls back to normal pages. Grant it with
Local Security Policy -> Local Policies -> User Rights Assignment -> "Lock pages in memory" (then
sign out and in). The engine prints which path it uses at startup and after every Hash change:
`info string hash 256 MB, ..., Windows large pages` or `normal pages (large pages need the Lock
pages in memory privilege)`. Linux: transparent huge pages are advised (`madvise`) for tables of
32 MB and more.

## 9. Profiling

- **Windows without admin rights:** `tools/winprof` (optional, std + Win32 only, not built with
  the engine) suspends the busy threads of the profiled program about every millisecond, reads
  RIP and symbolizes with dbghelp, attributing samples to the innermost inlined function and to
  the innermost `rusty::` frame:

  ```bat
  cd tools\winprof && cargo build --release && cd ..\..
  set CARGO_PROFILE_RELEASE_DEBUG=line-tables-only
  set RUSTFLAGS=-C target-cpu=native
  cargo build --release --target-dir target\prof
  tools\winprof\target\release\winprof.exe prof.txt target\prof\release\rusty.exe speedtest nodes=400000 runs=1 net=brain.bin
  ```
- **AMD uProf** (Windows / Linux): `AMDuProfCLI collect --config tbp -o out <rusty> speedtest
  nodes=400000 runs=1 net=brain.bin`, then `AMDuProfCLI report -i out`.
- **Linux perf:** `perf record -g ./rusty speedtest nodes=400000 runs=1 net=brain.bin` and
  `perf report --no-children`; build with `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`.

Self time by innermost `rusty::` frame, trained nets, 6.4 -> 6.5 (winprof, 4-8 k samples):

| | classical | HalfKA 1024 | threats 1024 |
|---|---|---|---|
| 6.4 top | alphabeta 11.5, TT probe 9.7, select 7.8, cont_score_of 5.6, classical eval 5.2 + 3.1 | nnz_groups 13.9, ft_update 11.6, l1_sparse 11.2, Finny refresh 7.6, alphabeta 6.4 | x_update 15.8, nnz_groups 8.5, l1_sparse 7.2, ft_update 6.8, Finny refresh 5.7, prefetch_x_row 3.3, threat_feature 2.8 |
| 6.5 top | alphabeta 10.7, TT probe 10.5, select 6.6, cont_score_of 5.4, classical eval 5.3 + 2.8 | l1_sparse 14.5, ft_update 12.9, alphabeta 6.8, make 3.9, TT probe 3.8, nnz_groups 1.9, Finny refresh 2.3 | ensure_extra (x_update inlined) 17.9, l1_sparse 9.2, ft_update 9.0, alphabeta 4.8, threat_feature 2.7, nnz_groups 1.6 |

`l1_sparse` already uses one maddubs + madd per 32 weight bytes (the AVX2 scheme of Stockfish);
the remaining HalfKA / threat update cost is memory traffic to 48-70 MB of rows.

## 10. SPRT, ablation, SPSA

`scripts/sprt.sh <mode> <new> <base> [extra options for NEW]` (Git Bash on Windows; binaries
`rusty.exe`) or `scripts\sprt.ps1 <mode> <new> <base> [...]` in PowerShell, same modes and
bounds. Each side's net: `NEW_NET=nets/gen4.bin BASE_NET=nets/gen3.bin scripts/sprt.sh stc ./rusty
./rusty` (or `-NewNet` / `-BaseNet`, or `BASE_OPTS` / extra options as before).

| Mode | TC | Threads / Hash | SPRT bounds (normalized Elo) | Use |
|---|---|---|---|---|
| `stc` | 8+0.08 | 1 / 16 | [0, 2] | gainers, first pass |
| `ltc` | 40+0.4 | 1 / 64 | [0.5, 2.5] | gainers that passed STC |
| `ablate` | 8+0.08 | 1 / 16 | [-1.75, 0.25] | non-regression / simplification |
| `smp` | 5+0.05 | 4 / 64 | [0, 2] | Lazy SMP changes |
| `smp-ablate` | 5+0.05 | 4 / 64 | [-1.75, 0.25] | SMP non-regression |

`scripts/ablate.sh ./rusty [feature ...]` / `scripts\ablate.ps1 .\rusty.exe [feature ...]` run
one non-regression SPRT per entry of FEATURES (the feature switched OFF). `scripts/ablate.sh ./rusty
--candidates [name ...]` / `scripts\ablate.ps1 .\rusty.exe -Candidates [name ...]` run the
CANDIDATES list instead: features that are off by default, each switched ON in the new engine, as
gainer SPRTs (stc mode, [0, 2]; `smp:` entries in smp mode). The PowerShell script reads both
lists from ablate.sh. Every search parameter can be set with `setoption name <param> value <v>`.

Since 6.9 the SPRT scripts and `spsa.py` start both engines with `args=--tune`: the engine lists
its search parameters as UCI options only in Tune mode, and fastchess 1.8 drops (with only a
"doesn't have option" warning) every `option.<name>=` setting the engine did not list, so
without it a parameter test plays the defaults against the defaults. Any other fastchess or
cutechess command that sets search parameters needs the same `--tune` argument.

Screening (6.9, PowerShell): `scripts\sprt.ps1 ... -Nodes 40000` plays fixed-node games (a 60+1
clock stays as a safety net): no clock noise or time losses, every logical core usable, and
several times the games per hour of 8+0.08, but blind to a change's speed cost. `-SprtLow 0
-SprtHigh 5` overrides the mode's bounds for a quicker decision on larger gains.
`scripts\screen.ps1 -Engine <exe> -Net <net> -Candidates "fh_damp=1", "hist_ed_w=20", ...` runs
one such test per candidate in a row (capped by `-MaxGames`) and appends each result to
`logs\screen-summary.txt`. Confirm every screening winner with a clock-based `stc` (and `ltc`)
SPRT before making it a default.

Default concurrency (6.8.1): physical cores - 1 (`smp` modes: physical cores / 4), from
`Win32_Processor.NumberOfCores` in PowerShell and `lscpu` on Linux (Git Bash: half the logical
CPUs). Two games on the hyperthreads of one core run slower and with noisy timing: on the
5800H, 15 concurrent games at 8+0.08 gave 34 time losses in 274 games for a net engine, 6
concurrent games about 1 per 100. Override with `-Concurrency` / `CONCURRENCY`.

### Elo candidates of 6.6 (off by default; no Elo measured)

| Item | What it does | Parameters (default = off) | Group | SPRT (switch ON) | Suggested SPSA range |
|---|---|---|---|---|---|
| S1 | aspiration re-search `asp_fh_red` plies shallower per consecutive fail-high (`aspiration_depth`, `Searcher::iterate`) | `asp_fh_red` 0 | window | `scripts/sprt.sh stc ./rusty ./rusty option.asp_fh_red=1` | 0..2 (integer; SPRT 1 rather than SPSA) |
| S2 | a TT fail-high cutoff gives its quiet TT move `tt_cut_bonus_pct` % of the depth bonus (`tt_cut_bonus`, `alphabeta`) | `tt_cut_bonus_pct` 0, `tt_cut_min_depth` 2 | history | `... option.tt_cut_bonus_pct=100` | pct 25..150, min depth 1..5 |
| S3 | quiet ordering: + `order_check` for a direct check, - `threat_into_*` for a queen / rook / minor moving onto a square a lesser piece attacks (`quiet_extra_terms`, `Board::check_squares`) | `order_check` 0, `threat_into_queen` 0, `threat_into_rook` 0, `threat_into_minor` 0 | history | `... option.order_check=6000` and `... option.threat_into_queen=8000 option.threat_into_rook=6000 option.threat_into_minor=3000` | check 2000..12000, queen 3000..14000, rook 2000..10000, minor 1000..6000 |
| S4 | capture futility at lmr depth <= `fpc_depth` (`capture_futile`, `Board::gives_check`, `alphabeta` move loop) | `fpc_depth` 0, `fpc_base` 150, `fpc_mult` 130, `fpc_hist_div` 8 | pruning | `... option.fpc_depth=6` | depth 4..8, base 50..300, mult 80..250, hist div 4..16 |
| N1 | NNUE eval x (1024 + npm * `eval_mat_npm` / 64 + pawns * `eval_mat_pawn`) / 1024 (`nnue_material_scale`, `Searcher::evaluate`; NNUE only) | `eval_mat_npm` 0, `eval_mat_pawn` 0 | eval (new) | `... option.eval_mat_npm=3 option.eval_mat_pawn=8` (needs a net: brain.bin or NEW_NET / BASE_NET) | npm 1..6, pawn 0..16; re-tune `pruning` afterwards (the cp scale moves) |
| T3 | datagen adjudication / opening filter / diversification options (`adjudicate`, `DatagenConfig`) | see section 3 (defaults = 6.5) | - | not an engine SPRT: generate data with and without, train both, gauntlet the nets | - |

All six are in the CANDIDATES list except T3. With every default the bench signatures are those
of 6.5. Speed: at defaults, 6.6 measured -0.1 % classical, -1.1 .. -3.6 % HalfKA (one run 9 of 9
paired rounds slower, two others within noise) and about -1.6 % threats against 6.5 (bench node
counts identical; the new code is guarded by its parameters, so the remainder looks like code
layout of the larger search functions; PGO usually absorbs such effects). Switched on, each
candidate's NPS stays within +-2 % of off (HalfKA: S1 +1.9, S2 +0.8, S3 +0.2, S4 -0.9, N1 +1.1 %;
classical: S1 +0.6, S2 +0.8, S3 -1.9 (14 % spread), S4 -0.7 %; 5 interleaved rounds, different
trees, so a per-node cost indication only).

### Elo candidates and simplification switches of 6.7 (no Elo measured)

| Item | What it does | Parameters (default) | Group | SPRT | Suggested SPSA range |
|---|---|---|---|---|---|
| A8 | the check extension (`check_extension`, `alphabeta`), the killers and the countermove (`SearchContext::picker_specials`: the move picker's killer / counter stages and the LMR special-move term; off also skips the table updates) | `ext_check` 1, `mp_killers` 1, `mp_counter` 1 | toggle | simplification, each switched off: `scripts/ablate.sh ./rusty ext_check killers countermove` (= `scripts/sprt.sh ablate ./rusty ./rusty option.ext_check=0`, `option.mp_killers=0`, `option.mp_counter=0`) | - (switches) |
| A1 | continuation histories keyed also by the regime of the keying move: quiet / capture x gives no check / gives check (`cont_row`, `cont_regime`, `SearchContext::do_move`, `cont_score_of`, `update_cont`) | `cont_split` 0 | toggle | `scripts/sprt.sh stc ./rusty ./rusty option.cont_split=1` | - (switch); after a pass re-tune `cont{1,2,4,6}_w` (history) |
| A5 | a multi-cut returns the exclusion search's score instead of the singular beta, never a TB / mate score (`multicut_value`); sizes of the negative extensions of a non-singular TT move: TT score >= beta, else cut node, else TT score <= alpha (`singular_negative_ext`) | `se_multicut_value` 0; `se_neg_ttbeta` 1, `se_neg_cut` 1, `se_neg_alpha_ext` 1 | toggle; extensions | `... option.se_multicut_value=1`; sizes: `... option.se_neg_ttbeta=3 option.se_neg_cut=2` (Stockfish's sizes) or SPSA | `se_neg_ttbeta` 0..3, `se_neg_cut` 0..3, `se_neg_alpha_ext` 0..3 (step 1) |
| D1 | pure speed: `Searcher.p` is a reference to the shared `Tunables` instead of a by-value copy bound by every `alphabeta` node | - | - | none needed (bench-identical) | - |
| B3 | train `ft_clip=` | 1.98 | train option | not an engine SPRT: train two nets on the same data (`ft_clip=3.0` vs default), then `NEW_NET=a.bin BASE_NET=b.bin scripts/sprt.sh stc ./rusty ./rusty` | 2.5, 3.0, 3.89 |
| C4 | train `save_epochs=1` (`snap_dir=`) | 0 | train option | gauntlet the snapshots: `NEW_NET=nets/x_ep08.bin BASE_NET=nets/x_ep12.bin scripts/sprt.sh stc ./rusty ./rusty` | - |

CANDIDATES gains `cont_split` and `se_multicut_value`, FEATURES gains `ext_check`, `killers` and
`countermove`. A1 note: Stockfish splits its continuation histories by whether the side making
the keying move was in check (an evasion) and by capture; A1 keys by whether the move gives
check, as specified for 6.7. The table grows from 0.56 MB to 2.25 MB per thread; with
`cont_split` 0 only the first quarter (the 6.6 offsets) is ever touched. Speed (5 interleaved rounds, same binary, fixed nodes, so a per-node cost only): `cont_split` on +1.6 % classical / +0.5 % HalfKA, `se_multicut_value` on -0.1 % classical / -0.4 % HalfKA, all inside the 4-5 % spreads.

| Group | Contents |
|---|---|
| `pruning` | `rfp_*`, `corr_margin_pct`, `razor_*`, `nmp_*`, `pc_*` (incl. `pc_red`, `pc_tt_depth`), `iir_*`, `lmp_*`, `hp_*`, `fp_*`, `fpc_*` (S4), `see_*`, `mp_*` (incl. `mp_caphist_div`), `qs_*` |
| `lmr` | `lmr_*` in 1/1024 ply, `deeper_margin`, `shallower_margin` |
| `history` | `hist_*`, `alpha_hist_div`, `cont{1,2,4,6}_w`, `lowply_w`, `threat_*` (incl. `threat_into_*`, S3), `pawnhist_w`, `prior_bonus`, `ttmove_malus`, `tt_cut_*` (S2), `order_check` (S3) |
| `extensions` | `se_*` (incl. `se_neg_ttbeta`, `se_neg_cut`, `se_neg_alpha_ext`, A5), `ext_margin`, `ext_check_margin`, `hd_*` |
| `correction` | `corr_w_*`, `corr_div`, `corr_max_depth` |
| `window` | `asp_*` (incl. `asp_full_delta`, `asp_fh_red` S1) |
| `eval` | `eval_mat_npm`, `eval_mat_pawn` (N1) |
| `draw` | `fifty_*`, `draw_jitter` |
| `time` | `tm_*` (clock-based TCs only) |
| `toggle` | `cuckoo smp_skip tt_compact lmr_int caphist_threat qs_sp_blend se_neg_alpha ext_check mp_killers mp_counter cont_split se_multicut_value` (`smp_skip` 0 / 1 / 2); exact names, not prefixes (so `ext_check` does not capture `ext_check_margin`, nor `se_neg_alpha` `se_neg_alpha_ext`); never in `all` |

Constants deliberately left hard-coded: move-picker stage scores (`GOOD_NOISY`, TT / killer
order, the 800 queen-promotion ordering bonus), the 50-move guard at 90 half-moves (a rule, not a
heuristic), the singular search depth `(depth - 1) / 2` and verification-search reductions of
NMP (`3 / 4` of the null-move depth), root LMR's start (third move, depth 3, one ply less than
the interior), the Lazy SMP helper diversity offsets (RFP / LMR / aspiration per thread id) and
the time manager's last-move-before-control and emergency (< 200 ms) rules. Each is either
structural (changing it changes what the code does, not how much) or only reachable in SMP /
clock situations that SPSA at fixed nodes cannot tune.

## 11. Generation workflow

1. **Generate** (16 threads): `rusty datagen 1000000 5000 16 out=gen5.bin format=v4 book=UHO.epd seed=5`
   (add `dfrc=10` for Double-FRC openings with castling). Stop with `STOP`, continue with `resume`.
2. **Inspect and calibrate**: `rusty datainfo gen5.bin`, `rusty datacalib gen5.bin` (6.8: the
   fitted K is `train wdl_scale=K`; 6.8.1 stores K in the trained nets, so the engine keeps the
   data's cp scale). Optional cleaning: `rusty datafilter gen5.bin gen5f.bin
   dedup=256 max_eval_gap=300`.
3. **Rescore (optional)**: `rusty rescore gen5.bin gen5_rs.bin 10000 16`.
4. **Train**: `rusty train 12 0.9 fresh data=data/ decay=0.8 lambda_end=0.6 threats=1 tdrop=kt,ka out=nets/gen5.bin save_epochs=1`
   (6.7: `nets/gen5_ep01.bin` ... `nets/gen5_ep12.bin` next to the output).
5. **Gauntlet**: `NEW_NET=nets/gen5.bin BASE_NET=nets/gen4.bin scripts/sprt.sh stc ./rusty ./rusty`; with
   snapshots, pick the epoch by games rather than by validation loss (e.g. `NEW_NET=nets/gen5_ep09.bin
   BASE_NET=nets/gen5.bin`).
6. **Promote**: copy the winner to `brain.bin`; build the release binary with PGO using it.

**Unattended generation** (6.8.1, Windows): `scripts\run_gen1_loop.ps1` runs `datagen` in
sessions of `-RunHours` (4) with pauses of `-PauseHours` (1) until `-Games` (1 000 000) are in
`-Out` (`data\gen1.bin`) or `STOP_LOOP` exists. It promotes `-Net` (`nets\net1.bin`) to
`brain.bin` first and stops a session if the net does not load. Plain `datagen N ... resume`
restarts its game count at 0 and, with a fixed seed, replays the same games, so the runner keeps
the total in `<out>.runner.json` (games per session, parsed from each session's log in
`logs\<name>\`), passes only the games still missing and uses seed `-Seed + session - 1`. It
stops sessions with the STOP file (waits up to 15 min, then kills; the file stays valid), runs
rusty at BelowNormal priority with `-Threads` (12), pauses generation on battery (`-RequireAC`),
and stops any other datagen writing the same file before it starts one. A killed runner's
datagen is stopped and counted at the next start (games after its last progress line are not
counted). `-PauseMode Sleep|Hibernate` sets a one-time wake task (WakeToRun) and suspends; that
needs "Allow wake timers" in the power plan (Hibernate also `powercfg /hibernate on`), and
Windows never powers on from a full shutdown. `scripts\install_gen1_task.ps1` registers a
Task Scheduler task that starts the runner at logon and every 15 minutes (extra copies exit at
once; `-Uninstall` removes it). Tested: sessions, seeds, the 3000-game end, a killed runner
with its orphaned datagen, a second concurrent runner, STOP_LOOP (data file valid, 0.00 %
duplicates); the Sleep / Hibernate pause and the task installer were not run.

Measured datagen throughput (16 threads, 5000 soft nodes, one run each, positions written):
trained 2x1024 CReLU 511 -> 591 positions/s (6.4 -> 6.5, +16 %), trained threats 296 -> 361
positions/s (+22 %); 16-thread datagen is memory and clock bound, so the gains are smaller than
single-thread. 10 million games at about 92 positions each: about 18 days with the CReLU net,
29 days with threats on this machine.

Measured with 6.8.1 and net1 (gen1, 5000 nodes, 88.5 positions per game): the 5800H plays 3.5
games/s (about 310 positions/s) with 12 or 16 threads alike, so 10 million games take about 33
days of non-stop generation there. A 32-vCPU RunPod CPU pod (AMD EPYC 9575F, "cpu5c", $1.12/hour)
plays 23-25 games/s: about 85 000 games an hour, $13 per million games. Check a new pod's clock
before using it (`grep MHz /proc/cpuinfo` under load, a single-thread `bench`): two of four pods
landed on a host throttled to 600-1500 MHz that benched 55 k instead of 1.8 M nodes/s.

## 12. CHANGES 6.8.1 -> 6.9 (branch rusty-6.9, in progress)

**Rating-list readiness** (bench signatures unchanged: classical 611 987, net1 566 250):

- OwnBook off by default; the Polyglot book is loaded only when it is switched on.
- `EvalFile`, `BookFile` and the default `SyzygyPath` are also looked up next to the executable
  (`resolve_data_path`) when they are relative and missing from the working directory.
- A Hash that cannot be allocated is halved until it can (`ClusterArray::try_zeroed`).
- `scripts\release.ps1`: x86-64-v3, x86-64-v3 without PEXT and baseline x86-64 Windows builds
  with a static C runtime, each checked against both bench signatures and for a VCRUNTIME140.dll
  import, zipped with the net into `dist\`.
- **Moves-to-go time controls** (`limits_from_go`): with `movestogo` the Move Overhead is
  reserved once per remaining move plus two (never more than half the clock) and the hard limit
  leaves every other move before the control at least half an even share. `scripts\timecheck.ps1`
  (self-play at 40 moves in 20 s, repeating, 7 games at a time on the 5800H) found 8 time
  forfeits in 200 games with 6.8.1, all in the last six moves before a control after long
  thinks had drained the clock; with the fix 1 in 200. That one came with about 190 ms left for
  two moves: the engine's limit was about 30 ms, the GUI measured 209 ms, so about 180 ms went
  outside the search (scheduling under full load or a cold tablebase read before the search).
  At 40/15 a move averages over 20 s, so such delays matter far less. Increment controls keep
  the 6.8.1 budgets exactly (test `moves_to_go_controls_reserve_overhead_and_time_for_the_rest`).

**Elo candidates of 6.9** (CANDIDATES in `scripts/ablate.sh`; off by default except the seventeen marked **on**, which became the defaults on 2026-11-28 after their combined clock test, +13.8 +- 7.0 Elo at 8+0.08, and are ablation FEATURES since):

| Item | What it does | Switch on with | Group |
|---|---|---|---|
| D1 | fail-high damping: a non-decisive fail-high returns (score * depth + beta) / (depth + 1) | `fh_damp=1` | toggle |
| D2 | after a reduced search fails high and the full-depth re-search runs, a quiet move's continuation histories get `lmr_cont_pct` % of the depth bonus when the re-search reaches beta, the same malus when it fails low | `lmr_cont_pct=100` | lmr |
| D3 | the previous quiet move's butterfly history learns from the static-eval swing it caused: clamp(-`hist_ed_w` * (parent eval + eval), `hist_ed_lo`, `hist_ed_hi`) + `hist_ed_base` | `hist_ed_w=20` | history |
| D4 | small ProbCut in check: a non-PV node whose TT move is a capture with a lower bound >= beta + `pc_small_margin` at depth >= depth - `pc_small_depth` returns that bound | `pc_small_margin=450` (**on**) | pruning |
| D5 | quiescence move-count pruning: out of check, with non-pawn material, captures after the first `qs_move_limit` are searched only when they recapture on the last move's square, promote or give check | `qs_move_limit=2` (**on**) | pruning |
| D6 | no reverse futility pruning at a node whose TT move is quiet (Stockfish's `!ttMove \|\| ttCapture`) | `rfp_quiet_tt=1` (**on**) | toggle |
| D7 | null-move pruning only at expected cut nodes (Stockfish since 16.1) | `nmp_cut_only=1` (**on**) | toggle |
| D8 | LMR extension: at PV and cut nodes a move whose reduction is at most -`lmr_deeper_thr` (1/1024 ply) searches one ply deeper than its normal depth, within the extension budget | `lmr_deeper_thr=1024` | lmr |
| D9 | a fail-high more than `hist_fh_margin` cp above beta gives the best move the history bonus of depth + 1 (the maluses keep the depth bonus) | `hist_fh_margin=80` | history |
| D10 | the second move at PV nodes is reduced like every later move (Stockfish); default 1 keeps it unreduced (6.8.1) | `lmr_pv_second=0` | toggle |
| D11 | late-move pruning never prunes a quiet move that gives direct check (`Board::is_direct_check` with the node's `check_squares`; discovered checks and castling rooks are not counted) | `lmp_check_guard=1` (**on**) | toggle |
| D12 | quiet futility pruning never prunes a direct check | `fp_check_guard=1` (**on**) | toggle |
| D13 | at PV nodes a noisy TT move that recaptures on the square the previous move captured on is extended one ply when no singular search ran (within the extension budget) | `recapture_ext=1` (**on**) | toggle |
| D14 | continuation-history updates share one gravity term: every entry moves by its bonus minus (the weighted sum of the entries the ordering reads) x abs(bonus) / 16384, clamped to +-16384 | `cont_sum_grav=1` (**on**) | toggle |
| D15 | fail-firm ProbCut: a non-decisive ProbCut cutoff returns (3 x score + beta) / 4 (the TT keeps the verification score) | `pc_firm=1` (**on**) | toggle |
| D16 | the LMP move-count limit of a quiet move is raised by its history / `lmp_hist_div` (lowered for negative history) | `lmp_hist_div=12288` (**on**) | pruning |
| T1 | the soft time budget is scaled by `tm_recapture_pct` % when the best root move lands on the square the game's last move captured on (`position ... moves`; `ucinewgame` clears it) | `tm_recapture_pct=90` (**on**) | time |
| E1 | optimism: NNUE evaluations of the root side gain opt * (`opt_base` + non-pawn material) / 32768 (the opponent's lose it) before the fifty-move damping; opt = `opt_scale` * avg / (abs(avg) + `opt_stretch`), avg the running average (halved per iteration) of the thread's non-decisive iteration scores | `opt_scale=150` | eval |
| D18 | at an upcoming repetition (cuckoo) that lifts alpha to the draw score, out of check, the correction histories are updated with draw - static eval at the node's depth | `corr_rep_draw=1` | toggle |
| D19 | the pawn and non-pawn correction slots are salted by the fifty-move bucket (halfmoves - 8) / 8, capped at 15; under 16 half-moves the slots are the plain ones (one table, no extra memory; Reckless adds a 16-bucket dimension instead) | `corr_hm_buckets=1` | toggle |
| D20 | the prior-move bonus after a fail-low only at cut and PV nodes | `prior_cut_only=1` (**on**) | toggle |
| D21 | the quiet malus after a fail-high is scaled by (1024 / (1024 + `malus_decay` * index))^2, index = the move's place among the quiets tried | `malus_decay=45` | history |
| D22 | the base singular margin of an exact TT bound is `se_exact_pct` % of `se_margin_base` | `se_exact_pct=50` (**on**) | extensions |
| D23 | quiescence SEE pruning keeps captures down to -`qs_see_margin` - capture history / `qs_see_hist_div` | `qs_see_hist_div=48` (**on**) | pruning |
| D24 | LMR reduces `lmr_corr_w` / 1024 ply less per cp of correction magnitude (abs(corrected - raw static eval)) | `lmr_corr_w=8` (**on**) | lmr |
| D25 | LMP uses the improving limit when the correction magnitude exceeds `lmp_corr_thr` cp | `lmp_corr_thr=30` (**on**) | pruning |
| D26 | TT probes, stores and prefetches use the position key XOR a salt of the fifty-move bucket (halfmoves - 8) / 8 capped at 15 (0 under 16 half-moves); repetition detection keeps the plain key | `tt_fifty=1` (**on**) | toggle |
| D27 | quiet ordering adds `order_offense` for a move onto an offense square of its role (`Board::offense_squares`: pawns hit minors and majors, knights bishops / rooks / queens, bishops rooks / queens, rooks queens, queens bishops on files and ranks and rooks on diagonals; squares attacked by enemy pieces of lower or equal value excluded); net2 bench with 6000: 611 713 | `order_offense=6000` | history |
| S1 | the pawn, white / black non-pawn, minor and major correction tables are shared by every search thread (`SharedCorr`, i16 behind relaxed atomics, owned by the search controller, cleared with the contexts); the continuation corrections stay per thread. Test `s1_shared_correction_tables`: with one thread the search is identical to the per-thread tables | `corr_shared=1` | toggle |
| D28 | LMR adds `lmr_alpha_raise` x the node's alpha raises before this move (quiet and noisy moves) | `lmr_alpha_raise=384` | lmr |
| D29 | the depth a TT cutoff needs grows by one ply when the TT score is at or above beta | `tt_cut_fh_deeper=1` | toggle |
| D30 | at depth <= `tt_cut_node_depth` a TT cutoff also needs cut_node == (TT score >= beta) | `tt_cut_node_depth=5` | history (the `tt_cut_` prefix) |
| D31 | razoring skips expected cut nodes | `razor_all_only=1` | toggle |
| D32 | a singular search needs depth >= `se_depth` + `se_formerpv_depth` (TT-PV but not a PV node) - `se_nonttpv_red` (not TT-PV) | `se_formerpv_depth=1 se_nonttpv_red=1` | extensions |
| D33 | quiescence skips futility and SEE pruning for a capture on the target square of the last move | `qs_recap_keep=1` | toggle |
| D34 | quiet SEE pruning keeps direct checks (`Board::is_direct_check`) | `see_check_guard=1` | toggle |
| D35 | no null move when the TT bound is a lower bound and the TT move captures a knight, bishop, rook or queen | `nmp_ttcap_guard=1` | toggle |
| D36 | TT replacement value depth + 2 x TT-PV - `tt_age_w` x age in searches (`TranspositionTable::age_w`, set at the start of every search) | `tt_age_w=32` | tt |
| D37 | at TT-PV nodes LMR subtracts `lmr_ttpv_val` when the TT score is above alpha and `lmr_ttpv_deep` when the TT depth is at least the node's | `lmr_ttpv_val=512 lmr_ttpv_deep=512` | lmr |
| D38 | LMR adds `lmr_cut_nott` at cut nodes without a TT move | `lmr_cut_nott=512` | lmr |
| D39 | the prior-move bonus is (`prior_bonus` + `prior_late_pct` if the parent's move number was above 9 (`SearchContext::move_cnt`) + `prior_low_pct` if best <= static eval - 106 out of check + `prior_opp_pct` if best <= -(parent static eval) - 68 with the parent out of check) % of the depth bonus | `prior_late_pct=50 prior_low_pct=40 prior_opp_pct=40` | history |
| D40 | a ProbCut cutoff adds `pc_hist_pct` % of the bonus at depth - `pc_red` + 1 to the capture's capture history | `pc_hist_pct=100` | pruning |
| D41 | `iterate` scales the thread's butterfly history to `hist_search_pct` % before every search | `hist_search_pct=75` | history |
| D42 | the first window of every iteration is `asp_delta` + avg^2 / `asp_sq_div`, avg the thread's running average (halved per iteration) of its non-decisive iteration scores | `asp_sq_div=12000` | window |
| D43 | two more continuation corrections, [piece][to] of the side to move's move 2 plies back (`pair_corr`) or 4 plies back (`pair_corr4`) x [piece][to] of the last move (`PairCorr`, 1.2 MB each per thread), weighted by `corr_w_pair` / `corr_w_pair4` in the corrected eval and updated with the other tables; read and written only while a weight is on, cleared and scaled only once written (`pair_dirty`), so rescore and datagen pay nothing | `corr_w_pair=32 corr_w_pair4=16` | correction |
| D44 | at a non-PV quiescence node out of check whose pseudo-legal TT move is quiet and whose TT bound is not an upper bound, `qs_tt_quiet=1` adds the TT move to the captures, `2` generates every quiet move (ordered by quiet history); they pass the usual quiescence futility, move-count and SEE pruning. `Searcher::qs_quiets` allows one quiet non-evasion per quiescence line, since quiescence has no repetition check | `qs_tt_quiet=2` | pruning |
| D45 | the move's `LmrInputs` are built before the pruning steps (check = in check only; the gives-check part is added after the move is made); with `lmr_depth_hoist` the pruning depth is depth - 1 - (`lmr_reduction` + `lmr_depth_off`) / 1024, clamped to [0, depth], instead of depth - 1 - table / 1024 | `lmr_depth_hoist=1 lmr_depth_off=-400` | toggle / lmr |
| D46 | LMR subtracts `lmr_wide_window` when 128 x (beta - alpha) > 33 x the root window of the aspiration attempt (`Searcher::root_delta`, set by `search_root`) | `lmr_wide_window=512` | lmr |
| D47 | LMR adds `lmr_all_node` at nodes that are neither PV nor cut nodes | `lmr_all_node=384` | lmr |
| D48 | a late move searched with reduction 0 whose zero-window score beat alpha but stayed below best + `shallower_margin` gets its PV re-search at new depth - 1 (new depth > 1) | `pv_shallower=1` | toggle |

Test `d28_d42_candidates`: defaults neutral, the LMR terms exact, every switch keeps the search
deterministic and finds the mate suite and changes the depth-10 search of a bench position (or of
a rook-up position for D42); D41 changes the second of two searches in one context; D36 is checked
on one TT cluster (a full cluster evicts a shallow entry of the current search at weight 8, a deep
one of the previous search at 64). Depth-13 net2 bench (UCI `bench`, 622 423 at the defaults before 2026-11-28) with
one switch on: D28 -7.6 %, D29 +30.1 %, D30 +3.8 %, D31 -0.5 %, D32 `se_formerpv_depth=1` -2.4 %
and `se_nonttpv_red=1` +16.5 %, D33 +10.6 %, D34 -1.4 %, D35 +10.3 %, D36 0 (the bench clears the
table between positions), D37 +7.0 % / +8.4 %, D38 -5.4 %, D39 -5.3 % / -10.5 % / -13.6 %, D40
-11.3 %, D41 -12.1 %, D42 -11.9 %, D43 +1.5 % (`corr_w_pair=32` alone +8.0 %, `corr_w_pair4=16`
alone -6.9 %), D44 +1.4 % (`qs_tt_quiet=1`) and -7.7 % (`qs_tt_quiet=2`), D45 -4.5 % (with
`lmr_depth_off=-400`; +6.9 % without the offset), D46 +19.5 % (with aspiration windows of about
24 cp most PV nodes count as wide), D47 -1.2 %, D48 -9.5 %. Older candidates in the forms queued
for screening on 2026-11-27: D21 `malus_decay=45` +22.5 % alone, +1.5 % with `lmr_hist_offset=1024`
(2048: -15.5 %, 3072: +7.6 %); D3 `hist_ed_w=10` (Alexandria's weight) +14.0 % with
`hist_ed_base=400`, +1.1 % with 200, -26.6 % with 100; D10 `lmr_pv_second=0` -9.3 %. The bench
tree reacts chaotically to small changes, so these locate a neutral setting only roughly. The same test checks that D43's tables stay untouched while it is off and are
cleared by `SearchContext::clear`.

Test `d_candidates_of_6_9_defaults_and_soundness` (the 6.9 defaults since 2026-11-28: D4-D7 and
D11-D16 on, D1-D3 and D8-D10 as before): every switch keeps the search deterministic and finds the
mate suite; D1-D3 switched on and D5 switched off change the depth-8 Kiwipete tree, D6-D16
switched the other way the depth-8 search of at least one bench position (D4 and D15 are checked
for soundness only, as before). Tests `d20_d23_reckless_candidates` and
`d24_d26_corrplexity_and_fifty_key` switch D20, D22-D26 off the same way (D25 is compared with a
threshold of 10, since 30 changes no depth-8 classical tree there; D26 is invisible inside one
fresh search, so it is checked across two searches: half-move 0, then the same position at 40,
whose whole tree lies in later buckets and reuses the first search's TT entries only with
`tt_fifty=0`). Test `direct_checks_are_checks`: every flagged direct check gives
check, and a discovered check is not flagged. (LMR from depth 2 was tried as a D10 and dropped: a
depth-2 reduction is capped at zero, so it changes nothing.) Depth-13 bench with net2 (622 423 in
Tune mode): D11 646 402, D12 558 351, D13 830 721 (+33 %: the extension deepens many PV lines),
D14 533 703; D15 622 428, D16 600 510, E1 565 066, D18 625 646, D19 622 423 (needs 16+ half-moves), D20 609 988, D21 762 371, D22 610 468, D23 608 057.

**Release builds for rating lists**: `release.ps1 -Embed -Net <net>` builds every variant with
`--features embed`, which puts the network (the file in RUSTY_EMBED_NET at build time) inside the
executable: with the default `EvalFile` and no `brain.bin` found the engine uses it, so a GUI or
a tester that runs the bare executable never falls back to the classical evaluation. The check
is that the bench in an empty directory equals the bench with the net file next to it (net2:
848 312 with the 6.9 defaults, 622 422 before). The executable grows to about 103 MB, since net files store f32 weights. The default
`Hash` is now 256 MB, what CCRL uses at 40/15 (scripts and tests set their own).

**Playing in a GUI** (En Croissant, Arena, Cute Chess): point the GUI at an embedded build
(`dist\RustyNNUE-6.9-dev\rusty-6.9-dev-x86-64-v3.exe`: the `release.ps1 -Pgo -Embed -Net
nets\net2.bin` steps for the x86-64-v3 variant only, rebuilt on 2026-11-28 with the 6.9 defaults), not at
`target\release\rusty.exe`.
GUIs start an engine in a folder of their own, and a plain build looks for `brain.bin` only in
the working folder and next to the executable. Without it the engine prints `info string no
brain.bin found - classical evaluation` and plays several hundred Elo weaker. That is how
En Croissant ran it until 2026-11-26. `go movetime` (a fixed time per move, En Croissant's
"Time" mode) now searches to the end of the move time (11f11d7). Before, the clock-style soft
stops applied, and `movetime 3000` used 65 % of the time on average (12 positions, one thread).
Stockfish's `UCI_LimitStrength` picks its weakened move when its main thread finishes depth
19 (at `UCI_Elo` 3190: skill level 18.4, four lines). So it gets stronger with more time per
move until it reaches that depth. Compare time controls only over many games.

**SPSA ranges** (defaults unchanged): razoring gains `razor_base` and `razor_sq` (cp and cp per
depth squared, 0 = the linear 6.8.1 margin) and `razor_mult` may go to 0, so SPSA can reach
Stockfish's quadratic shape; `hist_bonus_mult` may go to 0 and `hist_bonus_lin` to 320 (a linear
history bonus); `qs_see_margin` (default 0) lets quiescence keep captures down to that SEE loss.

**PGO release builds** (the default of `scripts\release.ps1`; `-NoPgo` builds without it, `-Pgo`
is kept for old command lines): the instrumented build is profiled with `bench` and `speedtest`
with the net, then rebuilt; without llvm-profdata (`rustup component add llvm-tools-preview`) the
run stops. All three variants keep both signatures and the static C runtime; x86-64-v3 measured
1 244 k against 1 146 k nps without PGO (+8.6 %, `speedtest` 16 x 200 k nodes with net1, 7
interleaved rounds, every PGO run faster than every plain one). On rusty-6.9 with net7rwx
(Linux x86-64-v3, AMD EPYC 7B13, lab-speed 150 k nodes x 16 positions, same node counts) it was
+3.1 % +- 0.5 alone and +4.8 % +- 0.9 with 15 cores busy; since those positions start with the
profile's bench positions, it was also measured on 64 UHO openings no profile saw (`smpbench 11`
at 1 thread, 12 alternating nps pairs): +3.6 % +- 0.9 alone, +2.7 % +- 1.6 busy. The other release settings were measured
there too and stay: thin LTO -0.4 %, 16 codegen units -0.3 %, `panic = "abort"` -0.6 %; a
profile with the net's `bench` and 4-thread `smpbench` was no better than this one; an
x86-64-v2 build costs 10.5 %.

**SPSA driver** `scripts/spsa.py` (Python 3.8+, fastchess): OpenBench's algorithm on the engine's
own `spsa <group>` listing, state saved after every iteration (resumable), tuned values printed as
OpenBench lines, `setoption` commands and a diff. Example: `py scripts/spsa.py --engine
target/release/rusty.exe --net nets/net1.bin --group pruning --iterations 2000 --pairs 8
--concurrency 7 --state spsa_pruning.json`.

**Gauntlet against rated engines** (`scripts\gauntlet.ps1`, G1). `opponents\ccrl4015.csv`: Halogen
10 (CCRL 40/15 3193), Frozenight 6.0.0 (3276), Seer 2.4.0 (3396), Black Marlin 8.0 (3437), the
official GitHub release builds (sizes checked against the release API, sha256 in
`opponents\README.txt`; ratings from the list computed 2026-11-21). Zahak 10.0 (3290) was dropped:
under the gauntlet's load it twice failed to answer at a game start, and fastchess scores such
abandoned games as wins for the other side; the report now leaves abandoned games out.
`-ReportOnly -Pgn x.pgn` prints the results so far of a running gauntlet, `-Adjudicate` adds
resign (800 cp for 3 moves, both sides) and draw (from move 40, 8 moves within 10 cp)
adjudication, `-SyzygyPath` gives RustyNNUE tablebases (opponents get theirs through the CSV's
options column, as CCRL gives them to every engine that takes them). The book must be balanced:
UHO positions make most games decisive and so stretch every Elo gap. `book.bin` cannot supply
openings (98 % of its 11 M positions hold a single move, the start position only e4 and d4), so
`genopenings` builds them: `opponents\books\eco_plausible_50cp.epd` is `genopenings ... count=2000
seed=2026` (4 000 walks, 240 s).

**Screening queue** (`scripts\screen.ps1`): every test now runs as a child process that the queue
watches. fastchess 1.8.3 once hung after an SPRT verdict (engines idle, no more output); when the
log holds the verdict and has not grown for `-HangSec` seconds (150) the test's own process tree is
stopped and the queue moves on. The summary file is written with retries (another program reading
it made `Add-Content` fail and ended the queue once).

**Trainer: best net at the final lambda.** The validation loss is computed at each epoch's
scheduled lambda, so with `lambda_end` different from `lambda` the epochs were compared on
different objectives: as the schedule moves weight to the noisier game results the loss rises
while the net still improves, and `out=` kept an early net trained at the peak learning rate.
net2 (lambda 0.9 -> 0.6) showed it: scheduled validation loss 0.00766, 0.00757, 0.00801, 0.00861
over epochs 1-4 while the result MSE fell 0.0743, 0.0732, 0.0720, 0.0709. The best net is now
judged by the loss at `lambda_end` (printed as `val at lambda ...` when it differs); constant-lambda
runs are unchanged. Test `best_net_is_chosen_at_the_final_lambda`. With a schedule, test the last
epoch's snapshot of runs trained before this fix.

**net2** (2026-11-26): `train 10 0.9 fresh data=data/gen0f.bin,data/gen1.bin decay=0.5
lambda_end=0.6 sched=wsd wdl_scale=110 save_epochs=1` (gen1: 1 002 089 games, 88.5 M positions
labelled by net1 at 5000 nodes; K = 110 from `datacalib` on gen1). The epoch-10 net against net1
at 8+0.08 (Hash 16, UHO_Lichess_4852_v1, 7 games at a time): **+255 +- 34 Elo** (nElo +370 +- 35,
374 games, +266 -32 =76), SPRT [0, 5] accepted. `brain.bin` is now net2 (net1 kept as
`nets\net1.bin`); bench with net2: 622 422 nodes (848 312 with the 6.9 defaults of 2026-11-28).

## 13. CHANGES 6.8 -> 6.8.1

- **Net output scale K**: a net trained with `wdl_scale=K` learns targets scaled by 400 / K, so
  its evals were 400 / K times the data's cp (about 3.4x for classical data with K = 117). Search
  margins (reverse futility 75 cp per ply, razoring, null move, aspiration), time management
  (score-drop margin 25 cp) and adjudication (datagen 1000 / 10 cp, fastchess resign at 600 cp)
  all assume the data's scale. Now every net the trainer saves stores K (header word 15, bits
  16..31) and the engine reports cp x K / 400. `netscale <in> <out> <K>` stores K in nets
  trained by 6.8. Nets without K are unchanged: all bench signatures identical to 6.8.
- **Measured** (5800H, 8+0.08, Hash 16, UHO_Lichess_4852_v1, fastchess, against the classical
  eval): the first net trained on 41 M classical positions with `wdl_scale=117` scored -47 +- 56
  Elo (104 games, concurrency 6) without the scale; with its output x 117 / 400 it scored
  **+227 +- 39 Elo** (300 games, 210 wins, 38 losses, 52 draws, concurrency 6). Its static evals
  averaged 2.3x the classical eval's on 400 book positions, and in the games it lost by
  adjudication the classical engine's own last score had a median of only +2.74.
- **SPRT scripts**: default concurrency is physical cores - 1 (section 10).
- **Unattended generation**: `scripts\run_gen1_loop.ps1` and `scripts\install_gen1_task.ps1`
  (section 11).
- **Tests**: `net_output_scale_k` (header round trip, exact cp x K / 400, `netscale` stamp and
  clear); `pipeline_end_to_end_68` checks that a `wdl_scale` run stores K and that a raw import
  plus `netscale` evaluates like the original.

## 14. CHANGES 6.7 -> 6.8

The training and data pipeline only: no search default and no bench signature changes (all twelve
identical to 6.7); trained nets are bit-identical to 6.7 with default options on a 16-thread
machine (and now identical across thread counts and between portable and native builds).

- **Trainer throughput**: `trainbench`; one thread per physical core; deterministic work slots;
  16 extra-row shards; next-row prefetch; compact bucket array. Real self-play data: HalfKA
  +18.9 %, threats +21.8 %; synthetic: +38.1 % / +38.1 % (section 6).
- **Determinism**: fixed-order sums for validation and the gradient-norm clip; scalar Adam equal
  to the AVX2 lanes (portable = native). `train threads=`.
- **B2** `wdl_scale=` target calibration and the `datacalib` command.
- **C3** `max_eval_gap=` in `datagen` and `datafilter` (`net=`); datafilter rejects unknown or
  invalid options.
- **C5** `sched=wsd` / `decay_frac=` and `loss_pow=`.
- **C7** validation breakdown by output stack, game phase and outcome every epoch.
- **Tests**: trainer kernels vs scalar references, bit-exact QAT integers on 11 architectures,
  thread-count determinism and extremes, the end-to-end pipeline, corrupt inputs, bench
  signatures in-process; debug skip list gains `trainer_determinism`, `pipeline_end_to_end`,
  `bench_signatures`, `loss_exponent`.
- **Docs**: README.md, module and item documentation of `train`, `data`, `datatools`, `nnue`.

## 15. CHANGES 6.6 -> 6.7

Defaults reproduce 6.6 (bench signatures of all twelve evaluators unchanged; no Elo measured):

- **D1** `Searcher.p` is `&SearchParams` (the shared `Tunables`), so `alphabeta` no longer copies
  the parameter struct at every node. Bench-identical. Measured alone against 6.6: +2.2 % classical, +2.3 % HalfKA, -0.3 % threats (spreads 5-12 %).
- **A8** switches `ext_check`, `mp_killers`, `mp_counter` (default 1) for the check extension,
  the killers and the countermove; FEATURES entries `ext_check`, `killers`, `countermove`. The
  `toggle` SPSA group now matches exact names.
- **A1** `cont_split` (default 0): continuation histories split by the keying move's regime
  (quiet / capture x check); `ContHist` becomes rows `cont_row(regime, piece, to)`, with the
  6.6 table as regime 0. CANDIDATES entry `cont_split`.
- **A5** `se_multicut_value` (default 0) and the negative-extension sizes `se_neg_ttbeta`,
  `se_neg_cut`, `se_neg_alpha_ext` (default 1 each). CANDIDATES entry `se_multicut_value`.
- **B3** `train ft_clip=` (default 1.98, range [0.1, 3.89]).
- **C4** `train save_epochs=1` / `snap_dir=`: per-epoch snapshots `<stem>_epNN.bin`.
- Tests for every item (section 2); the debug skip list gains `snapshots`. Speed of 6.7 against 6.6 at defaults (`scripts/speedab.sh`, 7 interleaved rounds, medians): classical +4.0 % (spreads 5.0 / 6.7 %), HalfKA +2.1 % (5.6 / 3.4 %), threats +1.1 % (3.5 / 3.7 %), bench node counts identical: a small gain at the noise floor, about the size of the 6.6 slowdown against 6.5 (measured separately).

## 16. CHANGES 6.5 -> 6.6

All new behaviour is off by default (bench signatures of 6.5 unchanged; no Elo measured):

- **S1** `asp_fh_red`: aspiration re-searches after fail-highs at reduced depth.
- **S2** `tt_cut_bonus_pct`, `tt_cut_min_depth`: history bonus for the quiet TT move of a TT
  fail-high cutoff.
- **S3** `order_check`, `threat_into_queen` / `_rook` / `_minor`: quiet ordering bonus for direct
  checks and maluses for moving into attacks by lesser pieces (`Board::check_squares`).
- **S4** `fpc_depth`, `fpc_base`, `fpc_mult`, `fpc_hist_div`: capture futility pruning
  (`Board::gives_check`).
- **N1** `eval_mat_npm`, `eval_mat_pawn`: material scaling of the NNUE eval; new SPSA group `eval`;
  `d` / `eval` prints the scaled eval when on.
- **T3** datagen `adj=`, `adj_win=`, `adj_win_plies=`, `adj_draw=`, `adj_draw_plies=`,
  `adj_draw_ply=`, `open_max=`, `div_plies=`, `div_pct=`, `div_margin=`.
- `scripts/ablate.sh --candidates` / `scripts\ablate.ps1 -Candidates`: gainer SPRTs of the
  off-by-default features (CANDIDATES list).
- Tests for every item: the pure function at default and non-default values, defaults reproducing
  6.5 (TT-cutoff history, datagen output byte for byte), and sound searches with the item on
  (deterministic, root restored, mates found).

## 17. CHANGES 6.4 -> 6.5

**Build and measurement (Phase 1)**
- `speedtest` (fixed-node, deterministic, interleaving-friendly; only searches timed),
  `scripts/speedab.{sh,ps1}`, optional PGO scripts `scripts/pgo.{sh,ps1}` with a bench check.

**Hot paths (Phase 2, all bench-identical)**
- Branchless lookup-table nnz extraction; register-tiled AVX2 FT and threat-row kernels; AVX2
  first-maximum move selection; i16 history and correction tables.

**Threat inputs (Phase 3)**
- Search skips threats onto kings (exact); lazy threat deltas without make-time precompute or
  row prefetch; reduced threat sets `tdrop=kt,ka,pp,def` as a new architecture option.

**Lazy SMP (Phase 4)**
- 128-byte padded worker contexts and shared counters; `smpbench` with ttd / any / overhead /
  main-work columns and `fens=`; `smp_skip=2`; opt-in `ThreadSpread`.

**Strength-enabling code (Phase 5)**
- Chess960 / DFRC: general castling (make / unmake, generation, rights, deltas), Shredder / X-FEN,
  `UCI_Chess960`, DFRC datagen with castling rights; Chess960 perft suite and shakmaty tests.
- Windows large pages for the TT with automatic fallback and an info line.
- `scripts/sprt.ps1`, `scripts/ablate.ps1`, `NEW_NET` / `BASE_NET`, GitHub Actions CI with a bench
  signature check, `.gitattributes` keeping shell scripts LF.
- Parameters `ext_check_margin`, `asp_full_delta`, `pc_red`, `pc_tt_depth`, `mp_caphist_div`
  (defaults reproduce 6.4).

**Compatibility**
- Every 6.4 network (v4 and v5, every architecture) loads and evaluates identically; data v3 / v4
  unchanged; `export_raw` / `import_raw` and QAT parity tested for reduced threat sets too.
- No search default changed: the 6.4 bench signatures stand.

## 18. CHANGES 6.3 -> 6.4 (summary)

Data tools (`rescore`, `datainfo`, `datamerge`, `datashuffle`, `datafilter`), crash-safe
resumable datagen with write-time filters and seeded large-book openings, data v4; network v5
(threat and pawn-pair inputs, 16 output stacks, CReLU / SCReLU / dual, FT widths 512-1536); a
1.8x faster QAT trainer with schedules, multi-file pipeline and bit-exact checkpoints; Phase-D
search features (fractional LMR, pawn history, prior-move bonus, TT-move history, 2-ply
continuation correction, threat-split capture history, hindsight depth, qsearch and singular
refinements, compact TT); `smpbench`, `randnet`, transparent huge pages on Linux.
