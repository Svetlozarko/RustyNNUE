<div align="center">

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/rustynnue-logo-dark-bg.svg">
    <img alt="RustyNNUE logo" src="assets/logo/rustynnue-logo.svg" width="240" height="240">
  </picture>

  <h1>RustyNNUE Chess Engine</h1>

  [![License: GPL v3](https://img.shields.io/badge/License-GPL_v3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
  [![RustyNNUE CI](https://github.com/Svetlozarko/RustyNNUE/actions/workflows/ci.yml/badge.svg)](https://github.com/Svetlozarko/RustyNNUE/actions/workflows/ci.yml)
  [![Release](https://img.shields.io/github/v/release/Svetlozarko/RustyNNUE)](https://github.com/Svetlozarko/RustyNNUE/releases/latest)

</div>

RustyNNUE is an open-source UCI chess engine written in Rust. It evaluates positions with an
efficiently updatable neural network (NNUE) trained by its own trainer, mostly on its own
self-play games, and the engine, the trainer and the data tools ship together in a single binary.

## Rating

RustyNNUE has not been tested by the rating lists yet. The estimates below come from our own
gauntlets against engines with known [CCRL 40/15](https://computerchess.org.uk/ccrl/4040/)
ratings and are converted to the CCRL 40/15 scale.

| Network     | Games | CCRL 40/15 estimate      | Plain fit          |
|:------------|------:|:-------------------------|:-------------------|
| `net8`      | 2,191 | **3556** (3551–3562)     | 3583 (3575–3593)   |
| `net7rwx`   | 1,944 | 3520 (3513–3529)         | 3567 (3557–3576)   |
| `net7r`     | 1,331 | 3514 (3504–3527)         | 3552 (3541–3565)   |
| `net4`      |   648 | 3428 (3417–3437)         | 3417 (3398–3436)   |
| `net2`      |   634 | 3326                     | 3313 (3293–3331)   |

Ranges are 95 % intervals. `net8` played two gauntlets, and its estimate fits both together:
1,291 games against the first set of nine engines below and 900 games against nine stronger
ones, from Seer 2.8.0 (3542) to Stockfish 19 (3629). The first gauntlet on its own gave 3572
(3558–3593), 16 points higher. The older networks were rated against the first set only, so
their estimates are probably a little high as well.

Results of `net8` against the stronger engines (about 100 games each):

| Opponent          | CCRL 40/15 | Wins | Draws | Losses | Score  |
|:------------------|-----------:|-----:|------:|-------:|-------:|
| Stockfish 19      | 3629       |    1 |    47 |     51 | 24.7 % |
| Reckless 0.9.0    | 3621       |    2 |    53 |     45 | 28.5 % |
| Viridithas 20.0.0 | 3610       |    1 |    59 |     40 | 30.5 % |
| Obsidian 16.0     | 3604       |    6 |    57 |     37 | 34.5 % |
| Berserk 14        | 3601       |   10 |    55 |     35 | 37.5 % |
| Halogen 16        | 3592       |   16 |    72 |     12 | 52.0 % |
| Clover 9.1        | 3585       |   11 |    58 |     31 | 40.0 % |
| Starzix 6.0       | 3564       |   23 |    62 |     15 | 54.0 % |
| Seer 2.8.0        | 3542       |   28 |    63 |     10 | 58.9 % |

Results of `net8` against the first set of engines (144 games each):

| Opponent         | CCRL 40/15 | Wins | Draws | Losses | Score  |
|:-----------------|-----------:|-----:|------:|-------:|-------:|
| Velvet 8.1.1     | 3530       |   26 |   108 |     10 | 55.6 % |
| Koivisto 9.0     | 3522       |   33 |    99 |     12 | 57.3 % |
| Igel 3.5.0       | 3520       |   72 |    65 |      7 | 72.6 % |
| Berserk 8.5.1    | 3486       |   50 |    89 |      5 | 65.6 % |
| Black Marlin 8.0 | 3436       |   72 |    67 |      5 | 73.3 % |
| Seer 2.4.0       | 3396       |  100 |    44 |      0 | 84.7 % |
| Igel 3.0.5       | 3391       |  106 |    37 |      1 | 86.5 % |
| Ethereal 12.75   | 3375       |  104 |    38 |      2 | 85.4 % |
| Xiphos 0.6       | 3301       |  122 |    18 |      4 | 91.0 % |

Five of these games were lost on time (one by RustyNNUE, four by its opponents); the rating fit
leaves them out.

RustyNNUE 7.0.1 ships with `net8`. In 2,000 games at 20+0.2 seconds it scored +54.1 ± 7.8 Elo
against `net7L`, the network of RustyNNUE 6.9, which had scored +41.6 ± 6.6 against `net7rwx`.

### Testing conditions

- **Hardware:** `net8`, `net4` and `net2` played on a laptop with an AMD Ryzen 7 5800H (8 cores),
  8 games at a time for `net8`'s first gauntlet, 6 for its second and 7 for the others (`net2`
  against a slightly different set of eight opponents). `net7rwx` and `net7r` played on a Google
  Cloud Tau T2D virtual machine with 16 AMD EPYC cores, 15 games at a time. One thread per engine in every gauntlet.
- **Games:** [fastchess](https://github.com/Disservin/fastchess) gauntlet at 40 moves in 20
  seconds (repeating), 64 MB hash, 5-man Syzygy tablebases, balanced openings (within 50 cp)
  played with both colours, PGO builds of RustyNNUE and the official release versions of the
  opponents. In both `net8` gauntlets each opponent met only 8 of the openings, repeated, because
  the round count shared a factor with the number of opponents
  ([#27](https://github.com/Svetlozarko/RustyNNUE/issues/27)). Resampling the results by opening
  instead of by game gives the same ranges.
- **Conversion:** the plain fit is the rating whose expected scores match the results. Fast
  games stretch the Elo gaps between engines, so the estimate also fits that stretch against
  the opponents' own CCRL ratings, which maps the result onto the 40/15 scale.

These are estimates, not list ratings: 40 moves in 20 seconds on a modern core is much faster
than the CCRL's 40/15 on its reference hardware.

## Getting started

### Precompiled binaries

Windows builds are on the [releases page](https://github.com/Svetlozarko/RustyNNUE/releases),
with the network embedded in every executable:

| Build               | CPUs                                                         |
|:--------------------|:-------------------------------------------------------------|
| `x86-64-v3`         | Intel Haswell (2013) and later, AMD Zen 3 (2020) and later    |
| `x86-64-v3-no-pext` | AMD Zen 1 and Zen 2 (Ryzen 1000–3000, EPYC Naples and Rome)   |
| `x86-64`            | Any other x86-64 CPU                                         |

On other systems, build from source and load the network file from the release with `EvalFile`.

### Building from source

Prerequisites:

- [Rust](https://www.rust-lang.org/tools/install) 1.91 or later

```bash
git clone https://github.com/Svetlozarko/RustyNNUE.git
cd RustyNNUE
cargo build --release
```

The executable is `target/release/rusty`. For the fastest build on your own machine, set
`RUSTFLAGS="-C target-cpu=native"` before building.

#### PGO builds

PGO builds require the LLVM tools:

```bash
rustup component add llvm-tools-preview
```

Then run `scripts/pgo.sh` (Linux, Git Bash) or `scripts\pgo.ps1` (PowerShell).
`scripts\release.ps1 -Net <net.bin>` builds the Windows release packages with the network
embedded.

### Usage

RustyNNUE is a UCI engine and is meant to be used with a chess GUI such as
[Cute Chess](https://github.com/cutechess/cutechess),
[En Croissant](https://encroissant.org) or [Nibbler](https://github.com/rooklift/nibbler).

> [!NOTE]
> The networks are not stored in the repository (about 340 MB each): download `net8.bin` from
> the [latest release](https://github.com/Svetlozarko/RustyNNUE/releases/latest). Without a
> network, the engine plays with its classical evaluation. Load one with the `EvalFile` option,
> or embed it at build time with `--features embed` and `RUSTY_EMBED_NET=<net.bin>`.

### UCI options

| Name             | Default     | Description                                                       |
|:-----------------|:------------|:------------------------------------------------------------------|
| `Hash`           | `256`       | Size of the transposition table in MB [1–65536]                    |
| `Threads`        | `1`         | Number of search threads [1–256]                                  |
| `Ponder`         | `false`     | Think on the opponent's time                                      |
| `UCI_Chess960`   | `false`     | Enable Chess960 and DFRC castling notation                        |
| `Move Overhead`  | `40`        | Time in milliseconds reserved for GUI and network delays [0–5000] |
| `Clear Hash`     |             | Clear the transposition table                                     |
| `SyzygyPath`     | `syzygy`    | Path to the Syzygy tablebase files                                |
| `EvalFile`       | `brain.bin` | Path to the network file; in the release builds the default is the embedded network, and a file that can't be loaded leaves it in use |
| `OwnBook`        | `false`     | Play from the Polyglot book in `BookFile`                         |
| `BookFile`       | `book.bin`  | Path to the Polyglot opening book                                 |
| `ThreadSpread`   | `false`     | Place search threads on separate physical cores first (Windows)   |
| `Tune`           | `false`     | Expose every search parameter as a UCI option                     |

### Custom commands

| Command    | Description                                                                         |
|:-----------|:------------------------------------------------------------------------------------|
| `perft`    | Run a [perft](https://www.chessprogramming.org/Perft) test of the move generator     |
| `bench`    | Run a [benchmark](scripts/bench_signature.txt) on a fixed set of positions          |
| `d`        | Display the current position                                                        |
| `eval`     | Print the static evaluation of the current position                                 |
| `speedtest`| Run a fixed-node speed test                                                         |
| `spsa`     | Print the search parameters as OpenBench SPSA input                                 |
| `datagen`  | Generate self-play training data                                                    |
| `train`    | Train a network on self-play data                                                   |

Every command also works from the command line, for example `rusty bench`. The data tools
(`rescore`, `datainfo`, `datacalib`, `datafilter`, `datashuffle`, `lc0conv`) and the full training workflow
are described in [TESTING.md](TESTING.md).

## Contributing

Pull requests are welcome; CI (clippy, tests and the bench signature) must pass. AI tools may
help you write code, but there must be a human in the middle: write pull requests, issues and
review replies yourself, understand and test every line you submit, and back strength claims
with games you actually played. Pull requests opened by bots or unattended agents are closed.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the checks and how to test a change, and the
[code of conduct](CODE_OF_CONDUCT.md). Report security problems privately as described in the
[security policy](SECURITY.md).

The public history starts at RustyNNUE 6.9; earlier development happened in a private repository.

## Sponsoring

[![Sponsor](https://img.shields.io/badge/Sponsor-%E2%9D%A4-ea4aaa?logo=githubsponsors)](https://github.com/sponsors/Svetlozarko)

Every dollar donated through [GitHub Sponsors](https://github.com/sponsors/Svetlozarko) goes to
hardware: the computing time that generates more self-play data and trains and tests stronger
networks for future versions of the engine.

## Acknowledgements

- [Leela Chess Zero](https://lczero.org): the networks `net8` and `net7L` were trained in part on positions
  from the [Leela Chess Zero training data](https://storage.lczero.org/files/training_data/),
  which is made available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/)
  (individual contents under the [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/)).
  The positions were converted with the `lc0conv` command (`src/lc0.rs`); each release that uses
  the data lists the Lc0 files and options in its notes.
- [Stockfish](https://github.com/official-stockfish/Stockfish),
  [Reckless](https://github.com/codedeliveryservice/Reckless), Sirius, Integral, Viridithas,
  Stormphrax, PlentyChess, Obsidian, Seer and Berserk for the published ideas many of the search
  techniques follow (each source is named in `src/params.rs`)
- [shakmaty](https://github.com/niklasf/shakmaty) and
  [shakmaty-syzygy](https://github.com/niklasf/shakmaty-syzygy) by Niklas Fiekas
- [bullet](https://github.com/jw1912/bullet) for the learning-rate schedules of the trainer
- [Fastchess](https://github.com/Disservin/fastchess) and
  [OpenBench](https://github.com/AndyGrant/OpenBench) for testing and SPSA tuning
- Stefan Pohl's UHO_Lichess openings, used to start the self-play games
- [Chess Programming Wiki](https://www.chessprogramming.org)

## License

RustyNNUE is distributed under the [GNU General Public License v3.0 or later](COPYING).
