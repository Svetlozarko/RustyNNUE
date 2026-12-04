# Contributing to RustyNNUE

Thank you for helping. This page explains how a change gets into the engine. Please also read
the [code of conduct](CODE_OF_CONDUCT.md).

## Before you start

- **Bugs:** open an issue with the bug report form: the engine version and build, your CPU, the
  GUI, the position and what happened.
- **Larger changes** (search, evaluation, the network format, the trainer): open an issue first,
  so that we agree on how the change will be tested before you spend time on it.
- **Security problems:** do not open a public issue; see the [security policy](SECURITY.md).

## Build and checks

```bash
cargo build --release
cargo clippy --all-targets -- -D warnings
cargo test --release
```

CI runs clippy and the tests on Windows and Linux for every network width (the default build and
`--features net512`, `net768`, `net1536` and `no_pext`). The four Syzygy tests need tablebase
files and are skipped in CI (the list is in `.github/workflows/ci.yml`).

## Bench

`rusty bench`, run from an empty folder (so that no network is loaded and the classical
evaluation is used), must print the node count in `scripts/bench_signature.txt`; CI checks this.

- A change that should not change the search (a refactor, a speed-up, a new tool) must keep it.
- A change that does change the search updates `scripts/bench_signature.txt` in the same pull
  request and says why the count changed.

## Strength and speed

Any change that may affect playing strength needs games:

- Test it with an SPRT: `scripts/sprt.sh` (Git Bash) or `scripts\sprt.ps1` (PowerShell), which
  run [fastchess](https://github.com/Disservin/fastchess). Use `stc` (8+0.08, bounds [0, 2])
  first, then `ltc` (40+0.4, bounds [0.5, 2.5]) for gainers, and `ablate` (bounds
  [-1.75, 0.25]) for simplifications that should not lose. Section 10 of [TESTING.md](TESTING.md)
  has the details.
- Put the result in the pull request: the time control, the number of games, the Elo with its
  error bars, the LLR and the network you used.

Speed changes show nodes per second before and after (`rusty speedtest`) together with an
unchanged bench.

## AI tools

AI tools may help you write code, but there must be a human in the middle:

- Write pull requests, issues and review replies yourself.
- Understand and test every line you submit; you must be able to explain it in review.
- Back strength claims with games you actually played.

Pull requests opened by bots or unattended agents are closed.

## Pull requests

- One topic per pull request, with a short description of what changes and why.
- Keep clippy clean and follow the style of the surrounding code.
- Networks and training data are not stored in the repository; networks are attached to the
  [releases](https://github.com/Svetlozarko/RustyNNUE/releases).

## Licence

RustyNNUE is distributed under the GNU General Public License v3.0 or later. By contributing,
you agree that your contribution is distributed under the same licence. Ideas from other engines
are welcome; code taken from elsewhere must have a compatible licence and be credited.
