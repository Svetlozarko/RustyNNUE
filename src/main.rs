//! RustyNNUE — UCI chess engine and NNUE trainer.
//!
//! Module map:
//! * `types`     — constants, bitboards, attack tables, Zobrist keys, moves
//! * `board`     — board representation, make / unmake, move generation, SEE, FEN, perft
//! * `book`      — Polyglot book
//! * `nnue`      — network architecture, quantised inference, SIMD kernels, accumulators
//! * `threats`   — threat and pawn-pair input features (indexing, incremental deltas)
//! * `eval`      — classical evaluation, endgame scaling, `finalize_classical` / `finalize_nnue`
//! * `tt`        — lockless transposition table
//! * `tb`        — Syzygy tablebases
//! * `params`    — SPSA-tunable search parameters
//! * `search`    — search context, move picker, alpha-beta
//! * `smp`       — persistent Lazy SMP pool, controller, time management
//! * `data`      — training-data formats, append-safe writer, streaming reader
//! * `datatools` — rescore, datainfo, datamerge, datashuffle, datafilter, genopenings
//! * `train`     — QAT trainer, Texel tuner
//! * `datagen`   — self-play data generation
//! * `lc0`       — Leela Chess Zero training data converted to data format v4 (`lc0conv`)
//! * `main`      — UCI loop, command dispatch, bench and the test suite
//!
//! Build with AVX2 everywhere: `RUSTFLAGS="-C target-cpu=native" cargo build --release`.
//! A plain `cargo build --release` still selects the AVX2 inference kernels at run time on CPUs
//! that support them.

mod board;
mod book;
mod data;
mod datagen;
mod datatools;
mod eval;
mod lc0;
mod nnue;
mod params;
mod search;
mod simd;
mod smp;
mod tb;
mod threats;
mod train;
mod tt;
mod types;

// Crate-wide prelude: every module starts with `use crate::*;`.
pub(crate) use board::*;
pub(crate) use book::*;
pub(crate) use data::*;
pub(crate) use datagen::*;
pub(crate) use datatools::*;
pub(crate) use eval::*;
pub(crate) use lc0::*;
pub(crate) use nnue::*;
pub(crate) use params::*;
pub(crate) use search::*;
pub(crate) use simd::*;
pub(crate) use smp::*;
pub(crate) use tb::*;
pub(crate) use threats::*;
pub(crate) use train::*;
pub(crate) use tt::*;
pub(crate) use types::*;

pub(crate) use rand::Rng;
pub(crate) use rayon::prelude::*;
pub(crate) use shakmaty::{fen::Fen, CastlingMode, Chess};
pub(crate) use shakmaty_syzygy::{MaybeRounded, Tablebase, Wdl};
pub(crate) use std::fs::{self, File, OpenOptions};
pub(crate) use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, Write};
pub(crate) use std::path::{Path, PathBuf};
pub(crate) use std::sync::atomic::{AtomicBool, AtomicI16, AtomicI32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
pub(crate) use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
pub(crate) use std::time::{Duration, Instant};

// ==========================================
// BENCH
// ==========================================

const BENCH_FENS: [&str; 8] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "8/8/8/4k3/8/8/2Q5/4K3 w - - 0 1",
];

fn run_bench(depth: i32, tt: &Arc<TranspositionTable>, eval: &Evaluator, tune: &Arc<Tunables>) -> (u64, u64) {
    tt.clear();
    let mut ctx = SearchContext::new();
    let limits = SearchLimits { print_info: false, ..SearchLimits::depth(depth) };
    let start = Instant::now();
    let mut nodes = 0u64;
    for fen in BENCH_FENS {
        let Some(pos) = Board::from_fen(fen) else { continue };
        let sh = SharedState::new(Arc::clone(tt), eval.clone(), None, Arc::new(SearchSignals::new(false)), Arc::clone(tune));
        let r = search_sync(&sh, &mut ctx, &pos, &[pos.h.key], &limits);
        let n = sh.nodes.load(Ordering::Relaxed);
        nodes += n;
        println!(
            "info string bench {:>10} nodes  {}  bestmove {}",
            n,
            format_score(r.score),
            r.best.map_or("0000".to_string(), |m| m.to_uci())
        );
    }
    let ms = start.elapsed().as_millis().max(1) as u64;
    let nps = nodes * 1000 / ms;
    // Exact lines parsed by OpenBench / fastchess.
    println!("Nodes searched: {}", nodes);
    println!("Nodes/second: {}", nps);
    let _ = io::stdout().flush();
    (nodes, nps)
}

/// Positions of `speedtest`: the bench positions plus eight middlegame / endgame positions with
/// more pieces in play (the speed of a search depends on what the evaluator sees).
const SPEED_FENS: [&str; 16] = [
    BENCH_FENS[0],
    BENCH_FENS[1],
    BENCH_FENS[2],
    BENCH_FENS[3],
    BENCH_FENS[4],
    BENCH_FENS[5],
    BENCH_FENS[6],
    BENCH_FENS[7],
    "r3k2r/2pb1ppp/2pp1q2/p7/1nP1B3/1P2P3/P2N1PPP/R2QK2R w KQkq a6 0 14",
    "4rrk1/2p1b1p1/p1p3q1/4p3/2P2n1p/1P1NR2P/PB3PP1/3R1QK1 b - - 2 24",
    "r3qbrk/6p1/2b2pPp/p3pP1Q/PpPpP2P/3P1B2/2PB3K/R5R1 w - - 16 42",
    "6k1/1R3p2/6p1/2Bp3p/3P2q1/P7/1P2rQ1K/5R2 b - - 4 44",
    "8/8/1p2k1p1/3p3p/1p1P1P1P/1P2PK2/8/8 w - - 3 54",
    "7r/2p3k1/1p1p1qp1/1P1Bp3/p1P2r1P/P7/4R3/Q4RK1 w - - 0 36",
    "r1bq1rk1/pp2b1pp/n1pp1n2/3P1p2/2P1p3/2N1P2N/PP2BPPP/R1BQK2R b KQ - 1 9",
    "3r3k/2r4p/1p1b3q/p4P2/P2Pp3/1B2P3/3BQ1RP/6K1 w - - 3 87",
];

/// Result of one `speedtest` pass.
#[derive(Clone, Copy, Debug)]
struct SpeedRun {
    nodes: u64,
    secs: f64,
}

/// One deterministic `speedtest` pass: every position from a cleared hash and a fresh search
/// context, single-threaded, stopped by an exact node budget (the stop is tested every 1024
/// nodes, so the node count is a pure function of the position, the evaluator and the budget).
/// Only the searches are timed (clearing a large hash is not).
fn speedtest_pass(nodes_per_pos: u64, tt: &Arc<TranspositionTable>, eval: &Evaluator, tune: &Arc<Tunables>) -> SpeedRun {
    tt.clear();
    let mut ctx = SearchContext::new();
    let limits = SearchLimits::nodes(nodes_per_pos, nodes_per_pos);
    let (mut nodes, mut secs) = (0u64, 0f64);
    for fen in SPEED_FENS {
        let pos = Board::from_fen(fen).expect("speedtest FEN");
        tt.clear();
        ctx.clear();
        let sh = SharedState::new(Arc::clone(tt), eval.clone(), None, Arc::new(SearchSignals::new(false)), Arc::clone(tune));
        let start = Instant::now();
        search_sync(&sh, &mut ctx, &pos, &[pos.h.key], &limits);
        secs += start.elapsed().as_secs_f64();
        nodes += sh.nodes.load(Ordering::Relaxed);
    }
    SpeedRun { nodes, secs }
}

/// Median, best and spread of a sample (spread = (max - min) / median).
fn median_best_spread(v: &[f64]) -> (f64, f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let med = if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 };
    (med, s[n - 1], (s[n - 1] - s[0]) / med.max(1e-9))
}

/// `speedtest [nodes=N] [hash=MB] [runs=K]`: reproducible single-threaded speed measurement
/// for A/B comparisons without time controls. Every pass searches the same node count (checked),
/// so NPS differences come only from speed; prints every pass and the median / best / spread.
fn run_speedtest(nodes_per_pos: u64, hash_mb: usize, runs: usize, eval: &Evaluator, tune: &Arc<Tunables>) -> Vec<SpeedRun> {
    let tt = Arc::new(TranspositionTable::with_layout(hash_mb, tune.p.tt_compact != 0));
    println!(
        "speedtest: {} positions x {} nodes, hash {} MB, 1 thread, {} evaluator, {} pass(es)",
        SPEED_FENS.len(),
        nodes_per_pos,
        hash_mb,
        eval.name(),
        runs
    );
    let mut out: Vec<SpeedRun> = Vec::with_capacity(runs);
    for i in 0..runs.max(1) {
        let r = speedtest_pass(nodes_per_pos, &tt, eval, tune);
        if let Some(first) = out.first() {
            assert_eq!(first.nodes, r.nodes, "speedtest node counts must not change between passes");
        }
        println!("speedtest pass {:>2}: nodes {} time {:.3} s nps {:.0}", i + 1, r.nodes, r.secs, r.nodes as f64 / r.secs.max(1e-9));
        let _ = io::stdout().flush();
        out.push(r);
    }
    let nps: Vec<f64> = out.iter().map(|r| r.nodes as f64 / r.secs.max(1e-9)).collect();
    let (med, best, spread) = median_best_spread(&nps);
    println!("speedtest signature {} nodes | nps median {:.0} best {:.0} spread {:.1} %", out[0].nodes, med, best, spread * 100.0);
    let _ = io::stdout().flush();
    out
}

/// Middlegame positions of `smpbench` (time-to-depth needs positions with a real search tree).
const SMP_FENS: [&str; 6] = [SPEED_FENS[1], SPEED_FENS[5], SPEED_FENS[8], SPEED_FENS[9], SPEED_FENS[13], SPEED_FENS[14]];

/// Per position: (main-thread seconds, first-thread-anywhere seconds, all threads' nodes and the
/// main thread's own nodes at the main thread's completion) for every depth from `from` to
/// `depth`, plus total time and nodes.
type SmpRun = (Vec<(f64, f64, u64, u64)>, f64, u64);

/// One `smpbench` search: `threads` threads to `depth` from a cleared hash and cleared contexts.
fn smp_bench_run(ctl: &mut SearchController, tt: &Arc<TranspositionTable>, eval: &Evaluator, tune: &Arc<Tunables>, fen: &str, depth: i32, from: i32) -> SmpRun {
    let pos = Board::from_fen(fen).expect("smpbench FEN");
    tt.clear();
    ctl.clear_contexts();
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut sh = SharedState::new(Arc::clone(tt), eval.clone(), None, Arc::new(SearchSignals::new(false)), Arc::clone(tune));
    sh.iter_log = Some(Arc::clone(&log));
    let t0 = Instant::now();
    ctl.go(sh, pos, vec![pos.h.key], SearchLimits { print_info: false, ..SearchLimits::depth(depth) });
    ctl.pool.wait_idle(); // the depth-limited search ends by itself (no stop signal)
    let secs = t0.elapsed().as_secs_f64();
    let nodes = ctl.last_nodes();
    let recs = log.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let per_depth = (from..=depth)
        .map(|d| {
            let main = recs.iter().find(|r| r.tid == 0 && r.depth == d);
            let any = recs.iter().filter(|r| r.depth >= d).map(|r| r.secs).fold(f64::INFINITY, f64::min);
            (main.map_or(secs, |r| r.secs), any.min(secs), main.map_or(nodes, |r| r.total_nodes), main.map_or(nodes, |r| r.thread_nodes))
        })
        .collect();
    (per_depth, secs, nodes)
}

/// `smpbench [depth] [threads...] [hash=MB] [from=D] [fens=file]`: Lazy SMP scaling over the
/// SMP_FENS middlegames (or the FENs of `file`, one per line, EPD operations ignored). For every thread count and every depth from `from` to `depth` it prints the
/// median (over positions) of: the main thread's time-to-depth speed-up, the speed-up of the
/// first thread of any id to finish that depth (the result the vote can already use), and the
/// search overhead (all threads' nodes when the main thread completes the depth, relative to one
/// thread), the main thread's own work (its nodes to the depth relative to one thread: below 1
/// when helpers save it work) and the NPS scaling. The first thread count is the reference.
struct SmpBenchConfig {
    depth: i32,
    from: i32,
    threads: Vec<usize>,
    hash_mb: usize,
    fens: Vec<String>,
    spread: bool,
}

fn run_smp_bench(cfg: &SmpBenchConfig, eval: &Evaluator, tune: &Arc<Tunables>) {
    let SmpBenchConfig { depth, threads, hash_mb, fens, spread, .. } = cfg;
    let (depth, hash_mb, spread) = (*depth, *hash_mb, *spread);
    let from = cfg.from.clamp(1, depth);
    let tt = Arc::new(TranspositionTable::new(hash_mb));
    let mut reference: Option<Vec<SmpRun>> = None;
    let med = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
    };
    println!("smpbench: {} positions, depths {}..{}, hash {} MB, {} evaluator, threads {:?}", fens.len(), from, depth, hash_mb, eval.name(), threads);
    for &t in threads {
        let mut ctl = SearchController::new(t, Arc::new(|_: &str| {}));
        ctl.set_spread(spread);
        let runs: Vec<SmpRun> = fens.iter().map(|fen| smp_bench_run(&mut ctl, &tt, eval, tune, fen, depth, from)).collect();
        let reference = reference.get_or_insert_with(|| runs.clone());
        let (secs, nodes): (f64, u64) = runs.iter().fold((0.0, 0), |(s, n), r| (s + r.1, n + r.2));
        let (rs, rn): (f64, u64) = reference.iter().fold((0.0, 0), |(s, n), r| (s + r.1, n + r.2));
        let nps = nodes as f64 / secs.max(1e-9);
        let mut line = format!("smpbench threads {:>3} | nps {:>9.0} | nps scaling {:.2}x", t, nps, nps / (rn as f64 / rs.max(1e-9)).max(1e-9));
        for (k, d) in (from..=depth).enumerate() {
            let ratio = |f: &dyn Fn(&SmpRun, &SmpRun) -> f64| med(runs.iter().zip(reference.iter()).map(|(r, b)| f(r, b)).collect());
            let ttd = ratio(&|r, b| b.0[k].0 / r.0[k].0.max(1e-9));
            let any = ratio(&|r, b| b.0[k].0 / r.0[k].1.max(1e-9));
            let overhead = ratio(&|r, b| r.0[k].2 as f64 / (b.0[k].2 as f64).max(1.0));
            let main_work = ratio(&|r, b| r.0[k].3 as f64 / (b.0[k].3 as f64).max(1.0));
            line += &format!(" | d{}: ttd {:.2}x any {:.2}x nodes {:.2}x main {:.2}x", d, ttd, any, overhead, main_work);
        }
        println!("{}", line);
        let _ = io::stdout().flush();
    }
}

// ==========================================
// UCI FRONT END
// ==========================================

const BENCH_DEPTH: i32 = 12;

struct EngineOptions {
    threads: usize,
    hash_mb: usize,
    own_book: bool,
    /// UCI_Chess960: castling notation king-takes-rook, Shredder-FEN output, no book.
    chess960: bool,
    book_file: String,
    syzygy_path: String,
    move_overhead: u64,
    eval_file: String,
    /// Expose the SearchParams registry as UCI spin options.
    tune: bool,
}

/// A data file named relative to the working directory (`brain.bin`, `book.bin`, `syzygy`).
/// GUIs often start an engine in a directory of their own, so a relative name that does not
/// exist there is also looked up next to the executable; otherwise the name is kept as given.
fn resolve_data_path(name: &str) -> String {
    let p = Path::new(name);
    if name.is_empty() || p.is_absolute() || p.exists() {
        return name.to_string();
    }
    match std::env::current_exe().ok().and_then(|exe| exe.parent().map(|dir| dir.join(p))) {
        Some(q) if q.exists() => q.to_string_lossy().into_owned(),
        _ => name.to_string(),
    }
}

/// The network a release build carries inside the executable (`--features embed`: the file
/// named by the RUSTY_EMBED_NET environment variable at build time). Rating lists then never run
/// a release without its net.
#[cfg(feature = "embed")]
static EMBEDDED_NET: &[u8] = include_bytes!(env!("RUSTY_EMBED_NET"));
#[cfg(not(feature = "embed"))]
static EMBEDDED_NET: &[u8] = &[];

fn load_evaluator(eval_file: &str) -> (Option<NeuralNet>, Evaluator) {
    load_evaluator_from(eval_file, EMBEDDED_NET)
}

/// The evaluator `EvalFile` names, with `embedded` the network inside the executable (empty in
/// builds without one). With an embedded network the default name (`brain.bin`) means that
/// network and no file is read for it, so a stray or broken `brain.bin` in the working folder or
/// next to the executable can't replace it (#1, #2); any other name is loaded from its file, and
/// if that fails the embedded network stays in use. Without one, `brain.bin` (or the given file)
/// is loaded, and the engine falls back to the classical evaluation when it can't be.
fn load_evaluator_from(eval_file: &str, embedded: &[u8]) -> (Option<NeuralNet>, Evaluator) {
    let has_embedded = !embedded.is_empty();
    if !has_embedded || eval_file != DEFAULT_EVAL_FILE {
        let path = resolve_data_path(eval_file);
        if !Path::new(&path).exists() {
            if has_embedded {
                println!("info string no {} found", eval_file);
            } else {
                println!("info string no {} found — classical evaluation (run datagen + train)", eval_file);
            }
        } else {
            match NeuralNet::load(&path) {
                Ok(net) => {
                    let q = QuantizedNet::from_f32(&net);
                    println!("info string loaded {} ({}{}, {} kernels)", path, net.arch.describe(), net.eval_k_note(), simd_description());
                    return (Some(net), Evaluator::Nnue(Arc::new(q)));
                }
                Err(e) if has_embedded => println!("info string {} not used: {}", path, e),
                Err(e) => println!("info string {} not used: {} — no network, classical evaluation", path, e),
            }
        }
    }
    if has_embedded {
        match NeuralNet::from_bytes(embedded, "the embedded network") {
            Ok(net) => {
                let q = QuantizedNet::from_f32(&net);
                println!("info string using the embedded network ({}{}, {} kernels)", net.arch.describe(), net.eval_k_note(), simd_description());
                return (Some(net), Evaluator::Nnue(Arc::new(q)));
            }
            Err(e) => println!("info string the embedded network is not usable: {} — classical evaluation", e),
        }
    }
    let (params, tuned) = ClassicalParams::load_or_default(CLASSICAL_PARAMS_FILE);
    if tuned {
        println!("info string using tuned {}", CLASSICAL_PARAMS_FILE);
    }
    (None, Evaluator::Classical(Arc::new(params)))
}

fn load_book(path: &str, enabled: bool) -> Option<PolyglotBook> {
    if !enabled {
        return None;
    }
    let path = &resolve_data_path(path);
    let book = PolyglotBook::load(path);
    match &book {
        Some(b) => println!("info string book {} ({} entries)", path, b.entries.len()),
        None if Path::new(path).exists() => println!("info string book {} is not a valid Polyglot file", path),
        None => {}
    }
    book
}

/// UCI spin options for every tunable parameter (shown when `Tune` is enabled).
fn tunable_option_lines(p: &SearchParams) -> Vec<String> {
    PARAM_TABLE
        .iter()
        .map(|d| format!("option name {} type spin default {} min {} max {}", d.name, p.get(d.name).unwrap_or(d.default), d.min, d.max))
        .collect()
}

fn print_uci_id(o: &EngineOptions, max_threads: usize, p: &SearchParams) {
    println!("id name {}", ENGINE_NAME);
    println!("id author RustyNNUE developers");
    println!("option name Threads type spin default {} min 1 max {}", o.threads, max_threads.max(256));
    println!("option name Hash type spin default {} min 1 max 65536", DEFAULT_HASH_MB);
    println!("option name Clear Hash type button");
    println!("option name Ponder type check default false");
    println!("option name OwnBook type check default {}", o.own_book);
    println!("option name UCI_Chess960 type check default false");
    println!("option name BookFile type string default {}", o.book_file);
    println!("option name SyzygyPath type string default {}", o.syzygy_path);
    println!("option name Move Overhead type spin default {} min 0 max 5000", DEFAULT_MOVE_OVERHEAD_MS);
    println!("option name ThreadSpread type check default false");
    println!("option name EvalFile type string default {}", o.eval_file);
    println!("option name Tune type check default {}", o.tune);
    if o.tune {
        for l in tunable_option_lines(p) {
            println!("{}", l);
        }
    }
    println!("uciok");
}

/// `setoption name <n> value <v>` for a tunable; returns false if `name` is not a parameter.
fn apply_param_option(p: &mut SearchParams, name: &str, value: &str) -> Result<bool, String> {
    if p.get(name).is_none() {
        return Ok(false);
    }
    let v = value.trim().parse::<f64>().map_err(|_| format!("'{}' is not a number for {}", value, name))?;
    // SPSA tuners may send fractional values; round to the nearest integer.
    Ok(p.set(name, v.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32))
}

/// `position startpos|fen <fen> [moves ...]`; `chess960` selects the castling notation of the
/// moves (king-takes-rook) and of FEN output.
/// A `position` command: the position, its game hashes, the square the last move captured on,
/// and notes for the GUI.
struct ParsedPosition {
    board: Board,
    hashes: Vec<u64>,
    capture_sq: Option<usize>,
    notes: Vec<String>,
}

/// `position ...`. A FEN with castling rights or an en passant square that don't fit the board
/// is read without them (#13). The moves are played up to the first one that isn't legal, as
/// Stockfish does, so the engine never keeps the previous command's position (#8). Only a FEN
/// that can't be read at all is an error.
fn parse_position(tokens: &[&str], chess960: bool) -> Result<ParsedPosition, String> {
    let moves_idx = tokens.iter().position(|&t| t == "moves");
    let mut notes = Vec::new();
    let mut pos = match tokens.get(1) {
        Some(&"startpos") => Board::startpos(),
        Some(&"fen") => {
            let fen = tokens.get(2..moves_idx.unwrap_or(tokens.len())).unwrap_or(&[]).join(" ");
            match board_from_fen_checked(&fen) {
                Some(b) => b,
                None => {
                    let fixed = repair_fen(&fen, chess960).and_then(|f| board_from_fen_checked(&f).map(|b| (f, b)));
                    let (fixed, b) = fixed.ok_or_else(|| format!("invalid FEN '{}'", fen))?;
                    notes.push(format!("FEN '{}' read as '{}' (castling rights or en passant square that don't fit the board dropped)", fen, fixed));
                    b
                }
            }
        }
        _ => return Err("expected 'startpos' or 'fen'".to_string()),
    };
    pos.chess960 = chess960;
    let mut hashes = vec![pos.h.key];
    let mut capture_sq = None;
    if let Some(mi) = moves_idx {
        let moves = &tokens[mi + 1..];
        for (i, s) in moves.iter().enumerate() {
            let Some(m) = pos.parse_uci(s) else {
                notes.push(format!("illegal move '{}' (move {} of {}): the position is the one before it, the rest is ignored", s, i + 1, moves.len()));
                break;
            };
            capture_sq = pos.captured_role(m).map(|_| m.to());
            pos.make_move(m);
            hashes.push(pos.h.key);
        }
    }
    Ok(ParsedPosition { board: pos, hashes, capture_sq, notes })
}

/// `spsa [group]`: OpenBench SPSA lines for one parameter group (default `all`).
fn print_spsa(params: &SearchParams, group: &str) {
    match spsa_listing(params, group) {
        Some(lines) => lines.iter().for_each(|l| println!("{}", l)),
        None => println!("info string unknown SPSA group '{}' (use {})", group, spsa_group_names()),
    }
}

/// `key=value` tokens of a command line.
fn kv_options<'a>(tokens: &[&'a str]) -> Vec<(&'a str, &'a str)> {
    tokens.iter().filter_map(|t| t.split_once('=')).collect()
}

/// Positional (non `key=value`) arguments after the command name.
fn positional<'a>(tokens: &[&'a str]) -> Vec<&'a str> {
    tokens.iter().skip(1).copied().filter(|t| !t.contains('=')).collect()
}

/// The whole engine state behind the UCI loop and the one-shot command line.
struct Engine {
    cpus: usize,
    params: SearchParams,
    opts: EngineOptions,
    tune: Arc<Tunables>,
    tt: Arc<TranspositionTable>,
    syzygy: Option<Syzygy>,
    net_f32: Option<NeuralNet>,
    evaluator: Evaluator,
    book: Option<PolyglotBook>,
    book_ok: bool,
    pos: Board,
    game_hashes: Vec<u64>,
    /// The square the game's last move captured on (recapture time factor).
    last_capture: Option<usize>,
    controller: SearchController,
}

impl Engine {
    fn new(cpus: usize, tune_flag: bool) -> Self {
        let book_ok = match polyglot_self_test() {
            Ok(()) => true,
            Err(e) => {
                println!("info string Polyglot self-test FAILED ({}); book disabled", e);
                false
            }
        };
        let opts = EngineOptions {
            threads: 1,
            hash_mb: DEFAULT_HASH_MB,
            // Off by default: rating lists and tournaments play from their own openings, and
            // the book is only loaded once OwnBook is switched on.
            own_book: false,
            book_file: "book.bin".to_string(),
            syzygy_path: "syzygy".to_string(),
            move_overhead: DEFAULT_MOVE_OVERHEAD_MS,
            eval_file: DEFAULT_EVAL_FILE.to_string(),
            tune: tune_flag,
            chess960: false,
        };
        let params = SearchParams::default();
        let syzygy = Syzygy::load(&opts.syzygy_path);
        if let Some(s) = &syzygy {
            println!("info string Syzygy {}-man tablebases loaded from '{}'", s.max_pieces, opts.syzygy_path);
        }
        let (net_f32, evaluator) = load_evaluator(&opts.eval_file);
        let book = if opts.own_book { load_book(&opts.book_file, book_ok) } else { None };
        let pos = Board::startpos();
        let tt = Arc::new(TranspositionTable::with_layout(opts.hash_mb, params.tt_compact != 0));
        println!("info string hash {} MB, {}", tt.size_mb(), tt.page_description());
        Self {
            cpus,
            tune: Arc::new(Tunables::new(params)),
            tt,
            controller: SearchController::new(opts.threads, stdout_sink()),
            params,
            opts,
            syzygy,
            net_f32,
            evaluator,
            book,
            book_ok,
            game_hashes: vec![pos.h.key],
            last_capture: None,
            pos,
        }
    }

    fn rebuild_tt(&mut self) {
        let compact = self.params.tt_compact != 0;
        drop(std::mem::replace(&mut self.tt, Arc::new(TranspositionTable::new(1))));
        self.tt = Arc::new(TranspositionTable::with_layout(self.opts.hash_mb, compact));
        println!(
            "info string hash {} MB, {} entries ({} layout), {}",
            self.tt.size_mb(),
            self.tt.capacity(),
            if self.tt.is_compact() { "compact 6x10-byte" } else { "4x16-byte" },
            self.tt.page_description()
        );
    }

    /// Swaps in another evaluation and drops everything cached from the old one: the threads'
    /// Finny tables and histories, and the static evals in the hash table.
    fn set_evaluator(&mut self, net: Option<NeuralNet>, evaluator: Evaluator) {
        self.net_f32 = net;
        self.evaluator = evaluator;
        self.controller.clear_contexts();
        self.tt.clear();
    }

    /// Swaps in a trained or imported network.
    fn use_net(&mut self, net: NeuralNet, what: &str) {
        let evaluator = Evaluator::Nnue(Arc::new(QuantizedNet::from_f32(&net)));
        self.set_evaluator(Some(net), evaluator);
        println!("info string now using the {} network", what);
    }

    /// Executes one command line; returns true on `quit`.
    fn handle(&mut self, tokens: &[&str]) -> bool {
        let Some(&cmd) = tokens.first() else { return false };
        match cmd {
            "uci" => print_uci_id(&self.opts, self.cpus, &self.params),
            "isready" => println!("readyok"),
            "spsa" => print_spsa(&self.params, tokens.get(1).copied().unwrap_or("all")),
            "tune_uci" => {
                self.opts.tune = true;
                for l in tunable_option_lines(&self.params) {
                    println!("{}", l);
                }
            }
            "setoption" => self.setoption(tokens),
            "ucinewgame" => {
                self.controller.stop_and_wait(true);
                self.tt.clear();
                self.controller.clear_contexts();
                self.pos = Board::startpos();
                self.game_hashes = vec![self.pos.h.key];
                self.last_capture = None;
            }
            "position" => {
                self.controller.stop_and_wait(true);
                match parse_position(tokens, self.opts.chess960) {
                    Ok(p) => {
                        self.pos = p.board;
                        self.game_hashes = p.hashes;
                        self.last_capture = p.capture_sq;
                        p.notes.iter().for_each(|n| println!("info string position: {}", n));
                    }
                    Err(e) => println!("info string position error: {}", e),
                }
            }
            "go" => {
                self.controller.stop_and_wait(true);
                let g = parse_go(tokens);
                if !g.ponder && !g.infinite && self.opts.own_book && !self.opts.chess960 {
                    if let Some(m) = self.book.as_ref().and_then(|b| b.probe(&self.pos)) {
                        println!("info string book move");
                        println!("bestmove {}", self.pos.move_to_uci(m));
                        return false;
                    }
                }
                let limits = SearchLimits { recapture_sq: self.last_capture, ..limits_from_go(&g, self.pos.stm, self.opts.move_overhead, &self.params) };
                let sh = SharedState::new(Arc::clone(&self.tt), self.evaluator.clone(), self.syzygy.clone(), Arc::new(SearchSignals::new(g.ponder)), Arc::clone(&self.tune));
                self.controller.go(sh, self.pos, self.game_hashes.clone(), limits);
            }
            "ponderhit" => self.controller.ponderhit(),
            "stop" => self.controller.stop_and_wait(false),
            "quit" => {
                self.controller.stop_and_wait(true);
                return true;
            }
            "d" | "eval" => {
                let e = evaluate_static(&self.pos, &self.evaluator);
                let white_e = if self.pos.stm == WHITE { e } else { -e };
                println!("{}", self.pos.to_fen());
                println!(
                    "{} eval (side to move): {} cp | endgame scale {}/128 | polyglot key {:016x}",
                    self.evaluator.name(),
                    e,
                    drawish_scale(&self.pos, white_e),
                    polyglot_key(&self.pos)
                );
                // N1: the search's material-scaled NNUE eval, when the scaling is on.
                let (npm_w, pawn_w) = (self.params.eval_mat_npm, self.params.eval_mat_pawn);
                if let (Evaluator::Nnue(net), true) = (&self.evaluator, npm_w != 0 || pawn_w != 0) {
                    let mut acc = Accumulator::EMPTY;
                    net.refresh_from_board(&mut acc, &self.pos);
                    let scaled = finalize_nnue(&self.pos, nnue_material_scale(&self.pos, nnue_eval(net, &acc, &self.pos), npm_w, pawn_w));
                    println!("search eval with material scaling (eval_mat_npm {}, eval_mat_pawn {}): {} cp", npm_w, pawn_w, scaled);
                }
            }
            "perft" => {
                let depth = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(5);
                let t0 = Instant::now();
                let mut b = self.pos;
                let n = b.perft(depth);
                println!("perft {} = {} ({} ms)", depth, n, t0.elapsed().as_millis());
            }
            "bench" => {
                self.controller.stop_and_wait(true);
                let depth = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(BENCH_DEPTH);
                run_bench(depth, &self.tt, &self.evaluator, &self.tune);
            }
            "speedtest" => {
                self.controller.stop_and_wait(true);
                let kv = kv_options(tokens);
                let get = |k: &str| kv.iter().find(|(n, _)| *n == k).map(|(_, v)| *v);
                let nodes = get("nodes").and_then(|v| v.parse().ok()).unwrap_or(200_000u64).max(1);
                let hash = get("hash").and_then(|v| v.parse().ok()).unwrap_or(16usize).max(1);
                let runs = get("runs").and_then(|v| v.parse().ok()).unwrap_or(5usize).max(1);
                // net=<file> measures another network without touching EvalFile.
                let eval = match get("net") {
                    Some("classical") => Evaluator::Classical(Arc::new(ClassicalParams::load_or_default(CLASSICAL_PARAMS_FILE).0)),
                    Some(f) => match NeuralNet::load(f) {
                        Ok(n) => Evaluator::Nnue(Arc::new(QuantizedNet::from_f32(&n))),
                        Err(e) => {
                            println!("info string speedtest: {}", e);
                            return false;
                        }
                    },
                    None => self.evaluator.clone(),
                };
                run_speedtest(nodes, hash, runs, &eval, &self.tune);
            }
            "smpbench" => {
                self.controller.stop_and_wait(true);
                let pos_args = positional(tokens);
                let depth = pos_args.first().and_then(|s| s.parse().ok()).unwrap_or(14);
                let mut threads: Vec<usize> = pos_args.iter().skip(1).filter_map(|s| s.parse().ok()).collect();
                if threads.is_empty() {
                    threads = vec![1, 4, 8, 16];
                }
                let kv = kv_options(tokens);
                let get = |k: &str| kv.iter().find(|(n, _)| *n == k).and_then(|(_, v)| v.parse::<i64>().ok());
                let hash = get("hash").unwrap_or(256).max(1) as usize;
                let from = get("from").map_or(depth - 2, |v| v as i32);
                let fens: Vec<String> = match kv.iter().find(|(k, _)| *k == "fens") {
                    Some((_, f)) => match fs::read_to_string(f) {
                        Ok(text) => text
                            .lines()
                            .map(|l| l.split(';').next().unwrap_or("").trim().to_string())
                            .filter(|l| board_from_fen_checked(l).is_some())
                            .collect(),
                        Err(e) => {
                            println!("info string smpbench: cannot read {}: {}", f, e);
                            return false;
                        }
                    },
                    None => SMP_FENS.iter().map(|f| f.to_string()).collect(),
                };
                if fens.is_empty() {
                    println!("info string smpbench: no valid FEN");
                    return false;
                }
                let cfg = SmpBenchConfig { depth, from, threads, hash_mb: hash, fens, spread: self.controller.spread };
                run_smp_bench(&cfg, &self.evaluator, &self.tune);
            }
            "datagen" | "datagen_txt" => {
                self.controller.stop_and_wait(true);
                match DatagenConfig::parse(tokens, self.cpus) {
                    Ok(cfg) => {
                        let _ = run_datagen(DatagenConfig { save_txt: cmd == "datagen_txt", ..cfg }, &self.evaluator, self.syzygy.clone());
                    }
                    Err(e) => println!("info string {}", e),
                }
            }
            "rescore" => {
                self.controller.stop_and_wait(true);
                let p = positional(tokens);
                let hash = kv_options(tokens).iter().find(|(k, _)| *k == "hash").and_then(|(_, v)| v.parse().ok()).unwrap_or(4);
                match (p.first(), p.get(1), p.get(2).and_then(|s| s.parse::<u64>().ok())) {
                    (Some(i), Some(o), Some(nodes)) => {
                        let threads = p.get(3).and_then(|s| s.parse().ok()).unwrap_or(self.cpus).max(1);
                        let cfg = RescoreConfig { input: PathBuf::from(i), output: PathBuf::from(o), nodes: nodes.max(1), threads, hash_mb: hash, block: 4096, quiet: false };
                        if let Err(e) = run_rescore(&cfg, &self.evaluator, self.syzygy.clone()) {
                            println!("info string rescore failed: {}", e);
                        }
                    }
                    _ => println!("info string usage: rescore <in.bin> <out.bin> <nodes> [threads] [hash=MB]"),
                }
            }
            "genopenings" => {
                self.controller.stop_and_wait(true);
                let p = positional(tokens);
                let kv = kv_options(tokens);
                let num = |k: &str, d: u64| kv.iter().find(|(n, _)| *n == k).and_then(|(_, v)| v.parse::<u64>().ok()).unwrap_or(d);
                let Some(out) = p.first() else {
                    println!(
                        "info string usage: genopenings <out.epd> [count=2000] [book=<polyglot.bin>] [min_plies=2] [max_plies=6] [extra_min=4] [extra_max=8] [margin=40] [probe_nodes=300] [max_cp=50] [nodes=20000] [seed=1] [threads=N]"
                    );
                    return false;
                };
                let cfg = OpeningsConfig {
                    output: PathBuf::from(out),
                    book: kv.iter().find(|(n, _)| *n == "book").map(|(_, v)| resolve_data_path(v)),
                    count: num("count", 2000) as usize,
                    min_plies: num("min_plies", 2) as usize,
                    max_plies: num("max_plies", 6) as usize,
                    extra_min: num("extra_min", 4) as usize,
                    extra_max: num("extra_max", 8) as usize,
                    margin: num("margin", 40).min(10_000) as i32,
                    probe_nodes: num("probe_nodes", 300).max(1),
                    max_cp: num("max_cp", 50).min(10_000) as i32,
                    nodes: num("nodes", 20_000).max(1),
                    seed: num("seed", 1),
                    threads: num("threads", self.cpus as u64).clamp(1, 256) as usize,
                };
                let t0 = Instant::now();
                match run_gen_openings(&cfg, &self.evaluator) {
                    Ok((n, walks)) => println!("info string genopenings: {} positions written to {} ({} walks, {:.1} s)", n, out, walks, t0.elapsed().as_secs_f64()),
                    Err(e) => println!("info string genopenings failed: {}", e),
                }
            }
            "datainfo" => {
                let p = positional(tokens);
                let sample = kv_options(tokens).iter().find(|(k, _)| *k == "sample").and_then(|(_, v)| v.parse().ok()).unwrap_or(1_000_000);
                if p.is_empty() {
                    println!("info string usage: datainfo <file...> [sample=N]");
                }
                for f in p {
                    match data_info(Path::new(f), sample) {
                        Ok(i) => print_data_info(Path::new(f), &i),
                        Err(e) => println!("info string datainfo {}: {}", f, e),
                    }
                }
            }
            "datacalib" => {
                let p = positional(tokens);
                if p.is_empty() {
                    println!("info string usage: datacalib <file...> [max=N] [score_cap= min_hm= max_hm= min_pieces= max_pieces= skip_check= min_ply=]");
                    return false;
                }
                let mut f = RecordFilter::default();
                let mut max = 10_000_000u64;
                for (k, v) in kv_options(tokens) {
                    match f.parse_option(k, v) {
                        Ok(true) => {}
                        Ok(false) if k == "max" => match v.parse() {
                            Ok(n) => max = n,
                            Err(_) => {
                                println!("info string bad value '{}' for max", v);
                                return false;
                            }
                        },
                        Ok(false) => {
                            println!("info string unknown datacalib option '{}'", k);
                            return false;
                        }
                        Err(e) => {
                            println!("info string {}", e);
                            return false;
                        }
                    }
                }
                let paths: Vec<PathBuf> = p.iter().map(PathBuf::from).collect();
                match data_calib(&paths, max.max(1), &f) {
                    Ok(c) => print_calibration(&c),
                    Err(e) => println!("info string datacalib failed: {}", e),
                }
            }
            "lc0conv" => {
                let usage = "info string usage: lc0conv <tar / gz files or folders...> out=<new v4 file> [threads=1] [score_cap=3000] [min_pieces=6] [dedup=64 (MB, 0 = off)] [max=0 (positions, 0 = all)] [txt=0 (print the first N positions)] [std_only=0 (1: skip games from Chess960 / DFRC starts)] [cp_scale=100 (scores times this many hundredths)]";
                let p = positional(tokens);
                let kv = kv_options(tokens);
                let Some(out) = kv.iter().find(|(k, _)| *k == "out").map(|(_, v)| *v) else {
                    println!("{}", usage);
                    return false;
                };
                if p.is_empty() {
                    println!("{}", usage);
                    return false;
                }
                let mut num = std::collections::HashMap::from([("threads", 1u64), ("score_cap", 3000), ("min_pieces", 6), ("dedup", 64), ("max", 0), ("txt", 0), ("std_only", 0), ("cp_scale", 100)]);
                for (k, v) in &kv {
                    if *k == "out" {
                        continue;
                    }
                    match (num.get_mut(k), v.parse::<u64>()) {
                        (Some(slot), Ok(n)) => *slot = n,
                        (Some(_), Err(_)) => {
                            println!("info string bad value '{}' for {}", v, k);
                            return false;
                        }
                        (None, _) => {
                            println!("info string unknown lc0conv option '{}'", k);
                            return false;
                        }
                    }
                }
                let cfg = Lc0ConvConfig {
                    inputs: lc0_input_files(&p),
                    out: PathBuf::from(out),
                    threads: num["threads"].clamp(1, 256) as usize,
                    score_cap: num["score_cap"].clamp(1, EVAL_MAX as u64) as i32,
                    min_pieces: num["min_pieces"].min(32) as u32,
                    dedup_mb: num["dedup"] as usize,
                    max: num["max"],
                    txt: num["txt"] as usize,
                    std_only: num["std_only"] != 0,
                    cp_scale_pct: num["cp_scale"].clamp(1, 1000) as u32,
                };
                let t0 = Instant::now();
                match run_lc0conv(&cfg) {
                    Ok(st) => {
                        print_lc0_stats(&st, &cfg.out);
                        println!("info string lc0conv done in {:.1} s", t0.elapsed().as_secs_f64());
                    }
                    Err(e) => println!("info string lc0conv failed: {}", e),
                }
            }
            "datamerge" | "datashuffle" => {
                let p = positional(tokens);
                if p.len() < 2 {
                    println!("info string usage: {} <in...> <out> {}", cmd, if cmd == "datashuffle" { "[mem=MB] [seed=N]" } else { "" });
                    return false;
                }
                let inputs: Vec<PathBuf> = p[..p.len() - 1].iter().map(PathBuf::from).collect();
                let out = PathBuf::from(p[p.len() - 1]);
                let kv = kv_options(tokens);
                let get = |k: &str| kv.iter().find(|(n, _)| *n == k).and_then(|(_, v)| v.parse::<u64>().ok());
                let t0 = Instant::now();
                let r = if cmd == "datamerge" {
                    data_merge(&inputs, &out)
                } else {
                    data_shuffle(&inputs, &out, get("mem").unwrap_or(2048) as usize, get("seed").unwrap_or_else(|| SeedRng::from_time().next_u64()))
                };
                match r {
                    Ok(s) => println!("info string {}: {} records read, {} invalid dropped, {} written to {} in {:.1}s", cmd, s.read, s.invalid, s.written, out.display(), t0.elapsed().as_secs_f64()),
                    Err(e) => println!("info string {} failed: {}", cmd, e),
                }
            }
            "datafilter" => {
                let p = positional(tokens);
                let (Some(i), Some(o)) = (p.first(), p.get(1)) else {
                    println!("info string usage: datafilter <in> <out> [score_cap=] [min_hm=] [max_hm=] [min_pieces=] [max_pieces=] [skip_check=1] [min_ply=] [dedup=MB] [max_eval_gap=cp [net=file|classical]]");
                    return false;
                };
                let mut f = RecordFilter::default();
                let (mut dedup, mut max_gap, mut net) = (0usize, 0i32, None);
                // Invalid or unknown options stop the command (no partial output file).
                for (k, v) in kv_options(tokens) {
                    let r = match f.parse_option(k, v) {
                        Ok(true) => Ok(()),
                        Ok(false) => match k {
                            "dedup" => v.parse().map(|x| dedup = x).map_err(|_| format!("bad value '{}' for dedup", v)),
                            "max_eval_gap" => parse_eval_gap(v).map(|x| max_gap = x),
                            "net" => {
                                net = Some(v);
                                Ok(())
                            }
                            _ => Err(format!("unknown datafilter option '{}'", k)),
                        },
                        Err(e) => Err(e),
                    };
                    if let Err(e) = r {
                        println!("info string {}", e);
                        return false;
                    }
                }
                // The eval-gap filter's evaluator: net=<file> / net=classical, else the engine's.
                let eval = match net {
                    Some("classical") => Evaluator::Classical(Arc::new(ClassicalParams::load_or_default(CLASSICAL_PARAMS_FILE).0)),
                    Some(file) => match NeuralNet::load(file) {
                        Ok(n) => Evaluator::Nnue(Arc::new(QuantizedNet::from_f32(&n))),
                        Err(e) => {
                            println!("info string datafilter: {}", e);
                            return false;
                        }
                    },
                    None => self.evaluator.clone(),
                };
                let gap = EvalGapFilter { max_gap, eval: &eval };
                match data_filter(Path::new(i), Path::new(o), &f, dedup, Some(&gap)) {
                    Ok(s) => println!(
                        "info string datafilter: {} read, {} invalid, {} rejected, {} eval-gap rejected{}, {} duplicates, {} written to {}",
                        s.read,
                        s.invalid,
                        s.rejected,
                        s.gap_rejected,
                        if max_gap > 0 { format!(" (max_eval_gap {} with {})", max_gap, eval.name()) } else { String::new() },
                        s.duplicates,
                        s.written,
                        o
                    ),
                    Err(e) => println!("info string datafilter failed: {}", e),
                }
            }
            "randnet" => {
                // A deterministic random network of any architecture (test nets for bench
                // signatures, NPS measurements and pipeline checks; not for play).
                let p = positional(tokens);
                let Some(out) = p.first() else {
                    println!("info string usage: randnet <out.bin> [buckets=pc|pp|pcq|pcs threats=0|1 pawns=0|1 act=crelu|screlu|dual tdrop=full|kt,ka,pp,def xw=full|half|quarter xscale=1]");
                    return false;
                };
                // xscale multiplies the extra-block weights (0 gives a net that evaluates exactly
                // like the HalfKA-only net of the same seed: a fair cost measurement).
                let xscale = kv_options(tokens).iter().find(|(k, _)| *k == "xscale").and_then(|(_, v)| v.parse::<f32>().ok()).unwrap_or(1.0);
                match NetArch::parse_options(&kv_options(tokens), NetArch::default()) {
                    Ok(arch) => {
                        let mut net = NeuralNet::new_random_arch(arch);
                        net.x_w.iter_mut().for_each(|w| *w *= xscale);
                        match net.save(out) {
                            Ok(()) => println!("info string wrote random {} (extra weights x{}) to {}", arch.describe(), xscale, out),
                            Err(e) => println!("info string randnet failed: {}", e),
                        }
                    }
                    Err(e) => println!("info string {}", e),
                }
            }
            "export_text" => {
                self.controller.stop_and_wait(true);
                match (tokens.get(1), tokens.get(2)) {
                    (Some(src), Some(dst)) => match export_text(Path::new(src), Path::new(dst)) {
                        Ok(n) => println!("info string exported {} positions to {}", n, dst),
                        Err(e) => println!("info string export failed: {}", e),
                    },
                    _ => println!("info string usage: export_text <in.bin> <out.txt>"),
                }
            }
            "export_raw" => match (tokens.get(1), &self.net_f32) {
                (Some(dst), Some(net)) => match net.export_raw(dst) {
                    Ok(()) => println!("info string wrote raw f32 weights ({}) to {}", net.arch.describe(), dst),
                    Err(e) => println!("info string export failed: {}", e),
                },
                (None, _) => println!("info string usage: export_raw <out.raw>"),
                (_, None) => println!("info string export_raw needs a loaded network"),
            },
            "import_raw" => {
                self.controller.stop_and_wait(true);
                let Some(src) = tokens.get(1).filter(|t| !t.contains('=')) else {
                    println!("info string usage: import_raw <in.raw> [out.bin] [arch options, e.g. buckets=pc threats=1 pawns=0 act=crelu]");
                    return false;
                };
                let dst = tokens.get(2).filter(|t| !t.contains('=')).copied().unwrap_or("brain.bin");
                let arch = match NetArch::parse_options(&kv_options(tokens), NetArch::default()) {
                    Ok(a) => a,
                    Err(e) => {
                        println!("info string {}", e);
                        return false;
                    }
                };
                match NeuralNet::import_raw(src, arch).and_then(|net| net.save(dst).map(|()| net)) {
                    Ok(net) => {
                        println!("info string imported {} ({}) -> {}", src, net.arch.describe(), dst);
                        if dst == self.opts.eval_file {
                            self.use_net(net, "imported");
                        }
                    }
                    Err(e) => println!("info string import failed: {}", e),
                }
            }
            "netavg" => {
                // Checkpoint averaging: the element-wise mean of nets of one architecture (for
                // example the last epoch snapshots of a run), saved as a new net.
                self.controller.stop_and_wait(true);
                let p = positional(tokens);
                if p.len() < 3 {
                    println!("info string usage: netavg <out.bin> <in1.bin> <in2.bin> [more.bin ...]");
                    return false;
                }
                let mut nets = Vec::new();
                for f in &p[1..] {
                    match NeuralNet::load(f) {
                        Ok(n) => nets.push(n),
                        Err(e) => {
                            println!("info string netavg: {}", e);
                            return false;
                        }
                    }
                }
                match NeuralNet::average(&nets) {
                    Some(avg) => match avg.save(p[0]) {
                        Ok(()) => println!("info string netavg: {} = mean of {} nets ({})", p[0], nets.len(), avg.arch.describe()),
                        Err(e) => println!("info string netavg: cannot write {}: {}", p[0], e),
                    },
                    None => println!("info string netavg: the nets differ in architecture or output scale"),
                }
            }
            "netscale" => {
                // Stores (or clears, K = 0) the output scale of a net trained with wdl_scale=K by
                // an older trainer: the engine then reports cp * K / 400 (see `apply_eval_k`).
                self.controller.stop_and_wait(true);
                let p = positional(tokens);
                let (Some(src), Some(dst), Some(k)) = (p.first(), p.get(1), p.get(2)) else {
                    println!("info string usage: netscale <in.bin> <out.bin> <K>  (K = the wdl_scale the net was trained with; 0 clears it)");
                    return false;
                };
                let k = match parse_wdl_scale(k) {
                    Ok(k) => k,
                    Err(e) => {
                        println!("info string {}", e);
                        return false;
                    }
                };
                match NeuralNet::load(src) {
                    Ok(mut net) => {
                        let before = net.eval_k_note();
                        net.eval_k4 = eval_k4_of(k);
                        match net.save(dst) {
                            Ok(()) => {
                                let show = |note: String| if note.is_empty() { "no output scale".to_string() } else { note.trim_start_matches(", ").to_string() };
                                println!("info string {} -> {}: {} -> {} ({})", src, dst, show(before), show(net.eval_k_note()), net.arch.describe());
                                if *dst == self.opts.eval_file {
                                    self.use_net(net, "rescaled");
                                }
                            }
                            Err(e) => println!("info string netscale failed: {}", e),
                        }
                    }
                    Err(e) => println!("info string netscale failed: {}", e),
                }
            }
            "trainbench" => {
                self.controller.stop_and_wait(true);
                match TrainBenchConfig::parse(tokens) {
                    Ok(cfg) => match run_trainbench(&cfg) {
                        Ok(r) => print_trainbench(&cfg, &r),
                        Err(e) => println!("info string trainbench failed: {}", e),
                    },
                    Err(e) => println!("info string {}", e),
                }
            }
            "train" => {
                self.controller.stop_and_wait(true);
                let cfg = match TrainConfig::parse(tokens) {
                    Ok(c) => c,
                    Err(e) => {
                        println!("info string {}", e);
                        return false;
                    }
                };
                let start_net = if cfg.fresh { None } else { self.net_f32.clone() };
                if let Some(net) = train_network(&cfg, start_net) {
                    self.use_net(net, "trained");
                }
            }
            "tune" => {
                self.controller.stop_and_wait(true);
                let n = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(1_000_000usize);
                let epochs = tokens.get(2).and_then(|s| s.parse().ok()).unwrap_or(300usize);
                if let Some(p) = run_texel_tuning(n, epochs) {
                    if let Evaluator::Classical(_) = self.evaluator {
                        self.set_evaluator(None, Evaluator::Classical(Arc::new(p)));
                        println!("info string classical evaluation now uses tuned parameters");
                    } else {
                        println!("info string tuned parameters saved; they apply when no network is loaded");
                    }
                }
            }
            _ => {}
        }
        false
    }

    fn setoption(&mut self, tokens: &[&str]) {
        let Some(ni) = tokens.iter().position(|&t| t == "name") else { return };
        let vi = tokens.iter().position(|&t| t == "value");
        let raw_name = tokens[ni + 1..vi.unwrap_or(tokens.len())].join(" ");
        let name = raw_name.to_ascii_lowercase();
        let value = vi.map_or(String::new(), |v| tokens[v + 1..].join(" "));
        self.controller.stop_and_wait(true);
        // Tunable search parameters are accepted at any time, even with Tune off, so SPSA
        // drivers can set them without enabling the option list first.
        let compact = self.params.tt_compact;
        match apply_param_option(&mut self.params, &raw_name, &value) {
            Ok(true) => {
                self.tune = Arc::new(Tunables::new(self.params));
                if self.params.tt_compact != compact {
                    self.rebuild_tt();
                }
                return;
            }
            Ok(false) => {}
            Err(e) => {
                println!("info string {}", e);
                return;
            }
        }
        match name.as_str() {
            "threads" => {
                self.opts.threads = value.parse::<usize>().unwrap_or(self.opts.threads).clamp(1, 1024);
                self.controller.set_threads(self.opts.threads);
                println!("info string {} search thread(s) ready", self.controller.threads());
            }
            "hash" => {
                let mb = value.parse::<usize>().unwrap_or(self.opts.hash_mb).clamp(1, 65_536);
                if mb != self.opts.hash_mb {
                    self.opts.hash_mb = mb;
                    self.rebuild_tt();
                }
            }
            "clear hash" => self.tt.clear(),
            "ownbook" => {
                self.opts.own_book = value.eq_ignore_ascii_case("true");
                if self.opts.own_book && self.book.is_none() {
                    self.book = load_book(&self.opts.book_file, self.book_ok);
                }
            }
            "uci_chess960" => {
                self.opts.chess960 = value.eq_ignore_ascii_case("true");
                self.pos.chess960 = self.opts.chess960;
            }
            "bookfile" => {
                self.opts.book_file = value.clone();
                self.book = if self.opts.own_book { load_book(&self.opts.book_file, self.book_ok) } else { None };
            }
            "syzygypath" => {
                self.opts.syzygy_path = value.clone();
                self.syzygy = if value.is_empty() || value == "<empty>" { None } else { Syzygy::load(&value) };
                match &self.syzygy {
                    Some(s) => println!("info string Syzygy {}-man loaded from '{}'", s.max_pieces, value),
                    None => println!("info string no Syzygy tables found at '{}'", value),
                }
            }
            "move overhead" => self.opts.move_overhead = value.parse::<u64>().unwrap_or(self.opts.move_overhead).min(5000),
            "threadspread" => {
                self.controller.set_spread(value.eq_ignore_ascii_case("true"));
                let order = spread_order();
                println!("info string ThreadSpread {}: ideal processors {:?}", if self.controller.spread { "on" } else { "off" }, &order[..order.len().min(16)]);
            }
            "evalfile" => {
                self.opts.eval_file = value.clone();
                let (net, evaluator) = load_evaluator(&self.opts.eval_file);
                self.set_evaluator(net, evaluator);
            }
            "tune" => self.opts.tune = value.eq_ignore_ascii_case("true"),
            _ => {}
        }
    }
}

fn main() {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let _ = rayon::ThreadPoolBuilder::new().num_threads(cpus).stack_size(8 * 1024 * 1024).build_global();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let tune_flag = args.iter().any(|a| a == "--tune" || a == "tune_uci");

    // Non-interactive CLI modes used by OpenBench / scripts: `bench [depth]`, `spsa`, and any
    // other engine command as a one-shot (`rusty datainfo x.bin`, `rusty rescore ...`).
    match args.first().map(String::as_str) {
        Some("bench") => {
            let depth = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(BENCH_DEPTH);
            // net=<file> benches that network file instead of the default one (the release script
            // checks this way that the embedded network is the file it was built from).
            let evaluator = match args.iter().find_map(|a| a.strip_prefix("net=")) {
                Some(f) => match NeuralNet::load(f) {
                    Ok(n) => Evaluator::Nnue(Arc::new(QuantizedNet::from_f32(&n))),
                    Err(e) => {
                        println!("info string bench: {}", e);
                        std::process::exit(1);
                    }
                },
                None => load_evaluator(DEFAULT_EVAL_FILE).1,
            };
            let p = SearchParams::default();
            run_bench(depth, &Arc::new(TranspositionTable::with_layout(16, p.tt_compact != 0)), &evaluator, &Tunables::defaults());
            return;
        }
        Some("spsa") => {
            print_spsa(&SearchParams::default(), args.get(1).map_or("all", String::as_str));
            return;
        }
        Some(cmd) if cmd != "--tune" && cmd != "tune_uci" => {
            println!("{} ({} kernels, {} sliders)", ENGINE_NAME, simd_description(), SLIDER_INDEXING);
            if let Some(note) = simd_cap_note() {
                println!("{note}");
            }
            let mut engine = Engine::new(cpus, tune_flag);
            let tokens: Vec<&str> = args.iter().map(String::as_str).collect();
            engine.handle(&tokens);
            engine.controller.stop_and_wait(false);
            let _ = io::stdout().flush();
            return;
        }
        _ => {}
    }

    println!("{} ({} kernels, {} sliders)", ENGINE_NAME, simd_description(), SLIDER_INDEXING);
    if let Some(note) = simd_cap_note() {
        println!("{note}");
    }
    let mut engine = Engine::new(cpus, tune_flag);
    let _ = io::stdout().flush();
    let mut stdin = io::stdin().lock();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match stdin.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let line = uci_line(&buf);
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if engine.handle(&tokens) {
            break;
        }
        let _ = io::stdout().flush();
    }
    engine.controller.stop_and_wait(true);
}

/// One UCI input line as text. A line that is not valid UTF-8 (a GUI writing a path in its
/// Windows code page) is decoded lossily instead of ending the engine, as `lines()` would; a
/// leading byte-order mark (PowerShell pipes) is dropped.
fn uci_line(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    text.trim_start_matches('\u{feff}').trim_end_matches(['\n', '\r']).to_string()
}

// ==========================================
// TESTS (`cargo test --release`)
// ==========================================

#[cfg(test)]
// Tests compare kernels element-by-element against scalar reference formulas.
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

    const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    const PERFT_SUITE: [(&str, u32, u64); 7] = [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4_865_609),
        (KIWIPETE, 4, 4_085_603),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674_624),
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422_333),
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2_103_487),
        ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3_894_594),
        ("8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1", 4, 0), // ep-pin position: compared against shakmaty only
    ];

    fn random_walk(fen: &str, plies: usize, seed: u64) -> Vec<Board> {
        let mut b = Board::from_fen(fen).unwrap();
        let mut s = seed;
        let mut out = vec![b];
        for _ in 0..plies {
            let legal = b.gen_legal();
            if legal.len == 0 {
                break;
            }
            b.make_move(legal.mv[(xorshift(&mut s) % legal.len as u64) as usize]);
            out.push(b);
        }
        out
    }

    #[test]
    fn polyglot_reference_keys() {
        assert_eq!(POLYGLOT_RANDOM.len(), 781);
        polyglot_self_test().expect("Polyglot keys must match the specification");
    }

    #[test]
    fn data_files_are_found_next_to_the_executable() {
        // Tests run in the package root. A name that exists only next to the test binary is
        // found there; a name present in the working directory, an absolute path and a name
        // found nowhere are kept as given.
        let exe_dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
        let name = format!("rusty_resolve_test_{}.bin", std::process::id());
        assert!(!Path::new(&name).exists());
        assert_eq!(resolve_data_path(&name), name);
        let beside = exe_dir.join(&name);
        std::fs::write(&beside, b"x").unwrap();
        let found = resolve_data_path(&name);
        std::fs::remove_file(&beside).unwrap();
        assert_eq!(PathBuf::from(found), beside);
        assert_eq!(resolve_data_path("Cargo.toml"), "Cargo.toml");
        let abs = beside.to_string_lossy().into_owned();
        assert_eq!(resolve_data_path(&abs), abs);
        assert_eq!(resolve_data_path(""), "");
    }

    #[test]
    fn syzygy_path_option_looks_next_to_the_executable() {
        // Only the name and the size of a table file are checked until it is probed.
        let exe_dir = std::env::current_exe().unwrap().parent().unwrap().to_path_buf();
        let name = format!("rusty_syzygy_test_{}", std::process::id());
        let beside = exe_dir.join(&name);
        std::fs::create_dir_all(&beside).unwrap();
        std::fs::write(beside.join("KQvK.rtbw"), [0u8; 16]).unwrap();
        let mut e = Engine::new(1, false);
        // Each directory of a list is looked up on its own.
        let found = [name.clone(), format!("rusty_no_such_dir;{name}"), "rusty_no_such_dir".to_string()].map(|value| {
            e.setoption(&["setoption", "name", "SyzygyPath", "value", &value]);
            e.syzygy.as_ref().map(|s| s.max_pieces)
        });
        std::fs::remove_dir_all(&beside).unwrap();
        assert_eq!(found, [Some(3), Some(3), None]);
    }

    #[test]
    fn own_book_is_off_by_default_and_not_loaded() {
        let e = Engine::new(1, false);
        assert!(!e.opts.own_book);
        assert!(e.book.is_none());
    }

    #[test]
    fn tt_allocation_failure_is_not_fatal() {
        // An impossible size is refused instead of aborting; the table builder then halves.
        assert!(ZeroedArray::<TTCluster>::try_zeroed(usize::MAX / 2).is_none());
        // Arrays are cache-line aligned, keep their length (zero included) and start zeroed.
        for n in [0usize, 1, 3, 1000] {
            let a = ZeroedArray::<i8>::zeroed(n);
            assert!(a.len() == n && (a.as_ptr() as usize).is_multiple_of(64) && a.iter().all(|&v| v == 0));
        }
        let big = ZeroedArray::<i16>::zeroed(20 << 20);
        assert!((big.as_ptr() as usize).is_multiple_of(2 << 20) && big.iter().all(|&v| v == 0));
        assert_eq!(&ZeroedArray::from_slice(&[1i32, -2, 3])[..], &[1, -2, 3]);
        let t = TranspositionTable::with_layout(1, false);
        assert_eq!(t.len(), 1024 * 1024 / 64);
    }

    #[test]
    fn perft_known_counts() {
        for (fen, depth, expected) in PERFT_SUITE {
            if expected > 0 {
                assert_eq!(Board::from_fen(fen).unwrap().perft(depth), expected, "{}", fen);
            }
        }
    }

    #[test]
    fn perft_matches_shakmaty() {
        for (fen, _, _) in PERFT_SUITE {
            let chess = parse_chess(fen).expect("valid FEN");
            for depth in 1..=3 {
                assert_eq!(Board::from_fen(fen).unwrap().perft(depth), shakmaty::perft(&chess, depth), "{} d{}", fen, depth);
            }
        }
    }

    /// Chess960 perft suite: the first 24 positions of the published list
    /// (chessprogramming.org "Chess960 Perft Results"), depths 1 to 4.
    const CHESS960_SUITE: [(&str, [u64; 4]); 24] = [
        ("bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9", [21, 528, 12189, 326672]),
        ("2nnrbkr/p1qppppp/8/1ppb4/6PP/3PP3/PPP2P2/BQNNRBKR w HEhe - 1 9", [21, 807, 18002, 667366]),
        ("b1q1rrkb/pppppppp/3nn3/8/P7/1PPP4/4PPPP/BQNNRKRB w GE - 1 9", [20, 479, 10471, 273318]),
        ("qbbnnrkr/2pp2pp/p7/1p2pp2/8/P3PP2/1PPP1KPP/QBBNNR1R w hf - 0 9", [22, 593, 13440, 382958]),
        ("1nbbnrkr/p1p1ppp1/3p4/1p3P1p/3Pq2P/8/PPP1P1P1/QNBBNRKR w HFhf - 0 9", [28, 1120, 31058, 1171749]),
        ("qnbnr1kr/ppp1b1pp/4p3/3p1p2/8/2NPP3/PPP1BPPP/QNB1R1KR w HEhe - 1 9", [29, 899, 26578, 824055]),
        ("q1bnrkr1/ppppp2p/2n2p2/4b1p1/2NP4/8/PPP1PPPP/QNB1RRKB w ge - 1 9", [30, 860, 24566, 732757]),
        ("qbn1brkr/ppp1p1p1/2n4p/3p1p2/P7/6PP/QPPPPP2/1BNNBRKR w HFhf - 0 9", [25, 635, 17054, 465806]),
        ("qnnbbrkr/1p2ppp1/2pp3p/p7/1P5P/2NP4/P1P1PPP1/Q1NBBRKR w HFhf - 0 9", [24, 572, 15243, 384260]),
        ("qn1rbbkr/ppp2p1p/1n1pp1p1/8/3P4/P6P/1PP1PPPK/QNNRBB1R w hd - 2 9", [28, 811, 23175, 679699]),
        ("qnr1bkrb/pppp2pp/3np3/5p2/8/P2P2P1/NPP1PP1P/QN1RBKRB w GDg - 3 9", [33, 823, 26895, 713420]),
        ("qb1nrkbr/1pppp1p1/1n3p2/p1B4p/8/3P1P1P/PPP1P1P1/QBNNRK1R w HEhe - 0 9", [31, 855, 25620, 735703]),
        ("qnnbrk1r/1p1ppbpp/2p5/p4p2/2NP3P/8/PPP1PPP1/Q1NBRKBR w HEhe - 0 9", [26, 790, 21238, 642367]),
        ("1qnrkbbr/1pppppp1/p1n4p/8/P7/1P1N1P2/2PPP1PP/QN1RKBBR w HDhd - 0 9", [37, 883, 32187, 815535]),
        ("qn1rkrbb/pp1p1ppp/2p1p3/3n4/4P2P/2NP4/PPP2PP1/Q1NRKRBB w FDfd - 1 9", [24, 585, 14769, 356950]),
        ("bb1qnrkr/pp1p1pp1/1np1p3/4N2p/8/1P4P1/P1PPPP1P/BBNQ1RKR w HFhf - 0 9", [29, 864, 25747, 799727]),
        ("bnqbnr1r/p1p1ppkp/3p4/1p4p1/P7/3NP2P/1PPP1PP1/BNQB1RKR w HF - 0 9", [26, 889, 24353, 832956]),
        ("bnqnrbkr/1pp2pp1/p7/3pP2p/4P1P1/8/PPPP3P/BNQNRBKR w HEhe d6 0 9", [31, 984, 28677, 962591]),
        ("b1qnrrkb/ppp1pp1p/n2p1Pp1/8/8/P7/1PPPP1PP/BNQNRKRB w GE - 0 9", [20, 484, 10532, 281606]),
        ("n1bqnrkr/pp1ppp1p/2p5/6p1/2P2b2/PN6/1PNPPPPP/1BBQ1RKR w HFhf - 2 9", [23, 732, 17746, 558191]),
        ("n1bb1rkr/qpnppppp/2p5/p7/P1P5/5P2/1P1PPRPP/NQBBN1KR w Hhf - 1 9", [27, 697, 18724, 505089]),
        ("nqb1rbkr/pppppp1p/4n3/6p1/4P3/1NP4P/PP1P1PP1/1QBNRBKR w HEhe - 1 9", [28, 641, 18811, 456916]),
        ("n1bnrrkb/pp1pp2p/2p2p2/6p1/5B2/3P4/PPP1PPPP/NQ1NRKRB w GE - 2 9", [28, 606, 16883, 381646]),
        ("nbqnbrkr/2ppp1p1/pp3p1p/8/4N2P/1N6/PPPPPPP1/1BQ1BRKR w HFhf - 0 9", [26, 626, 17268, 437525]),
    ];

    #[test]
    fn chess960_perft_suite_and_shakmaty_agreement() {
        for (fen, counts) in CHESS960_SUITE {
            let b = Board::from_fen(fen).unwrap_or_else(|| panic!("{}", fen));
            assert!(!b.std_castle && b.castling != 0, "{}", fen);
            let chess = parse_chess(fen).expect("shakmaty reads the Shredder FEN");
            for (d, &n) in counts.iter().enumerate() {
                let depth = d as u32 + 1;
                assert_eq!(b.clone().perft(depth), n, "{} d{}", fen, depth);
                if depth <= 3 {
                    assert_eq!(shakmaty::perft(&chess, depth), n, "shakmaty {} d{}", fen, depth);
                }
            }
        }
    }

    /// Legal moves (in Chess960 UCI notation) equal shakmaty's along random DFRC games, and every
    /// make / unmake restores the board and its incremental hashes.
    #[test]
    fn chess960_moves_match_shakmaty_along_random_games() {
        use shakmaty::Position;
        let (mut castles, mut overlapping) = (0, 0);
        let mut rng = SeedRng(960);
        for game in 0..60u64 {
            let start = dfrc_start(&mut rng);
            let mut b = start;
            let mut s = game * 31 + 7;
            for _ in 0..80 {
                let chess = parse_chess(&b.to_fen()).unwrap_or_else(|| panic!("{}", b.to_fen()));
                let mut want: Vec<String> = chess.legal_moves().iter().map(|m| m.to_uci(CastlingMode::Chess960).to_string()).collect();
                let legal = b.gen_legal();
                let mut got: Vec<String> = legal.as_slice().iter().map(|&m| b.move_to_uci(m)).collect();
                want.sort();
                got.sort();
                assert_eq!(got, want, "{}", b.to_fen());
                for &m in legal.as_slice() {
                    assert!(b.is_pseudo_legal(m) && b.parse_uci(&b.move_to_uci(m)) == Some(m), "{} {}", b.to_fen(), b.move_to_uci(m));
                    let mut c = b;
                    let u = c.make_move(m);
                    let fresh = Board::from_fen(&c.to_fen()).unwrap();
                    assert_eq!(fresh.h, c.h, "hash after {} at {}", b.move_to_uci(m), b.to_fen());
                    assert_eq!(fresh.castling, c.castling);
                    assert!((0..4).all(|i| c.castling & (1 << i) == 0 || fresh.castle_rooks[i] == c.castle_rooks[i]));
                    c.unmake_move(m, &u);
                    assert!(c.pieces == b.pieces && c.mailbox == b.mailbox && c.h == b.h && c.castling == b.castling);
                    if m.is_castle() {
                        castles += 1;
                        let (rf, rt) = b.castle_squares(b.stm, m.flag());
                        overlapping += usize::from(m.to() == rf || rt == m.from() || m.from() == m.to());
                    }
                }
                if legal.len == 0 {
                    break;
                }
                // Prefer castling when available so the long tail of castle shapes is covered.
                let castle = legal.as_slice().iter().copied().find(|m| m.is_castle());
                let m = match castle {
                    Some(c) if xorshift(&mut s).is_multiple_of(2) => c,
                    _ => legal.mv[(xorshift(&mut s) % legal.len as u64) as usize],
                };
                b.make_move(m);
            }
        }
        assert!(castles > 80 && overlapping > 20, "{} castles, {} with shared squares", castles, overlapping);
    }

    #[test]
    fn chess960_fen_and_uci_notation() {
        // Shredder and X-FEN castling fields; output uses Shredder letters for 960 squares.
        let b = Board::from_fen("bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9").unwrap();
        assert_eq!(b.to_fen(), "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9");
        let x = Board::from_fen("bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w KQkq - 2 9").unwrap();
        assert_eq!((x.castling, x.castle_rooks, x.h), (b.castling, b.castle_rooks, b.h), "X-FEN KQkq = outermost rooks");
        // Standard positions keep their notation and fast paths; with chess960 set they print
        // Shredder letters and king-takes-rook castling.
        let mut s = Board::startpos();
        assert!(s.std_castle && s.to_fen() == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let k = Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let oo = k.parse_uci("e1g1").expect("standard notation");
        assert!(oo.is_castle());
        let mut k960 = k;
        k960.chess960 = true;
        assert_eq!(k960.move_to_uci(oo), "e1h1");
        assert_eq!(k960.parse_uci("e1h1"), Some(oo));
        // GUIs that send the other castling notation are understood too (#8).
        assert_eq!((k960.parse_uci("e1g1"), k.parse_uci("e1h1")), (Some(oo), Some(oo)));
        s.chess960 = true;
        assert!(s.to_fen().contains(" w HAha - "));
        // A king already on its castling square: the move is encoded from == to.
        let g = Board::from_fen("1r4kr/8/8/8/8/8/8/1R4KR w BHbh - 0 1").unwrap();
        let oo = g.gen_legal().as_slice().iter().copied().find(|m| m.flag() == F_OO).expect("king-side castling");
        assert_eq!((oo.from(), oo.to()), (6, 6));
        assert!(g.is_pseudo_legal(oo));
        let mut c = g;
        c.make_move(oo);
        assert_eq!((c.mailbox[6] as usize, c.mailbox[5] as usize, c.mailbox[7]), (KING, ROOK, NO_PIECE));
        // UCI: position with UCI_Chess960 notation.
        let p = parse_position(&["position", "fen", "1r4kr/8/8/8/8/8/8/1R4KR", "w", "BHbh", "-", "0", "1", "moves", "g1h1"], true).unwrap();
        assert_eq!((p.board.mailbox[6] as usize, p.board.mailbox[5] as usize, p.hashes.len(), p.notes.len()), (KING, ROOK, 2, 0));
        let q = parse_position(&["position", "fen", "1r4kr/8/8/8/8/8/8/1R4KR", "w", "BHbh", "-", "0", "1", "moves", "g1h1"], false).unwrap();
        assert_eq!((q.board.mailbox, q.hashes), (p.board.mailbox, p.hashes), "king-takes-rook castling without UCI_Chess960");
    }

    #[test]
    fn make_unmake_and_incremental_hashes() {
        for (fen, _, _) in PERFT_SUITE {
            for (i, b) in random_walk(fen, 60, 7 + fen.len() as u64).iter().enumerate() {
                let fresh = Board::from_fen(&b.to_fen()).unwrap();
                assert_eq!(fresh.h, b.h, "incremental hash mismatch at ply {} of {}", i, fen);
                for &m in b.gen_legal().as_slice() {
                    let mut c = *b;
                    let u = c.make_move(m);
                    c.unmake_move(m, &u);
                    assert!(c.pieces == b.pieces && c.mailbox == b.mailbox && c.h == b.h && c.castling == b.castling && c.ep == b.ep);
                    assert!(b.is_pseudo_legal(m), "generated move rejected: {}", m.to_uci());
                }
                if !b.in_check() {
                    let mut c = *b;
                    let u = c.make_null();
                    let fresh = Board::from_fen(&c.to_fen()).unwrap();
                    assert_eq!(fresh.h.key, c.h.key, "null-move hash at ply {} of {}", i, fen);
                    c.unmake_null(&u);
                    assert!(c.h == b.h && c.ep == b.ep && c.stm == b.stm && c.halfmoves == b.halfmoves);
                }
            }
        }
    }

    /// #21: after a double push the ep square must be recorded only when some capture onto it is
    /// legal. A pinned capturer makes every ep capture illegal, and a hashed ep right without a
    /// legal move behind it splits the hash key of otherwise identical positions.
    #[test]
    fn ep_square_requires_a_legal_capturer() {
        // The black f4 pawn could take on g3, but it is pinned on the f-file by the rook f1
        // against the king f6: fxg3 e.p. would expose the king, so the ep right must not be
        // recorded (nor hashed).
        let mut pinned = Board::from_fen("8/8/5k2/8/5p2/8/6PP/5R1K w - - 0 1").unwrap();
        let g4 = pinned.gen_legal().as_slice().iter().copied().find(|m| pinned.mailbox[m.from()] as usize % 6 == PAWN && m.to() == 30).expect("g2g4 must be generated");
        pinned.make_move(g4);
        assert_eq!(pinned.ep, NO_SQ, "pinned f4 pawn must not grant an ep square");
        let fresh = Board::from_fen("8/8/5k2/8/5pP1/8/7P/5R1K b - - 0 1").unwrap();
        assert_eq!(pinned.h.key, fresh.h.key, "position with an unplayable ep right must hash like the same position without it");

        // Same shape with the king off the pin line: the ep right must still be recorded.
        let mut free = Board::from_fen("8/8/4k3/8/5p2/8/6PP/5R1K w - - 0 1").unwrap();
        let g4 = free.gen_legal().as_slice().iter().copied().find(|m| free.mailbox[m.from()] as usize % 6 == PAWN && m.to() == 30).expect("g2g4 must be generated");
        free.make_move(g4);
        assert_ne!(free.ep, NO_SQ, "legal fxg3 must keep the ep square recorded");
    }

    #[test]
    fn pseudo_legal_rejects_garbage() {
        let b = Board::from_fen(KIWIPETE).unwrap();
        let mut all = MoveBuf::new();
        b.gen_noisy(&mut all);
        b.gen_quiet(&mut all);
        let generated: std::collections::HashSet<u16> = all.as_slice().iter().map(|m| m.0).collect();
        for raw in 1..=u16::MAX {
            let m = Mv(raw);
            assert_eq!(b.is_pseudo_legal(m), generated.contains(&raw), "{}", m.to_uci());
        }
    }

    /// Which network EvalFile ends up with (#1, #2): with an embedded network the default name is
    /// that network even when a brain.bin is in the working folder (the repository root holds one
    /// in development checkouts), another file replaces it only when it loads, and a missing or
    /// broken file keeps it; without one, a broken or missing file means the classical evaluation.
    #[test]
    fn evalfile_embedded_network_and_fallbacks() {
        let dir = std::env::temp_dir().join(format!("rusty_evalfile_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (pa, pb) = (dir.join("a.bin"), dir.join("b.bin"));
        NeuralNet::new_random().save(&pa.to_string_lossy()).unwrap();
        let mut other = NeuralNet::new_random(); // new_random is seeded: change one weight
        other.tensors_mut()[0][0] += 0.25;
        other.save(&pb.to_string_lossy()).unwrap();
        // compared as stored: what the engine reads back from each file
        let (a, b) = (NeuralNet::load(&pa.to_string_lossy()).unwrap(), NeuralNet::load(&pb.to_string_lossy()).unwrap());
        assert!(a.tensors() != b.tensors());
        let embedded = fs::read(&pa).unwrap();
        let broken = dir.join("broken.bin");
        fs::write(&broken, b"not a network").unwrap();
        let (pb, broken, missing) = (pb.to_string_lossy().to_string(), broken.to_string_lossy().to_string(), dir.join("missing.bin").to_string_lossy().to_string());
        let net = |file: &str, emb: &[u8]| load_evaluator_from(file, emb).0.map(|n| n.tensors().map(|t| t.clone()));
        let (ta, tb) = (Some(a.tensors().map(|t| t.clone())), Some(b.tensors().map(|t| t.clone())));
        assert!(net(DEFAULT_EVAL_FILE, &embedded) == ta, "default name: the embedded network");
        assert!(net(&pb, &embedded) == tb, "another valid file replaces it");
        assert!(net(&broken, &embedded) == ta, "a broken file keeps the embedded network");
        assert!(net(&missing, &embedded) == ta, "a missing file keeps the embedded network");
        assert!(net(&pb, &[]) == tb, "without an embedded network the file is loaded");
        assert!(net(&broken, &[]).is_none() && net(&missing, &[]).is_none(), "without one, a broken or missing file is classical");
        let _ = fs::remove_dir_all(&dir);
    }

    /// #14: a new EvalFile drops the static evals the old network left in the hash table, so the
    /// first search after the switch visits the same nodes as in a newly started engine.
    #[test]
    fn evalfile_drops_the_old_evals_in_the_hash() {
        let missing = std::env::temp_dir().join(format!("rusty_no_such_net_{}.bin", std::process::id()));
        let set_net = |e: &mut Engine| e.handle(&["setoption", "name", "EvalFile", "value", &missing.to_string_lossy()]);
        let search = |e: &mut Engine| {
            e.handle(&["go", "depth", "8"]);
            e.controller.last_nodes() // waits for the search to finish
        };
        let hash_is_empty = |e: &Engine| (0..e.tt.len()).all(|i| e.tt.cluster_data(i).iter().all(|&d| d == 0));
        let mut engine = Engine::new(1, false);
        engine.handle(&["setoption", "name", "Hash", "value", "1"]);
        set_net(&mut engine);
        let fresh = search(&mut engine);
        assert!(fresh > 0 && !hash_is_empty(&engine), "the search fills the hash table");
        set_net(&mut engine);
        assert!(hash_is_empty(&engine), "no evals of the old network are left");
        assert_eq!(search(&mut engine), fresh);
    }

    #[test]
    fn incremental_accumulator_matches_refresh() {
        let q = QuantizedNet::from_f32(&NeuralNet::new_random());
        for fen in PERFT_SUITE.iter().map(|p| p.0).chain(CHESS960_SUITE.iter().map(|p| p.0)) {
            let boards = random_walk(fen, 40, 99);
            let mut finny = FinnyTable::new();
            let mut acc = Accumulator::EMPTY;
            finny.refresh_full(&q, &mut acc, &boards[0]);
            for w in boards.windows(2) {
                let m = w[0].gen_legal().as_slice().iter().copied().find(|&m| {
                    let mut c = w[0];
                    c.make_move(m);
                    c.h == w[1].h
                }).unwrap();
                let mut next = Accumulator::EMPTY;
                update_accumulator(&q, &mut finny, &mut next, &acc, &w[0], m, &w[1]);
                let mut fresh = Accumulator::EMPTY;
                FinnyTable::new().refresh_full(&q, &mut fresh, &w[1]);
                assert!(next.v[0].0 == fresh.v[0].0 && next.v[1].0 == fresh.v[1].0 && next.psqt == fresh.psqt, "{}", w[1].to_fen());
                acc = next;
            }
        }
    }

    #[test]
    fn qat_forward_matches_quantized_inference() {
        let mut net = NeuralNet::new_random();
        net.l3_w.iter_mut().for_each(|w| *w *= 3.0);
        let q = QuantizedNet::from_f32(&net);
        let qc = QCache::new(&net);
        let mut f = Forward::new();
        let mut worst = 0;
        for (fen, _, _) in PERFT_SUITE {
            for b in random_walk(fen, 30, 5) {
                let s = PosRec::from_board(&b, 0, 0.5).to_sample(0.5, &net.arch).unwrap();
                qat_forward(&qc, &s, &mut f);
                let float_cp = (f.z * EVAL_SCALE) as i32;
                let mut acc = Accumulator::EMPTY;
                FinnyTable::new().refresh_full(&q, &mut acc, &b);
                let int_cp = nnue_eval(&q, &acc, &b);
                worst = worst.max((float_cp - int_cp).abs());
                // Fake quantisation makes QAT integer-exact up to the final f32 -> cp truncation.
                assert!((float_cp - int_cp).abs() <= 1, "float {} vs int {} at {}", float_cp, int_cp, b.to_fen());
            }
        }
        println!("worst QAT/int deviation: {} cp", worst);
    }

    #[test]
    fn fused_accumulator_update_matches_manual() {
        let q = QuantizedNet::from_f32(&NeuralNet::new_random());
        let src = q.ft_b;
        let mut fused = AccVec::ZERO;
        q.update_copy(&mut fused, &src, &[10, 700], &[5, 24_000]);
        let mut manual = src;
        for (i, v) in manual.0.iter_mut().enumerate() {
            let r = |f: usize| q.ft_w[f * HIDDEN_SIZE + i];
            *v = v.wrapping_add(r(10)).wrapping_add(r(700)).wrapping_sub(r(5)).wrapping_sub(r(24_000));
        }
        assert_eq!(fused.0, manual.0);
        let mut inplace = src;
        q.update_in_place(&mut inplace, &[10, 700], &[5, 24_000]);
        assert_eq!(inplace.0, manual.0);
    }

    #[test]
    fn pairwise_and_dot_kernels_match_scalar() {
        let mut acc = AccVec::ZERO;
        let mut s = 3u64;
        for v in acc.0.iter_mut() {
            *v = (xorshift(&mut s) % 400) as i16 - 60;
        }
        let mut out = [0u8; PAIR_SIZE];
        QuantizedNet::pairwise(&acc, &mut out);
        for i in 0..PAIR_SIZE {
            let (x, y) = (i32::from(acc.0[i]).clamp(0, 255), i32::from(acc.0[i + PAIR_SIZE]).clamp(0, 255));
            assert_eq!(i32::from(out[i]), (x * y) >> 9);
        }
        let w: Vec<i8> = (0..PAIR_SIZE).map(|_| (xorshift(&mut s) % 255) as i8).collect();
        let expect: i32 = out.iter().zip(&w).map(|(&a, &b)| i32::from(a) * i32::from(b)).sum();
        assert_eq!(QuantizedNet::dot_u8_i8(&out, &w), expect);
    }

    #[test]
    fn data_v3_and_v2_roundtrip() {
        // 2.0 feature layout (16 buckets) used to build a v2 record.
        const OLD_MAP: [usize; 64] = [
            0, 1, 2, 3, 3, 2, 1, 0, 4, 5, 6, 7, 7, 6, 5, 4, 8, 8, 9, 9, 9, 9, 8, 8, 10, 10, 11, 11, 11, 11, 10, 10,
            12, 12, 13, 13, 13, 13, 12, 12, 12, 12, 13, 13, 13, 13, 12, 12, 14, 14, 15, 15, 15, 15, 14, 14, 14, 14, 15, 15, 15, 15, 14, 14,
        ];
        let old_feature = |persp: usize, ksq: usize, p: usize, sq: usize| {
            let (k, mut s) = if persp == WHITE { (ksq, sq) } else { (ksq ^ 56, sq ^ 56) };
            if k & 7 >= 4 {
                s ^= 7;
            }
            OLD_MAP[k] * 768 + usize::from(p / 6 != persp) * 384 + (p % 6) * 64 + s
        };
        let sorted = |s: &TrainSample| {
            let n = s.count as usize;
            let mut a = s.us[..n].to_vec();
            let mut b = s.them[..n].to_vec();
            a.sort_unstable();
            b.sort_unstable();
            (a, b)
        };
        for b in random_walk(KIWIPETE, 40, 11) {
            let rec = PosRec::from_board(&b, -123, 1.0);
            let mut buf = Vec::new();
            rec.encode(&mut buf);
            assert_eq!(buf.len(), V3_RECORD);
            let back = PosRec::decode_v3(&buf).unwrap();
            let direct = rec.to_sample(0.5, &NetArch::default()).unwrap();
            assert_eq!(sorted(&back.to_sample(0.5, &NetArch::default()).unwrap()), sorted(&direct));

            let mut v2 = vec![0u8; V2_RECORD];
            let (stm, mut occ, mut n) = (b.stm, b.occ[2], 0);
            while occ != 0 {
                let sq = pop_lsb(&mut occ);
                let f = old_feature(stm, b.king_sq(stm), b.mailbox[sq] as usize, sq) as u16;
                v2[2 * n..2 * n + 2].copy_from_slice(&f.to_le_bytes());
                n += 1;
            }
            v2[128] = n as u8;
            v2[130] = 2;
            v2[132..134].copy_from_slice(&(-123i16).to_le_bytes());
            let from_v2 = PosRec::decode_v2(&v2, false).unwrap().to_sample(0.5, &NetArch::default()).unwrap();
            assert_eq!(sorted(&from_v2), sorted(&direct), "v2 reconstruction at {}", b.to_fen());
            // v2 records carry no 50-move clock, so they match a v3 record with halfmoves 0.
            let no_clock = PosRec { halfmoves: 0, ..rec }.to_sample(0.5, &NetArch::default()).unwrap();
            assert!((from_v2.target - no_clock.target).abs() < 1e-6);
            assert_eq!(back.halfmoves, rec.halfmoves);
        }
    }

    #[test]
    fn tt_score_roundtrip_and_packing() {
        let tt = TranspositionTable::new(1);
        for &(score, ply) in &[(MATE - 7, 5usize), (-MATE + 9, 7), (TB_WIN - 3, 2), (123, 40), (-EVAL_MAX, 1)] {
            let key = 0xDEAD_BEEF_0000_0000u64 ^ (score as u64) ^ ply as u64;
            tt.store(key, 9, ply, score, -321, Bound::Exact, 0x8123, PvFlags { node: true, sticky: true });
            let hit = tt.probe(key, ply).expect("entry present");
            assert_eq!((hit.score, hit.eval, hit.depth, hit.bound, hit.mv), (score, -321, 9, Bound::Exact, 0x8123));
        }
    }

    #[test]
    fn misc_helpers() {
        assert_eq!(format_score(MATE - 1), "mate 1");
        assert_eq!(format_score(-MATE + 2), "mate -1");
        assert!(is_threefold(&[1, 2, 3, 4, 1, 2, 3, 4, 1], 8));
        assert!(!is_threefold(&[1, 2, 3, 4, 1, 2, 3, 4, 1], 7));
        assert!(Board::from_fen("8/8/8/4k3/8/8/8/4K1N1 w - - 0 1").unwrap().insufficient_material());
        assert!(!Board::from_fen("8/8/8/4k3/8/8/8/4KNN1 w - - 0 1").unwrap().insufficient_material());
        let b = Board::startpos();
        assert!(b.see_ge(b.parse_uci("e2e4").unwrap(), 0));
    }

    #[test]
    fn move_picker_yields_every_legal_move_once() {
        let mut ctx = SearchContext::new();
        for (fen, _, _) in PERFT_SUITE {
            for (k, b) in random_walk(fen, 30, 41).into_iter().enumerate() {
                let legal = b.gen_legal();
                if legal.len == 0 {
                    continue;
                }
                ctx.begin_search(&b, &[b.h.key]);
                let pick = |i: usize| legal.mv[(i * 7 + k) % legal.len];
                // TT move / killers / counter drawn from real moves plus deliberate garbage.
                let tt = if k % 3 == 0 { Mv(0x0FFF) } else { pick(0) };
                let mut picker = MovePicker::new(0, tt, [pick(1), pick(2)], pick(3), 64, Mv::NONE);
                let (checkers, pinned) = (b.checkers(), b.pinned());
                let mut seen = std::collections::HashSet::new();
                while let Some(m) = picker.next(&mut ctx) {
                    assert!(seen.insert(m.0), "duplicate {} in {}", m.to_uci(), b.to_fen());
                    assert!(b.is_pseudo_legal(m), "non-pseudo-legal {} in {}", m.to_uci(), b.to_fen());
                    let _ = (checkers, pinned);
                }
                let expected: std::collections::HashSet<u16> = legal.as_slice().iter().map(|m| m.0).collect();
                let got_legal: std::collections::HashSet<u16> =
                    seen.iter().copied().filter(|&r| b.is_legal(Mv(r), checkers, pinned)).collect();
                assert_eq!(got_legal, expected, "{}", b.to_fen());
            }
        }
    }

    #[test]
    fn search_stack_accumulators_match_refresh() {
        let q = QuantizedNet::from_f32(&NeuralNet::new_random());
        let mut ctx = SearchContext::new();
        let mut s = 1234u64;
        for (fen, _, _) in PERFT_SUITE {
            let root = Board::from_fen(fen).unwrap();
            ctx.begin_search(&root, &[root.h.key]);
            let mut a = Accumulator::EMPTY;
            ctx.finny.refresh_full(&q, &mut a, &root);
            ctx.acc[0] = a;
            let mut ply = 0;
            while ply < 60 {
                let legal = ctx.board.gen_legal();
                if legal.len == 0 {
                    break;
                }
                let null = !ctx.board.in_check() && xorshift(&mut s).is_multiple_of(9);
                let m = if null { Mv::NONE } else { legal.mv[(xorshift(&mut s) % legal.len as u64) as usize] };
                ctx.do_move(ply, m, None);
                ply += 1;
                if xorshift(&mut s).is_multiple_of(3) {
                    ctx.ensure_accumulator(ply, &q); // exercises multi-ply lazy replay
                    let mut fresh = Accumulator::EMPTY;
                    FinnyTable::new().refresh_full(&q, &mut fresh, &ctx.board);
                    let got = &ctx.acc[ply];
                    assert!(got.v[0].0 == fresh.v[0].0 && got.v[1].0 == fresh.v[1].0 && got.psqt == fresh.psqt, "ply {} {}", ply, ctx.board.to_fen());
                }
            }
            while ply > 0 {
                ply -= 1;
                ctx.undo_move(ply);
            }
            assert!(ctx.board.h == root.h && ctx.board.pieces == root.pieces && ctx.board.mailbox == root.mailbox);
            assert!(ctx.board.castling == root.castling && ctx.board.ep == root.ep && ctx.board.halfmoves == root.halfmoves);
        }
    }

    #[test]
    fn search_restores_root_and_finds_mate() {
        let tt = Arc::new(TranspositionTable::new(8));
        let q = Arc::new(QuantizedNet::from_f32(&NeuralNet::new_random()));
        for eval in [Evaluator::Classical(Arc::new(ClassicalParams::load_or_default("__none__").0)), Evaluator::Nnue(q)] {
            let sh = SharedState::new(Arc::clone(&tt), eval, None, Arc::new(SearchSignals::new(false)), Tunables::defaults());
            let mut ctx = SearchContext::new();
            let limits = SearchLimits { print_info: false, ..SearchLimits::depth(7) };
            for fen in BENCH_FENS {
                let root = Board::from_fen(fen).unwrap();
                let moves = root.gen_legal().as_slice().to_vec();
                let r = Searcher::new(&sh, &mut ctx, &limits, 0).iterate(&root, &[root.h.key], &moves);
                assert!(r.best.is_some_and(|m| moves.contains(&m)), "{}", fen);
                assert!(ctx.board.h == root.h && ctx.board.pieces == root.pieces, "root not restored for {}", fen);
            }
            let mate = Board::from_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1").unwrap();
            let r = Searcher::new(&sh, &mut ctx, &limits, 0).iterate(&mate, &[mate.h.key], mate.gen_legal().as_slice());
            assert_eq!(r.best.map(|m| m.to_uci()), Some("d1d8".to_string()));
            assert_eq!(r.score, MATE - 1);
            tt.clear();
        }
    }

    #[test]
    fn dense_layer_matches_scalar() {
        // Every input width the network has (L1, and L2 with one or two activations), all groups live.
        let mut s = 77u64;
        for n_in in [L1_IN, L2_SIZE, 2 * L2_SIZE] {
            let x: Vec<u8> = (0..n_in).map(|_| (xorshift(&mut s) % 128) as u8).collect();
            let w: Vec<i8> = (0..n_in * 32).map(|_| (xorshift(&mut s) % 255) as i64 as i8).map(|v| v.max(-127)).collect();
            let bias: Vec<i32> = (0..32).map(|_| (xorshift(&mut s) % 20_000) as i32 - 10_000).collect();
            let all: Vec<u16> = (0..n_in as u16 / 4).collect();
            let (mut out, mut dense) = ([0u8; 32], [0u8; 32]);
            QuantizedNet::layer32(&x, &all, &group_layout(&w, 1, n_in), &bias, &mut out);
            forward_hidden_scalar(&x, &w, &bias, &mut dense);
            assert_eq!(out, dense);
            for j in 0..32 {
                let v: i32 = bias[j] + (0..n_in).map(|i| i32::from(x[i]) * i32::from(w[j * n_in + i])).sum::<i32>();
                assert_eq!(i32::from(out[j]), (v >> DENSE_SHIFT).clamp(0, QH), "row {}", j);
            }
        }
        assert!(ALL_GROUPS.iter().enumerate().all(|(i, &g)| usize::from(g) == i));
    }

    #[test]
    fn trainer_kernels_match_scalar() {
        let mut s = 5u64;
        let mut r = |m: u64| (xorshift(&mut s) % m) as f32;
        let a: Vec<f32> = (0..L1_IN).map(|_| r(128)).collect();
        let b: Vec<f32> = (0..L1_IN).map(|_| r(255) - 127.0).collect();
        let exact: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert_eq!(dot_f32(&a, &b), exact, "integer-valued dot products must be exact");
        assert_eq!(dot_l1(&a, &b), f64::from(exact));

        // Integer row accumulation (the trainer's FT pass) against a plain i32 reference.
        let mut acc = [0i32; HIDDEN_SIZE];
        let row16: Vec<i16> = (0..HIDDEN_SIZE).map(|i| ((i as i32 * 37) % 900 - 450) as i16).collect();
        let row8: Vec<i8> = (0..HIDDEN_SIZE).map(|i| ((i * 53) % 255) as i32 as i8).collect();
        acc_i16(&mut acc, &row16);
        acc_i8(&mut acc, &row8);
        for i in 0..HIDDEN_SIZE {
            assert_eq!(acc[i], i32::from(row16[i]) + i32::from(row8[i]));
        }
        let mut c = [0f32; HIDDEN_SIZE];
        let mut pre = [0i32; HIDDEN_SIZE];
        for i in 0..HIDDEN_SIZE {
            pre[i] = (r(600) as i32) - 200;
            c[i] = pre[i].clamp(0, QA) as f32;
        }
        let mut x = [0f32; PAIR_SIZE];
        pairwise_f32(&c, &mut x);
        for i in 0..PAIR_SIZE {
            assert_eq!(x[i] as i32, (c[i] as i32 * c[i + PAIR_SIZE] as i32) >> PAIR_SHIFT);
        }
        let gx: Vec<f32> = (0..PAIR_SIZE).map(|_| r(1000) / 500.0 - 1.0).collect();
        let mut d = [0f32; HIDDEN_SIZE];
        pairwise_backward(&pre, &c, &gx, &mut d);
        for i in 0..PAIR_SIZE {
            let (ia, ib) = (i, i + PAIR_SIZE);
            let live = |v: i32| v > 0 && v < QA;
            let ea = if live(pre[ia]) { gx[i] / QA as f32 * c[ib] } else { 0.0 };
            let eb = if live(pre[ib]) { gx[i] / QA as f32 * c[ia] } else { 0.0 };
            assert!((d[ia] - ea).abs() <= 1e-6 && (d[ib] - eb).abs() <= 1e-6);
        }

        let n = 37; // exercises the vector body and the scalar tail
        let g: Vec<f32> = (0..n).map(|_| r(2000) / 1000.0 - 1.0).collect();
        let (mut w1, mut m1, mut v1) = (vec![0.3f32; n], vec![0.01f32; n], vec![0.002f32; n]);
        let (mut w2, mut m2, mut v2) = (w1.clone(), m1.clone(), v1.clone());
        adam_update(&mut w1, &mut m1, &mut v1, &g, 0.5, 1e-3, (0.1, 0.01), 1.0, 1e-4);
        for i in 0..n {
            let gi = g[i] * 0.5;
            m2[i] = ADAM_BETA1 * m2[i] + (1.0 - ADAM_BETA1) * gi;
            v2[i] = ADAM_BETA2 * v2[i] + (1.0 - ADAM_BETA2) * gi * gi;
            let step = 1e-3 * (m2[i] / 0.1) / ((v2[i] / 0.01).sqrt() + ADAM_EPS);
            w2[i] = (w2[i] * (1.0 - 1e-3 * 1e-4) - step).clamp(-1.0, 1.0);
            assert!((w1[i] - w2[i]).abs() < 1e-6 && (m1[i] - m2[i]).abs() < 1e-7 && (v1[i] - v2[i]).abs() < 1e-7);
        }
    }

    #[test]
    fn net_file_validation() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("rnnue_test_{}.bin", std::process::id()));
        let p = path.to_str().unwrap();
        let net = NeuralNet::new_random();
        net.save(p).unwrap();
        let back = NeuralNet::load(p).unwrap();
        assert!(back.l3_w == net.l3_w && back.ft_b == net.ft_b);
        let mut bytes = fs::read(p).unwrap();
        bytes.truncate(bytes.len() - 4);
        fs::write(p, &bytes).unwrap();
        assert!(NeuralNet::load(p).is_err(), "truncated payload must be rejected");
        net.save(p).unwrap();
        let mut bytes = fs::read(p).unwrap();
        let last = bytes.len() - 4;
        bytes[last..].copy_from_slice(&f32::NAN.to_le_bytes());
        fs::write(p, &bytes).unwrap();
        assert!(NeuralNet::load(p).is_err(), "NaN weights must be rejected");
        bytes[last..].copy_from_slice(&0f32.to_le_bytes());
        bytes[8] = 2; // version field
        fs::write(p, &bytes).unwrap();
        assert!(NeuralNet::load(p).is_err(), "wrong version must be rejected");
        bytes[..8].copy_from_slice(b"NOTANNUE");
        fs::write(p, &bytes).unwrap();
        assert!(NeuralNet::load(p).is_err(), "bad magic must be rejected");
        let _ = fs::remove_file(p);
    }

    #[test]
    fn psqt_update_matches_scalar() {
        let q = QuantizedNet::from_f32(&NeuralNet::new_random());
        let src: [i32; MAX_BUCKETS] = std::array::from_fn(|i| (i as i32 - 8) * 3);
        let (adds, subs) = ([3usize, 24_575], [0usize, 12_345]);
        let mut got = [0i32; MAX_BUCKETS];
        q.psqt_update(&mut got, &src, &adds, &subs);
        for k in 0..MAX_BUCKETS {
            let r = |f: usize| q.psqt[f * MAX_BUCKETS + k];
            assert_eq!(got[k], src[k] + r(3) + r(24_575) - r(0) - r(12_345));
        }
        for f in [0, 1, INPUT_SIZE - 1] {
            q.prefetch_feature(f); // must be a no-op semantically
        }
    }

    #[test]
    fn tt_mate_and_tb_scores_at_extreme_plies() {
        for ply in [0usize, 1, 17, MAX_PLY - 2, MAX_PLY - 1] {
            for score in [MATE - ply as i32, -MATE + ply as i32, TB_WIN - ply as i32, -TB_WIN + ply as i32, EVAL_MAX, -EVAL_MAX, 0] {
                let stored = score_to_tt(score, ply);
                assert!(stored.abs() <= MATE && i32::from(stored as i16) == stored, "{} at ply {}", score, ply);
                assert_eq!(score_from_tt(stored, ply), score);
                // Same entry read at another ply keeps the distance-to-mate from the node.
                let other = (ply + 5).min(MAX_PLY - 1);
                let moved = score_from_tt(stored, other);
                if score.abs() >= TB_WIN_IN_MAX {
                    assert_eq!(moved.abs(), score.abs() - (other - ply) as i32);
                    assert!(moved.abs() >= TB_WIN_IN_MAX);
                } else {
                    assert_eq!(moved, score);
                }
            }
        }
        // Classes never overlap: the worst mate is above the best TB win, which is above EVAL_MAX.
        assert!(MATE - MAX_PLY as i32 > TB_WIN && TB_WIN - MAX_PLY as i32 > EVAL_MAX);
    }

    #[test]
    fn repetition_two_fold_in_tree_three_fold_in_history() {
        let mut ctx = SearchContext::new();
        let root = Board::startpos();
        let (x, y, z) = (11u64, 22u64, root.h.key);
        // Game: x y x y z(root). Search: ply1 = y', ply2 = x.
        ctx.begin_search(&root, &[x, y, x, y, z]);
        ctx.set_key(0, z);
        ctx.set_key(1, 33);
        assert!(ctx.is_repetition(2, x, 50), "third occurrence through game history");
        assert!(!ctx.is_repetition(2, x, 3), "halfmove clock bounds the scan");
        ctx.null_floor[2] = ctx.root_idx + 1;
        assert!(!ctx.is_repetition(2, x, 50), "never scan across a null move");
        ctx.null_floor[2] = 0;
        // Only one earlier occurrence, in game history: not yet a draw.
        ctx.begin_search(&root, &[x, y, z]);
        ctx.set_key(0, z);
        ctx.set_key(1, 33);
        assert!(!ctx.is_repetition(2, x, 50));
        // One earlier occurrence inside the tree: 2-fold is enough.
        ctx.set_key(2, 44);
        ctx.set_key(3, 55);
        assert!(ctx.is_repetition(4, 44, 50));
    }

    #[test]
    fn fifty_move_rule_and_mate_precedence() {
        let tt = Arc::new(TranspositionTable::new(4));
        let sh = SharedState::new(
            Arc::clone(&tt),
            Evaluator::Classical(Arc::new(ClassicalParams::load_or_default("__none__").0)),
            None,
            Arc::new(SearchSignals::new(false)),
            Tunables::defaults(),
        );
        let mut ctx = SearchContext::new();
        let limits = SearchLimits { print_info: false, ..SearchLimits::depth(6) };
        let mut run = |fen: &str| {
            tt.clear();
            let b = Board::from_fen(fen).unwrap();
            Searcher::new(&sh, &mut ctx, &limits, 0).iterate(&b, &[b.h.key], b.gen_legal().as_slice())
        };
        // Mate delivered on the 100th half-move is still mate.
        let r = run("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 99 60");
        assert_eq!((r.best.map(|m| m.to_uci()), r.score), (Some("d1d8".to_string()), MATE - 1));
        // KQ vs K with the clock at 99: every move ends the game as a draw (+- the jitter).
        let jitter = SearchParams::default().draw_jitter;
        assert!(run("8/8/8/4k3/8/8/2Q5/4K3 w - - 99 80").score.abs() <= jitter);
        // Terminal nodes searched directly: stalemate is 0, checkmate is -MATE + ply, and a
        // checkmate with the clock at 100 is still a loss.
        for (fen, expected) in [
            ("k7/8/1Q6/8/8/8/8/7K b - - 0 1", 0),
            ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", -MATE),
            ("7k/6Q1/6K1/8/8/8/8/8 b - - 100 90", -MATE),
            ("k7/8/1Q6/8/8/8/8/7K b - - 100 90", 0),
        ] {
            let b = Board::from_fen(fen).unwrap();
            ctx.begin_search(&b, &[b.h.key]);
            let v = Searcher::new(&sh, &mut ctx, &limits, 0).alphabeta(3, 0, -INF, INF, false, Mv::NONE);
            // A 50-move draw carries the draw jitter; stalemate and mate are exact.
            let tol = if expected == 0 && b.halfmoves >= 100 { jitter } else { 0 };
            assert!((v - expected).abs() <= tol, "{} {}", fen, v);
        }
    }

    #[test]
    fn age_and_clear_cover_every_table() {
        let mut ctx = SearchContext::new();
        ctx.butterfly[1][0][1][2][3] = 1000;
        ctx.low_ply[2][8][9] = 900;
        ctx.cont_corr[1][5][17] = 700;
        ctx.cap_hist[4][5][1][1] = -800;
        ctx.pawn_hist[3][2][9] = 1200;
        ctx.cont_corr2[0][4][4] = 900;
        ctx.tt_move_hist = 1000;
        ctx.cont_hist[6 * 64 + 7][2][9] = 600;
        ctx.counter[3][4] = Mv(77);
        ctx.killers[5] = [Mv(1), Mv(2)];
        for t in ctx.corr_tables_mut() {
            t[1][42] = 400;
        }
        ctx.age_histories();
        assert_eq!((ctx.butterfly[1][0][1][2][3], ctx.cap_hist[4][5][1][1], ctx.cont_hist[6 * 64 + 7][2][9]), (500, -400, 300));
        assert_eq!((ctx.low_ply[2][8][9], ctx.cont_corr[1][5][17]), (450, 350));
        assert_eq!((ctx.pawn_hist[3][2][9], ctx.cont_corr2[0][4][4], ctx.tt_move_hist), (600, 450, 500));
        assert!(ctx.counter[3][4].is_none() && ctx.killers[5] == [Mv::NONE; 2]);
        assert!(ctx.corr_tables_mut().iter().all(|t| t[1][42] == 200));
        ctx.clear();
        assert_eq!((ctx.butterfly[1][0][1][2][3], ctx.cap_hist[4][5][1][1], ctx.cont_hist[6 * 64 + 7][2][9]), (0, 0, 0));
        assert_eq!((ctx.low_ply[2][8][9], ctx.cont_corr[1][5][17]), (0, 0));
        assert_eq!((ctx.pawn_hist[3][2][9], ctx.cont_corr2[0][4][4], ctx.tt_move_hist), (0, 0, 0));
        assert!(ctx.corr_tables_mut().iter().all(|t| t[1][42] == 0));
    }

    // ---------------- RustyNNUE 6.0 additions ----------------

    /// Colour-mirrored FEN: ranks flipped, piece colours and side to move swapped.
    fn mirror_fen(fen: &str) -> String {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        let swap = |c: char| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() };
        let board: Vec<String> = parts[0].split('/').rev().map(|r| r.chars().map(swap).collect()).collect();
        let stm = if parts[1] == "w" { "b" } else { "w" };
        let castling: String = if parts[2] == "-" {
            "-".to_string()
        } else {
            let sw: String = parts[2].chars().map(swap).collect();
            "KQkq".chars().filter(|c| sw.contains(*c)).collect()
        };
        let ep = if parts[3] == "-" {
            "-".to_string()
        } else {
            let f = &parts[3][..1];
            format!("{}{}", f, if &parts[3][1..] == "3" { "6" } else { "3" })
        };
        format!("{} {} {} {} {} {}", board.join("/"), stm, castling, ep, parts.get(4).unwrap_or(&"0"), parts.get(5).unwrap_or(&"1"))
    }

    fn classical() -> Evaluator {
        Evaluator::Classical(Arc::new(ClassicalParams::load_or_default("__none__").0))
    }

    #[test]
    fn wide_ft_kernels_match_scalar_and_never_overflow() {
        let width = if cfg!(feature = "net512") {
            512
        } else if cfg!(feature = "net768") {
            768
        } else if cfg!(feature = "net1536") {
            1536
        } else {
            1024
        };
        assert_eq!((HIDDEN_SIZE, PAIR_SIZE, L1_IN), (width, width / 2, width));
        assert_eq!(std::mem::align_of::<AccVec>(), 64);
        let mut net = NeuralNet::new_random();
        // Worst case for i16: every weight at the quantisation limit with the same sign.
        net.ft_w.iter_mut().for_each(|w| *w = 10.0);
        net.ft_b.iter_mut().for_each(|w| *w = 10.0);
        let q = QuantizedNet::from_f32(&net);
        let feats: Vec<usize> = (0..MAX_ACTIVE).map(|i| i * 701 % INPUT_SIZE).collect();
        let mut acc = q.ft_b;
        q.update_in_place(&mut acc, &feats, &[]);
        for (i, &v) in acc.0.iter().enumerate() {
            let exact: i32 = i32::from(q.ft_b.0[i]) + feats.iter().map(|&f| i32::from(q.ft_w[f * HIDDEN_SIZE + i])).sum::<i32>();
            assert_eq!(i32::from(v), exact, "lane {} overflowed", i);
            assert!(exact <= i32::from(i16::MAX));
        }
        // Random mixed-sign updates: AVX2 / scalar kernel vs. a plain i32 reference.
        let q = QuantizedNet::from_f32(&NeuralNet::new_random());
        let mut s = 99u64;
        for _ in 0..20 {
            let adds: Vec<usize> = (0..2).map(|_| (xorshift(&mut s) % INPUT_SIZE as u64) as usize).collect();
            let subs: Vec<usize> = (0..2).map(|_| (xorshift(&mut s) % INPUT_SIZE as u64) as usize).collect();
            let mut out = AccVec::ZERO;
            q.update_copy(&mut out, &q.ft_b, &adds, &subs);
            for i in 0..HIDDEN_SIZE {
                let r = |f: usize| i32::from(q.ft_w[f * HIDDEN_SIZE + i]);
                let e = i32::from(q.ft_b.0[i]) + r(adds[0]) + r(adds[1]) - r(subs[0]) - r(subs[1]);
                assert_eq!(i32::from(out.0[i]), e);
            }
        }
    }

    #[test]
    fn wide_net_inference_matches_qat_on_more_positions() {
        let net = NeuralNet::new_random();
        let q = QuantizedNet::from_f32(&net);
        let qc = QCache::new(&net);
        let mut f = Forward::new();
        for b in random_walk(KIWIPETE, 60, 1234) {
            let s = PosRec::from_board(&b, 0, 0.5).to_sample(0.5, &net.arch).unwrap();
            qat_forward(&qc, &s, &mut f);
            let mut acc = Accumulator::EMPTY;
            FinnyTable::new().refresh_full(&q, &mut acc, &b);
            let bucket = output_bucket_for(&b, q.arch.scheme);
            let int = q.evaluate(&acc, b.stm, bucket);
            let float = (f.z * EVAL_SCALE) as i32;
            assert!((float - int).abs() <= 1, "{} vs {}", float, int);
        }
    }

    #[test]
    fn spsa_registry_parsing_and_format() {
        let mut p = SearchParams::default();
        assert!(apply_param_option(&mut p, "rfp_mult", "90").unwrap());
        assert_eq!(p.rfp_mult, 90);
        assert!(apply_param_option(&mut p, "RFP_MULT", "1000").unwrap(), "names are case-insensitive");
        assert_eq!(p.rfp_mult, 130, "values clamp to max");
        assert!(apply_param_option(&mut p, "lmr_div", "231.6").unwrap());
        assert_eq!(p.lmr_div, 232, "fractional SPSA values round");
        assert!(!apply_param_option(&mut p, "Hash", "64").unwrap(), "non-tunables fall through");
        assert!(apply_param_option(&mut p, "rfp_mult", "abc").is_err());
        let lines = spsa_listing(&SearchParams::default(), "all").unwrap();
        let tunable: Vec<&ParamDesc> = PARAM_TABLE.iter().filter(|d| param_group(d.name) != Some("toggle")).collect();
        assert_eq!(lines.len(), tunable.len());
        for (l, d) in lines.iter().zip(tunable) {
            assert_eq!(*l, format!("{}, int, {}, {}, {}, {}, 0.002", d.name, d.default, d.min, d.max, d.step));
        }
        assert!(tunable_option_lines(&SearchParams::default())[0].starts_with("option name asp_min_depth type spin default 4 min 2 max 8"));
        // The LMR table (1/1024 ply) follows the historical formula 0.75 + ln d ln m / 2.25;
        // with lmr_int it is that formula's whole plies.
        let old = SearchParams { lmr_base: 75, lmr_div: 225, ..SearchParams::default() };
        let t = Tunables::new(old);
        let ti = Tunables::new(SearchParams { lmr_int: 1, ..old });
        for (d, m) in [(3usize, 4usize), (8, 20), (20, 40), (63, 63)] {
            let f = 0.75 + (d as f64).ln() * (m as f64).ln() / 2.25;
            assert_eq!(t.lmr[d][m], (f * 1024.0) as i32, "d {} m {}", d, m);
            assert_eq!(ti.lmr[d][m], (f as i32) * 1024, "d {} m {}", d, m);
        }
        // Train argument parsing keeps the 6.3 positional form and adds key=value options.
        let tc = |t: &[&str]| TrainConfig::parse(t).unwrap();
        let a = tc(&["train", "12", "0.5", "fresh"]);
        assert!((a.epochs, a.lambda, a.fresh, a.lr) == (12, 0.5, true, None));
        let a = tc(&["train", "3", "0.7", "resume", "2e-4"]);
        assert!((a.epochs, a.lambda, a.fresh, a.lr) == (3, 0.7, false, Some(2e-4)));
        let a = tc(&["train"]);
        assert!((a.epochs, a.lambda, a.fresh, a.lr, a.lambda_end) == (12, 0.5, false, None, 0.5));
        assert_eq!(tc(&["train", "8", "0.4", "fresh", "buckets=pp"]).arch.scheme, BucketScheme::PhasePawns);
        assert_eq!(tc(&["train", "8", "0.4", "buckets=pcq", "threats=1", "act=dual"]).arch, NetArch { threats: true, pawns: false, act: Activation::Dual, scheme: BucketScheme::PieceCountQueen, tdrop: 0, xw: 0 });
        assert!(TrainConfig::parse(&["train", "8", "0.4", "buckets=xx"]).is_err());
        assert!(TrainConfig::parse(&["train", "8", "0.4", "nonsense=1"]).is_err());
        let full = tc(&["train", "4", "0.9", "fresh", "lambda_end=0.6", "batch=8192", "sched=step", "step_every=2", "step_gamma=0.5", "clip=2", "wd_x=0.001", "decay=0.8", "score_cap=2500", "skip_check=1", "min_ply=8", "val=1000", "threats=1", "pawns=1"]);
        assert_eq!((full.lambda_end, full.batch, full.sched, full.clip, full.decay), (0.6, 8192, LrSchedule::Step { every: 2, gamma: 0.5 }, 2.0, 0.800000011920929));
        assert!(full.filter.skip_check && full.filter.score_cap == 2500 && full.filter.min_ply == 8 && full.val == 1000);
        // Checkpoints store the config as arguments: the round trip is exact.
        let args = full.to_args();
        let back = TrainConfig::parse(&args.iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
        assert_eq!(back, full);
        assert!(tc(&["train", "continue"]).cont);
        for (v, n) in [("full", 0u8), ("half", 1), ("quarter", 2)] {
            let xw = format!("xw={}", v);
            let opts = ["train", "3", "0.9", "fresh", "data=a.bin,b.bin", "threats=1", "tdrop=kt,ka", xw.as_str()];
            let a = tc(&opts);
            assert_eq!(a.arch, NetArch { threats: true, tdrop: TDROP_KING_TARGETS | TDROP_KING_ATTACKERS, xw: n, ..NetArch::default() });
            let args = a.to_args();
            assert_eq!(TrainConfig::parse(&args.iter().map(String::as_str).collect::<Vec<_>>()), Ok(a));
            assert_eq!(TrainBenchConfig::parse(&["trainbench", "threats=1", "tdrop=kt,ka", xw.as_str()]).map(|b| b.arch.xw), Ok(n));
        }
    }

    #[test]
    fn evaluation_is_colour_symmetric() {
        let q = Evaluator::Nnue(Arc::new(QuantizedNet::from_f32(&NeuralNet::new_random())));
        let mut fens: Vec<String> = Vec::new();
        for (fen, _, _) in PERFT_SUITE {
            fens.extend(random_walk(fen, 30, 3).iter().map(|b| b.to_fen()));
        }
        fens.extend(
            [
                "8/4kp2/8/3b4/8/2B2P2/4KP2/8 w - - 0 1",
                "8/8/4k3/8/3K4/8/3R4/5b2 w - - 0 1",
                "7k/8/8/3p4/8/3K4/8/8 b - - 7 60",
                "7k/8/6K1/7P/8/8/8/8 w - - 0 1",
                "k7/8/1K6/P7/8/8/8/4B3 w - - 0 1",
                "4k3/8/8/8/8/8/8/2N1KN2 w - - 0 1",
            ]
            .iter()
            .map(|s| s.to_string()),
        );
        for fen in &fens {
            let (a, b) = (Board::from_fen(fen).unwrap(), Board::from_fen(&mirror_fen(fen)).unwrap());
            for ev in [classical(), q.clone()] {
                assert_eq!(evaluate_static(&a, &ev), evaluate_static(&b, &ev), "{} vs {}", fen, mirror_fen(fen));
            }
            let wa = classical_eval_white(&a, &ClassicalParams::load_or_default("__none__").0);
            assert_eq!(drawish_scale(&a, wa), drawish_scale(&b, -wa), "scale symmetry {}", fen);
        }
    }

    #[test]
    fn endgame_drawishness_scaling() {
        let scale = |fen: &str, white_ahead: bool| drawish_scale(&Board::from_fen(fen).unwrap(), if white_ahead { 100 } else { -100 });
        // Middlegame / normal positions are never scaled.
        assert_eq!(scale("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", true), 128);
        assert_eq!(scale(KIWIPETE, true), 128);
        // Pure opposite-coloured bishops with an extra pawn: heavily drawish.
        assert_eq!(scale("8/4kp2/8/3b4/8/2B2P2/4KP2/8 w - - 0 1", true), 36);
        // Same-coloured bishops are not.
        assert_eq!(scale("8/4kp2/8/4b3/8/2B2P2/4KP2/8 w - - 0 1", true), 128);
        // KR v KB, KBN-less low material, lone minor, two knights.
        assert_eq!(scale("8/8/4k3/8/3K4/8/3R4/5b2 w - - 0 1", true), 16);
        assert_eq!(scale("8/8/4k3/8/3K4/8/3B4/8 w - - 0 1", true), 0);
        assert_eq!(scale("4k3/8/8/8/8/8/8/2N1KN2 w - - 0 1", true), 2);
        // KQ v KR and KR v K are wins: untouched.
        assert_eq!(scale("8/8/4k3/8/3K4/8/3Q4/5r2 w - - 0 1", true), 128);
        assert_eq!(scale("8/8/4k3/8/3K4/8/3R4/8 w - - 0 1", true), 128);
        // K+P v K: defender in front draws, rook pawn with defender in the corner draws.
        assert_eq!(scale("7k/8/8/3p4/8/3K4/8/8 b - - 0 1", false), 12);
        assert_eq!(scale("7k/8/6K1/7P/8/8/8/8 w - - 0 1", true), 0);
        assert_eq!(scale("8/8/8/3k4/8/3K4/3P4/8 w - - 0 1", true), 128);
        // Rook pawn + wrong bishop with the defender in the corner.
        assert_eq!(scale("k7/8/1K6/P7/8/8/8/4B3 w - - 0 1", true), 0);
        assert_eq!(scale("k7/8/1K6/P7/8/8/8/3B4 w - - 0 1", true), 128);
        // finalize_classical applies the scale symmetrically and keeps the 50-move damper on top.
        let b = Board::from_fen("8/4kp2/8/3b4/8/2B2P2/4KP2/8 w - - 0 1").unwrap();
        assert_eq!(finalize_classical(&b, 256), 256 * 36 / 128);
        let mut b50 = b;
        b50.halfmoves = 100;
        assert_eq!(finalize_classical(&b50, 256), 256 * 36 / 128 / 2);
    }

    #[test]
    fn insufficient_material_rules() {
        let ins = |fen: &str| Board::from_fen(fen).unwrap().insufficient_material();
        assert!(ins("8/8/4k3/8/8/3K4/8/8 w - - 0 1"));
        assert!(ins("8/8/4k3/8/8/3K4/8/6B1 w - - 0 1"));
        assert!(ins("8/8/4k3/8/8/3K4/8/6n1 b - - 0 1"));
        assert!(ins("8/8/4kb2/8/8/3K4/8/6B1 w - - 0 1"), "bishops on the same colour (f6, g1)");
        assert!(!ins("8/8/4k1b1/8/8/3K4/8/6B1 w - - 0 1"), "opposite bishops (g6, g1) can mate");
        assert!(!ins("8/8/4k3/8/8/3K4/8/5NN1 w - - 0 1"), "two knights can mate (with help)");
        assert!(!ins("8/8/4k3/8/8/3K4/7P/8 w - - 0 1"));
    }

    #[test]
    fn thread_vote_and_time_scale() {
        let mk = |m: u16, score: i32, depth: i32| ThreadResult { depth, score, best: Some(Mv(m)), pv: vec![Mv(m)], nodes: 1000 };
        // Majority agreement beats a single slightly higher score.
        let r = select_best_thread(&[mk(1, 30, 10), mk(2, 35, 10), mk(1, 28, 11), mk(1, 31, 10)]);
        assert_eq!(r.best, Some(Mv(1)));
        // A proven mate is always taken, and the shortest one wins.
        let r = select_best_thread(&[mk(1, 50, 14), mk(2, MATE - 9, 9), mk(3, MATE - 5, 8)]);
        assert_eq!(r.best, Some(Mv(3)));
        // Empty / failed helpers are ignored.
        let r = select_best_thread(&[mk(4, 10, 6), ThreadResult::empty()]);
        assert_eq!(r.best, Some(Mv(4)));

        let p = SearchParams::default();
        let rm = |nodes: u64| RootMove { mv: Mv(1), score: 0, prev_score: 0, nodes, pv: Vec::new() };
        assert!((time_scale(&p, &[rm(100)], 0, 0, 0, 10, 0.0) - 0.10).abs() < 1e-9, "single legal move");
        let focused = [rm(900), rm(50), rm(50)];
        let spread = [rm(300), rm(350), rm(350)];
        assert!(time_scale(&p, &focused, 0, 0, 0, 10, 0.0) < time_scale(&p, &spread, 0, 0, 0, 10, 0.0));
        assert!(time_scale(&p, &spread, 6, 0, 0, 10, 0.0) < time_scale(&p, &spread, 0, 0, 0, 10, 0.0), "stability saves time");
        assert!(time_scale(&p, &spread, 3, 100, 0, 10, 0.0) > time_scale(&p, &spread, 3, 0, 0, 10, 0.0), "score drops buy time");
        // Clock budgets: soft below hard, both below the remaining time.
        let g = GoParams { wtime: Some(60_000), winc: 1000, ..GoParams::default() };
        let l = limits_from_go(&g, WHITE, 30, &p);
        let (soft, hard) = (l.soft_time.unwrap(), l.hard_time.unwrap());
        assert!(soft <= hard && hard < Duration::from_millis(60_000));
        let g = GoParams { btime: Some(5_000), movestogo: Some(1), ..GoParams::default() };
        let l = limits_from_go(&g, BLACK, 30, &p);
        assert!(l.hard_time.unwrap() <= Duration::from_millis(5_000));
        // A fixed move time is searched to its end: no soft limit, hard = movetime - overhead.
        let g = GoParams { movetime: Some(3_000), wtime: Some(60_000), ..GoParams::default() };
        let l = limits_from_go(&g, WHITE, 30, &p);
        assert_eq!((l.soft_time, l.hard_time), (None, Some(Duration::from_millis(2_970))));
    }

    #[test]
    fn moves_to_go_controls_reserve_overhead_and_time_for_the_rest() {
        let p = SearchParams::default();
        let oh = DEFAULT_MOVE_OVERHEAD_MS;
        // Increment controls keep the 6.8.1 budgets (one overhead reservation).
        let g = GoParams { wtime: Some(60_000), winc: 600, ..GoParams::default() };
        let l = limits_from_go(&g, WHITE, oh, &p);
        let avail = 60_000 - oh;
        let soft = (avail / 30 + 600 * 75 / 100).min(avail * 40 / 100);
        assert_eq!(l.soft_time.unwrap(), Duration::from_millis(soft));
        assert_eq!(l.hard_time.unwrap(), Duration::from_millis((soft * 4).min(avail * 75 / 100)));
        // Moves-to-go controls (40/15 style): the overhead is reserved for every move left
        // plus two, and one long think leaves each other move half an even share.
        let g = GoParams { wtime: Some(900_000), movestogo: Some(40), ..GoParams::default() };
        let even = (900_000 - 42 * oh) / 40;
        assert_eq!(limits_from_go(&g, WHITE, oh, &p).soft_time.unwrap(), Duration::from_millis(even * p.tm_mtg_pct as u64 / 100), "more than an even share early");
        for (time, mtg) in [(900_000u64, 40u64), (20_000, 40), (20_000, 5), (3_000, 3), (2_000, 2), (1_500, 1), (300, 4)] {
            let g = GoParams { wtime: Some(time), movestogo: Some(mtg), ..GoParams::default() };
            let l = limits_from_go(&g, WHITE, oh, &p);
            let hard = l.hard_time.unwrap().as_millis() as u64;
            let reserve = (oh * (mtg + 2)).min(time / 2);
            assert!(hard <= time - reserve, "time {} mtg {}: hard {} eats the overhead reserve {}", time, mtg, hard, reserve);
            if mtg > 1 {
                let avail = time - reserve;
                assert!(time - hard >= reserve + (mtg - 1) * avail / (2 * mtg), "time {} mtg {}: hard {} starves the other moves", time, mtg, hard);
            }
            assert!(l.soft_time.unwrap() <= l.hard_time.unwrap());
        }
    }

    /// Collects pool output lines for assertions.
    fn collecting_sink() -> (OutputSink, Arc<Mutex<Vec<String>>>) {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let l2 = Arc::clone(&lines);
        (Arc::new(move |s: &str| l2.lock().unwrap().push(s.to_string())), lines)
    }

    fn bestmoves(lines: &Arc<Mutex<Vec<String>>>) -> usize {
        lines.lock().unwrap().iter().filter(|l| l.starts_with("bestmove")).count()
    }

    #[test]
    fn persistent_worker_pool_lifecycle() {
        let (sink, lines) = collecting_sink();
        let tt = Arc::new(TranspositionTable::new(8));
        let tune = Tunables::defaults();
        let mut ctl = SearchController::new(4, sink);
        assert_eq!(ctl.threads(), 4);
        let shared = |ponder: bool| SharedState::new(Arc::clone(&tt), classical(), None, Arc::new(SearchSignals::new(ponder)), Arc::clone(&tune));
        let quiet = |d: i32| SearchLimits { print_info: false, ..SearchLimits::depth(d) };
        let root = Board::from_fen(KIWIPETE).unwrap();

        // 1. Plain depth-limited search: exactly one legal bestmove.
        ctl.go(shared(false), root, vec![root.h.key], quiet(6));
        ctl.stop_and_wait(false);
        assert_eq!(bestmoves(&lines), 1);
        let last = lines.lock().unwrap().last().cloned().unwrap();
        let mv = last.split_whitespace().nth(1).unwrap().to_string();
        assert!(root.parse_uci(&mv).is_some(), "{}", last);

        // 2. go infinite + stop: one bestmove, only after stop.
        let mut inf = quiet(MAX_PLY as i32 - 4);
        inf.infinite = true;
        ctl.go(shared(false), root, vec![root.h.key], inf.clone());
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(bestmoves(&lines), 1, "no bestmove during go infinite");
        ctl.stop_and_wait(false);
        assert_eq!(bestmoves(&lines), 2);

        // 3. Ponder: the search may finish, but bestmove waits for ponderhit.
        ctl.go(shared(true), root, vec![root.h.key], quiet(3));
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(bestmoves(&lines), 2, "no bestmove while pondering");
        ctl.ponderhit();
        ctl.stop_and_wait(false);
        assert_eq!(bestmoves(&lines), 3);

        // 4. Silent teardown (position / ucinewgame / quit): no stray bestmove.
        ctl.go(shared(false), root, vec![root.h.key], inf.clone());
        std::thread::sleep(Duration::from_millis(30));
        ctl.stop_and_wait(true);
        assert_eq!(bestmoves(&lines), 3);

        // 5. ucinewgame clears contexts; resizing rebuilds the pool; searching still works.
        ctl.clear_contexts();
        ctl.set_threads(2);
        assert_eq!(ctl.threads(), 2);
        for _ in 0..5 {
            ctl.go(shared(false), root, vec![root.h.key], quiet(4));
            ctl.stop_and_wait(false);
        }
        assert_eq!(bestmoves(&lines), 8);
        // A mated root reports bestmove 0000 immediately.
        let mated = Board::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        ctl.go(shared(false), mated, vec![mated.h.key], quiet(4));
        ctl.stop_and_wait(false);
        assert_eq!(lines.lock().unwrap().last().map(String::as_str), Some("bestmove 0000"));
    }

    /// #17: with no legal moves there is nothing to search, but `bestmove` still has to wait for
    /// `stop` under `go infinite` and for `ponderhit` (or `stop`) under `go ponder`.
    #[test]
    fn no_legal_moves_bestmove_waits_for_stop_or_ponderhit() {
        let (sink, lines) = collecting_sink();
        let tt = Arc::new(TranspositionTable::new(1));
        let tune = Tunables::defaults();
        let mut ctl = SearchController::new(1, sink);
        let shared = |ponder: bool| SharedState::new(Arc::clone(&tt), classical(), None, Arc::new(SearchSignals::new(ponder)), Arc::clone(&tune));
        let timed = SearchLimits { print_info: false, ..SearchLimits::depth(4) };
        let inf = SearchLimits { infinite: true, ..timed.clone() };
        let mated = Board::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let stalemated = Board::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        let mut want = 0;
        for root in [mated, stalemated] {
            assert!(root.gen_legal().as_slice().is_empty());
            let go = |ctl: &mut SearchController, ponder: bool, l: &SearchLimits| ctl.go(shared(ponder), root, vec![root.h.key], l.clone());
            // a plain go answers at once, and a later stop adds nothing
            go(&mut ctl, false, &timed);
            want += 1;
            assert_eq!(bestmoves(&lines), want);
            ctl.stop_and_wait(false);
            assert_eq!(bestmoves(&lines), want);
            // go infinite: only stop releases it, once
            go(&mut ctl, false, &inf);
            ctl.ponderhit();
            assert_eq!(bestmoves(&lines), want, "no bestmove during go infinite");
            ctl.stop_and_wait(false);
            ctl.stop_and_wait(false);
            want += 1;
            assert_eq!(bestmoves(&lines), want);
            // go ponder: ponderhit releases it, and so does stop
            for hit in [true, false] {
                go(&mut ctl, true, &timed);
                assert_eq!(bestmoves(&lines), want, "no bestmove while pondering");
                if hit {
                    ctl.ponderhit();
                }
                ctl.stop_and_wait(false);
                want += 1;
                assert_eq!(bestmoves(&lines), want);
            }
            // a silent teardown (position, ucinewgame, a new go, quit) drops it
            go(&mut ctl, false, &inf);
            ctl.stop_and_wait(true);
            ctl.stop_and_wait(false);
            assert_eq!(bestmoves(&lines), want);
        }
        assert!(lines.lock().unwrap().iter().all(|l| l == "bestmove 0000"));
    }

    #[test]
    fn multi_step_qat_training_reduces_loss() {
        // A small fixed dataset labelled by the classical evaluation.
        let params = ClassicalParams::load_or_default("__none__").0;
        let mut recs = Vec::new();
        for (i, (fen, _, _)) in PERFT_SUITE.iter().enumerate() {
            for b in random_walk(fen, 120, 17 + i as u64) {
                let w = classical_eval_white(&b, &params).clamp(-1500, 1500);
                let stm_score = if b.stm == WHITE { w } else { -w };
                recs.push(PosRec::from_board(&b, stm_score, 0.5));
            }
        }
        assert!(recs.len() > 300);
        let mut trainer = Trainer::new(NeuralNet::new_random(), 256);
        let before = validation_stats(&trainer.q, &recs, 1.0);
        for _ in 0..30 {
            for chunk in recs.chunks(256) {
                trainer.train_batch(chunk, &StepParams::simple(1e-3, 1.0));
            }
        }
        let after = validation_stats(&trainer.q, &recs, 1.0);
        assert!(after.loss < before.loss * 0.8, "loss {} -> {}", before.loss, after.loss);
        assert!(after.cp_rmse < before.cp_rmse, "cp rmse {} -> {}", before.cp_rmse, after.cp_rmse);
        // The trained float net still quantises into a valid integer network.
        let q = QuantizedNet::from_f32(&trainer.net);
        let b = Board::startpos();
        let mut acc = Accumulator::EMPTY;
        FinnyTable::new().refresh_full(&q, &mut acc, &b);
        let e = nnue_eval(&q, &acc, &b);
        assert!(e.abs() < EVAL_MAX);
        assert!(auto_lr(1_000_000, false) < auto_lr(100_000_000, false) && auto_lr(100_000_000, true) < auto_lr(100_000_000, false));
    }

    #[test]
    fn qsearch_searches_quiet_evasions_until_safe() {
        // Black is in check and only a quiet king move escapes mate; qsearch must find it.
        let tt = Arc::new(TranspositionTable::new(4));
        let sh = SharedState::new(Arc::clone(&tt), classical(), None, Arc::new(SearchSignals::new(false)), Tunables::defaults());
        let mut ctx = SearchContext::new();
        let limits = SearchLimits::depth(1);
        for fen in ["4k3/8/8/8/8/8/8/4R1K1 b - - 0 1", "k7/8/8/8/8/8/8/R5K1 b - - 0 1", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1"] {
            let b = Board::from_fen(fen).unwrap();
            ctx.begin_search(&b, &[b.h.key]);
            let v = Searcher::new(&sh, &mut ctx, &limits, 0).qsearch(0, -INF, INF);
            assert!(v > -MATE_IN_MAX, "{} scored as mated: {}", fen, v);
        }
        // A real mate in qsearch is still reported with the correct distance.
        let b = Board::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        ctx.begin_search(&b, &[b.h.key]);
        assert_eq!(Searcher::new(&sh, &mut ctx, &limits, 0).qsearch(3, -INF, INF), -MATE + 3);
    }

    // ---------------- RustyNNUE 7 refinements ----------------

    #[test]
    fn refresh_from_board_matches_finny_refresh() {
        let q = QuantizedNet::from_f32(&NeuralNet::new_random());
        for (fen, _, _) in PERFT_SUITE {
            for b in random_walk(fen, 40, 21) {
                let (mut a, mut f) = (Accumulator::EMPTY, Accumulator::EMPTY);
                q.refresh_from_board(&mut a, &b);
                FinnyTable::new().refresh_full(&q, &mut f, &b);
                assert!(a.v[0].0 == f.v[0].0 && a.v[1].0 == f.v[1].0 && a.psqt == f.psqt && a.valid == [true; 2], "{}", b.to_fen());
                assert_eq!(nnue_eval(&q, &a, &b), nnue_eval(&q, &f, &b));
            }
        }
    }

    #[test]
    fn runtime_dispatched_kernels_are_bit_exact() {
        let q = QuantizedNet::from_f32(&NeuralNet::new_random());
        let mut s = 4242u64;
        let mut acc = AccVec::ZERO;
        for v in acc.0.iter_mut() {
            *v = (xorshift(&mut s) % 700) as i16 - 200; // includes values outside [0, 255]
        }
        let x: Vec<u8> = (0..L1_IN).map(|_| (xorshift(&mut s) % 128) as u8).collect();
        let w: Vec<i8> = (0..L1_IN * L2_SIZE).map(|_| ((xorshift(&mut s) % 255) as i32 - 127) as i8).collect();
        let bias: Vec<i32> = (0..L2_SIZE).map(|_| (xorshift(&mut s) % 40_000) as i32 - 20_000).collect();
        let adds = [3usize, 777, INPUT_SIZE - 1];
        let subs = [0usize, 12_000];

        // Scalar references.
        let mut ft_s = AccVec::ZERO;
        // SAFETY: both buffers hold HIDDEN_SIZE i16s; feature indices < INPUT_SIZE.
        unsafe { ft_update_scalar(&q.ft_w, ft_s.0.as_mut_ptr(), acc.0.as_ptr(), &adds, &subs) };
        let psrc: [i32; MAX_BUCKETS] = std::array::from_fn(|i| if i % 2 == 0 { 5 + i as i32 } else { -5 - i as i32 });
        let mut ps_s = [0i32; MAX_BUCKETS];
        psqt_update_scalar(&q.psqt, &mut ps_s, &psrc, &adds, &subs);
        let mut pw_s = [0u8; PAIR_SIZE];
        pairwise_scalar(&acc, &mut pw_s);
        let dot_s = dot_u8_i8_scalar(&x, &w[..L1_IN]);
        let mut fh_s = [0u8; L2_SIZE];
        forward_hidden_scalar(&x, &w, &bias, &mut fh_s);
        let gw = group_layout(&w, 1, L1_IN);
        let all: Vec<u16> = (0..L1_GROUPS as u16).collect();
        // Every pair of extreme activations: the kernels clamp the two factors differently.
        let ends = [i16::MIN, -256, -1, 0, 1, 254, 255, 256, i16::MAX];
        let mut ext = AccVec::ZERO;
        for (i, (x, y)) in ends.iter().flat_map(|&x| ends.iter().map(move |&y| (x, y))).cycle().take(PAIR_SIZE).enumerate() {
            ext.0[i] = x;
            ext.0[i + PAIR_SIZE] = y;
        }
        let mut ext_s = [0u8; PAIR_SIZE];
        pairwise_scalar(&ext, &mut ext_s);
        let mut ext_d = [0u8; PAIR_SIZE];
        QuantizedNet::pairwise(&ext, &mut ext_d);
        assert_eq!(ext_d, ext_s);

        // The dispatching entry points must agree on every machine ...
        let mut ft_d = AccVec::ZERO;
        q.update_copy(&mut ft_d, &acc, &adds, &subs);
        assert_eq!(ft_d.0, ft_s.0);
        let mut ps_d = [0i32; MAX_BUCKETS];
        q.psqt_update(&mut ps_d, &psrc, &adds, &subs);
        assert_eq!(ps_d, ps_s);
        let mut pw_d = [0u8; PAIR_SIZE];
        QuantizedNet::pairwise(&acc, &mut pw_d);
        assert_eq!(pw_d, pw_s);
        assert_eq!(QuantizedNet::dot_u8_i8(&x, &w[..L1_IN]), dot_s);
        let mut fh_d = [0u8; L2_SIZE];
        QuantizedNet::layer32(&x, &all, &gw, &bias, &mut fh_d);
        assert_eq!(fh_d, fh_s);
        // Every array a vector kernel reads starts on a cache line.
        let starts = [q.ft_w.as_ptr() as usize, q.psqt.as_ptr() as usize, q.x_w.as_ptr() as usize, q.l1_w.as_ptr() as usize, q.l2_w.as_ptr() as usize];
        assert!(starts.iter().all(|a| a.is_multiple_of(64)));

        // ... and the AVX2 bodies, called directly, whenever the CPU has AVX2.
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let mut ft_a = AccVec::ZERO;
            let mut ps_a = [0i32; MAX_BUCKETS];
            let mut pw_a = [0u8; PAIR_SIZE];
            let mut fh_a = [0u8; L2_SIZE];
            // SAFETY: AVX2 detected at runtime; shapes match each kernel's contract.
            let dot_a = unsafe {
                ft_update_avx2(&q.ft_w, ft_a.0.as_mut_ptr(), acc.0.as_ptr(), &adds, &subs);
                psqt_update_avx2(&q.psqt, &mut ps_a, &psrc, &adds, &subs);
                pairwise_avx2(&acc, &mut pw_a);
                layer32_avx2(&x, &all, &gw, &bias, &mut fh_a);
                dot_u8_i8_avx2(&x, &w[..L1_IN])
            };
            let mut ext_a = [0u8; PAIR_SIZE];
            // SAFETY: AVX2 detected; the buffer holds PAIR_SIZE bytes.
            unsafe { pairwise_avx2(&ext, &mut ext_a) };
            assert_eq!(ext_a, ext_s);
            assert_eq!(ft_a.0, ft_s.0);
            assert_eq!(ps_a, ps_s);
            assert_eq!(pw_a, pw_s);
            assert_eq!(dot_a, dot_s);
            assert_eq!(fh_a, fh_s);
            // In-place (aliased) update agrees too.
            let mut inplace = acc;
            let p = inplace.0.as_mut_ptr();
            // SAFETY: AVX2 detected; dst == src is supported by the kernel.
            unsafe { ft_update_avx2(&q.ft_w, p, p as *const i16, &adds, &subs) };
            assert_eq!(inplace.0, ft_s.0);
        }

        // The AVX-512 bodies, called directly, whenever the CPU has them.
        #[cfg(target_arch = "x86_64")]
        if has_avx512() {
            let mut ft_w = AccVec::ZERO;
            let mut ps_w = [0i32; MAX_BUCKETS];
            let mut pw_w = [0u8; PAIR_SIZE];
            let mut ext_w = [0u8; PAIR_SIZE];
            let mut fh_w = [0u8; L2_SIZE];
            // SAFETY: AVX-512 detected; shapes match each kernel's contract.
            unsafe {
                ft_update_avx512(&q.ft_w, ft_w.0.as_mut_ptr(), acc.0.as_ptr(), &adds, &subs);
                psqt_update_avx512(&q.psqt, &mut ps_w, &psrc, &adds, &subs);
                pairwise_avx512(&acc, &mut pw_w);
                pairwise_avx512(&ext, &mut ext_w);
                layer32_avx512(&x, &all, &gw, &bias, &mut fh_w);
            }
            assert!(ft_w.0 == ft_s.0 && ps_w == ps_s && pw_w == pw_s && ext_w == ext_s && fh_w == fh_s);
            let mut inplace = acc;
            let p = inplace.0.as_mut_ptr();
            // SAFETY: AVX-512 detected; dst == src is supported by the kernel.
            unsafe { ft_update_avx512(&q.ft_w, p, p as *const i16, &adds, &subs) };
            assert_eq!(inplace.0, ft_s.0);
        }
        // Says which kernels this machine could test (shown with --nocapture).
        println!("kernels: {} (flags {:#b})", simd_description(), simd_flags());
    }

    #[test]
    fn output_buckets_agree_between_inference_and_training() {
        let mut fens: Vec<String> = Vec::new();
        for (fen, _, _) in PERFT_SUITE {
            fens.extend(random_walk(fen, 80, 8).iter().map(|b| b.to_fen()));
        }
        fens.extend(
            [
                "8/8/4k3/8/3K4/8/8/8 w - - 0 1",
                "8/pp3kpp/8/8/8/8/PP3KPP/8 w - - 0 1",
                "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
                "2q1k3/8/8/8/8/8/8/2Q1K3 w - - 0 1",
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
                "r1bqkb1r/pp3ppp/2n1pn2/2ppP3/3P4/2P2N2/PP3PPP/RNBQKB1R w KQkq - 0 1",
                "4k3/1p1p1p2/1P1P1P2/8/8/8/8/4K3 w - - 0 1",
            ]
            .iter()
            .map(|s| s.to_string()),
        );
        for scheme in BucketScheme::ALL {
            let arch = NetArch { scheme, ..NetArch::default() };
            let mut seen = vec![false; scheme.count()];
            for fen in &fens {
                let b = Board::from_fen(fen).unwrap();
                let s = PosRec::from_board(&b, 0, 0.5).to_sample(0.5, &arch).unwrap();
                let ib = output_bucket_for(&b, scheme);
                assert_eq!(usize::from(s.bucket), ib, "{:?} {}", scheme, fen);
                assert!(ib < scheme.count() && scheme.count() <= MAX_BUCKETS);
                seen[ib] = true;
            }
            assert!(seen.iter().filter(|&&x| x).count() >= 5, "{:?} buckets are used broadly: {:?}", scheme, seen);
            assert_eq!(BucketScheme::from_tag(scheme as u32), Some(scheme));
            assert_eq!(BucketScheme::from_short(scheme.short()), Some(scheme));
        }
        // Piece count: the 6.0 formula, bit for bit.
        for b in random_walk(KIWIPETE, 50, 3) {
            let legacy = ((b.piece_count().saturating_sub(2) * 8) / 30).min(7);
            assert_eq!(output_bucket_for(&b, BucketScheme::PieceCount), legacy);
            // The 16-stack schemes refine the piece-count bucket.
            assert_eq!(output_bucket_for(&b, BucketScheme::PieceCountQueen) % 8, legacy);
            assert_eq!(output_bucket_for(&b, BucketScheme::PieceCountStructure) % 8, legacy);
        }
        // Phase x pawns: queenless pawn endgame vs. full middlegame use different heads.
        let end = Board::from_fen("8/pp3kpp/8/8/8/8/PP3KPP/8 w - - 0 1").unwrap();
        let mid = Board::startpos();
        let pp = BucketScheme::PhasePawns;
        assert_ne!(output_bucket_for(&end, pp), output_bucket_for(&mid, pp));
        assert_eq!(output_bucket_for(&mid, pp), 7);
        assert_eq!(phase_pawn_bucket(0, 0), 0);
        // Queens and closed structures select the upper half of the 16-stack schemes.
        assert!(output_bucket_for(&mid, BucketScheme::PieceCountQueen) >= 8);
        assert!(output_bucket_for(&Board::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1").unwrap(), BucketScheme::PieceCountQueen) < 8);
        let closed = Board::from_fen("4k3/1p1p1p2/1P1P1P2/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(bucket_inputs(&closed).blocked, 3);
        assert!(output_bucket_for(&closed, BucketScheme::PieceCountStructure) >= 8);
        assert!(output_bucket_for(&mid, BucketScheme::PieceCountStructure) < 8);
    }

    #[test]
    fn rfp_margin_scales_with_depth_and_probcut_is_isolated() {
        let p = SearchParams::default();
        let m1 = rfp_margin(&p, 0, 1, false, false, false, 0, 0, false);
        assert_eq!(m1, p.rfp_mult);
        assert_eq!(rfp_margin(&p, 0, 8, false, false, false, 0, 0, false), 8 * m1, "margin is per-ply x depth");
        assert!(rfp_margin(&p, 0, 8, true, true, false, 0, 0, false) < 8 * m1);
        assert_eq!(rfp_margin(&p, 0, 4, false, false, false, 30, 0, false), 4 * m1 + 30);
        assert_eq!(rfp_margin(&p, 0, 4, false, false, false, 0, 90, false), 4 * m1 + 10 * p.fifty_rfp);
        assert_eq!(rfp_margin(&p, 0, 4, false, false, false, 0, 0, true), 4 * (p.rfp_mult - p.rfp_worsening), "opponent worsening");

        let ctx = SearchContext::new();
        let b = Board::from_fen(KIWIPETE).unwrap();
        let t = b.threats(b.stm);
        let (moves, n) = probcut_candidates(&b, &ctx.cap_hist, &t, true, 4, 0);
        let mut noisy = MoveBuf::new();
        b.gen_noisy(&mut noisy);
        assert!(n > 0);
        let mut last = i32::MAX;
        for &m in &moves[..n] {
            assert!(m.is_capture() && b.see_ge(m, 0) && noisy.as_slice().contains(&m));
            let sc = noisy_score_of(&ctx.cap_hist, &b, m, &t, true, 4);
            assert!(sc <= last, "ordered best first");
            last = sc;
        }
        // A threshold nothing reaches yields no candidates.
        assert_eq!(probcut_candidates(&b, &ctx.cap_hist, &t, true, 4, 5000).1, 0);
    }

    #[test]
    fn move_picker_never_emits_the_excluded_move() {
        let mut ctx = SearchContext::new();
        for (fen, _, _) in PERFT_SUITE {
            for (k, b) in random_walk(fen, 20, 77).into_iter().enumerate() {
                let legal = b.gen_legal();
                if legal.len < 2 {
                    continue;
                }
                ctx.begin_search(&b, &[b.h.key]);
                let ex = legal.mv[k % legal.len];
                // The excluded move is offered as TT move, killer and counter at once.
                let mut picker = MovePicker::new(0, ex, [ex, legal.mv[(k + 1) % legal.len]], ex, 64, ex);
                let mut count = 0;
                while let Some(m) = picker.next(&mut ctx) {
                    assert_ne!(m, ex, "{}", b.to_fen());
                    if b.is_legal(m, b.checkers(), b.pinned()) {
                        count += 1;
                    }
                }
                assert_eq!(count, legal.len - 1, "{}", b.to_fen());
            }
        }
    }

    #[test]
    fn heavy_piece_endgame_scaling_and_symmetry() {
        let scale = |fen: &str| {
            let b = Board::from_fen(fen).expect(fen);
            let s = drawish_scale(&b, 100);
            let m = Board::from_fen(&mirror_fen(fen)).expect("mirror");
            assert_eq!(s, drawish_scale(&m, -100), "mirror symmetry for {}", fen);
            let ev = classical();
            assert_eq!(evaluate_static(&b, &ev), evaluate_static(&m, &ev), "eval symmetry {}", fen);
            s
        };
        // Q+P v Q: one pawn, two on one wing, two on both wings.
        assert_eq!(scale("6k1/8/8/8/3q4/8/1P6/2Q3K1 w - - 0 1"), 72);
        assert_eq!(scale("6k1/8/8/8/3q4/8/PP6/2Q3K1 w - - 0 1"), 96);
        assert_eq!(scale("6k1/8/8/8/3q4/8/P6P/2Q3K1 w - - 0 1"), 112);
        // Q+2P v Q with a queen up is never touched.
        assert_eq!(scale("6k1/8/8/8/8/8/PP6/2Q3K1 w - - 0 1"), 128);
        // Philidor: defender's king in front of the e-pawn on its back ranks, active rook.
        assert_eq!(scale("4k3/8/2r5/8/4P3/8/4K3/7R w - - 0 1"), 24);
        assert_eq!(scale("4k3/8/2r5/4P3/8/8/4K3/7R w - - 0 1"), 30);
        // Defending king cut off far from the pawn: not drawish.
        assert_eq!(scale("8/8/8/8/4P3/k7/4K3/r6R w - - 0 1"), 128);
        // Pawnless edges: drawish below a rook, then a smooth ramp (no jump).
        let a = scale("8/8/2k5/8/4K3/8/RR6/7r w - - 0 1"); // KRR v KR (+500)
        let b = scale("8/8/2k5/8/4K3/8/RN6/7r w - - 0 1"); // KRN v KR (+320)
        assert!(b == 16 && a > b && a < 128, "ramp {} {}", b, a);
    }

    #[test]
    fn thread_vote_uses_node_weight() {
        let mk = |m: u16, score: i32, depth: i32, nodes: u64| ThreadResult { depth, score, best: Some(Mv(m)), pv: vec![Mv(m)], nodes };
        // Same score and depth: the move backed by more search effort wins.
        let r = select_best_thread(&[mk(1, 20, 12, 1_000), mk(2, 20, 12, 9_000)]);
        assert_eq!(r.best, Some(Mv(2)));
        // Node weight never overrides a proven mate.
        let r = select_best_thread(&[mk(1, 40, 15, 1_000_000), mk(2, MATE - 7, 9, 10)]);
        assert_eq!(r.best, Some(Mv(2)));
        // Nor a much better score at equal depth.
        let r = select_best_thread(&[mk(1, 10, 12, 50_000), mk(2, 120, 12, 5_000)]);
        assert_eq!(r.best, Some(Mv(2)));
        // Very low clocks stay safe.
        let p = SearchParams::default();
        for t in [1u64, 20, 60, 150, 199] {
            let g = GoParams { wtime: Some(t), ..GoParams::default() };
            let l = limits_from_go(&g, WHITE, DEFAULT_MOVE_OVERHEAD_MS, &p);
            assert!(l.hard_time.unwrap() <= Duration::from_millis(t.max(1)), "t {}", t);
            assert!(l.soft_time.unwrap() <= l.hard_time.unwrap());
        }
        assert_eq!(DEFAULT_MOVE_OVERHEAD_MS, 40);
    }

    // ---------------- 6.2: finalizers, bucket-scheme tag, sticky TT-PV ----------------

    #[test]
    fn finalizers_are_colour_symmetric_and_nnue_is_unscaled() {
        let mut fens: Vec<String> = Vec::new();
        for (fen, _, _) in PERFT_SUITE {
            fens.extend(random_walk(fen, 40, 31).iter().map(|b| b.to_fen()));
        }
        for f in [
            "8/4kp2/8/3b4/8/2B2P2/4KP2/8 w - - 37 70",
            "8/8/4k3/8/3K4/8/3R4/5b2 b - - 99 90",
            "6k1/8/8/8/3q4/8/1P6/2Q3K1 w - - 12 50",
            "4k3/8/2r5/8/4P3/8/4K3/7R w - - 0 1",
            "8/8/4k3/8/3K4/8/3Q4/8 w - - 64 80",
        ] {
            fens.push(f.to_string());
        }
        for fen in &fens {
            let (a, m) = (Board::from_fen(fen).unwrap(), Board::from_fen(&mirror_fen(fen)).unwrap());
            for e in [-1234, -400, -37, -1, 0, 1, 256, 999, EVAL_MAX] {
                assert_eq!(finalize_classical(&a, e), finalize_classical(&m, e), "classical {} {}", fen, e);
                assert_eq!(finalize_nnue(&a, e), finalize_nnue(&m, e), "nnue {} {}", fen, e);
                assert_eq!(finalize_nnue(&a, -e), -finalize_nnue(&a, e), "nnue is odd in e");
            }
        }
        // Opposite-coloured bishops: classical scales 256 -> 72, NNUE only damps (hm 0: none).
        let mut ocb = Board::from_fen("8/4kp2/8/3b4/8/2B2P2/4KP2/8 w - - 0 1").unwrap();
        assert_eq!(finalize_classical(&ocb, 256), 256 * 36 / 128);
        assert_eq!(finalize_nnue(&ocb, 256), 256);
        ocb.halfmoves = 100;
        assert_eq!(finalize_nnue(&ocb, 256), 128);
        // Pawnless mop-up position: no mop-up bonus on the NNUE path.
        let kqk = Board::from_fen("8/8/8/4k3/8/8/2Q5/4K3 w - - 0 1").unwrap();
        assert_ne!(finalize_classical(&kqk, 900), 900);
        assert_eq!(finalize_nnue(&kqk, 900), 900);
        // evaluate_static routes NNUE through finalize_nnue.
        let q = Arc::new(QuantizedNet::from_f32(&NeuralNet::new_random()));
        let mut acc = Accumulator::EMPTY;
        let b = Board::from_fen("8/4kp2/8/3b4/8/2B2P2/4KP2/8 w - - 20 50").unwrap();
        q.refresh_from_board(&mut acc, &b);
        let raw = nnue_eval(&q, &acc, &b);
        assert_eq!(evaluate_static(&b, &Evaluator::Nnue(Arc::clone(&q))), damp_fifty(&b, raw));
    }

    #[test]
    fn v3_halfmove_byte_roundtrip_and_undamping() {
        let mut b = Board::from_fen(KIWIPETE).unwrap();
        b.halfmoves = 37;
        let rec = PosRec::from_board(&b, -150, 0.0);
        assert_eq!(rec.halfmoves, 37);
        let mut buf = Vec::new();
        rec.encode(&mut buf);
        assert_eq!(buf.len(), V3_RECORD);
        assert_eq!((buf[28], &buf[29..32]), (37, &[0u8, 0, 0][..]), "byte 28 + 3 zero bytes");
        let back = PosRec::decode_v3(&buf).unwrap();
        assert_eq!((back.halfmoves, back.score, back.result), (37, -150, 0));
        // Pre-6.2 records (zero padding) read as halfmoves 0 and train exactly as before.
        let mut old = buf.clone();
        old[28] = 0;
        let legacy = PosRec::decode_v3(&old).unwrap();
        assert_eq!(legacy.halfmoves, 0);
        let s = legacy.to_sample(1.0, &NetArch::default()).unwrap();
        assert_eq!(s.score_cp, -150.0);
        assert!((s.target - sigmoid(-150.0 / EVAL_SCALE)).abs() < 1e-7);
        // Out-of-range bytes clamp to 100; v2 / legacy-feature records carry 0.
        old[28] = 250;
        assert_eq!(PosRec::decode_v3(&old).unwrap().halfmoves, 100);
        assert_eq!(PosRec::from_board(&Board::empty(), 0, 0.5).halfmoves, 0);
        // Undamping inverts damp_fifty (up to integer truncation) and is used for the target.
        for hm in [0u16, 1, 37, 80, 99, 100] {
            for raw in [-2000, -333, -1, 0, 1, 77, 512, 1999] {
                let mut p = Board::from_fen(KIWIPETE).unwrap();
                p.halfmoves = hm;
                let r = PosRec::from_board(&p, damp_fifty(&p, raw), 0.5);
                let u = r.undamped_score();
                assert!((u - raw).abs() <= 2, "hm {} raw {} -> {}", hm, raw, u);
                let s = r.to_sample(1.0, &NetArch::default()).unwrap();
                assert_eq!(s.score_cp, u as f32);
            }
        }
        // Never leaves the eval range even from a saturated i16 score.
        let mut p = Board::from_fen(KIWIPETE).unwrap();
        p.halfmoves = 100;
        assert_eq!(PosRec::from_board(&p, 32_000, 1.0).undamped_score(), EVAL_MAX);
    }

    #[test]
    fn bucket_scheme_header_tag_roundtrip_and_rejection() {
        assert_eq!(BucketScheme::from_tag(0), Some(BucketScheme::PieceCount));
        assert_eq!(BucketScheme::from_tag(1), Some(BucketScheme::PhasePawns));
        assert_eq!(BucketScheme::from_tag(4), None);
        let pp = NetArch { scheme: BucketScheme::PhasePawns, ..NetArch::default() };
        assert_eq!(pp.header()[NET_BUCKET_WORD], 8 | 1 << 16);
        let dir = scratch_dir("scheme");
        let p = dir.join("n.bin");
        let p = p.to_str().unwrap();
        // Every architecture round-trips through the v5 header and keeps its inference buckets.
        for arch in [NetArch::default(), pp, NetArch { scheme: BucketScheme::PieceCountQueen, act: Activation::Dual, ..NetArch::default() }] {
            let net = NeuralNet::new_random_arch(arch);
            net.save(p).unwrap();
            let loaded = NeuralNet::load(p).unwrap();
            assert_eq!(loaded.arch, arch);
            assert!(loaded.l2_w == net.l2_w && loaded.psqt == net.psqt);
            let q = QuantizedNet::from_f32(&loaded);
            let b = Board::from_fen("8/pp3kpp/8/8/8/8/PP3KPP/8 w - - 0 1").unwrap();
            let mut acc = Accumulator::EMPTY;
            q.refresh_from_board(&mut acc, &b);
            assert_eq!(nnue_eval(&q, &acc, &b), q.evaluate(&acc, b.stm, output_bucket_for(&b, arch.scheme)));
        }
        // Unknown tag: rejected with a clear message; a wrong width names the build feature.
        let net = NeuralNet::new_random();
        net.save(p).unwrap();
        let word = 8 + 4 * NET_BUCKET_WORD;
        let mut bad = fs::read(p).unwrap();
        bad[word..word + 4].copy_from_slice(&(8u32 | 7 << 16).to_le_bytes());
        fs::write(p, &bad).unwrap();
        let err = NeuralNet::load(p).err().expect("unknown tag rejected").to_string();
        assert!(err.contains("unknown output-bucket scheme tag 7"), "{}", err);
        let mut bad = fs::read(p).unwrap();
        bad[word..word + 4].copy_from_slice(&8u32.to_le_bytes());
        bad[8 + 4 * 3..8 + 4 * 4].copy_from_slice(&(HIDDEN_SIZE as u32 * 2).to_le_bytes());
        fs::write(p, &bad).unwrap();
        let err = NeuralNet::load(p).err().expect("wrong width rejected").to_string();
        assert!(err.contains("FT width") && err.contains("--features"), "{}", err);
        // A v4 file (6.3 layout: 7 header words, no extra tensor) still loads as the default arch.
        let v4 = dir.join("v4.bin");
        {
            let mut f = Vec::new();
            f.extend_from_slice(NET_MAGIC);
            for w in [4u32, TRAIN_INPUT as u32, INPUT_SIZE as u32, HIDDEN_SIZE as u32, L2_SIZE as u32, L3_SIZE as u32, 8 | 1 << 16] {
                f.extend_from_slice(&w.to_le_bytes());
            }
            for t in net.tensors() {
                write_f32s(&mut f, t).unwrap();
            }
            fs::write(&v4, f).unwrap();
        }
        let old = NeuralNet::load(v4.to_str().unwrap()).unwrap();
        assert_eq!(old.arch, pp, "v4 tag 1 = phase x pawns, no extra blocks, CReLU");
        assert!(old.ft_w == net.ft_w && old.l3_b == net.l3_b && old.x_w.is_empty());
        // Unknown versions ask for a retrain.
        let mut v3 = fs::read(p).unwrap();
        v3[8..12].copy_from_slice(&3u32.to_le_bytes());
        fs::write(p, &v3).unwrap();
        assert!(NeuralNet::load(p).err().unwrap().to_string().contains("retrain"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn uci_line_survives_bom_and_non_utf8() {
        assert_eq!(uci_line(b"\xef\xbb\xbfuci\r\n"), "uci");
        assert_eq!(uci_line(b"isready\n"), "isready");
        let l = uci_line(b"setoption name SyzygyPath value C:/J\xfcrgen/TB\n");
        assert!(l.starts_with("setoption name SyzygyPath value C:/J") && l.ends_with("rgen/TB"), "{l}");
    }

    #[test]
    fn scalar_cap_warning_only_where_it_is_ignored() {
        let avx2_build = cfg!(all(target_arch = "x86_64", target_feature = "avx2"));
        assert_eq!(scalar_cap_ignored("scalar"), avx2_build);
        assert!(!scalar_cap_ignored("") && !scalar_cap_ignored("avx2"));
    }

    #[test]
    fn tt_pv_flag_roundtrip_and_generation_wrap() {
        for compact in [false, true] {
            let tt = TranspositionTable::with_layout(1, compact);
            assert_eq!(tt.is_compact(), compact);
            // Small keys map to cluster 0 (multiply-high indexing), so raw entries can be inspected.
            tt.store(1, 7, 3, 55, -20, Bound::Lower, 0x0123, PvFlags { node: false, sticky: true });
            tt.store(2, 7, 3, -55, 20, Bound::Upper, 0x0456, PvFlags::NONE);
            let (a, b) = (tt.probe(1, 3).unwrap(), tt.probe(2, 3).unwrap());
            assert!(a.pv && !b.pv);
            assert_eq!((a.score, a.eval, a.depth, a.bound, a.mv), (55, -20, 7, Bound::Lower, 0x0123));
            assert_eq!((b.score, b.eval, b.depth, b.bound, b.mv), (-55, 20, 7, Bound::Upper, 0x0456));

            // The highest generation (31) next to a set PV bit must not alias into 6-bit 63.
            tt.clear();
            for _ in 0..31 {
                tt.new_search();
            }
            assert_eq!(tt.generation.load(Ordering::Relaxed), 31);
            tt.store(3, 9, 0, 10, 10, Bound::Exact, 0x0789, PvFlags::sticky(true));
            let raw = tt.cluster_data(0).into_iter().find(|&d| d != 0).unwrap();
            assert_eq!(((raw >> 58) & GEN_MASK, raw >> 63), (31, 1));
            assert!(tt.hashfull() > 0, "entry counts as current generation");
            assert!(tt.probe(3, 0).unwrap().pv);
            // 32 generations wrap back to 0; the entry is then one generation old.
            tt.new_search();
            assert_eq!(tt.generation.load(Ordering::Relaxed), 0);
            assert_eq!(tt.hashfull(), 0);
            for _ in 0..31 {
                tt.new_search();
            }
            assert_eq!(tt.generation.load(Ordering::Relaxed), 31, "period is exactly 32");
            assert!(tt.hashfull() > 0);
        }
    }

    #[test]
    fn search_marks_pv_positions_in_the_tt() {
        let tt = Arc::new(TranspositionTable::new(8));
        let sh = SharedState::new(Arc::clone(&tt), classical(), None, Arc::new(SearchSignals::new(false)), Tunables::defaults());
        let mut ctx = SearchContext::new();
        let limits = SearchLimits { print_info: false, ..SearchLimits::depth(8) };
        let root = Board::startpos();
        let r = search_sync(&sh, &mut ctx, &root, &[root.h.key], &limits);
        // Every position along the reported PV was searched as a PV node.
        let mut b = root;
        for &m in r.pv.iter().take(3) {
            b.make_move(m);
            let hit = tt.probe(b.h.key, 1).expect("PV position stored");
            assert!(hit.pv, "PV position {} not flagged", b.to_fen());
        }
        // A singular (excluded) search inherits its node's flag instead of recomputing it.
        let mut s = Searcher::new(&sh, &mut ctx, &limits, 0);
        s.ctx.begin_search(&root, &[root.h.key]);
        s.ctx.tt_pv[0] = true;
        let first = root.gen_legal().mv[0];
        let _ = s.alphabeta(3, 0, -1, 0, false, first);
        assert!(s.ctx.tt_pv[0], "excluded search keeps the inherited flag");
    }

    // ---------------- 6.3: kernels, sliders, QAT parity, data tooling ----------------

    #[test]
    fn sparse_l1_is_bit_identical_to_dense() {
        let net = NeuralNet::new_random();
        let q = QuantizedNet::from_f32(&net);
        let dense: Vec<i8> = net.l1_w.iter().map(|&v| quant(v, QW, 127) as i8).collect();
        let mut s = 0x5EED_u64;
        for trial in 0..48 {
            // 0 %, ~50 % and ~95 % zero groups; values in the pairwise range 0..=127.
            let zero_pct = [0u64, 50, 95][trial % 3];
            let mut x = Aligned([0u8; L1_IN]);
            for g in 0..L1_GROUPS {
                if xorshift(&mut s) % 100 >= zero_pct {
                    for k in 0..4 {
                        x.0[4 * g + k] = if trial % 7 == 0 { 127 } else { (xorshift(&mut s) % 128) as u8 };
                    }
                }
            }
            let (mut ga, mut gs) = ([0u16; L1_GROUPS], [0u16; L1_GROUPS]);
            let n = nnz_groups(&x.0, &mut ga);
            let ns = nnz_groups_scalar(&x.0, &mut gs);
            assert_eq!((n, &ga[..n]), (ns, &gs[..ns]), "dispatched nnz == scalar nnz");
            assert!(gs[..ns].windows(2).all(|w| w[0] < w[1]));
            #[cfg(target_arch = "x86_64")]
            if has_avx512() {
                let mut g5 = [0u16; L1_GROUPS];
                // SAFETY: AVX-512 is available (checked).
                let n5 = unsafe { nnz_groups_avx512(&x.0, &mut g5) };
                assert_eq!(&g5[..n5], &gs[..ns]);
            }
            for b in 0..net.arch.buckets() {
                let bias = &q.l1_b[b * L2_SIZE..(b + 1) * L2_SIZE];
                let w = &q.l1_w[b * L1_GROUPS * L2_SIZE * 4..(b + 1) * L1_GROUPS * L2_SIZE * 4];
                let mut want = [0u8; L2_SIZE];
                forward_hidden_scalar(&x.0, &dense[b * L2_SIZE * L1_IN..(b + 1) * L2_SIZE * L1_IN], bias, &mut want);
                let (mut sp, mut sc) = ([0u8; L2_SIZE], [0u8; L2_SIZE]);
                QuantizedNet::layer32(&x.0, &ga[..n], w, bias, &mut sp);
                layer32_scalar(&x.0, &gs[..ns], w, bias, &mut sc);
                assert_eq!(sp, want, "dispatched sparse L1 == dense");
                assert_eq!(sc, want, "scalar sparse L1 == dense");
                #[cfg(target_arch = "x86_64")]
                if has_avx2() {
                    let mut g2 = [0u16; L1_GROUPS];
                    let mut sa = [0u8; L2_SIZE];
                    // SAFETY: AVX2 is available (checked); shapes as in forward_mlp.
                    let n2 = unsafe { nnz_groups_avx2(&x.0, &mut g2) };
                    assert_eq!(&g2[..n2], &gs[..ns]);
                    // SAFETY: as above.
                    unsafe { layer32_avx2(&x.0, &g2[..n2], w, bias, &mut sa) };
                    assert_eq!(sa, want, "AVX2 sparse L1 == dense");
                }
                #[cfg(target_arch = "x86_64")]
                {
                    // Every other kernel this CPU has, on every remainder of its unrolled loop.
                    let simd = simd_flags();
                    for m in [ns, ns.saturating_sub(1), ns.saturating_sub(2), ns.saturating_sub(3)] {
                        let g = &gs[..m];
                        let mut want = [0u8; L2_SIZE];
                        layer32_scalar(&x.0, g, w, bias, &mut want);
                        let mut got = [0u8; L2_SIZE];
                        if simd & SIMD_AVX512 != 0 {
                            // SAFETY: AVX-512 is available (checked); shapes as in forward_mlp.
                            unsafe { layer32_avx512(&x.0, g, w, bias, &mut got) };
                            assert_eq!(got, want, "AVX-512 sparse L1");
                        }
                        if simd & SIMD_VNNI512 != 0 {
                            // SAFETY: AVX-512 VNNI is available (checked).
                            unsafe { layer32_vnni512(&x.0, g, w, bias, &mut got) };
                            assert_eq!(got, want, "AVX-512 VNNI sparse L1");
                        }
                        if simd & SIMD_AVXVNNI != 0 {
                            // SAFETY: AVX-VNNI is available (checked).
                            unsafe { layer32_avxvnni(&x.0, g, w, bias, &mut got) };
                            assert_eq!(got, want, "AVX-VNNI sparse L1");
                        }
                    }
                }
            }
        }
        // The branchless nnz kernel at the extremes: no live group and every group live.
        for fill in [0u8, 1] {
            let x = Aligned([fill; L1_IN]);
            let (mut ga, mut gs) = ([0u16; L1_GROUPS], [0u16; L1_GROUPS]);
            let (n, ns) = (nnz_groups(&x.0, &mut ga), nnz_groups_scalar(&x.0, &mut gs));
            assert_eq!((n, &ga[..n]), (ns, &gs[..ns]));
            assert_eq!(n, usize::from(fill) * L1_GROUPS);
            #[cfg(target_arch = "x86_64")]
            if has_avx512() {
                // SAFETY: AVX-512 is available (checked).
                let n5 = unsafe { nnz_groups_avx512(&x.0, &mut ga) };
                assert_eq!((n5, &ga[..n5]), (ns, &gs[..ns]));
            }
        }
        // group_layout is a permutation of the dense weights.
        let mut a = dense.clone();
        let mut b = q.l1_w.to_vec();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);
    }

    // ---------------- 6.5: speed kernels (bench-identical) ----------------

    #[test]
    fn nnz_lut_and_first_max_selection_match_references() {
        for (m, row) in NNZ_LUT.iter().enumerate() {
            let bits: Vec<u16> = (0..8).filter(|b| m & (1 << b) != 0).collect();
            assert_eq!(&row[..bits.len()], &bits[..]);
            assert!(row[bits.len()..].iter().all(|&v| v == 0));
        }
        // First maximum on lengths around the 8-lane boundaries, with many ties.
        let mut s = 0xFEED_u64;
        for len in 1..=80 {
            for trial in 0..40 {
                let range = [3u64, 50, 1 << 30][trial % 3];
                let v: Vec<i32> = (0..len).map(|_| (xorshift(&mut s) % range) as i32 - (range / 2) as i32).collect();
                let want = first_max_index_scalar(&v);
                assert_eq!(first_max_index(&v), want, "len {} {:?}", len, v);
                assert!(v[..want].iter().all(|&x| x < v[want]) && v.iter().all(|&x| x <= v[want]));
                #[cfg(target_arch = "x86_64")]
                if len >= 8 && has_avx2() {
                    // SAFETY: AVX2 is available (checked) and len >= 8.
                    assert_eq!(unsafe { first_max_index_avx2(&v) }, want);
                }
            }
        }
        let same = vec![7i32; 33];
        assert_eq!(first_max_index(&same), 0);
        // History tables store i16: every gravity step from any in-range value stays in range.
        for e in [-MAX_HISTORY, -9000, -1, 0, 1, 5000, MAX_HISTORY] {
            for b in [-100_000, -MAX_HISTORY, -1600, -1, 0, 1, 1600, MAX_HISTORY, 100_000] {
                let v = gravity(e, b);
                assert!(v.abs() <= MAX_HISTORY, "{} {} -> {}", e, b, v);
                let mut x16 = e as i16;
                hist_gravity16(&mut x16, b);
                assert_eq!(i32::from(x16), v);
            }
        }
    }

    #[test]
    fn slider_tables_match_reference_rays() {
        let mut s = 0xC0FF_EE00_u64;
        for sq in 0..64 {
            for k in 0..400 {
                let occ = match k {
                    0 => 0,
                    1 => !0,
                    _ => xorshift(&mut s) & (xorshift(&mut s) | if k % 3 == 0 { xorshift(&mut s) } else { 0 }),
                };
                assert_eq!(rook_attacks(sq, occ), rook_attacks_slow(sq, occ), "rook {} {:x}", sq, occ);
                assert_eq!(bishop_attacks(sq, occ), bishop_attacks_slow(sq, occ), "bishop {} {:x}", sq, occ);
            }
            // Every relevant-occupancy subset, with noise outside the mask, indexes correctly, and
            // the embedded magics are collision-free even when PEXT does the indexing.
            for (e, slow) in [(SLIDERS.rook[sq], rook_attacks_slow as fn(usize, u64) -> u64), (SLIDERS.bishop[sq], bishop_attacks_slow)] {
                let mut seen: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
                let mut sub = 0u64;
                loop {
                    let noisy = sub | (xorshift(&mut s) & !e.mask);
                    let want = slow(sq, sub);
                    assert_eq!(SLIDERS.attacks[slider_index(&e, noisy)], want);
                    let mi = magic_index(&e, noisy);
                    assert!(mi < 1usize << (64 - e.shift));
                    assert_eq!(*seen.entry(mi).or_insert(want), want, "magic collision on {}", sq);
                    sub = sub.wrapping_sub(e.mask) & e.mask;
                    if sub == 0 {
                        break;
                    }
                }
            }
        }
        assert!(SLIDER_INDEXING == "PEXT" || SLIDER_INDEXING == "magic");
    }

    #[test]
    fn fake_quantised_rows_round_like_quant() {
        // The trainer's integer cache and the engine's quantiser are the same function.
        let mut net = NeuralNet::new_random_arch(NetArch { threats: true, pawns: true, ..NetArch::default() });
        let mut s = 99u64;
        // Ties (x.5 after scaling by QA), clamps and both signs in a few rows.
        let specials = [0.5f32, 1.5, 2.5, 0.25, 0.75, 5.0, 100.0, 1e-7, 0.0, 1.0 / 255.0, 0.5 / 255.0];
        for (i, v) in net.ft_w.iter_mut().take(4096).enumerate() {
            *v = specials[i % specials.len()] / 255.0 * if i % 2 == 0 { 1.0 } else { -1.0 } + rand_f32_sym(&mut s) * 1e-9;
        }
        for v in net.x_w.iter_mut().step_by(97) {
            *v = rand_f32_sym(&mut s) * 2.0; // beyond the i8 limits: must clamp identically
        }
        let q = QuantizedNet::from_f32(&net);
        let c = QCache::new(&net);
        assert!(q.ft_w[..] == c.ft[..]);
        assert!(q.x_w[..] == c.x[..]);
        assert_eq!(q.ft_b.0.iter().map(|&v| i32::from(v)).collect::<Vec<_>>(), c.ft_b);
        let b = net.arch.buckets();
        for f in 0..INPUT_SIZE {
            assert_eq!(&q.psqt[f * MAX_BUCKETS..f * MAX_BUCKETS + b], &c.psqt[f * b..(f + 1) * b]);
        }
        assert!(q.x_w.iter().all(|&v| i32::from(v).abs() <= THREAT_LIMIT_SHARED));
        assert_eq!(quant(1.5, QA, FT_QUANT_LIMIT), 383, "382.5 rounds away from zero");
        assert_eq!(quant(-1.5, QA, FT_QUANT_LIMIT), -383);
        assert_eq!(quant(100.0, QA, FT_QUANT_LIMIT), FT_QUANT_LIMIT, "clamped");
    }

    #[test]
    fn qat_head_output_equals_integer_inference_exactly() {
        // Every architecture variant: feature blocks x L1 activation x output stacks.
        let mut archs = Vec::new();
        for (threats, pawns) in [(false, false), (true, false), (false, true), (true, true)] {
            for act in [Activation::CReLU, Activation::SCReLU, Activation::Dual] {
                archs.push(NetArch { threats, pawns, act, scheme: BucketScheme::PieceCount, tdrop: 0, xw: 0 });
            }
        }
        for scheme in BucketScheme::ALL {
            archs.push(NetArch { threats: true, pawns: false, act: Activation::Dual, scheme, tdrop: 0, xw: 0 });
        }
        // Reduced threat sets train and infer exactly too.
        for tdrop in [TDROP_KING_TARGETS, TDROP_MASK, TDROP_KING_TARGETS | TDROP_PAWN_PAWN] {
            archs.push(NetArch { threats: true, pawns: tdrop == TDROP_MASK, act: Activation::CReLU, scheme: BucketScheme::PieceCount, tdrop, xw: 0 });
        }
        // Extra rows that feed half or a quarter of the lanes.
        for xw in [1, 2] {
            archs.push(NetArch { threats: true, tdrop: TDROP_KING_TARGETS | TDROP_KING_ATTACKERS, xw, ..NetArch::default() });
            archs.push(NetArch { threats: true, pawns: true, act: Activation::Dual, xw, ..NetArch::default() });
        }
        for arch in archs {
            let mut net = NeuralNet::new_random_arch(arch);
            net.l3_w.iter_mut().for_each(|w| *w *= 3.0);
            net.psqt.iter_mut().for_each(|w| *w *= 40.0);
            net.x_w.iter_mut().for_each(|w| *w *= 6.0);
            let q = QuantizedNet::from_f32(&net);
            let qc = QCache::new(&net);
            let mut f = Forward::new();
            for (fen, _, _) in PERFT_SUITE {
                for b in random_walk(fen, 12, 17) {
                    let s = PosRec::from_board(&b, 0, 0.5).to_sample(0.5, &arch).unwrap();
                    qat_forward(&qc, &s, &mut f);
                    let mut acc = Accumulator::EMPTY;
                    q.refresh_from_board(&mut acc, &b); // full scope: the trainer's feature set
                    let bucket = output_bucket_for(&b, arch.scheme);
                    let stm = b.stm;
                    let mlp = i64::from(q.forward_mlp(&acc, stm, bucket));
                    let psqt = (i64::from(acc.psqt[stm][bucket]) - i64::from(acc.psqt[1 - stm][bucket])) / 2;
                    let qat = f64::from(f.z) * Q_OUT as f64;
                    assert!((qat - (mlp + psqt) as f64).abs() < 0.5 + qat.abs() * 1e-6, "{:?}: {} vs {} at {}", arch, qat, mlp + psqt, b.to_fen());
                    // The FT pre-activations are the engine's accumulator sums, exactly.
                    for i in 0..HIDDEN_SIZE {
                        let e = i32::from(acc.v[stm].0[i]) + if arch.has_extra() { i32::from(acc.x[stm].0[i]) } else { 0 };
                        assert_eq!(f.au[i], e, "{:?} lane {}", arch, i);
                    }
                    let cp = ((f.z * EVAL_SCALE) as i32).clamp(-EVAL_MAX, EVAL_MAX);
                    assert!((cp - nnue_eval(&q, &acc, &b)).abs() <= 1, "{:?}: cp {} vs {}", arch, cp, nnue_eval(&q, &acc, &b));
                }
            }
        }
    }

    /// Whether a process with this id still runs. Unknown platforms and failed checks answer yes, so nothing is removed then.
    fn process_alive(pid: u32) -> bool {
        if cfg!(target_os = "linux") {
            return Path::new(&format!("/proc/{}", pid)).exists();
        }
        if cfg!(windows) {
            return std::process::Command::new("tasklist")
                .args(["/FI", &format!("PID eq {}", pid), "/NH", "/FO", "CSV"])
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).contains(&format!("\"{}\"", pid)))
                .unwrap_or(true);
        }
        true
    }

    /// A fresh, empty scratch directory under the system temp dir. Tests do not always remove their own, and several sessions
    /// run the suite many times a day (2026-12-02: 123 left-over directories, 64 GB, filled C:). So left-over directories
    /// named exactly rnnue_<tag>_<pid> are removed first, but only when they are older than an hour AND their process has
    /// ended: two suites running at once never remove each other's directories.
    fn scratch_dir(tag: &str) -> PathBuf {
        let tmp = std::env::temp_dir();
        let prefix = format!("rnnue_{}_", tag);
        if let Ok(rd) = fs::read_dir(&tmp) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let Some(pid) = name.strip_prefix(&prefix).and_then(|p| p.parse::<u32>().ok()) else { continue };
                let old = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|a| a.as_secs() > 3600);
                if old && pid != std::process::id() && e.path().is_dir() && !process_alive(pid) {
                    let _ = fs::remove_dir_all(e.path());
                }
            }
        }
        let d = tmp.join(format!("{}{}", prefix, std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_v3(path: &Path, recs: &[PosRec]) {
        let mut buf = Vec::new();
        write_data_header(&mut buf).unwrap();
        for r in recs {
            r.encode(&mut buf);
        }
        fs::write(path, buf).unwrap();
    }

    fn read_all(path: &Path) -> Vec<PosRec> {
        let mut r = SampleReader::open(path).unwrap();
        let mut out = Vec::new();
        let mut chunk = Vec::new();
        while r.read_chunk(1000, &mut chunk).unwrap() > 0 {
            out.append(&mut chunk);
        }
        out
    }

    #[test]
    fn export_text_roundtrips_through_convert_txt_to_bin() {
        let dir = scratch_dir("export");
        let mut recs = Vec::new();
        for (i, b) in random_walk(KIWIPETE, 60, 9).iter().enumerate() {
            let mut b = *b;
            b.halfmoves = (i * 3 % 90) as u16;
            recs.push(PosRec::from_board(&b, (i as i32 * 37) % 900 - 450, [0.0, 0.5, 1.0][i % 3]));
        }
        let (bin, txt, back) = (dir.join("a.bin"), dir.join("a.txt"), dir.join("b.bin"));
        write_v3(&bin, &recs);
        assert_eq!(export_text(&bin, &txt).unwrap(), recs.len());
        let text = fs::read_to_string(&txt).unwrap();
        assert_eq!(text.lines().count(), recs.len());
        for line in text.lines() {
            let parts: Vec<&str> = line.split('|').map(str::trim).collect();
            assert_eq!(parts.len(), 3, "{}", line);
            assert!(Board::from_fen(parts[0]).is_some() && parts[1].parse::<i32>().is_ok() && parts[2].parse::<f32>().is_ok());
        }
        assert_eq!(convert_txt_to_bin(&txt, &back).unwrap(), recs.len());
        let got = read_all(&back);
        assert_eq!(got.len(), recs.len());
        for (a, b) in recs.iter().zip(&got) {
            assert_eq!((a.occ, a.pcs, a.stm, a.result), (b.occ, b.pcs, b.stm, b.result));
            // The export undoes the 50-move damping once and writes clock 0, so a re-import
            // carries the undamped score and is never damped twice.
            assert_eq!((i32::from(b.score), b.halfmoves), (a.undamped_score(), 0));
            assert_eq!(b.undamped_score(), a.undamped_score());
        }
        // Legacy fixed-target records (no score / result) are skipped.
        let legacy = dir.join("legacy.bin");
        let mut raw = vec![0u8; V2_RECORD];
        let start = Board::startpos();
        let mut occ = start.occ[2];
        let mut n = 0;
        while occ != 0 {
            let sq = pop_lsb(&mut occ);
            let p = start.mailbox[sq] as usize;
            let f = ((p / 6) * 384 + (p % 6) * 64 + sq) as u16;
            raw[2 * n..2 * n + 2].copy_from_slice(&f.to_le_bytes());
            n += 1;
        }
        raw[128] = n as u8;
        raw[132..136].copy_from_slice(&0.6f32.to_le_bytes());
        fs::write(&legacy, [raw.clone(), raw].concat()).unwrap();
        assert_eq!(read_all(&legacy).len(), 2, "legacy records decode");
        assert_eq!(export_text(&legacy, &dir.join("l.txt")).unwrap(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn posrec_to_board_roundtrip_and_rejection() {
        for (fen, _, _) in PERFT_SUITE {
            for mut b in random_walk(fen, 30, 21) {
                b.halfmoves = b.halfmoves.min(100);
                let r = PosRec::from_board(&b, 12, 1.0);
                let back = r.to_board().expect("legal position");
                assert_eq!((back.pieces, back.stm, back.halfmoves), (b.pieces, b.stm, b.halfmoves));
                assert_eq!(back.h.pawn, b.h.pawn, "hashes recomputed");
                let (mut e1, mut e2) = (Vec::new(), Vec::new());
                r.encode(&mut e1);
                PosRec::from_board(&back, 12, 1.0).encode(&mut e2);
                assert_eq!(e1, e2);
            }
        }
        // The side not to move in check is rejected, as is a record without both kings.
        let mut b = Board::empty();
        b.put(KING, 4);
        b.put(ROOK, 12);
        b.put(6 + KING, 60);
        assert!(PosRec::from_board(&b, 0, 0.5).to_board().is_none(), "black king en prise with white to move");
        b.stm = BLACK;
        assert!(PosRec::from_board(&b, 0, 0.5).to_board().is_some());
        let mut nk = Board::empty();
        nk.put(KING, 4);
        assert!(PosRec::from_board(&nk, 0, 0.5).to_board().is_none());
    }

    #[test]
    fn raw_export_import_preserves_the_quantised_net() {
        let dir = scratch_dir("raw");
        for arch in [NetArch::default(), NetArch { threats: true, pawns: true, act: Activation::SCReLU, scheme: BucketScheme::PieceCountStructure, tdrop: 0, xw: 0 }, NetArch { threats: true, pawns: false, act: Activation::CReLU, scheme: BucketScheme::PieceCount, tdrop: TDROP_KING_TARGETS | TDROP_DEFENCES, xw: 0 }] {
            let mut net = NeuralNet::new_random_arch(arch);
            let nb = arch.buckets();
            // Non-zero factor rows so the export has something to fold.
            let mut s = 7u64;
            for v in &mut net.ft_w[INPUT_SIZE * HIDDEN_SIZE..] {
                *v = rand_f32_sym(&mut s) * 0.05;
            }
            for v in &mut net.psqt[INPUT_SIZE * nb..] {
                *v = rand_f32_sym(&mut s) * 0.2;
            }
            let nx = arch.extra_rows();
            for v in &mut net.x_w[nx * HIDDEN_SIZE..] {
                *v = rand_f32_sym(&mut s) * 0.02;
            }
            let path = dir.join("n.raw");
            let p = path.to_str().unwrap();
            net.export_raw(p).unwrap();
            let back = NeuralNet::import_raw(p, arch).unwrap();
            let (a, b) = (QuantizedNet::from_f32(&net), QuantizedNet::from_f32(&back));
            assert!(a.ft_w[..] == b.ft_w[..] && a.ft_b.0 == b.ft_b.0 && a.psqt[..] == b.psqt[..] && a.x_w[..] == b.x_w[..]);
            assert!(a.l1_w[..] == b.l1_w[..] && a.l1_b[..] == b.l1_b[..] && a.l2_w[..] == b.l2_w[..] && a.l2_b[..] == b.l2_b[..] && a.l3_w[..] == b.l3_w[..] && a.l3_b == b.l3_b);
            let (ea, eb) = (Evaluator::Nnue(Arc::new(a)), Evaluator::Nnue(Arc::new(b)));
            for bd in random_walk(KIWIPETE, 20, 4) {
                assert_eq!(evaluate_static(&bd, &ea), evaluate_static(&bd, &eb));
            }
            // Without the PSQT tensor: detected from the size, PSQT imports as zero.
            let bytes = fs::read(&path).unwrap();
            let ps0 = (INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE) * 4;
            let no_psqt = [&bytes[..ps0], &bytes[ps0 + INPUT_SIZE * nb * 4..]].concat();
            let np = dir.join("np.raw");
            fs::write(&np, &no_psqt).unwrap();
            let back2 = NeuralNet::import_raw(np.to_str().unwrap(), arch).unwrap();
            let c = QuantizedNet::from_f32(&back2);
            let a = QuantizedNet::from_f32(&net);
            assert!(c.psqt.iter().all(|&v| v == 0) && c.ft_w[..] == a.ft_w[..] && c.l1_w[..] == a.l1_w[..] && c.x_w[..] == a.x_w[..]);
            // Wrong sizes (e.g. the wrong arch) and non-finite weights are rejected.
            let bad = dir.join("bad.raw");
            fs::write(&bad, &bytes[..bytes.len() - 4]).unwrap();
            assert_eq!(NeuralNet::import_raw(bad.to_str().unwrap(), arch).err().map(|e| e.kind()), Some(io::ErrorKind::InvalidData));
            let other = NetArch { threats: !arch.threats, ..arch };
            assert!(NeuralNet::import_raw(p, other).is_err());
            let mut nan = bytes.clone();
            nan[ps0 + 8..ps0 + 12].copy_from_slice(&f32::NAN.to_le_bytes());
            fs::write(&bad, &nan).unwrap();
            assert!(NeuralNet::import_raw(bad.to_str().unwrap(), arch).is_err());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hash_split_is_deterministic_duplicate_safe_and_sized() {
        let mut distinct = std::collections::HashMap::new();
        for seed in 1..=6 {
            for (fen, _, _) in PERFT_SUITE {
                for b in random_walk(fen, 150, seed) {
                    let r = PosRec::from_board(&b, 0, 0.5);
                    distinct.insert(r.split_hash(), r);
                }
            }
        }
        assert!(distinct.len() > 2000, "{}", distinct.len());
        // Duplicates (same pieces and side, any score / result / clock) share a side of the split.
        let thr = validation_threshold_for(50_000_000, VALIDATION_SAMPLES);
        for r in distinct.values().take(300) {
            let dup = PosRec { score: -r.score - 77, result: 2 - r.result, halfmoves: 37, ..*r };
            assert_eq!(dup.split_hash(), r.split_hash());
            assert_eq!(dup.in_validation(thr), r.in_validation(thr));
            let copy = *r;
            assert_eq!(r.split_hash(), copy.split_hash(), "deterministic");
        }
        // The side to move is part of the key.
        let r = *distinct.values().next().unwrap();
        assert_ne!(PosRec { stm: 1 - r.stm, ..r }.split_hash(), r.split_hash());
        // A quarter threshold holds out a quarter of the distinct positions (5 sigma band).
        let n = distinct.len() as f64;
        let held = distinct.values().filter(|r| r.in_validation(u64::MAX / 4)).count() as f64;
        assert!((held / n - 0.25).abs() < 5.0 * (0.25 * 0.75 / n).sqrt(), "{} of {}", held, n);
        // Thresholds: about VALIDATION_SAMPLES positions, clamped to [0.1 %, 2 %].
        let frac = |t: u64| validation_threshold_for(t, VALIDATION_SAMPLES) as f64 / u64::MAX as f64;
        assert!((frac(VALIDATION_SAMPLES * 100) - 0.01).abs() < 1e-9);
        assert!((frac(1_000) - 0.02).abs() < 1e-9 && (frac(u64::MAX / 2) - 0.001).abs() < 1e-9);
    }

    // ---------------- 6.3: search, time management, SMP, SPSA groups ----------------

    #[test]
    fn cuckoo_table_holds_every_reversible_move() {
        let c = &*CUCKOO;
        assert_eq!(c.moves.iter().filter(|m| m.is_some()).count(), CUCKOO_MOVES);
        let mut found = 0;
        for p in 0..12 {
            if p % 6 == PAWN {
                continue;
            }
            for s1 in 0..64 {
                for s2 in s1 + 1..64 {
                    let key = ZOB.piece[p][s1] ^ ZOB.piece[p][s2] ^ ZOB.side;
                    if piece_attacks(p % 6, p / 6, s1, 0) & bit(s2) != 0 {
                        assert_eq!(c.lookup(key), Some((s1, s2)));
                        found += 1;
                    } else {
                        assert_eq!(c.lookup(key), None);
                    }
                }
            }
        }
        assert_eq!(found, 3668);
        // Pawn pushes are irreversible and never stored.
        assert_eq!(c.lookup(ZOB.piece[PAWN][8] ^ ZOB.piece[PAWN][16] ^ ZOB.side), None);
    }

    /// Plays `line` on a fresh context rooted at `fen`, recording keys like the search does.
    fn play_line(fen: &str, line: &[&str]) -> SearchContext {
        let root = Board::from_fen(fen).unwrap();
        let mut ctx = SearchContext::new();
        ctx.begin_search(&root, &[root.h.key]);
        for (ply, u) in line.iter().enumerate() {
            let key = ctx.board.h.key;
            ctx.set_key(ply, key);
            let m = ctx.board.parse_uci(u).unwrap_or_else(|| panic!("{} illegal", u));
            ctx.do_move(ply, m, None);
        }
        ctx
    }

    #[test]
    fn upcoming_repetition_is_found_inside_the_tree_only() {
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        // 1. e4 Nf6 2. Nf3 Ng8: Nf3-g1 recreates the position after 1. e4 (ply 1).
        let ctx = play_line(start, &["e2e4", "g8f6", "g1f3", "f6g8"]);
        let (key, hm) = (ctx.board.h.key, ctx.board.halfmoves);
        assert!(ctx.has_game_cycle(4, key, hm));
        assert!(!ctx.has_game_cycle(4, key, 2), "the 50-move clock bounds the scan");
        let mut blocked = play_line(start, &["e2e4", "g8f6", "g1f3", "f6g8"]);
        blocked.null_floor[4] = blocked.root_idx + 2;
        assert!(!blocked.has_game_cycle(4, key, hm), "never across a null move");
        // The repeated position is the root itself: not strictly inside the tree.
        let ctx = play_line(start, &["g1f3", "g8f6", "f3g1"]);
        assert!(!ctx.has_game_cycle(3, ctx.board.h.key, ctx.board.halfmoves));
        // The opponent's moves must cancel out: Ng8-f6 then Nb8-c6 is no cycle.
        let ctx = play_line(start, &["e2e4", "g8f6", "g1f3", "b8c6"]);
        assert!(!ctx.has_game_cycle(4, ctx.board.h.key, ctx.board.halfmoves));
        // A queen detour (a2-b3-a4) closes with Qa4-a2 only when a3 is empty.
        let line = ["e1f1", "h5h6", "a2b3", "h6g6", "b3a4", "g6h5"];
        let open = play_line("8/8/8/7k/8/8/Q7/4K3 w - - 0 1", &line);
        assert!(open.has_game_cycle(6, open.board.h.key, open.board.halfmoves));
        let shut = play_line("8/8/8/7k/8/P7/Q7/4K3 w - - 0 1", &line);
        assert!(!shut.has_game_cycle(6, shut.board.h.key, shut.board.halfmoves), "a3 blocks the queen");
    }

    fn shared(tt: &Arc<TranspositionTable>, p: SearchParams) -> SharedState {
        SharedState::new(Arc::clone(tt), classical(), None, Arc::new(SearchSignals::new(false)), Arc::new(Tunables::new(p)))
    }

    #[test]
    fn draw_score_jitter_is_bounded_and_switchable() {
        let tt = Arc::new(TranspositionTable::new(1));
        let limits = SearchLimits { print_info: false, ..SearchLimits::depth(1) };
        for jitter in [0, 1, 3] {
            let sh = shared(&tt, SearchParams { draw_jitter: jitter, ..SearchParams::default() });
            let mut ctx = SearchContext::new();
            let mut s = Searcher::new(&sh, &mut ctx, &limits, 0);
            let mut seen = std::collections::BTreeSet::new();
            for n in 0..16 {
                s.nodes = n;
                seen.insert(s.draw_score());
            }
            let want: std::collections::BTreeSet<i32> = if jitter == 0 { [0].into() } else { [-jitter, jitter].into() };
            assert_eq!(seen, want);
        }
        // Bare kings: every line is a draw, scored within the jitter.
        let sh = shared(&tt, SearchParams::default());
        let mut ctx = SearchContext::new();
        let limits = SearchLimits { print_info: false, ..SearchLimits::depth(7) };
        let b = Board::from_fen("8/8/4k3/8/8/4K3/8/8 w - - 0 1").unwrap();
        assert!(search_sync(&sh, &mut ctx, &b, &[b.h.key], &limits).score.abs() <= SearchParams::default().draw_jitter);
    }

    #[test]
    fn threats_match_brute_force_and_mirror() {
        for (fen, _, _) in PERFT_SUITE.iter().take(6) {
            for b in random_walk(fen, 40, 3) {
                for us in [WHITE, BLACK] {
                    let t = b.threats(us);
                    let them = 1 - us;
                    let mut want = Threats::default();
                    for sq in 0..64 {
                        let att = b.attackers_to(sq, b.occ[2]) & b.occ[them];
                        let by = |roles: &[usize]| roles.iter().any(|&r| att & b.bb(them, r) != 0);
                        let s = bit(sq);
                        if by(&[PAWN]) {
                            want.by_pawn |= s;
                        }
                        if by(&[PAWN, KNIGHT, BISHOP]) {
                            want.by_minor |= s;
                        }
                        if by(&[PAWN, KNIGHT, BISHOP, ROOK]) {
                            want.by_rook |= s;
                        }
                        if att != 0 {
                            want.all |= s;
                        }
                    }
                    assert_eq!(t, want, "{} us {}", b.to_fen(), us);
                    let m = Board::from_fen(&mirror_fen(&b.to_fen())).unwrap();
                    let tm = m.threats(1 - us);
                    let flip = |x: u64| x.swap_bytes();
                    assert_eq!((flip(tm.by_pawn), flip(tm.by_minor), flip(tm.by_rook), flip(tm.all)), (t.by_pawn, t.by_minor, t.by_rook, t.all));
                }
            }
        }
    }

    #[test]
    fn threat_escape_bonus_and_threat_indexed_history() {
        let w = OrderWeights::from_params(&SearchParams::default());
        // White queen d4 attacked by the knight on c6, which also covers b4 and e5.
        let b = Board::from_fen("4k3/8/2n5/8/3Q4/8/8/4K3 w - - 0 1").unwrap();
        let t = b.threats(WHITE);
        let sq = |s: &str| (s.as_bytes()[0] - b'a') as usize + 8 * (s.as_bytes()[1] - b'1') as usize;
        let (d4, h4, e5, b4) = (sq("d4"), sq("h4"), sq("e5"), sq("b4"));
        assert!(t.by_minor & bit(d4) != 0 && t.by_minor & bit(h4) == 0 && t.by_minor & bit(e5) != 0);
        assert_eq!(escape_bonus(&t, QUEEN, d4, h4, &w), w.threat_queen, "escape to a safe square");
        assert_eq!(escape_bonus(&t, QUEEN, d4, e5, &w), 0, "still attacked by the knight");
        assert_eq!(escape_bonus(&t, QUEEN, d4, b4, &w), 0, "c6 knight attacks b4");
        assert_eq!(escape_bonus(&t, ROOK, h4, d4, &w), 0, "not threatened at all");
        // Knight b4 attacked by the c5 pawn: safe squares earn the minor bonus, d4 (also hit by
        // the pawn) does not.
        let b2 = Board::from_fen("4k3/8/8/2p5/1N6/8/8/4K3 w - - 0 1").unwrap();
        let t2 = b2.threats(WHITE);
        assert_eq!(escape_bonus(&t2, KNIGHT, sq("b4"), sq("a6"), &w), w.threat_minor);
        assert_eq!(escape_bonus(&t2, KNIGHT, sq("b4"), sq("d5"), &w), w.threat_minor);
        assert_eq!(escape_bonus(&t2, KNIGHT, sq("b4"), sq("d4"), &w), 0);
        assert_eq!(escape_bonus(&t2, BISHOP, sq("b4"), sq("a5"), &w), w.threat_minor);
        assert_eq!(escape_bonus(&t2, KNIGHT, sq("e1"), sq("f3"), &w), 0, "not attacked");

        // History updates land in the slot of the move's threat class, low-ply only near the root.
        let mut ctx = SearchContext::new();
        ctx.begin_search(&b, &[b.h.key]);
        ctx.threats[1] = t;
        ctx.update_quiet(1, WHITE, d4, h4, QUEEN, 2000);
        assert!(ctx.butterfly[WHITE][1][0][d4][h4] > 0 && ctx.butterfly[WHITE][0][0][d4][h4] == 0);
        assert!(ctx.low_ply[1][d4][h4] > 0);
        ctx.threats[6] = t;
        ctx.update_quiet(6, WHITE, d4, e5, QUEEN, 2000);
        assert!(ctx.butterfly[WHITE][1][1][d4][e5] > 0 && ctx.low_ply.iter().all(|p| p[d4][e5] == 0));
        // Ordering = history + low-ply term + escape bonus; history alone drives pruning / LMR.
        let m = Mv::new(d4, h4, F_QUIET);
        let qt = ctx.quiet();
        let low = i32::from(ctx.low_ply[1][d4][h4]) * w.lowply / 32;
        assert_eq!(qt.order(&b, 1, m), qt.hist(&b, 1, m) + low + w.threat_queen);
        let pawn = i32::from(ctx.pawn_hist[pawn_bucket(b.h.pawn)][QUEEN][h4]) * w.pawnhist / 64;
        assert!(pawn > 0, "the pawn-structure history learned the move too");
        assert_eq!(qt.hist(&b, 1, m), i32::from(ctx.butterfly[WHITE][1][0][d4][h4]) + pawn);
        // A new search clears the low-ply table but keeps the butterfly history.
        ctx.begin_search(&b, &[b.h.key]);
        assert!(ctx.low_ply[1][d4][h4] == 0 && ctx.butterfly[WHITE][1][0][d4][h4] > 0);
        assert_eq!(ctx.threats[0], b.threats(b.stm), "root threats set by begin_search");
    }

    #[test]
    fn continuation_correction_follows_the_previous_move() {
        let p = SearchParams::default();
        let mut ctx = SearchContext::new();
        let b = Board::startpos();
        ctx.begin_search(&b, &[b.h.key]);
        ctx.cont_key[0] = Some((KNIGHT, 21));
        let raw = 40;
        assert_eq!(ctx.corrected_eval(raw, 1, &p), raw);
        for _ in 0..40 {
            ctx.update_correction(1, 8, 300, &p);
        }
        let with = ctx.corrected_eval(raw, 1, &p);
        assert!(ctx.cont_corr[WHITE][KNIGHT][21] > 0 && with > raw);
        ctx.cont_key[0] = None;
        let without = ctx.corrected_eval(raw, 1, &p);
        assert!(raw < without && without < with, "{} {} {}", raw, without, with);
        ctx.cont_key[0] = Some((KNIGHT, 21));
        assert_eq!(ctx.corrected_eval(raw, 1, &SearchParams { corr_w_cont: 0, ..p }), without);
        assert_eq!(ctx.corrected_eval(raw, 0, &p), without, "no previous move at the root");
        ctx.cont_key[0] = Some((BISHOP, 21));
        assert_eq!(ctx.corrected_eval(raw, 1, &p), without, "keyed by the previous piece");
    }

    #[test]
    fn tt_stores_the_raw_static_eval() {
        let tt = Arc::new(TranspositionTable::new(8));
        let sh = shared(&tt, SearchParams::default());
        let mut ctx = SearchContext::new();
        // Large corrections everywhere: corrected and raw evals differ in every position.
        ctx.pawn_corr.iter_mut().flatten().for_each(|v| *v = 12_000);
        let root = Board::from_fen(KIWIPETE).unwrap();
        let limits = SearchLimits { print_info: false, ..SearchLimits::depth(5) };
        let _ = search_sync(&sh, &mut ctx, &root, &[root.h.key], &limits);
        let mut checked = 0;
        for &m in root.gen_legal().as_slice() {
            let mut c = root;
            c.make_move(m);
            if c.in_check() {
                continue;
            }
            if let Some(hit) = tt.probe(c.h.key, 1) {
                let raw = evaluate_static(&c, &sh.eval);
                assert_eq!(hit.eval, raw, "stored eval of {} must be raw", c.to_fen());
                ctx.board = c;
                assert_ne!(ctx.corrected_eval(raw, 1, &sh.tune.p), raw);
                checked += 1;
            }
        }
        assert!(checked > 10, "{}", checked);
    }

    #[test]
    fn tt_replacement_prefers_old_shallow_non_pv_entries() {
        let mk = |depth: u64, gen: u64, pv: bool| depth << 48 | (gen & GEN_MASK) << 58 | u64::from(pv) << 63 | 1;
        assert_eq!(replace_quality(mk(10, 3, false), 3, 8), 10);
        assert_eq!(replace_quality(mk(10, 3, true), 3, 8), 12, "TT-PV entries are worth two plies");
        assert_eq!(replace_quality(mk(10, 1, false), 3, 8), -6, "8 per generation of age");
        assert_eq!(replace_quality(mk(10, 31, false), 0, 8), 2, "the 5-bit generation wraps");
        // D36: tt_age_w sets the penalty per generation; 64 puts any older entry below every
        // current one (depths are at most 255, but a real search stays far below 64 plies).
        assert_eq!(replace_quality(mk(10, 1, false), 3, 64), 10 - 128);
        assert_eq!(SearchParams::default().tt_age_w, 8);
        // A full cluster of same-depth entries, one without the PV bit: it is replaced first.
        for (compact, n) in [(false, TT_CLUSTER_SIZE as u64), (true, TT_COMPACT_SIZE as u64)] {
            let tt = TranspositionTable::with_layout(1, compact);
            let base = 0x8000_0000_0000_0000u64;
            assert_eq!(tt.index(base), tt.index(base + n));
            for i in 0..n {
                tt.store(base + i, 9, 0, 10, 0, Bound::Lower, 0, PvFlags::sticky(i != 2));
            }
            tt.store(base + n, 1, 0, 10, 0, Bound::Lower, 0, PvFlags::NONE);
            let present: Vec<bool> = (0..=n).map(|i| tt.probe(base + i, 0).is_some()).collect();
            assert_eq!(present.iter().filter(|&&p| p).count() as u64, n, "{:?}", present);
            assert!(!present[2], "the non-PV entry was replaced ({})", if compact { "compact" } else { "wide" });
            assert_eq!(tt.capacity(), tt.len() * n as usize);
        }
    }

    #[test]
    fn singular_lmr_and_research_helpers() {
        let p = SearchParams::default();
        // Singular margin: base/64 per ply, more on TT-PV positions off the PV.
        assert_eq!(singular_beta(&p, 100, 8, false, false, false), 100 - p.se_margin_base * 8 / 64);
        assert_eq!(singular_beta(&p, 100, 8, true, true, false), singular_beta(&p, 100, 8, false, false, false), "PV nodes use the base");
        assert_eq!(singular_beta(&p, 100, 8, true, false, false), 100 - (p.se_margin_base + p.se_margin_ttpv) * 8 / 64);
        // D22: exact TT bounds halve the base margin at the 6.9 default of 50 %; 100 % keeps it.
        let full = SearchParams { se_exact_pct: 100, ..p };
        assert_eq!(singular_beta(&full, 100, 8, false, false, true), singular_beta(&full, 100, 8, false, false, false));
        assert_eq!(p.se_exact_pct, 50);
        assert_eq!(singular_beta(&p, 100, 8, true, false, true), 100 - (p.se_margin_base / 2 + p.se_margin_ttpv) * 8 / 64);
        // Extensions: 1 / 2 / 3, triple only for quiet TT moves, nothing extra on the PV or past the budget.
        let sb = 50;
        assert_eq!(singular_extension(&p, sb - 1, sb, false, false, 0, 8, false), 1);
        assert_eq!(singular_extension(&p, sb - p.se_double_margin - 1, sb, false, false, 0, 8, false), 2);
        assert_eq!(singular_extension(&p, sb - p.se_triple_margin - 1, sb, false, false, 0, 8, false), 3);
        assert_eq!(singular_extension(&p, sb - p.se_triple_margin - 1, sb, false, true, 0, 8, false), 2, "capture TT move");
        assert_eq!(singular_extension(&p, sb - 500, sb, true, false, 0, 8, false), 1, "PV node");
        assert_eq!(singular_extension(&p, sb - 500, sb, false, false, p.se_double_max as u8, 8, false), 1, "budget used up");
        // LMR adjustments for TT-PV, cut nodes and child cutoff counts (1/1024 ply).
        assert_eq!(lmr_tt_adjust(&p, false, false, 0), 0);
        assert_eq!(lmr_tt_adjust(&p, true, false, 0), -p.lmr_ttpv);
        assert_eq!(lmr_tt_adjust(&p, false, true, 0), p.lmr_cut_nonpv);
        assert_eq!(lmr_tt_adjust(&p, true, true, 0), -p.lmr_ttpv, "TT-PV cut nodes get no extra reduction");
        let c = p.lmr_cutoff_cnt as u32;
        assert_eq!((lmr_tt_adjust(&p, false, false, c), lmr_tt_adjust(&p, false, false, c + 1)), (0, p.lmr_cutoff_w));
        // Re-search depth: deeper on a big fail-high, shallower when barely above the best.
        assert_eq!(research_depth(&p, 6, 100 + p.deeper_margin + 13, 100), 7);
        assert_eq!(research_depth(&p, 6, 100 + p.shallower_margin - 1, 100), 5);
        assert_eq!(research_depth(&p, 6, 100 + p.shallower_margin + 1, 100), 6);
        // The RFP margin widens on TT-PV positions.
        assert_eq!(rfp_margin(&p, 0, 4, false, false, true, 0, 0, false), 4 * (p.rfp_mult + p.rfp_ttpv));
    }

    #[test]
    fn search_is_deterministic_and_keeps_finding_mates() {
        let tt = Arc::new(TranspositionTable::new(8));
        let limits = SearchLimits { print_info: false, ..SearchLimits::depth(9) };
        let run = |p: SearchParams, fen: &str| {
            tt.clear();
            let sh = shared(&tt, p);
            let mut ctx = SearchContext::new();
            let b = Board::from_fen(fen).unwrap();
            search_sync(&sh, &mut ctx, &b, &[b.h.key], &limits)
        };
        let d = SearchParams::default();
        let (a, b) = (run(d, KIWIPETE), run(d, KIWIPETE));
        assert_eq!((a.best, a.score, a.nodes, a.pv.clone()), (b.best, b.score, b.nodes, b.pv.clone()), "single-thread search is deterministic");
        // Mates in 2 and 3, with every new search feature switched to its extreme.
        let variants = [
            d,
            SearchParams { cuckoo: 0, draw_jitter: 0, ..d },
            SearchParams { lmr_ttpv: 2048, lmr_cut_nonpv: 2048, lmr_cutoff_cnt: 1, lmr_nonpv: 2048, ..d },
            SearchParams { lmr_int: 1, caphist_threat: 0, qs_sp_blend: 0, se_neg_alpha: 0, tt_compact: 0, ..d },
            SearchParams { pawnhist_w: 96, prior_bonus: 200, ttmove_malus: 200, lmr_tthist: 2048, lmr_worsening: 1024, hd_ext_r: 1, hd_red_sum: 1, corr_w_cont2: 96, ..d },
            SearchParams { se_triple_margin: 30, se_double_margin: 5, se_margin_ttpv: 128, se_triple_cap: 0, se_double_ttpv: 0, ..d },
            SearchParams { deeper_margin: 10, shallower_margin: 30, rfp_ttpv: 120, ..d },
        ];
        for v in variants {
            for (fen, mate) in [
                ("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1", 1), // Qxf7#
                ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 1),                              // Rd8#
                ("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", 3),                              // Rxh7+ Kxh7 Rh6#... mate in 3
            ] {
                let r = run(v, fen);
                assert_eq!(r.score, MATE - (2 * mate - 1), "{} {:?}", fen, r.best.map(|m| m.to_uci()));
            }
        }
    }

    #[test]
    fn root_dominance_and_instability_drive_time() {
        let rm = |m: u16, nodes: u64| RootMove { mv: Mv(m), score: 0, prev_score: 0, nodes, pv: Vec::new() };
        let roots = [rm(1, 900), rm(2, 60), rm(3, 40)];
        assert!(root_dominates(&roots, Mv(1), 88));
        assert!(!root_dominates(&roots, Mv(1), 95));
        assert!(!root_dominates(&roots, Mv(2), 10), "only the committed best move can dominate");
        assert!(!root_dominates(&roots, Mv::NONE, 10));
        assert!(!root_dominates(&[rm(1, 10)], Mv(1), 10), "a single move is handled elsewhere");
        assert!(!root_dominates(&[rm(1, 0), rm(2, 0)], Mv(1), 10));
        let p = SearchParams::default();
        let spread = [rm(1, 300), rm(2, 350), rm(3, 350)];
        let calm = time_scale(&p, &spread, 2, 0, 0, 10, 0.0);
        assert!(time_scale(&p, &spread, 2, 0, 0, 10, 2.0) > calm, "best-move changes buy time");
        assert!((time_scale(&p, &spread, 2, 0, 0, 10, 2.0) / calm - (1.0 + 2.0 * f64::from(p.tm_instab_pct) / 100.0)).abs() < 1e-9);
        let off = SearchParams { tm_instab_pct: 0, ..p };
        assert_eq!(time_scale(&off, &spread, 2, 0, 0, 10, 5.0), time_scale(&off, &spread, 2, 0, 0, 10, 0.0));
        assert!(time_scale(&p, &spread, 0, 0, 0, 10, 1e9) <= 3.0, "bounded");
    }

    #[test]
    fn mid_iteration_stop_only_with_a_clock() {
        let tt = Arc::new(TranspositionTable::new(1));
        let sh = shared(&tt, SearchParams::default());
        let mut ctx = SearchContext::new();
        let rm = |m: u16, nodes: u64| RootMove { mv: Mv(m), score: 0, prev_score: 0, nodes, pv: Vec::new() };
        let roots = [rm(1, 990), rm(2, 10)];
        let timed = SearchLimits { soft_time: Some(Duration::ZERO), ..SearchLimits::depth(20) };
        let mut s = Searcher::new(&sh, &mut ctx, &timed, 0);
        s.root_depth = 10;
        s.committed_best = Mv(1);
        assert!(s.dominant_stop(&roots));
        s.root_depth = 5;
        assert!(!s.dominant_stop(&roots), "never in the first iterations");
        s.root_depth = 10;
        s.tid = 1;
        assert!(!s.dominant_stop(&roots), "helpers never decide");
        let fixed = SearchLimits::depth(20);
        let mut s = Searcher::new(&sh, &mut ctx, &fixed, 0);
        s.root_depth = 10;
        s.committed_best = Mv(1);
        assert!(!s.dominant_stop(&roots), "no soft clock, no early stop");
    }

    #[test]
    fn smp_shallow_helpers_and_skip_toggle() {
        let mk = |m: u16, score: i32, depth: i32, nodes: u64| ThreadResult { depth, score, best: Some(Mv(m)), pv: vec![Mv(m)], nodes };
        // A shallow helper with a better score and most of the nodes no longer decides.
        let r = select_best_thread(&[mk(1, 20, 14, 1_000), mk(2, 25, 10, 1_000_000)]);
        assert_eq!(r.best, Some(Mv(1)));
        // ... unless it proved a win.
        let r = select_best_thread(&[mk(1, 20, 15, 1_000), mk(2, MATE - 5, 9, 10)]);
        assert_eq!(r.best, Some(Mv(2)));
        // Within the gap it still competes normally.
        let r = select_best_thread(&[mk(1, 20, 14, 1_000), mk(2, 60, 12, 1_000)]);
        assert_eq!(r.best, Some(Mv(2)));
        // Shallow votes are quartered: two shallow helpers backing a deep thread's move no longer
        // outvote two deep threads (unquartered: 16 + 2 x 12 = 40 > 32 depth units).
        let r = select_best_thread(&[mk(1, 20, 16, 1_000), mk(1, 20, 16, 1_000), mk(2, 20, 16, 1_000), mk(2, 20, 12, 1_000), mk(2, 20, 12, 1_000)]);
        assert_eq!(r.best, Some(Mv(1)));
        // smp_skip switches helper depth skipping off; the main thread never skips.
        let tt = Arc::new(TranspositionTable::new(1));
        let limits = SearchLimits::depth(20);
        for (skip, want) in [(1, true), (0, false)] {
            let sh = shared(&tt, SearchParams { smp_skip: skip, ..SearchParams::default() });
            let mut ctx = SearchContext::new();
            let s = Searcher::new(&sh, &mut ctx, &limits, 1);
            assert_eq!((1..20).any(|d| s.skips_iteration(d, 20)), want);
            assert!(!s.skips_iteration(20, 20), "never the last iteration");
            let mut ctx0 = SearchContext::new();
            let s0 = Searcher::new(&sh, &mut ctx0, &limits, 0);
            assert!(!(1..20).any(|d| s0.skips_iteration(d, 20)));
        }
        // smp_skip = 2: no skipping, odd helpers one ply deeper (capped at the depth limit).
        let sh = shared(&tt, SearchParams { smp_skip: 2, ..SearchParams::default() });
        for tid in 0..4 {
            let mut ctx = SearchContext::new();
            let s = Searcher::new(&sh, &mut ctx, &limits, tid);
            assert!(!(1..=20).any(|d| s.skips_iteration(d, 20)));
            assert_eq!(s.iteration_depth(7, 20), 7 + i32::from(tid % 2 == 1));
            assert_eq!(s.iteration_depth(20, 20), 20);
        }
    }

    #[test]
    fn spsa_groups_partition_the_registry() {
        let mut total = 0;
        for (g, _) in PARAM_GROUPS {
            let v = params_in_group(g).unwrap();
            assert!(!v.is_empty(), "empty group {}", g);
            total += v.len();
        }
        assert!(PARAM_TABLE.iter().all(|d| param_group(d.name).is_some()), "every parameter has a group");
        assert_eq!(total, PARAM_TABLE.len(), "groups are disjoint and cover the table");
        let toggles = params_in_group("toggle").unwrap();
        // Switches: 0 / 1, except the three-way Lazy SMP helper depth scheme.
        assert!(toggles.iter().all(|d| d.min == 0 && (d.max == 1 || (d.name == "smp_skip" && d.max == 2))));
        assert_eq!(params_in_group("ALL").unwrap().len(), PARAM_TABLE.len() - toggles.len());
        assert!(params_in_group("nope").is_none() && spsa_listing(&SearchParams::default(), "nope").is_none());
        let lmr = spsa_listing(&SearchParams::default(), "lmr").unwrap();
        assert!(lmr.iter().all(|l| ["lmr_", "deeper_", "shallower_"].iter().any(|p| l.starts_with(p))) && lmr.len() >= 10);
        assert_eq!(param_group("corr_margin_pct"), Some("pruning"), "first match wins");
        assert_eq!(param_group("corr_w_cont"), Some("correction"));
        assert_eq!(param_group("cont1_w"), Some("history"));
        assert!(spsa_group_names().contains("extensions") && spsa_group_names().ends_with("all"));
    }

    // ---------------- 6.4: data formats, datagen, rescore, data tools ----------------

    /// Records from random walks over the perft suite with varied scores / results / plies.
    fn sample_recs(plies: usize, seed: u64) -> Vec<PosRec> {
        let mut v = Vec::new();
        for (i, (fen, _, _)) in PERFT_SUITE.iter().enumerate() {
            for (k, b) in random_walk(fen, plies, seed + i as u64).iter().enumerate() {
                let mut b = *b;
                b.halfmoves = b.halfmoves.min(100);
                let mut r = PosRec::from_board(&b, (k as i32 * 41) % 1200 - 600, [0.0, 0.5, 1.0][k % 3]);
                r.ply = k as u16;
                v.push(r);
            }
        }
        v
    }

    /// The Syzygy tables for tests: `$RUSTY_SYZYGY`, else the crate's `syzygy` directory. The 3-5
    /// man WDL + DTZ tables are not in the repository; CI skips the four tests that need them.
    fn test_syzygy() -> Syzygy {
        let dir = std::env::var("RUSTY_SYZYGY").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/syzygy").to_string());
        Syzygy::load(&dir).unwrap_or_else(|| panic!("no Syzygy tables in {}: copy the 3-5 man tables there or set RUSTY_SYZYGY", dir))
    }

    fn write_recs(path: &Path, version: u32, recs: &[PosRec]) {
        let mut w = DataWriter::create(path, version).unwrap();
        let mut buf = Vec::new();
        for r in recs {
            r.encode_as(version, &mut buf);
        }
        w.append(&buf).unwrap();
        w.sync().unwrap();
    }

    #[test]
    fn data_v4_roundtrip_torn_tail_and_append() {
        let dir = scratch_dir("v4");
        let recs = sample_recs(20, 3);
        for version in [DATA_VERSION, DATA_VERSION_V4] {
            let p = dir.join(format!("d{}.bin", version));
            write_recs(&p, version, &recs);
            let back = read_all(&p);
            assert_eq!(back.len(), recs.len());
            for (a, b) in recs.iter().zip(&back) {
                assert_eq!((a.occ, a.pcs, a.stm, a.result, a.score, a.halfmoves), (b.occ, b.pcs, b.stm, b.result, b.score, b.halfmoves));
                assert_eq!(b.ply, if version == DATA_VERSION_V4 { a.ply } else { PLY_UNKNOWN });
            }
            // A torn final record (crash mid-write) is invisible to readers ...
            let mut bytes = fs::read(&p).unwrap();
            bytes.extend_from_slice(&[0xAB; 13]);
            fs::write(&p, &bytes).unwrap();
            assert_eq!(SampleReader::count(&p), recs.len() as u64);
            assert_eq!(read_all(&p).len(), recs.len());
            // ... and cut off before appending, so new records stay aligned.
            let mut w = DataWriter::open_append(&p).unwrap();
            assert_eq!((w.version, w.records), (version, recs.len() as u64));
            let mut extra = Vec::new();
            recs[0].encode_as(version, &mut extra);
            w.append(&extra).unwrap();
            w.sync().unwrap();
            drop(w);
            assert_eq!(fs::metadata(&p).unwrap().len(), (DATA_HEADER_BYTES + (recs.len() + 1) * V3_RECORD) as u64);
            let all = read_all(&p);
            assert_eq!(all.len(), recs.len() + 1);
            assert_eq!(all.last().unwrap().occ, recs[0].occ);
        }
        // v4 keeps bytes 0..29 identical to v3, so no v3 field moves.
        let (mut a, mut b) = (Vec::new(), Vec::new());
        recs[5].encode_as(DATA_VERSION, &mut a);
        recs[5].encode_as(DATA_VERSION_V4, &mut b);
        assert_eq!(a[..29], b[..29]);
        assert_eq!(u16::from_le_bytes([b[29], b[30]]), recs[5].ply);
        assert!(DataWriter::open_append(&dir.join("missing.bin")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gen_openings_are_reproducible_new_and_balanced() {
        let dir = std::env::temp_dir().join(format!("rusty_genopenings_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let play = |b: &Board, from: usize, to: usize| {
            let mut c = *b;
            c.make_move(b.gen_legal().as_slice().iter().copied().find(|m| m.from() == from && m.to() == to).unwrap());
            c
        };
        let start = Board::startpos();
        let (e4, d4) = (play(&start, 12, 28), play(&start, 11, 27));
        let (e4e5, d4d5) = (play(&e4, 52, 36), play(&d4, 51, 35));
        // A four-entry Polyglot book: 1. e4 (weight 10) or 1. d4 (5), each with one reply.
        let entries = [(&start, 12, 28, 10u16), (&start, 11, 27, 5), (&e4, 52, 36, 1), (&d4, 51, 35, 1)];
        let mut bytes = Vec::new();
        for (b, from, to, w) in entries {
            bytes.extend_from_slice(&polyglot_key(b).to_be_bytes());
            bytes.extend_from_slice(&(((from << 6) | to) as u16).to_be_bytes());
            bytes.extend_from_slice(&w.to_be_bytes());
            bytes.extend_from_slice(&0u32.to_be_bytes());
        }
        let book = dir.join("tiny.bin");
        fs::write(&book, &bytes).unwrap();
        let eval = Evaluator::Classical(Arc::new(ClassicalParams::load_or_default("__none__").0));
        let cfg = |out: &str| OpeningsConfig {
            output: dir.join(out),
            book: Some(book.to_string_lossy().into_owned()),
            count: 5,
            min_plies: 2,
            max_plies: 2,
            extra_min: 0,
            extra_max: 0,
            margin: 40,
            probe_nodes: 200,
            max_cp: 10_000,
            nodes: 2_000,
            seed: 7,
            threads: 2,
        };
        // Book walks only: the two two-ply lines, each written once, then the walk budget ends.
        assert_eq!(run_gen_openings(&cfg("a.epd"), &eval).unwrap().0, 2);
        let text = fs::read_to_string(dir.join("a.epd")).unwrap();
        let mut got: Vec<&str> = text.lines().collect();
        got.sort_unstable();
        let mut want = vec![e4e5.to_fen(), d4d5.to_fen()];
        want.sort_unstable();
        assert_eq!(got, want);
        // A score window nothing fits in keeps nothing; walks that leave the book before
        // min_plies are dropped.
        assert_eq!(run_gen_openings(&OpeningsConfig { max_cp: -1, ..cfg("b.epd") }, &eval).unwrap().0, 0);
        assert_eq!(run_gen_openings(&OpeningsConfig { min_plies: 3, max_plies: 3, ..cfg("c.epd") }, &eval).unwrap().0, 0);
        // ECO seeds plus plausible plies: distinct legal positions within the score window, the
        // same file for the same settings whatever the thread count.
        let eco = |out: &str, threads| OpeningsConfig { book: None, count: 12, extra_min: 2, extra_max: 3, max_cp: 60, threads, ..cfg(out) };
        let (n, _) = run_gen_openings(&eco("d.epd", 3), &eval).unwrap();
        assert_eq!(n, 12);
        run_gen_openings(&eco("e.epd", 1), &eval).unwrap();
        let d = fs::read_to_string(dir.join("d.epd")).unwrap();
        assert_eq!(d, fs::read_to_string(dir.join("e.epd")).unwrap());
        let mut keys = std::collections::HashSet::new();
        for line in d.lines() {
            let b = Board::from_fen(line).unwrap();
            assert!(!b.in_check() && b.has_legal_move(), "{}", line);
            assert!(keys.insert(b.h.key), "duplicate {}", line);
            let mut w = RescoreWorker::new(&eval, None, 16);
            assert!(w.search(&b, 2_000).score.abs() <= 60, "{}", line);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rescore_is_deterministic_resumable_and_keeps_labels() {
        let dir = scratch_dir("rescore");
        let mut recs = sample_recs(6, 11);
        recs.truncate(36);
        let input = dir.join("in.bin");
        // A malformed record stays a (zero) placeholder: input and output records stay 1:1.
        let mut bytes = Vec::new();
        write_data_header_v(&mut bytes, DATA_VERSION_V4).unwrap();
        for (i, r) in recs.iter().enumerate() {
            if i == 7 {
                bytes.extend_from_slice(&[0u8; V3_RECORD]);
            }
            r.encode_as(DATA_VERSION_V4, &mut bytes);
        }
        fs::write(&input, &bytes).unwrap();
        let ev = classical();
        let cfg = |out: &str, threads: usize, block: usize| RescoreConfig { input: input.clone(), output: dir.join(out), nodes: 300, threads, hash_mb: 1, block, quiet: true };
        let s1 = run_rescore(&cfg("a.bin", 1, 8), &ev, None).unwrap();
        run_rescore(&cfg("b.bin", 3, 5), &ev, None).unwrap();
        let (a, b) = (fs::read(dir.join("a.bin")).unwrap(), fs::read(dir.join("b.bin")).unwrap());
        assert_eq!(a, b, "identical output for any thread count / block split");
        assert_eq!((s1.rescored, s1.invalid), (recs.len() as u64, 1));
        assert_eq!(a.len(), bytes.len());
        // Resume after a crash that tore the output mid-record.
        let c = dir.join("c.bin");
        fs::write(&c, &a[..DATA_HEADER_BYTES + 17 * V3_RECORD + 9]).unwrap();
        let s2 = run_rescore(&cfg("c.bin", 2, 8), &ev, None).unwrap();
        assert_eq!(s2.rescored + s2.invalid + s2.skipped, (recs.len() + 1 - 17) as u64);
        assert_eq!(fs::read(&c).unwrap(), a, "resumed output equals an uninterrupted run");
        // A complete output file has nothing left to do.
        assert_eq!(run_rescore(&cfg("c.bin", 2, 8), &ev, None).unwrap(), RescoreStats::default());
        // Labels are kept, scores come from the fresh search.
        let out = read_all(&dir.join("a.bin"));
        assert_eq!(out.len(), recs.len());
        let mut changed = 0;
        for (o, r) in out.iter().zip(&recs) {
            assert_eq!((o.occ, o.pcs, o.stm, o.result, o.halfmoves, o.ply), (r.occ, r.pcs, r.stm, r.result, r.halfmoves, r.ply));
            changed += usize::from(o.score != r.score);
        }
        assert!(changed > recs.len() / 2, "{} of {} scores changed", changed, recs.len());
        // With tablebases the result becomes the 50-move-consistent tablebase result.
        let sz = test_syzygy();
        let kqk = Board::from_fen("8/8/8/4k3/8/8/2Q5/4K3 w - - 0 1").unwrap();
        let p = dir.join("tb.bin");
        write_recs(&p, DATA_VERSION, &[PosRec::from_board(&kqk, 0, 0.0)]); // stored as a loss on purpose
        let cfg = RescoreConfig { input: p, output: dir.join("tb_out.bin"), nodes: 200, threads: 1, hash_mb: 1, block: 8, quiet: true };
        assert_eq!(run_rescore(&cfg, &ev, Some(sz)).unwrap().tb_results, 1);
        let o = read_all(&dir.join("tb_out.bin"));
        assert_eq!(o[0].result, 2, "KQ v K is a win for the side to move");
        assert!(i32::from(o[0].score) > 500, "{}", o[0].score);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn datagen_writes_filtered_resumable_append_safe_files() {
        let dir = scratch_dir("datagen");
        let out = dir.join("g.bin");
        let mut cfg = DatagenConfig::new(3, 400, 2);
        cfg.out = Some(out.clone());
        cfg.stop_file = dir.join("STOP");
        cfg.seed = Some(7);
        cfg.format = DATA_VERSION_V4;
        cfg.score_cap = 900;
        cfg.min_ply = 2;
        cfg.flush_secs = 1;
        cfg.dfrc_pct = 34;
        let s = run_datagen(cfg.clone(), &classical(), None).unwrap();
        assert!(s.games == 3 && s.written > 0 && !s.stopped, "{:?}", s);
        let recs = read_all(&out);
        assert_eq!(recs.len() as u64, s.records_in_file);
        let mut seen = std::collections::HashSet::new();
        for r in &recs {
            assert!(i32::from(r.score).abs() <= 900 && r.ply >= 2 && r.ply != PLY_UNKNOWN);
            assert_eq!(r.in_check(), Some(false));
            assert!(seen.insert(r.split_hash()), "write-time dedup");
        }
        // `resume` appends to the same file (and re-seeds the duplicate table from it).
        let s2 = run_datagen(DatagenConfig { resume: true, games: 2, seed: Some(8), ..cfg.clone() }, &classical(), None).unwrap();
        assert_eq!(s2.records_in_file, s.records_in_file + s2.written);
        let all = read_all(&out);
        assert_eq!(all.len() as u64, s2.records_in_file);
        let distinct: std::collections::HashSet<u64> = all.iter().map(|r| r.split_hash()).collect();
        assert_eq!(distinct.len(), all.len());
        // A STOP file blocks a start, and stops a running generation between games.
        fs::write(&cfg.stop_file, b"").unwrap();
        assert!(run_datagen(cfg.clone(), &classical(), None).is_none());
        fs::remove_file(&cfg.stop_file).unwrap();
        let stop = cfg.stop_file.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(400));
            fs::write(&stop, b"").unwrap();
        });
        let s3 = run_datagen(DatagenConfig { games: 100_000, out: Some(dir.join("h.bin")), ..cfg.clone() }, &classical(), None).unwrap();
        h.join().unwrap();
        assert!(s3.stopped && s3.games < 100_000);
        assert_eq!(read_all(&dir.join("h.bin")).len() as u64, s3.records_in_file);
        // Option parsing.
        let c = DatagenConfig::parse(
            &["datagen", "10", "800", "4", "out=x.bin", "resume", "dfrc=10", "rplies=2-6", "min_ply=8", "score_cap=2500", "dedup=0", "format=v4", "hash=32", "flush=5", "seed=3", "book=b.epd", "hard=5000"],
            16,
        )
        .unwrap();
        assert_eq!((c.games, c.soft_nodes, c.threads, c.resume, c.dfrc_pct, c.rplies, c.min_ply), (10, 800, 4, true, 10, Some((2, 6)), 8));
        assert_eq!((c.score_cap, c.dedup_mb, c.format, c.hash_mb, c.flush_secs, c.seed, c.hard_nodes), (2500, 0, 4, 32, 5, Some(3), 5000));
        assert_eq!((c.out, c.book), (Some(PathBuf::from("x.bin")), Some(PathBuf::from("b.epd"))));
        assert!(DatagenConfig::parse(&["datagen", "1", "1", "1", "bogus=1"], 1).is_err());
        assert!(DatagenConfig::parse(&["datagen", "1", "1", "1", "rplies=5-2"], 1).is_err());
        let d = DatagenConfig::parse(&["datagen"], 16).unwrap();
        assert_eq!((d.games, d.soft_nodes, d.hard_nodes, d.threads, d.format, d.resume), (1000, 5000, 20000, 16, DATA_VERSION, false));
        assert_eq!(format_duration(93_784.0), "1d 02h 03m");
        assert_eq!(format_duration(367.0), "6m 07s");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn epd_book_selection_without_replacement_and_dfrc_starts() {
        for n in [1u64, 2, 3, 7, 50, 1000, 4097] {
            for key in [0u64, 99, 0xDEAD_BEEF] {
                let mut seen = vec![false; n as usize];
                for i in 0..n {
                    let j = perm_index(i, n, key);
                    assert!(j < n && !seen[j as usize], "n {} key {}", n, key);
                    seen[j as usize] = true;
                }
            }
        }
        assert_ne!((0..50).map(|i| perm_index(i, 50, 1)).collect::<Vec<_>>(), (0..50).collect::<Vec<_>>());
        assert_ne!((0..50).map(|i| perm_index(i, 50, 1)).collect::<Vec<_>>(), (0..50).map(|i| perm_index(i, 50, 2)).collect::<Vec<_>>());
        let dir = scratch_dir("epd");
        let p = dir.join("b.epd");
        let boards = random_walk(KIWIPETE, 40, 5);
        let mut text = String::from("# comment\n\n");
        for b in &boards {
            text.push_str(&format!("{} ; id \"x\"\n", b.to_fen()));
        }
        fs::write(&p, &text).unwrap();
        let book = EpdBook::open(&p).unwrap();
        assert_eq!(book.len(), boards.len() as u64);
        let mut f = File::open(&p).unwrap();
        for (i, b) in boards.iter().enumerate().rev() {
            let line = book.line(&mut f, i as u64).unwrap();
            assert_eq!(EpdBook::parse_line(&line).unwrap().h, b.h, "{}", line);
        }
        // DFRC starts: Chess960 back ranks for both sides independently, with castling rights.
        let mut rng = SeedRng(5);
        let mut shapes = std::collections::HashSet::new();
        for _ in 0..200 {
            let b = dfrc_start(&mut rng);
            for (color, rank) in [(WHITE, 0usize), (BLACK, 7)] {
                let row: Vec<usize> = (0..8).map(|f| b.mailbox[rank * 8 + f] as usize % 6).collect();
                let bishops: Vec<usize> = (0..8).filter(|&f| row[f] == BISHOP).collect();
                assert!(bishops.len() == 2 && bishops[0] % 2 != bishops[1] % 2, "opposite-coloured bishops");
                let k = row.iter().position(|&r| r == KING).unwrap();
                let rooks: Vec<usize> = (0..8).filter(|&f| row[f] == ROOK).collect();
                assert!(rooks.len() == 2 && rooks[0] < k && k < rooks[1], "king between the rooks");
                assert!((0..8).all(|f| b.mailbox[rank * 8 + f] as usize / 6 == color));
            }
            assert_eq!(b.castling, CASTLE_WK | CASTLE_WQ | CASTLE_BK | CASTLE_BQ);
            assert!(parse_chess(&b.to_fen()).is_some(), "{}", b.to_fen());
            assert!(b.gen_legal().len >= 16);
            shapes.insert(b.h.key);
        }
        assert!(shapes.len() > 150, "DFRC starts are diverse: {}", shapes.len());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn root_tb_ranking_respects_its_deadline() {
        let sz = test_syzygy();
        let b = Board::from_fen("8/8/8/4k3/8/8/8/KQ6 w - - 0 1").unwrap();
        let all: Vec<Mv> = b.gen_legal().as_slice().to_vec();
        let mut ranked = all.clone();
        assert_eq!(tb_filter_root(&sz, &b, &mut ranked, None), Some(2));
        assert!(!ranked.is_empty() && ranked.len() < all.len(), "DTZ keeps only the fastest wins");
        // A deadline far ahead changes nothing; one already passed skips DTZ and WDL alike.
        let mut far = all.clone();
        assert_eq!(tb_filter_root(&sz, &b, &mut far, Some(Instant::now() + Duration::from_secs(60))), Some(2));
        assert_eq!(far, ranked);
        let mut late = all.clone();
        assert_eq!(tb_filter_root(&sz, &b, &mut late, Some(Instant::now())), None);
        assert_eq!(late, all, "no filter: every move stays");
        // The deadline: a quarter of the hard limit after the clock started; none without a hard
        // limit, for infinite searches and while pondering.
        let tt = Arc::new(TranspositionTable::new(1));
        let state = |ponder: bool| SharedState::new(Arc::clone(&tt), classical(), None, Arc::new(SearchSignals::new(ponder)), Tunables::defaults());
        let timed = SearchLimits { hard_time: Some(Duration::from_millis(400)), ..SearchLimits::depth(10) };
        let sh = state(false);
        assert_eq!(root_tb_deadline(&sh, &timed), sh.signals.timing.start.checked_add(Duration::from_millis(100)));
        assert_eq!(root_tb_deadline(&sh, &SearchLimits::depth(10)), None);
        assert_eq!(root_tb_deadline(&sh, &SearchLimits { infinite: true, ..timed.clone() }), None);
        assert_eq!(root_tb_deadline(&state(true), &timed), None);
    }

    #[test]
    fn syzygy_results_respect_the_fifty_move_clock() {
        let sz = test_syzygy();
        let r = |fen: &str| sz.result_50(&Board::from_fen(fen).unwrap());
        assert_eq!(r("8/8/8/4k3/8/8/2Q5/4K3 w - - 0 1"), Some(1));
        assert_eq!(r("8/8/8/4k3/8/8/2Q5/4K3 b - - 0 1"), Some(-1));
        // The same KQ v K with the clock almost at 100: mate cannot land in time, a draw.
        assert_eq!(r("8/8/8/4k3/8/8/2Q5/4K3 w - - 98 120"), Some(0));
        assert_eq!(r("8/8/8/4k3/8/8/2Q5/4K3 b - - 98 120"), Some(0));
        // KR v K with a running clock that still leaves room: still a win.
        assert_eq!(r("8/8/8/4k3/8/8/8/R3K3 w - - 40 60"), Some(1));
        assert_eq!(r("8/8/8/2k5/8/8/1N6/1B2K3 w - - 0 1"), Some(1), "KBN v K");
        assert!(sz.result_50(&Board::startpos()).is_none(), "out of the tables");
    }

    #[test]
    fn syzygy_memory_maps_read_what_system_calls_read() {
        // F12, F13: on 64-bit Linux and Windows the default reader maps the table files; on random
        // 3-5 man positions it must give the crate's own reader's WDL and DTZ (elsewhere both are
        // the crate's reader).
        let dir = std::env::var("RUSTY_SYZYGY").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/syzygy").to_string());
        let mapped = Syzygy::load_reader(&dir, true).unwrap_or_else(|| panic!("no Syzygy tables in {}", dir));
        let calls = Syzygy::load_reader(&dir, false).unwrap();
        let mut rng = SeedRng(0x05EE_DF12);
        let (mut probed, mut found) = (0, 0);
        while probed < 4000 {
            let men = 3 + rng.below(3) as usize;
            let mut cells = [' '; 64];
            let mut ok = true;
            for i in 0..men {
                let sq = rng.below(64) as usize;
                let c = match i {
                    0 => 'K',
                    1 => 'k',
                    _ => b"QRBNPqrbnp"[rng.below(10) as usize] as char,
                };
                if cells[sq] != ' ' || (c.eq_ignore_ascii_case(&'p') && !(8..56).contains(&sq)) {
                    ok = false;
                    break;
                }
                cells[sq] = c;
            }
            if !ok {
                continue;
            }
            let ranks: Vec<String> = (0..8)
                .rev()
                .map(|r| {
                    let mut s = String::new();
                    let mut gap = 0;
                    for &c in &cells[r * 8..r * 8 + 8] {
                        if c == ' ' {
                            gap += 1;
                        } else {
                            if gap > 0 {
                                s.push_str(&gap.to_string());
                                gap = 0;
                            }
                            s.push(c);
                        }
                    }
                    if gap > 0 {
                        s.push_str(&gap.to_string());
                    }
                    s
                })
                .collect();
            let fen = format!("{} {} - - 0 1", ranks.join("/"), if rng.below(2) == 0 { "w" } else { "b" });
            let Some(b) = board_from_fen_checked(&fen) else { continue };
            if !calls.can_probe(&b) {
                continue;
            }
            let (w, d) = (calls.wdl(&b), calls.dtz(&b));
            assert_eq!(mapped.wdl(&b), w, "WDL of {}", fen);
            assert_eq!(mapped.dtz(&b), d, "DTZ of {}", fen);
            found += usize::from(w.is_some());
            probed += 1;
        }
        assert!(found > 3000, "only {} of {} positions were in the tables", found, probed);
    }

    #[test]
    fn data_tools_info_merge_shuffle_filter() {
        let dir = scratch_dir("tools");
        let recs = sample_recs(25, 21);
        let n = recs.len();
        let (a, b) = (dir.join("a.bin"), dir.join("b.bin"));
        write_recs(&a, DATA_VERSION, &recs[..100]);
        write_recs(&b, DATA_VERSION_V4, &recs[100..]);
        // datainfo, including the torn tail and the hash-sampled duplicate rate.
        let mut dup = recs[..100].to_vec();
        dup.extend_from_slice(&recs[..20]);
        let d = dir.join("d.bin");
        write_recs(&d, DATA_VERSION, &dup);
        let mut bytes = fs::read(&d).unwrap();
        bytes.extend_from_slice(&[1, 2, 3]);
        fs::write(&d, &bytes).unwrap();
        let info = data_info(&d, 1_000_000).unwrap();
        assert_eq!((info.records, info.valid, info.torn_bytes, info.format), (120, 120, 3, Some(DataFormat::V3)));
        for total in [info.results.iter().sum::<u64>(), info.white_results.iter().sum(), info.score_bins.iter().sum(), info.pieces.iter().sum(), info.halfmove_bins.iter().sum()] {
            assert_eq!(total, 120);
        }
        let distinct = dup.iter().map(|r| r.split_hash()).collect::<std::collections::HashSet<_>>().len();
        assert!((info.dup_rate() - (1.0 - distinct as f64 / 120.0)).abs() < 1e-9 && info.dup_rate() > 0.1);
        assert_eq!(data_info(&b, 10).unwrap().ply_known, (n - 100) as u64);
        // datamerge: concatenation, v4 output when any input is v4 (v3 plies unknown).
        let m = dir.join("m.bin");
        let st = data_merge(&[a.clone(), b.clone()], &m).unwrap();
        assert_eq!((st.read, st.written, st.invalid), (n as u64, n as u64, 0));
        let merged = read_all(&m);
        assert_eq!(SampleReader::open(&m).unwrap().format, DataFormat::V4);
        assert!(merged.iter().zip(&recs).all(|(x, y)| x.occ == y.occ && x.score == y.score));
        assert_eq!((merged[0].ply, merged[100].ply), (PLY_UNKNOWN, recs[100].ply));
        // datashuffle: a permutation, reproducible per seed, with several buckets in 1 MB.
        let big: Vec<PosRec> = (0..40_000).map(|i| PosRec { score: (i % 30_000) as i16, result: (i % 3) as u8, ..recs[i % n] }).collect();
        let bigp = dir.join("big.bin");
        write_recs(&bigp, DATA_VERSION, &big);
        let key = |r: &PosRec| (r.occ, r.pcs, r.stm, r.score, r.result);
        let mut want: Vec<_> = big.iter().map(key).collect();
        want.sort_unstable();
        let mut orders = Vec::new();
        for (name, seed) in [("s1.bin", 42), ("s2.bin", 42), ("s3.bin", 43)] {
            let out = dir.join(name);
            let st = data_shuffle(std::slice::from_ref(&bigp), &out, 1, seed).unwrap();
            assert_eq!(st.written, big.len() as u64);
            let got = read_all(&out);
            let mut k: Vec<_> = got.iter().map(key).collect();
            orders.push(k.clone());
            k.sort_unstable();
            assert_eq!(k, want, "same multiset of records");
            assert!(!fs::read_dir(&dir).unwrap().flatten().any(|e| e.file_name().to_string_lossy().contains(".shuf")), "bucket files removed");
        }
        assert_eq!(orders[0], orders[1], "same seed, same order");
        assert_ne!(orders[0], orders[2]);
        assert_ne!(orders[0], big.iter().map(key).collect::<Vec<_>>(), "actually shuffled");
        // datafilter: every filter plus dedup.
        let f = RecordFilter { score_cap: 300, min_pieces: 20, skip_check: true, ..RecordFilter::default() };
        let fo = dir.join("f.bin");
        let st = data_filter(&d, &fo, &f, 1, None).unwrap();
        let kept = read_all(&fo);
        let table = DedupTable::new(1).unwrap();
        let expect = dup.iter().filter(|r| f.accepts(r)).filter(|r| !table.seen(r.split_hash())).count();
        assert_eq!(kept.len(), expect);
        assert!(kept.iter().all(|r| i32::from(r.score).abs() <= 300 && r.occ.count_ones() >= 20 && r.in_check() == Some(false)));
        assert_eq!((st.written as usize, st.rejected + st.duplicates + st.written), (kept.len(), 120));
        assert!(st.duplicates > 0);
        let g = RecordFilter { min_ply: 10, min_hm: 1, max_hm: 60, ..RecordFilter::default() };
        data_filter(&b, &dir.join("g.bin"), &g, 0, None).unwrap();
        let gk = read_all(&dir.join("g.bin"));
        assert!(!gk.is_empty() && gk.iter().all(|r| r.ply >= 10 && (1..=60).contains(&r.halfmoves)));
        let mut rf = RecordFilter::default();
        assert!(rf.parse_option("score_cap", "100").unwrap() && rf.score_cap == 100);
        assert!(!rf.parse_option("bogus", "1").unwrap() && rf.parse_option("min_hm", "x").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    // ---------------- 6.4: threat and pawn-pair inputs ----------------

    fn arch_x() -> NetArch {
        NetArch { threats: true, pawns: true, act: Activation::Dual, scheme: BucketScheme::PieceCount, tdrop: 0, xw: 0 }
    }

    #[test]
    fn threat_indexing_is_a_compact_bijection() {
        let full = threat_table(0).features;
        for drop in 0..=TDROP_MASK {
            let tt = threat_table(drop);
            assert_eq!(tt.drop, drop);
            let mut seen = vec![false; tt.features];
            let mut count = 0;
            for att in 0..12 {
                for a in 0..64 {
                    for tgt in 0..12 {
                        for t in 0..64 {
                            let Some(f) = threat_feature(tt, att, a, tgt, t) else { continue };
                            assert!(!seen[f], "duplicate index");
                            seen[f] = true;
                            count += 1;
                            assert_eq!(usize::from(tt.factor_of[f]), att * 12 + tgt);
                            assert!(TH_ATT[att][a] & bit(t) != 0, "only attacked squares are indexed");
                            let (ac, ar, tc, tr) = (att / 6, att % 6, tgt / 6, tgt % 6);
                            assert!(!(tr == KING && tc == ac), "a king of the attacker's colour is never a target");
                            assert!(!(ar == KING && tr == KING));
                            assert!(!(ar == tr && ar <= QUEEN && ac == 1 && tc == 0), "symmetric enemy -> own pairs are dropped");
                            if ar == tr && (KNIGHT..=QUEEN).contains(&ar) && ac == tc {
                                assert!(a < t, "symmetric same-colour pairs keep a < t");
                            }
                            if tr == PAWN {
                                assert!(PAWN_RANKS & bit(t) != 0);
                            }
                            if ar == PAWN {
                                assert!(PAWN_RANKS & bit(a) != 0);
                            }
                            // The reduction removed exactly its categories.
                            let (p1, p2) = ((ac * 6 + ar) as u8, (tc * 6 + tr) as u8);
                            assert!(tdrop_keeps(drop, p1, p2), "drop {} keeps {} -> {}", drop, att, tgt);
                        }
                    }
                }
            }
            assert_eq!(count, tt.features, "every index is used: the layout is compact (drop {})", drop);
            assert!(tt.features <= full && (drop == 0 || tt.features < full));
            // A subset of the reductions keeps a superset of the features.
            for sub in 0..=TDROP_MASK {
                if sub & drop == sub {
                    assert!(threat_table(sub).features >= tt.features);
                }
            }
        }
        assert_eq!(full, THREAT_FEATURES);
        assert!((60_000..90_000).contains(&THREAT_FEATURES), "{}", THREAT_FEATURES);
        let t0 = threat_table(0);
        // Symmetric relations keep exactly one of their two directions.
        let (n0, n1) = (threat_feature(t0, 1, 18, 7, 35), threat_feature(t0, 7, 35, 1, 18)); // own N c3 <-> enemy N d5
        assert!(n0.is_some() && n1.is_none());
        assert_eq!((threat_feature(t0, 3, 0, 3, 7).is_some(), threat_feature(t0, 3, 7, 3, 0).is_some()), (true, false));
        // Option names round-trip.
        for drop in 0..=TDROP_MASK {
            assert_eq!(parse_tdrop(&tdrop_name(drop)), Ok(drop));
        }
        assert_eq!(parse_tdrop("all"), Ok(TDROP_MASK));
        assert!(parse_tdrop("kt,xx").is_err());
        // Pawn pairs: order independent, adjacent files only, unique per unordered pair.
        let mut owner: std::collections::HashMap<usize, (usize, usize, usize, usize)> = std::collections::HashMap::new();
        for ca in 0..2 {
            for cb in 0..2 {
                for a in 8..56 {
                    for b in 8..56 {
                        if a == b {
                            continue;
                        }
                        let f = pawn_feature(ca, a, cb, b);
                        assert_eq!(f, pawn_feature(cb, b, ca, a), "order independent");
                        let df = (a & 7) as i32 - (b & 7) as i32;
                        assert_eq!(f.is_some(), df.abs() <= 1);
                        if let Some(f) = f {
                            assert!(f < PAWN_FEATURES && pawn_factor(f) < PAWN_FACTORS);
                            let canon = if (a, ca) < (b, cb) { (ca, a, cb, b) } else { (cb, b, ca, a) };
                            assert_eq!(*owner.entry(f).or_insert(canon), canon, "two pairs share feature {}", f);
                        }
                    }
                }
            }
        }
        let l = ExtraLayout::new(true, true, 0);
        assert_eq!((l.features(), l.factors()), (THREAT_FEATURES + PAWN_FEATURES, THREAT_FACTORS + PAWN_FACTORS));
        assert_eq!(l.factor_row(0), l.features() + usize::from(t0.factor_of[0]));
        let r = ExtraLayout::new(true, true, TDROP_KING_TARGETS | TDROP_DEFENCES);
        assert_eq!(r.pawn_base(), threat_table(TDROP_KING_TARGETS | TDROP_DEFENCES).features);
        assert_eq!(r.factor_row(r.pawn_base() + 17), r.features() + THREAT_FACTORS + pawn_factor(17));
        assert_eq!(l.factor_row(THREAT_FEATURES + 17), l.features() + THREAT_FACTORS + pawn_factor(17));
        // Crowded positions stay within the accumulator bounds.
        for fen in ["QQQQQQQQ/QQQQQQQQ/8/8/8/8/8/K6k b - - 0 1", "knnnnnnn/nnnnnnnn/8/8/8/8/NNNNNNNN/NNNNNNNK w - - 0 1", KIWIPETE] {
            let b = Board::from_fen(fen).unwrap();
            for persp in [WHITE, BLACK] {
                let mut out = [0u32; MAX_X_FEATURES];
                let n = extra_features(&b, persp, l, FeatureScope::Full, &mut out);
                assert!(n <= MAX_X_FEATURES && out[..n].iter().all(|&f| (f as usize) < l.features()));
            }
        }
    }

    fn x_multiset(b: &Board, persp: usize, l: ExtraLayout) -> Vec<u32> {
        x_multiset_in(b, persp, l, FeatureScope::Search)
    }

    fn x_multiset_in(b: &Board, persp: usize, l: ExtraLayout, scope: FeatureScope) -> Vec<u32> {
        let mut v = [0u32; MAX_X_FEATURES];
        let n = extra_features(b, persp, l, scope, &mut v);
        let mut v = v[..n].to_vec();
        v.sort_unstable();
        v
    }

    #[test]
    fn narrow_extra_rows_roundtrip_and_kernels_match_scalar() {
        for xw in [1u8, 2] {
            let arch = NetArch { threats: true, tdrop: 3, xw, ..NetArch::default() };
            assert_eq!(arch.x_lanes(), HIDDEN_SIZE >> xw);
            assert_eq!(arch.header()[15], THREAT_LAYOUT | 3 << 8 | u32::from(xw) << 12);
            assert_eq!(NetArch::from_header(&arch.header()), Ok(arch));
            assert_eq!(NetArch::parse_options(&[("threats", "1"), ("tdrop", "kt,ka"), ("xw", ["half", "quarter"][usize::from(xw) - 1])], NetArch::default()), Ok(arch));
            let net = NeuralNet::new_random_arch(arch);
            assert!(net.x_w.chunks(HIDDEN_SIZE).all(|r| r[arch.x_lanes()..].iter().all(|&v| v == 0.0)));
            // Kernels: rows as wide as the lanes, the rest of the accumulator untouched.
            let lanes = arch.x_lanes();
            let w: Vec<i8> = (0..20 * lanes).map(|i| (((i * 31 + i / 7) % 255) as i32 - 127) as i8).collect();
            let mut s = 5u64;
            let (mut src, mut a) = (AccVec::ZERO, AccVec::ZERO);
            for i in 0..HIDDEN_SIZE {
                src.0[i] = if i < lanes { (xorshift(&mut s) % 60_000) as i32 as i16 } else { 0 };
                a.0[i] = [32_000i16, -32_000, 200, -150, 0, 255, 30_000, (xorshift(&mut s) % 400) as i16 - 100][i % 8];
            }
            let (adds, subs) = ([3u32, 9, 0, 19], [7u32, 1]);
            let mut want = AccVec::ZERO;
            x_update_scalar(&w, &mut want, &src, &adds, &subs, lanes);
            let mut p_want = [0u8; PAIR_SIZE];
            pairwise_part_scalar(&a, &want, lanes, &mut p_want);
            for i in 0..PAIR_SIZE {
                let e = if i < lanes { i32::from(want.0[i]) } else { 0 };
                assert_eq!(i32::from(p_want[i]), ((i32::from(a.0[i]) + e).clamp(0, QA) * i32::from(a.0[i + PAIR_SIZE]).clamp(0, QA)) >> PAIR_SHIFT);
            }
            let mut p_d = [0u8; PAIR_SIZE];
            QuantizedNet::pairwise_part(&a, &want, lanes, &mut p_d);
            assert_eq!(p_d, p_want);
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                let (mut v, mut p) = (AccVec::ZERO, [0u8; PAIR_SIZE]);
                // SAFETY: AVX2 is available; 20 rows of `lanes` bytes; buffers hold HIDDEN_SIZE lanes and PAIR_SIZE bytes.
                unsafe {
                    x_update_avx2(&w, v.0.as_mut_ptr(), src.0.as_ptr(), &adds, &subs, lanes);
                    pairwise_part_avx2(&a, &want, lanes, &mut p);
                }
                assert!(v.0[..lanes] == want.0[..lanes] && p == p_want);
            }
            #[cfg(target_arch = "x86_64")]
            if has_avx512() {
                let (mut v, mut p) = (AccVec::ZERO, [0u8; PAIR_SIZE]);
                // SAFETY: AVX-512 is available; as above.
                unsafe {
                    x_update_avx512(&w, v.0.as_mut_ptr(), src.0.as_ptr(), &adds, &subs, lanes);
                    pairwise_part_avx512(&a, &want, lanes, &mut p);
                }
                assert!(v.0[..lanes] == want.0[..lanes] && p == p_want);
            }
        }
        assert!(NetArch::parse_options(&[("xw", "half")], NetArch::default()).is_err(), "needs extra rows");
        let mut h = NetArch::default().header();
        h[15] = THREAT_LAYOUT | 1 << 12;
        assert!(NetArch::from_header(&h).is_err());
    }

    #[test]
    fn threat_set_reductions_roundtrip_and_reject_bad_headers() {
        let arch = NetArch { threats: true, tdrop: TDROP_KING_TARGETS | TDROP_PAWN_PAWN, ..NetArch::default() };
        let h = arch.header();
        assert_eq!(h[15], THREAT_LAYOUT | 5 << 8);
        assert_eq!(h[8] as usize, threat_table(5).features);
        assert_eq!(NetArch::from_header(&h), Ok(arch));
        // Full-set headers are the 6.4 headers.
        assert_eq!(NetArch { threats: true, ..NetArch::default() }.header()[15], THREAT_LAYOUT);
        let mut bad = h;
        bad[15] = THREAT_LAYOUT | 0x40 << 8;
        assert!(NetArch::from_header(&bad).unwrap_err().contains("reduction bits"));
        let mut no_threats = NetArch::default().header();
        no_threats[15] = THREAT_LAYOUT | 1 << 8;
        assert!(NetArch::from_header(&no_threats).is_err());
        assert!(NetArch::parse_options(&[("tdrop", "kt")], NetArch::default()).is_err());
        assert_eq!(NetArch::parse_options(&[("threats", "1"), ("tdrop", "kt,pp")], NetArch::default()), Ok(arch));
        // Save / load keeps the reduction; a build would reject unknown bits with a clear message.
        let dir = scratch_dir("tdrop");
        let path = dir.join("r.bin");
        let net = NeuralNet::new_random_arch(arch);
        net.save(path.to_str().unwrap()).unwrap();
        let back = NeuralNet::load(path.to_str().unwrap()).unwrap();
        assert_eq!(back.arch, arch);
        assert_eq!(back.x_w.len(), (threat_table(5).features + THREAT_FACTORS) * HIDDEN_SIZE);
        assert!(arch.describe().contains("kt,pp"));
        let _ = fs::remove_dir_all(&dir);
    }

    /// 6.8.1: a net's output scale K (the wdl_scale of its training run) lives in bits 16..31
    /// of header word 15, survives save / load / netscale, and the engine reports
    /// cp * K / 400 of the unscaled output; nets without K evaluate exactly as before.
    #[test]
    fn net_output_scale_k() {
        assert_eq!((eval_k4_of(0.0), eval_k4_of(117.0), eval_k4_of(116.6), eval_k4_of(10_000.0)), (0, 468, 466, 40_000));
        assert_eq!((apply_eval_k(1000, 0), apply_eval_k(1000, 468), apply_eval_k(-1000, 468), apply_eval_k(37, 1600)), (1000, 292, -292, 37));
        let dir = scratch_dir("evalk");
        let p = |n: &str| dir.join(n).to_string_lossy().to_string();
        let arch = NetArch { threats: true, tdrop: TDROP_KING_TARGETS, ..NetArch::default() };
        let mut net = NeuralNet::new_random_arch(arch);
        net.save(&p("plain.bin")).unwrap();
        net.eval_k4 = eval_k4_of(117.0);
        net.save(&p("k.bin")).unwrap();
        let (plain, k) = (NeuralNet::load(&p("plain.bin")).unwrap(), NeuralNet::load(&p("k.bin")).unwrap());
        assert_eq!((plain.eval_k4, k.eval_k4, k.arch), (0, 468, arch));
        assert!(plain.tensors() == k.tensors());
        // Only the high half of word 15 differs; the architecture check never sees it.
        let (a, b) = (fs::read(p("plain.bin")).unwrap(), fs::read(p("k.bin")).unwrap());
        let w15 = 8 + 4 * NET_K_WORD;
        assert_eq!((a.len(), &a[..w15 + 2], &a[w15 + 4..]), (b.len(), &b[..w15 + 2], &b[w15 + 4..]));
        assert_eq!(u16::from_le_bytes([b[w15 + 2], b[w15 + 3]]), 468);
        // The engine's cp: exactly cp * 117 / 400 of the unscaled net, position by position.
        let (q0, qk) = (QuantizedNet::from_f32(&plain), QuantizedNet::from_f32(&k));
        let mut large = 0;
        for (fen, _, _) in PERFT_SUITE {
            for b in random_walk(fen, 10, 3) {
                let mut acc = Accumulator::EMPTY;
                q0.refresh_from_board(&mut acc, &b);
                let bucket = output_bucket_for(&b, arch.scheme);
                let e0 = q0.evaluate(&acc, b.stm, bucket);
                assert_eq!(qk.evaluate(&acc, b.stm, bucket), (i64::from(e0) * 117 / 400) as i32, "{}", b.to_fen());
                large += usize::from(e0.abs() > 400);
            }
        }
        assert!(large > 0, "some evals are large enough for the scale to matter");
        // netscale stamps and clears K (K = 0 gives back the plain file byte for byte) and
        // rejects K outside [10, 10000].
        let mut engine = Engine::new(1, false);
        engine.handle(&["netscale", &p("plain.bin"), &p("s.bin"), "117"]);
        assert_eq!(NeuralNet::load(&p("s.bin")).unwrap().eval_k4, 468);
        engine.handle(&["netscale", &p("s.bin"), &p("c.bin"), "0"]);
        assert_eq!(fs::read(p("c.bin")).unwrap(), a);
        engine.handle(&["netscale", &p("plain.bin"), &p("bad.bin"), "5"]);
        assert!(!dir.join("bad.bin").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    /// The search scope drops exactly the threats onto kings, and those are never active in a
    /// position that is not in check (so search evaluations are unchanged for every network).
    #[test]
    fn search_scope_drops_only_threats_onto_kings() {
        let l = ExtraLayout::new(true, true, 0);
        let (mut in_check, mut quiet) = (0, 0);
        for (fi, (fen, _, _)) in PERFT_SUITE.iter().enumerate() {
            for b in random_walk(fen, 80, fi as u64 + 11) {
                for persp in [WHITE, BLACK] {
                    let (full, search) = (x_multiset_in(&b, persp, l, FeatureScope::Full), x_multiset_in(&b, persp, l, FeatureScope::Search));
                    if b.in_check() {
                        in_check += 1;
                        assert!(full.len() > search.len());
                    } else {
                        quiet += 1;
                        assert_eq!(full, search, "{}", b.to_fen());
                    }
                    // Every dropped feature is a threat onto a king.
                    let mut kings_only = full.clone();
                    for f in &search {
                        let i = kings_only.iter().position(|x| x == f).expect("search scope is a subset");
                        kings_only.swap_remove(i);
                    }
                    let xor = orient_xor(persp, persp_mirror(b.king_sq(persp)));
                    for &f in &kings_only {
                        let k_feats: Vec<u32> = (0..64)
                            .filter(|&a| b.mailbox[a] != NO_PIECE)
                            .filter_map(|a| {
                                let pa = b.mailbox[a] as usize;
                                (0..2).find_map(|c| {
                                    let k = b.king_sq(c);
                                    (piece_attacks(pa % 6, pa / 6, a, b.occ[2]) & bit(k) != 0)
                                        .then(|| threat_feature(l.tt, rel_class(pa, persp), a ^ xor, rel_class(c * 6 + KING, persp), k ^ xor))
                                        .flatten()
                                })
                            })
                            .map(|v| v as u32)
                            .collect();
                        assert!(k_feats.contains(&f), "{} drops a non-king feature {}", b.to_fen(), f);
                    }
                }
            }
        }
        assert!(in_check > 20 && quiet > 1000, "{} {}", in_check, quiet);
    }

    #[test]
    fn threat_and_pawn_deltas_match_brute_force() {
        let (mut checked, mut castles, mut eps, mut promos, mut caps, mut nulls, mut mirrors) = (0, 0, 0, 0, 0, 0, 0);
        let mut scratch = Board::empty();
        let mut d = PairDelta::new();
        let (mut adds, mut subs) = ([0u32; MAX_DELTA_PAIRS], [0u32; MAX_DELTA_PAIRS]);
        let layouts = [
            ExtraLayout::new(true, true, 0),
            ExtraLayout::new(true, false, 0),
            ExtraLayout::new(false, true, 0),
            ExtraLayout::new(true, true, TDROP_MASK),
            ExtraLayout::new(true, false, TDROP_KING_ATTACKERS | TDROP_PAWN_PAWN),
            ExtraLayout::new(true, false, TDROP_DEFENCES),
            ExtraLayout::new(true, false, TDROP_KING_TARGETS | TDROP_KING_ATTACKERS),
            ExtraLayout::new(true, false, TDROP_MASK),
        ];
        // Chess960 positions cover castling with shared king / rook squares.
        let starts: Vec<&str> = PERFT_SUITE.iter().map(|p| p.0).chain(["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"; 2]).chain(CHESS960_SUITE.iter().take(6).map(|p| p.0)).collect();
        for l in layouts {
            for (fi, fen) in starts.iter().enumerate() {
                for seed in 0..4u64 {
                    let mut b = Board::from_fen(fen).unwrap();
                    let mut s = seed * 7919 + fi as u64 + 1;
                    for _ in 0..70 {
                        let legal = b.gen_legal();
                        if legal.len == 0 {
                            break;
                        }
                        let specials: Vec<Mv> = legal.as_slice().iter().copied().filter(|m| m.is_castle() || m.is_ep() || m.promo().is_some() || m.is_capture()).collect();
                        let null = !b.in_check() && xorshift(&mut s).is_multiple_of(11);
                        let m = if null {
                            Mv::NONE
                        } else if !specials.is_empty() && xorshift(&mut s).is_multiple_of(2) {
                            specials[(xorshift(&mut s) % specials.len() as u64) as usize]
                        } else {
                            legal.mv[(xorshift(&mut s) % legal.len as u64) as usize]
                        };
                        let mut after = b;
                        if m.is_none() {
                            after.make_null();
                            nulls += 1;
                        } else {
                            after.make_move(m);
                            castles += usize::from(m.is_castle());
                            eps += usize::from(m.is_ep());
                            promos += usize::from(m.promo().is_some());
                            caps += usize::from(m.is_capture());
                        }
                        move_pair_delta(&b, m, l, &mut scratch, &mut d);
                        for persp in [WHITE, BLACK] {
                            if persp_mirror(b.king_sq(persp)) != persp_mirror(after.king_sq(persp)) {
                                mirrors += 1; // the engine refreshes this perspective instead
                                continue;
                            }
                            let (na, ns) = delta_features(&d, persp, after.king_sq(persp), l, &mut adds, &mut subs);
                            let mut expect = x_multiset(&b, persp, l);
                            expect.extend_from_slice(&adds[..na]);
                            for &f in &subs[..ns] {
                                let i = expect.iter().position(|&x| x == f).unwrap_or_else(|| panic!("removed an inactive feature {} at {} {}", f, b.to_fen(), m.to_uci()));
                                expect.swap_remove(i);
                            }
                            expect.sort_unstable();
                            assert_eq!(expect, x_multiset(&after, persp, l), "{:?} {} {} persp {}", l, b.to_fen(), m.to_uci(), persp);
                            checked += 1;
                        }
                        b = after;
                    }
                }
            }
        }
        assert!(castles > 0 && eps > 0 && promos > 0 && caps > 50 && nulls > 0 && mirrors > 0 && checked > 3000, "{} {} {} {} {} {} {}", castles, eps, promos, caps, nulls, mirrors, checked);
    }

    #[test]
    fn extra_accumulator_lazy_replay_matches_refresh() {
        for arch in [
            arch_x(),
            NetArch { threats: true, ..NetArch::default() },
            NetArch { pawns: true, act: Activation::SCReLU, ..NetArch::default() },
            NetArch { threats: true, tdrop: TDROP_KING_ATTACKERS | TDROP_PAWN_PAWN, ..arch_x() },
            NetArch { threats: true, tdrop: TDROP_DEFENCES, ..NetArch::default() },
            NetArch { threats: true, tdrop: TDROP_KING_TARGETS | TDROP_KING_ATTACKERS, xw: 1, ..NetArch::default() },
            NetArch { threats: true, tdrop: TDROP_KING_TARGETS | TDROP_KING_ATTACKERS | TDROP_DEFENCES, xw: 2, ..NetArch::default() },
        ] {
            let mut net = NeuralNet::new_random_arch(arch);
            net.x_w.iter_mut().for_each(|w| *w *= 8.0);
            let q = QuantizedNet::from_f32(&net);
            let mut ctx = SearchContext::new();
            let mut s = 99u64;
            for fen in PERFT_SUITE.iter().map(|p| p.0).chain(CHESS960_SUITE.iter().take(4).map(|p| p.0)) {
                let root = Board::from_fen(fen).unwrap();
                ctx.begin_search(&root, &[root.h.key]);
                ctx.track_x = true;
                {
                    let SearchContext { finny, acc, .. } = &mut ctx;
                    finny.refresh_full(&q, &mut acc[0], &root);
                }
                let mut ply = 0;
                while ply < 60 {
                    let legal = ctx.board.gen_legal();
                    if legal.len == 0 {
                        break;
                    }
                    let null = !ctx.board.in_check() && xorshift(&mut s).is_multiple_of(9);
                    let m = if null { Mv::NONE } else { legal.mv[(xorshift(&mut s) % legal.len as u64) as usize] };
                    ctx.do_move(ply, m, None);
                    ply += 1;
                    if xorshift(&mut s).is_multiple_of(3) {
                        ctx.ensure_accumulator(ply, &q); // multi-ply lazy replay of both blocks
                        let mut fresh = Accumulator::EMPTY;
                        q.refresh_from_board(&mut fresh, &ctx.board);
                        if !ctx.board.in_check() {
                            // Outside check the search scope is the full feature set.
                            for p in [WHITE, BLACK] {
                                let mut s_acc = AccVec::ZERO;
                                q.x_refresh(&mut s_acc, &ctx.board, p, FeatureScope::Search);
                                assert!(s_acc.0 == fresh.x[p].0);
                            }
                        }
                        // The search accumulators hold the search scope (no threats onto kings).
                        for p in [WHITE, BLACK] {
                            q.x_refresh(&mut fresh.x[p], &ctx.board, p, FeatureScope::Search);
                        }
                        let got = &ctx.acc[ply];
                        let xs = [&ctx.acc[usize::from(ctx.x_at[ply][0])].x[0], &ctx.acc[usize::from(ctx.x_at[ply][1])].x[1]];
                        for p in [WHITE, BLACK] {
                            assert!(got.v[p].0 == fresh.v[p].0 && xs[p].0 == fresh.x[p].0, "{:?} ply {} {}", arch, ply, ctx.board.to_fen());
                            assert!(usize::from(ctx.x_at[ply][p]) <= ply);
                        }
                        assert!(got.psqt == fresh.psqt && got.x_valid == [true; 2]);
                        assert_eq!(nnue_eval_x(&q, got, xs, &ctx.board), nnue_eval(&q, &fresh, &ctx.board));
                    }
                }
                while ply > 0 {
                    ply -= 1;
                    ctx.undo_move(ply);
                }
                assert!(ctx.board.h == root.h && ctx.board.pieces == root.pieces);
            }
        }
    }

    #[test]
    fn extra_kernels_match_scalar_and_saturate_exactly() {
        let rows = 40;
        let w: Vec<i8> = (0..rows * HIDDEN_SIZE).map(|i| (((i * 31 + i / 7) % 255) as i32 - 127) as i8).collect();
        let mut s = 17u64;
        let mut src = AccVec::ZERO;
        for v in src.0.iter_mut() {
            *v = (xorshift(&mut s) % 60_000) as i32 as i16; // wraps through the whole i16 range
        }
        let adds: Vec<u32> = (0..9).map(|_| (xorshift(&mut s) % rows as u64) as u32).collect();
        let subs: Vec<u32> = (0..7).map(|_| (xorshift(&mut s) % rows as u64) as u32).collect();
        let mut sc = AccVec::ZERO;
        x_update_scalar(&w, &mut sc, &src, &adds, &subs, HIDDEN_SIZE);
        for i in 0..HIDDEN_SIZE {
            let mut e = src.0[i];
            for &f in &adds {
                e = e.wrapping_add(i16::from(w[f as usize * HIDDEN_SIZE + i]));
            }
            for &f in &subs {
                e = e.wrapping_sub(i16::from(w[f as usize * HIDDEN_SIZE + i]));
            }
            assert_eq!(sc.0[i], e);
        }
        // Pre-activation sums far outside i16 (saturating SIMD adds vs exact i32 sums).
        let (mut a, mut x) = (AccVec::ZERO, AccVec::ZERO);
        for i in 0..HIDDEN_SIZE {
            let v = [32_000i16, -32_000, 200, -150, 0, 255, 30_000, 7][i % 8];
            a.0[i] = v;
            x.0[i] = [32_000i16, -32_000, 100, 300, 254, -1, -29_990, 248][(i / 8) % 8];
        }
        let mut p_s = [0u8; PAIR_SIZE];
        pairwise_sum_scalar(&a, &x, &mut p_s);
        for i in 0..PAIR_SIZE {
            let c = |j: usize| (i32::from(a.0[j]) + i32::from(x.0[j])).clamp(0, QA);
            assert_eq!(i32::from(p_s[i]), (c(i) * c(i + PAIR_SIZE)) >> PAIR_SHIFT);
        }
        let mut p_d = [0u8; PAIR_SIZE];
        QuantizedNet::pairwise_sum(&a, &x, &mut p_d);
        assert_eq!(p_d, p_s);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let mut av = AccVec::ZERO;
            let mut pa = [0u8; PAIR_SIZE];
            // SAFETY: AVX2 detected; rows < 40 lie inside `w`; buffers hold HIDDEN_SIZE lanes.
            unsafe {
                x_update_avx2(&w, av.0.as_mut_ptr(), src.0.as_ptr(), &adds, &subs, HIDDEN_SIZE);
                pairwise_sum_avx2(&a, &x, &mut pa);
            }
            assert_eq!(av.0, sc.0);
            assert_eq!(pa, p_s);
            let mut inplace = src;
            let ptr = inplace.0.as_mut_ptr();
            // SAFETY: as above; dst == src is supported.
            unsafe { x_update_avx2(&w, ptr, ptr as *const i16, &adds, &subs, HIDDEN_SIZE) };
            assert_eq!(inplace.0, sc.0);
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx512() {
            let mut av = AccVec::ZERO;
            let mut pa = [0u8; PAIR_SIZE];
            let mut inplace = src;
            let ptr = inplace.0.as_mut_ptr();
            // SAFETY: AVX-512 detected; rows < 40 lie inside `w`; buffers hold HIDDEN_SIZE lanes and
            // PAIR_SIZE bytes; dst == src is supported.
            unsafe {
                x_update_avx512(&w, av.0.as_mut_ptr(), src.0.as_ptr(), &adds, &subs, HIDDEN_SIZE);
                pairwise_sum_avx512(&a, &x, &mut pa);
                x_update_avx512(&w, ptr, ptr as *const i16, &adds, &subs, HIDDEN_SIZE);
            }
            assert!(av.0 == sc.0 && pa == p_s && inplace.0 == sc.0);
        }
    }

    #[test]
    fn threat_net_search_is_deterministic_symmetric_and_restores_root() {
        // The full set and a reduced set (every tdrop category) behave the same way.
        for arch in [arch_x(), NetArch { tdrop: TDROP_MASK, ..arch_x() }, NetArch { xw: 1, ..arch_x() }, NetArch { pawns: false, tdrop: 3, xw: 2, ..arch_x() }] {
            let net = NeuralNet::new_random_arch(arch);
            let ev = Evaluator::Nnue(Arc::new(QuantizedNet::from_f32(&net)));
            let tt = Arc::new(TranspositionTable::new(8));
            let limits = SearchLimits { print_info: false, ..SearchLimits::depth(6) };
            let run = |fen: &str| {
                tt.clear();
                let sh = SharedState::new(Arc::clone(&tt), ev.clone(), None, Arc::new(SearchSignals::new(false)), Tunables::defaults());
                let mut ctx = SearchContext::new();
                let b = Board::from_fen(fen).unwrap();
                let r = search_sync(&sh, &mut ctx, &b, &[b.h.key], &limits);
                assert!(ctx.board.h == b.h && ctx.board.pieces == b.pieces, "root restored for {}", fen);
                (r.best, r.score, sh.nodes.load(Ordering::Relaxed))
            };
            for fen in BENCH_FENS {
                assert_eq!(run(fen), run(fen), "{}", fen);
            }
            // Threat and pawn-pair features are perspective-relative: colour mirrors evaluate equally.
            for (fen, _, _) in PERFT_SUITE {
                for b in random_walk(fen, 25, 13) {
                    let m = Board::from_fen(&mirror_fen(&b.to_fen())).unwrap();
                    assert_eq!(evaluate_static(&b, &ev), evaluate_static(&m, &ev), "{}", b.to_fen());
                }
            }
        }
    }

    // ---------------- 6.4: trainer ----------------

    fn labelled_recs() -> Vec<PosRec> {
        let params = ClassicalParams::load_or_default("__none__").0;
        let mut recs = Vec::new();
        for (i, (fen, _, _)) in PERFT_SUITE.iter().enumerate() {
            for b in random_walk(fen, 90, 17 + i as u64) {
                let w = classical_eval_white(&b, &params).clamp(-1500, 1500);
                let stm_score = if b.stm == WHITE { w } else { -w };
                recs.push(PosRec::from_board(&b, stm_score, if w > 100 { 1.0 } else if w < -100 { 0.0 } else { 0.5 }));
            }
        }
        recs
    }

    #[test]
    fn lr_and_lambda_schedules() {
        let c = LrSchedule::Cosine;
        assert!((schedule_lr(c, 0, 1000, 100, 1e-3, 1e-5, 0.0) - 1e-5).abs() < 1e-12, "warm-up starts at peak / warmup");
        assert!((schedule_lr(c, 99, 1000, 100, 1e-3, 1e-5, 0.0) - 1e-3).abs() < 1e-9);
        assert!((schedule_lr(c, 100, 1000, 100, 1e-3, 1e-5, 0.0) - 1e-3).abs() < 1e-9);
        assert!((schedule_lr(c, 550, 1000, 100, 1e-3, 1e-5, 0.0) - (1e-3 + 1e-5) / 2.0).abs() < 1e-8);
        assert!((schedule_lr(c, 1000, 1000, 100, 1e-3, 1e-5, 0.0) - 1e-5).abs() < 1e-9);
        let st = LrSchedule::Step { every: 2, gamma: 0.5 };
        assert_eq!(schedule_lr(st, 500, 1000, 100, 1e-3, 1e-6, 1.9), 1e-3);
        assert_eq!(schedule_lr(st, 500, 1000, 100, 1e-3, 1e-6, 2.0), 5e-4);
        assert_eq!(schedule_lr(st, 500, 1000, 100, 1e-3, 1e-6, 4.5), 2.5e-4);
        assert_eq!(schedule_lr(st, 500, 1000, 100, 1e-3, 3e-4, 4.5), 3e-4, "floored at lr_min");
        assert_eq!(schedule_lambda(1.0, 0.5, 0, 100), 1.0);
        assert_eq!(schedule_lambda(1.0, 0.5, 50, 100), 0.75);
        assert_eq!(schedule_lambda(1.0, 0.5, 300, 100), 0.5);
        assert_eq!(schedule_lambda(0.7, 0.7, 30, 100), 0.7);
    }

    #[test]
    fn pipeline_mixes_files_with_weights_filters_and_holdout() {
        let dir = scratch_dir("pipe");
        let recs = sample_recs(40, 5);
        let (old, new) = (dir.join("training_data_gen2.bin"), dir.join("training_data_gen10.bin"));
        write_recs(&old, DATA_VERSION, &recs[..150]);
        write_recs(&new, DATA_VERSION_V4, &recs[150..]);
        // Natural order: generation 10 is the newest.
        assert_eq!(discover_training_files_in(&dir), vec![old.clone(), new.clone()]);
        let files = vec![old.clone(), new.clone()];
        let mut p = Pipeline::new(&files, 0.5, 9, 16);
        assert_eq!((p.files[0].budget, p.files[1].budget), (75, (recs.len() - 150) as u64));
        let filter = RecordFilter { score_cap: 300, ..RecordFilter::default() };
        let thr = u64::MAX / 5;
        let val = collect_validation(&files, thr, 1_000, &filter);
        assert!(!val.is_empty() && val.iter().all(|r| r.in_validation(thr) && filter.accepts(r)));
        let drain = |p: &mut Pipeline| {
            p.begin_epoch();
            let (mut all, mut buf) = (Vec::new(), Vec::new());
            while p.next_buffer(64, &filter, thr, &mut buf).unwrap() {
                assert!(buf.len() <= 64 + 16);
                all.extend(buf.iter().copied());
            }
            all
        };
        let epoch1 = drain(&mut p);
        assert!(!epoch1.is_empty());
        assert!(epoch1.iter().all(|r| !r.in_validation(thr) && i32::from(r.score).abs() <= 300), "hold-out and filters applied");
        let held: std::collections::HashSet<u64> = val.iter().map(|r| r.split_hash()).collect();
        assert!(epoch1.iter().all(|r| !held.contains(&r.split_hash())));
        // About half of the older file per epoch: it is read cyclically from where it stopped.
        assert_eq!(p.files[0].offset, 75);
        let epoch2 = drain(&mut p);
        assert_eq!(p.files[0].offset, 150);
        assert!(!epoch2.is_empty());
        // Same seed, same sequence.
        let mut q = Pipeline::new(&files, 0.5, 9, 16);
        assert_eq!(drain(&mut q), epoch1);
        let _ = fs::remove_dir_all(&dir);
    }

    /// `data=a.bin,b.bin@w`: a weighted file draws w x size records an epoch outside the decay chain; the
    /// other files keep the chain among themselves, a command without weights builds the same pipeline as
    /// before, the weight survives a checkpoint's arguments, and a run whose weights equal the chain's
    /// trains the same net as the plain command.
    #[test]
    fn data_file_weights_set_budgets_outside_the_decay_chain() {
        let dir = scratch_dir("fw");
        let recs = labelled_recs();
        let n = recs.len() / 3;
        let (a, b, c) = (dir.join("a.bin"), dir.join("b.bin"), dir.join("c.bin"));
        write_recs(&a, DATA_VERSION, &recs[..n]);
        write_recs(&b, DATA_VERSION, &recs[n..2 * n]);
        write_recs(&c, DATA_VERSION, &recs[2 * n..]);
        let files = vec![a.clone(), b.clone(), c.clone()];
        // Parsing.
        let (f, w) = parse_weighted_files(&format!("{},{}", a.display(), b.display())).unwrap();
        assert_eq!((f, w), (vec![a.clone(), b.clone()], vec![]), "no weight: the plain list");
        let (f, w) = parse_weighted_files(&format!("{},{}@0.4", a.display(), b.display())).unwrap();
        assert_eq!((f, w), (vec![a.clone(), b.clone()], vec![None, Some(0.4)]));
        for bad in ["x.bin@0", "x.bin@-1", "x.bin@9", "x.bin@nan", "x.bin@"] {
            assert!(parse_weighted_files(bad).is_err(), "{}", bad);
        }
        // Budgets: b has its own weight; a and c keep the chain of two files (a older: decay^1).
        let p = Pipeline::weighted(&files, &[None, Some(0.25), None], 0.5, 9, 16);
        let budgets: Vec<u64> = p.files.iter().map(|f| f.budget).collect();
        let total = |i: usize| p.files[i].total as f64;
        assert_eq!(budgets, vec![(0.5 * total(0)).round() as u64, (0.25 * total(1)).round() as u64, p.files[2].total]);
        // Without weights: exactly the old pipeline.
        assert_eq!(Pipeline::weighted(&files, &[], 0.5, 9, 16).files, Pipeline::new(&files, 0.5, 9, 16).files);
        assert_eq!(Pipeline::weighted(&files, &[None, None, None], 0.5, 9, 16).files, Pipeline::new(&files, 0.5, 9, 16).files);
        // Arguments round trip (checkpoints store them).
        let data = format!("data={},{}@0.25,{}", a.display(), b.display(), c.display());
        let cfg = TrainConfig::parse(&["train", "1", "0.7", "fresh", &data]).unwrap();
        assert_eq!(cfg.file_w, vec![None, Some(0.25), None]);
        let args = cfg.to_args();
        let back = TrainConfig::parse(&args.iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
        assert_eq!((back.files.clone(), back.file_w.clone()), (cfg.files.clone(), cfg.file_w.clone()));
        let plain = TrainConfig::parse(&["train", "1", "0.7", "fresh", &format!("data={},{}", a.display(), b.display())]).unwrap();
        assert!(plain.file_w.is_empty() && !plain.to_args().iter().any(|t| t.contains('@')), "plain commands print no weights");
        // Same net: a weighted command equal to the chain against the plain command.
        let run = |name: &str, data: String| {
            let mut c = TrainConfig::parse(&["train", "2", "0.7", "fresh", "batch=64", "buffer=192", "block=24", "val=60", "lambda_end=0.4", "clip=5", "decay=0.8", "ckpt_mins=0", &data]).unwrap();
            c.ckpt = dir.join(format!("{}.ckpt", name));
            c.best_out = dir.join(format!("{}_best.bin", name)).to_string_lossy().to_string();
            c.latest_out = dir.join(format!("{}_latest.bin", name)).to_string_lossy().to_string();
            c.quiet = true;
            train_network(&c, None).unwrap()
        };
        let x = run("plain", format!("data={},{},{}", a.display(), b.display(), c.display()));
        // decay 0.8 over three files: 0.64, 0.8, 1; f32 parsing of decay makes the chain's numbers
        // the f64 of 0.8f32, so the explicit weights are written from the same value.
        let d = f64::from(0.8f32);
        let y = run("same", format!("data={}@{},{}@{},{}", a.display(), d * d, b.display(), d, c.display()));
        assert_eq!(net_digest(&x), net_digest(&y), "weights equal to the chain train the same net");
        let z = run("other", format!("data={},{}@0.3,{}", a.display(), b.display(), c.display()));
        assert_ne!(net_digest(&x), net_digest(&z), "another weight changes the run");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Issue #10: the start words count wherever they stand, and a word or number that is not
    /// understood is an error instead of being dropped.
    #[test]
    fn train_words_are_recognised_anywhere_and_unknown_ones_rejected() {
        let get = |line: &str| TrainConfig::parse(&line.split_whitespace().collect::<Vec<_>>()).map(|c| (c.epochs, c.lambda, c.fresh, c.cont, c.lr));
        for (line, want) in [
            ("train fresh", (12, 0.5, true, false, None)),
            ("train 5 fresh", (5, 0.5, true, false, None)),
            ("train 5 fresh 2e-4", (5, 0.5, true, false, Some(2e-4))),
            ("train 5 0.9 fresh 2e-4", (5, 0.9, true, false, Some(2e-4))),
            ("train fresh 5 0.9 2e-4", (5, 0.9, true, false, Some(2e-4))),
            ("train 5 0.9 2e-4 fresh", (5, 0.9, true, false, Some(2e-4))),
            ("train batch=64 5 val=10 fresh", (5, 0.5, true, false, None)),
            ("train 5 resume", (5, 0.5, false, false, None)),
            ("train 5 continue", (5, 0.5, false, true, None)),
            ("train 5 0.9 continue", (5, 0.9, false, true, None)),
        ] {
            assert_eq!(get(line), Ok(want), "{}", line);
        }
        for (line, word) in [
            ("train 12 0.9 frsh", "frsh"),
            ("train frsh", "frsh"),
            ("train 5 frsh 2e-4", "frsh"),
            ("train 5.5 fresh", "5.5"),
            ("train -3", "-3"),
            ("train 5 nan", "nan"),
            ("train 5 0.9 fresh 0", "0"),
            ("train 5 0.9 fresh inf", "inf"),
            ("train 5 0.9 fresh 2e-4 7", "7"),
        ] {
            let e = get(line).expect_err(line);
            assert!(e.contains(&format!("'{}'", word)), "{}: {}", line, e);
        }
    }

    #[test]
    fn trainer_checkpoint_resume_is_bit_exact() {
        let root = scratch_dir("ckpt");
        // A space in the paths: the checkpoint stores them in its space-separated arguments.
        let dir = root.join("my nets");
        fs::create_dir_all(&dir).unwrap();
        let recs = labelled_recs();
        let (a, b) = (dir.join("a.bin"), dir.join("b.bin"));
        write_recs(&a, DATA_VERSION, &recs[..recs.len() / 2]);
        write_recs(&b, DATA_VERSION, &recs[recs.len() / 2..]);
        let base = |name: &str| {
            let mut c = TrainConfig::parse(&["train", "2", "0.7", "fresh", "batch=64", "buffer=192", "block=24", "val=60", "lambda_end=0.4", "clip=5", "decay=0.8", "ckpt_mins=0"]).unwrap();
            c.files = vec![a.clone(), b.clone()];
            c.ckpt = dir.join(format!("{}.ckpt", name));
            c.best_out = dir.join(format!("{}_best.bin", name)).to_string_lossy().to_string();
            c.latest_out = dir.join(format!("{}_latest.bin", name)).to_string_lossy().to_string();
            c.quiet = true;
            c
        };
        let full = train_network(&base("full"), None).unwrap();
        let mut part = base("part");
        part.max_buffers = 2;
        train_network(&part, None).unwrap();
        assert!(part.ckpt.exists());
        let resumed = train_network(&TrainConfig { cont: true, ..base("part") }, None).unwrap();
        for (x, y) in full.tensors().iter().zip(resumed.tensors()) {
            assert!(*x == y, "continued run equals the uninterrupted run");
        }
        assert_eq!(fs::read(&base("full").best_out).unwrap(), fs::read(&part.best_out).unwrap());
        // A checkpoint of another file is rejected cleanly.
        assert!(train_network(&TrainConfig { cont: true, ckpt: a.clone(), ..base("x") }, None).is_none());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn threat_and_pawn_blocks_train_and_stay_exact() {
        let recs = labelled_recs();
        let arch = arch_x();
        let mut t = Trainer::new(NeuralNet::new_random_arch(arch), 128);
        let before = validation_stats(&t.q, &recs, 1.0);
        for _ in 0..10 {
            for c in recs.chunks(128) {
                t.train_batch(c, &StepParams { clip: 1.0, ..StepParams::simple(1e-3, 1.0) });
            }
        }
        let after = validation_stats(&t.q, &recs, 1.0);
        assert!(after.loss < before.loss * 0.9, "loss {} -> {}", before.loss, after.loss);
        let lim_t = THREAT_LIMIT_SHARED as f32 / QA as f32 / 2.0;
        let lim_p = PAWN_LIMIT_SHARED as f32 / QA as f32 / 2.0;
        let (th, pw) = t.net.x_w.split_at(THREAT_FEATURES * HIDDEN_SIZE);
        assert!(th.iter().all(|w| w.abs() <= lim_t + 1e-6) && pw[..PAWN_FEATURES * HIDDEN_SIZE].iter().all(|w| w.abs() <= lim_p + 1e-6));
        assert!(t.net.x_w.iter().any(|&w| w.abs() > 0.012), "extra rows learned");
        // The trained net is still exactly the engine's integer network.
        let q = QuantizedNet::from_f32(&t.net);
        let mut f = Forward::new();
        for r in recs.iter().step_by(7) {
            let b = r.to_board().unwrap();
            let s = r.to_sample(1.0, &arch).unwrap();
            qat_forward(&t.q, &s, &mut f);
            let mut acc = Accumulator::EMPTY;
            q.refresh_from_board(&mut acc, &b);
            let cp = ((f.z * EVAL_SCALE) as i32).clamp(-EVAL_MAX, EVAL_MAX);
            assert!((cp - nnue_eval(&q, &acc, &b)).abs() <= 1);
        }
    }

    // ---------------- 6.4: search upgrades ----------------

    /// The 6.3 integer reduction of a move, kept verbatim as the reference.
    fn lmr_63(p63: (i32, i32, i32, i32, i32, i32, i32), table: i32, x: &LmrInputs) -> i32 {
        let (nonpv, ttpv, cut_nonpv, cutoff_cnt, hist_div, cap_div, cap_pct) = p63;
        let mut r = table;
        if x.quiet {
            r += nonpv * i32::from(!x.pv_node) + i32::from(x.cut_node) - i32::from(x.improving) + i32::from(x.tt_capture);
            if x.special {
                r -= 1;
            }
            r -= (x.hist / hist_div).clamp(-2, 2);
            r += i32::from(x.helper_extra);
        } else {
            r = r * cap_pct / 100 + i32::from(x.cut_node) - (x.hist / cap_div).clamp(-2, 2);
        }
        r += -ttpv * i32::from(x.tt_pv) + cut_nonpv * i32::from(x.cut_node && !x.tt_pv) + i32::from(x.child_cutoffs > cutoff_cnt as u32);
        if x.check {
            r -= 1;
        }
        r
    }

    #[test]
    fn fractional_lmr_reproduces_the_integer_reductions() {
        // D24 (on by default since 6.9) is a term of its own that the 6.3 integer reductions
        // never had: both sides leave it out.
        let w63 = SearchParams {
            lmr_base: 75, lmr_div: 225, lmr_hist_div: 8192, lmr_cap_div: 6000, lmr_hist_max: 2048, lmr_hist_offset: 0,
            lmr_nonpv: 1024, lmr_ttpv: 1024, lmr_cut_nonpv: 1024, lmr_cutoff_w: 1024, lmr_cut: 1024, lmr_improving: 1024,
            lmr_ttcap: 1024, lmr_killer: 1024, lmr_check: 1024, lmr_worsening: 0, lmr_corr_w: 0,
            ..SearchParams::default()
        };
        let pi = SearchParams { lmr_int: 1, ..w63 };
        let pf = w63;
        let (ti, tf) = (Tunables::new(pi), Tunables::new(pf));
        let p63 = (1, 1, 1, pi.lmr_cutoff_cnt, pi.lmr_hist_div, pi.lmr_cap_div, pi.lmr_cap_pct);
        let mut s = 0xF00D_u64;
        let mut differ = 0;
        for _ in 0..200_000 {
            let r = xorshift(&mut s);
            let bitf = |k: u32| (r >> k) & 1 != 0;
            let x = LmrInputs {
                quiet: bitf(0),
                pv_node: bitf(1),
                cut_node: bitf(2),
                improving: bitf(3),
                tt_capture: bitf(4),
                special: bitf(5),
                hist: (xorshift(&mut s) % 70_000) as i32 - 35_000,
                tt_pv: bitf(6),
                child_cutoffs: ((r >> 7) % 8) as u32,
                check: bitf(10),
                helper_extra: bitf(11),
                after_tt_move: false,
                tt_move_hist: 0,
                opp_worsening: false,
                corr: (r >> 13) as i32 % 200,
                alpha_raises: (r >> 40) as i32 % 4,
                tt_above_alpha: bitf(44),
                tt_deep: bitf(45),
                no_tt_move: bitf(46),
                wide_window: bitf(47),
            };
            let (d, m) = (3 + (r >> 12) as usize % 60, 2 + (r >> 20) as usize % 62);
            let max = (r >> 30) as i32 % 20;
            let want = lmr_63(p63, ti.lmr[d][m] / 1024, &x).clamp(0, max.max(0));
            assert_eq!(lmr_plies(lmr_reduction(&pi, ti.lmr[d][m], &x), max), want, "{:?} d {} m {} max {}", x, d, m, max);
            let frac = lmr_plies(lmr_reduction(&pf, tf.lmr[d][m], &x), max);
            differ += usize::from(frac != want);
            assert!((frac - want).abs() <= 2, "fractional reductions stay close to the integer ones");
        }
        assert!(differ > 0, "fractional terms do change some reductions");
        // Finer steps are visible to SPSA: a quarter-ply change of one term moves reductions.
        let quiet = LmrInputs { quiet: true, hist: 3000, ..LmrInputs::default() };
        let base = lmr_reduction(&pf, tf.lmr[12][20], &quiet);
        assert_eq!(lmr_reduction(&SearchParams { lmr_nonpv: pf.lmr_nonpv + 256, ..pf }, tf.lmr[12][20], &quiet), base + 256);
        assert_eq!(lmr_hist_term(&pf, 4096, 8192), 512, "half a ply of history");
        assert_eq!(lmr_hist_term(&pi, 4096, 8192), 0, "whole plies only");
        // TT-move history and opponent worsening are extra 1/1024-ply terms.
        let tt = LmrInputs { after_tt_move: true, tt_move_hist: MAX_HISTORY, ..quiet };
        assert_eq!(lmr_reduction(&pf, tf.lmr[12][20], &tt), base + pf.lmr_tthist);
        let w = SearchParams { lmr_worsening: 512, ..pf };
        assert_eq!(lmr_reduction(&w, tf.lmr[12][20], &LmrInputs { opp_worsening: true, ..quiet }), base - 512);
        assert_eq!(lmr_plies(-5000, 7), 0);
        assert_eq!(lmr_plies(7 * 1024 + 1023, 9), 7);
        assert_eq!(lmr_plies(90 * 1024, 9), 9);
    }

    #[test]
    fn pawn_history_prior_bonus_tt_move_history_and_cont2_correction() {
        let p = SearchParams::default();
        let mut ctx = SearchContext::new();
        let b = Board::from_fen(KIWIPETE).unwrap();
        ctx.begin_search(&b, &[b.h.key]);
        ctx.ensure_threats(0);
        let m = b.parse_uci("e2a6").unwrap(); // bishop takes: use a quiet move instead
        assert!(m.is_capture());
        let q = b.parse_uci("a2a3").unwrap();
        ctx.update_quiet(0, WHITE, q.from(), q.to(), PAWN, 2000);
        let pb = pawn_bucket(b.h.pawn);
        assert!(ctx.pawn_hist[pb][PAWN][q.to()] > 0);
        let with = ctx.quiet().hist(&b, 0, q);
        ctx.order_w.pawnhist = 0;
        let without = ctx.quiet().hist(&b, 0, q);
        assert!(with > without, "pawn history adds to the quiet history");
        ctx.order_w = OrderWeights::from_params(&p);
        // Prior-move bonus: the child of a quiet move failed low -> the parent's move gains.
        ctx.set_key(0, b.h.key);
        let parent_bf = |c: &SearchContext| {
            let (fa, ta) = threat_idx(&c.threats[0], q.from(), q.to());
            c.butterfly[WHITE][fa][ta][q.from()][q.to()]
        };
        let before = parent_bf(&ctx);
        ctx.do_move(0, q, Some((PAWN, q.to())));
        ctx.reward_prior_quiet(1, 800);
        assert!(parent_bf(&ctx) > before);
        ctx.undo_move(0);
        // A capture or null parent move earns nothing.
        ctx.do_move(0, m, Some((BISHOP, m.to())));
        let snapshot = ctx.butterfly.clone();
        ctx.reward_prior_quiet(1, 800);
        assert!(*ctx.butterfly == *snapshot);
        ctx.undo_move(0);
        // The TT-move history stays inside the history bounds.
        for _ in 0..1000 {
            hist_gravity(&mut ctx.tt_move_hist, 1600);
        }
        assert!(ctx.tt_move_hist <= MAX_HISTORY && ctx.tt_move_hist > MAX_HISTORY / 2);
        // 2-ply continuation correction keys on the side to move's own previous move.
        let mut c2 = SearchContext::new();
        let s = Board::startpos();
        c2.begin_search(&s, &[s.h.key]);
        c2.cont_key[0] = Some((KNIGHT, 21));
        c2.cont_key[1] = Some((6 + KNIGHT, 42));
        let raw = 10;
        for _ in 0..40 {
            c2.update_correction(2, 8, 300, &p);
        }
        let full = c2.corrected_eval(raw, 2, &p);
        assert!(c2.cont_corr2[WHITE][KNIGHT][21] > 0 && full > raw);
        assert!(c2.corrected_eval(raw, 2, &SearchParams { corr_w_cont2: 0, ..p }) < full);
        // Capture-history slot: the target square attacked by the opponent or not.
        let t = b.threats(b.stm);
        let capture = b.gen_legal().as_slice().iter().copied().find(|m| m.is_capture()).unwrap();
        let slot = cap_threat_idx(&t, capture.to(), true);
        assert_eq!(slot, usize::from(t.all & bit(capture.to()) != 0));
        assert_eq!(cap_threat_idx(&t, capture.to(), false), 0, "caphist_threat off: one slot");
        let mut ch = SearchContext::new();
        ch.cap_hist[b.mailbox[capture.from()] as usize][capture.to()][b.captured_role(capture).unwrap()][slot] = 4000;
        assert_eq!(noisy_score_of(&ch.cap_hist, &b, capture, &t, true, 4) - noisy_score_of(&SearchContext::new().cap_hist, &b, capture, &t, true, 4), 1000);
    }

    #[test]
    fn singular_margins_and_the_extension_budget_prevent_explosions() {
        let p = SearchParams::default();
        assert_eq!(singular_margins(&p, 8, false, false), (p.se_double_margin, p.se_triple_margin));
        let (d1, t1) = singular_margins(&p, 8, true, true);
        assert_eq!((d1, t1), (p.se_double_margin + p.se_double_ttpv, p.se_triple_margin + p.se_triple_ttpv + p.se_triple_cap));
        let deep = SearchParams { se_double_depth: 16, se_triple_depth: 32, ..p };
        assert_eq!(singular_margins(&deep, 10, false, false), (p.se_double_margin + 10, p.se_triple_margin + 20));
        // Forcing lines with every extension maximised: the search still terminates quickly,
        // stays far from the stack limit and costs a bounded multiple of the default.
        let wild = SearchParams { se_double_margin: 5, se_triple_margin: 30, se_triple_cap: 0, se_double_max: 16, se_margin_base: 64, hd_ext_r: 1, hd_red_sum: 0, ext_margin: 24, ..p };
        let tt = Arc::new(TranspositionTable::new(16));
        for fen in [
            "6k1/5ppp/8/8/8/8/q4PPP/3Q2K1 w - - 0 1",        // queen checks everywhere
            "3r2k1/5ppp/8/8/8/1q6/5PPP/2R3K1 b - - 0 1",
            "r1b1k2r/ppppqppp/2n5/1B2n3/4P3/2N2Q2/PPP2PPP/R1B1K2R w KQkq - 0 1",
            KIWIPETE,
        ] {
            let b = Board::from_fen(fen).unwrap();
            let mut nodes = [0u64; 2];
            for (k, params) in [p, wild].into_iter().enumerate() {
                tt.clear();
                let sh = shared(&tt, params);
                let mut ctx = SearchContext::new();
                let limits = SearchLimits { print_info: false, ..SearchLimits::depth(9) };
                let mut s = Searcher::new(&sh, &mut ctx, &limits, 0);
                let r = s.iterate(&b, &[b.h.key], b.gen_legal().as_slice());
                assert!(r.best.is_some() && s.seldepth < MAX_PLY - 8, "{} seldepth {}", fen, s.seldepth);
                nodes[k] = s.nodes;
            }
            assert!(nodes[1] < 40 * nodes[0].max(1000), "{}: {} vs {} nodes", fen, nodes[1], nodes[0]);
        }
    }

    #[test]
    fn compact_tt_holds_more_entries_and_searches_correctly() {
        // Same 2 MB: the compact layout keeps 1.5x the entries and loses fewer stores.
        let keys: Vec<u64> = {
            let mut s = 0xABCD_u64;
            (0..300_000).map(|_| xorshift(&mut s)).collect()
        };
        let mut kept = Vec::new();
        for compact in [false, true] {
            let tt = TranspositionTable::with_layout(2, compact);
            for (i, &k) in keys.iter().enumerate() {
                tt.store(k, (i % 20) as i32, 0, (i % 500) as i32, 0, Bound::Lower, 0x0102, PvFlags::NONE);
            }
            let hits = keys.iter().filter(|&&k| tt.probe(k, 0).is_some_and(|h| h.mv == 0x0102)).count();
            assert_eq!(tt.capacity(), tt.len() * if compact { 6 } else { 4 });
            assert!(tt.usage_permille(tt.capacity(), false) > 950, "a full table");
            kept.push(hits);
        }
        assert!(kept[1] as f64 > 1.35 * kept[0] as f64, "{:?}", kept);
        // Random probes of absent keys: the 16-bit check rarely accepts a stranger.
        let tt = TranspositionTable::with_layout(1, true);
        for &k in &keys[..60_000] {
            tt.store(k, 5, 0, 1, 0, Bound::Exact, 1, PvFlags::NONE);
        }
        let mut s = 77u64;
        let false_hits = (0..200_000).filter(|_| tt.probe(xorshift(&mut s) | 1 << 63, 0).is_some()).count();
        assert!(false_hits < 200_000 * 12 / 65_536, "{} false hits", false_hits);
        // Searches find the same mates with either layout.
        for compact in [0, 1] {
            let tt = Arc::new(TranspositionTable::with_layout(4, compact != 0));
            let sh = shared(&tt, SearchParams { tt_compact: compact, ..SearchParams::default() });
            let mut ctx = SearchContext::new();
            let b = Board::from_fen("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1").unwrap();
            let r = search_sync(&sh, &mut ctx, &b, &[b.h.key], &SearchLimits { print_info: false, ..SearchLimits::depth(9) });
            assert_eq!(r.score, MATE - 5);
        }
    }

    #[test]
    fn qsearch_blends_fail_highs_but_keeps_mates_exact() {
        let tt = Arc::new(TranspositionTable::new(4));
        for blend in [0, 1] {
            let sh = shared(&tt, SearchParams { qs_sp_blend: blend, ..SearchParams::default() });
            let mut ctx = SearchContext::new();
            let limits = SearchLimits::depth(1);
            // Stand pat far above beta off the PV: blended towards beta, still >= beta.
            let b = Board::from_fen("4k3/8/8/8/8/8/8/QQQ1K3 w - - 0 1").unwrap();
            tt.clear();
            ctx.begin_search(&b, &[b.h.key]);
            let v = Searcher::new(&sh, &mut ctx, &limits, 0).qsearch(0, 0, 1);
            assert!(v >= 1);
            let sp = evaluate_static(&b, &sh.eval);
            if blend == 1 {
                assert_eq!(v, (sp + 1) / 2);
            } else {
                assert_eq!(v, sp);
            }
            // Mate in qsearch stays exact.
            let m = Board::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1").unwrap();
            ctx.begin_search(&m, &[m.h.key]);
            assert_eq!(Searcher::new(&sh, &mut ctx, &limits, 0).qsearch(3, -INF, INF), -MATE + 3);
        }
    }

    // ---------------- 6.6: Elo candidates behind parameters ----------------

    /// Mate positions every switched-on candidate must still solve (mate in 1, 1 and 3).
    const MATE_CHECKS: [(&str, i32); 3] = [
        ("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1", 1),
        ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 1),
        ("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", 3),
    ];

    /// A candidate switched on keeps the search sound: single-thread search is deterministic,
    /// the root position is restored, and the mates of MATE_CHECKS are found with exact scores.
    fn assert_search_sound(p: SearchParams, ev: &Evaluator, what: &str) {
        let tt = Arc::new(TranspositionTable::new(8));
        let run = |fen: &str, depth: i32| {
            tt.clear();
            let sh = SharedState::new(Arc::clone(&tt), ev.clone(), None, Arc::new(SearchSignals::new(false)), Arc::new(Tunables::new(p)));
            let mut ctx = SearchContext::new();
            let b = Board::from_fen(fen).unwrap();
            let r = search_sync(&sh, &mut ctx, &b, &[b.h.key], &SearchLimits { print_info: false, ..SearchLimits::depth(depth) });
            assert!(ctx.board.h == b.h && ctx.board.pieces == b.pieces, "{}: root restored for {}", what, fen);
            (r.best, r.score, sh.nodes.load(Ordering::Relaxed), r.pv)
        };
        for fen in [KIWIPETE, BENCH_FENS[5], BENCH_FENS[2]] {
            assert_eq!(run(fen, 9), run(fen, 9), "{}: deterministic on {}", what, fen);
        }
        for (fen, mate) in MATE_CHECKS {
            let r = run(fen, 9);
            assert_eq!(r.1, MATE - (2 * mate - 1), "{}: mate in {} at {} ({:?})", what, mate, fen, r.0.map(|m| m.to_uci()));
        }
    }

    #[test]
    fn s1_aspiration_fail_high_reduction() {
        // Default 0: every attempt searches the iteration depth (the 6.5 behaviour).
        for depth in 1..30 {
            for fh in 0..6 {
                assert_eq!(aspiration_depth(depth, fh, 0), depth);
            }
        }
        assert_eq!(SearchParams::default().asp_fh_red, 0);
        // On: one or two plies less per consecutive fail-high, never below 1.
        assert_eq!((aspiration_depth(10, 1, 1), aspiration_depth(10, 3, 1), aspiration_depth(10, 2, 2)), (9, 7, 6));
        assert_eq!((aspiration_depth(3, 5, 2), aspiration_depth(1, 1, 1)), (1, 1));
        assert_search_sound(SearchParams { asp_fh_red: 1, ..SearchParams::default() }, &classical(), "asp_fh_red=1");
        assert_search_sound(SearchParams { asp_fh_red: 2, asp_delta: 5, ..SearchParams::default() }, &classical(), "asp_fh_red=2");
    }

    #[test]
    fn s2_tt_cutoff_history_bonus() {
        let d = SearchParams::default();
        assert_eq!((d.tt_cut_bonus_pct, tt_cut_bonus(&d, 10, 1600)), (0, 0), "off by default");
        let on = SearchParams { tt_cut_bonus_pct: 50, tt_cut_min_depth: 3, ..d };
        assert_eq!((tt_cut_bonus(&on, 2, 1000), tt_cut_bonus(&on, 3, 1000), tt_cut_bonus(&on, 12, 1600)), (0, 500, 800));
        // A fail-high TT cutoff rewards the quiet TT move only when switched on.
        let root = Board::from_fen(KIWIPETE).unwrap();
        let quiet = root.parse_uci("a2a3").unwrap();
        let butterfly_after_cutoff = |p: SearchParams| {
            let tt = Arc::new(TranspositionTable::new(1));
            tt.store(root.h.key, 20, 0, 900, 30, Bound::Lower, quiet.0, PvFlags::NONE);
            let sh = SharedState::new(Arc::clone(&tt), classical(), None, Arc::new(SearchSignals::new(false)), Arc::new(Tunables::new(p)));
            let mut ctx = SearchContext::new();
            ctx.begin_search(&root, &[root.h.key]);
            let limits = SearchLimits::depth(6);
            let score = Searcher::new(&sh, &mut ctx, &limits, 0).alphabeta(6, 0, 99, 100, true, Mv::NONE);
            assert_eq!(score, 900, "TT cutoff");
            let (fa, ta) = threat_idx(&root.threats(root.stm), quiet.from(), quiet.to());
            i32::from(ctx.butterfly[root.stm][fa][ta][quiet.from()][quiet.to()])
        };
        assert_eq!(butterfly_after_cutoff(d), 0);
        assert!(butterfly_after_cutoff(SearchParams { tt_cut_bonus_pct: 100, ..d }) > 0);
        assert_search_sound(SearchParams { tt_cut_bonus_pct: 100, tt_cut_min_depth: 1, ..d }, &classical(), "tt_cut_bonus_pct=100");
    }

    #[test]
    fn s3_quiet_check_bonus_and_threat_into_malus() {
        // check_squares: a quiet move lands on its role's entry exactly when it gives a direct check
        // (moves whose own from-square blocked the line are excluded by construction).
        let mut direct = 0;
        for (fen, _, _) in PERFT_SUITE {
            for b in random_walk(fen, 40, 21) {
                let cs = b.check_squares();
                let ek = b.king_sq(1 - b.stm);
                for &m in b.gen_legal().as_slice() {
                    if m.is_noisy() || m.is_castle() || m.promo().is_some() {
                        continue;
                    }
                    let role = b.mailbox[m.from()] as usize % 6;
                    if between(m.to(), ek) & bit(m.from()) != 0 {
                        continue;
                    }
                    let mut c = b;
                    c.make_move(m);
                    let gives = piece_attacks(role, b.stm, m.to(), c.occ[2]) & bit(ek) != 0;
                    assert_eq!(cs[role] & bit(m.to()) != 0, gives, "{} {}", b.to_fen(), m.to_uci());
                    direct += usize::from(gives);
                }
            }
        }
        assert!(direct > 50, "{} direct checks", direct);
        // Weights: off by default; on, a check scores the bonus and an en-prise move the malus.
        let d = SearchParams::default();
        let w0 = OrderWeights::from_params(&d);
        let b = Board::from_fen("4k3/8/8/3p4/8/8/2N5/4K2Q w - - 0 1").unwrap();
        let (t, cs) = (b.threats(b.stm), b.check_squares());
        for (role, to) in [(QUEEN, 60 - 8), (QUEEN, 44 - 16), (KNIGHT, 35), (KNIGHT, 28)] {
            assert_eq!(quiet_extra_terms(&t, &cs, &[0; 6], role, to, &w0), 0);
        }
        let w = OrderWeights::from_params(&SearchParams { order_check: 3000, threat_into_queen: 9000, threat_into_minor: 2000, ..d });
        // White Ke1 Qh1 Nc2, black Ke8 Pd5 (the pawn attacks c4 and e4).
        assert_eq!(quiet_extra_terms(&t, &cs, &[0; 6], QUEEN, 28, &w), 3000 - 9000, "Qe4 checks on the e-file but stands en prise to the pawn");
        assert_eq!(quiet_extra_terms(&t, &cs, &[0; 6], QUEEN, 39, &w), 3000, "Qh5 checks on the diagonal, safely");
        assert_eq!(quiet_extra_terms(&t, &cs, &[0; 6], KNIGHT, 26, &w), -2000, "Nc4 is attacked by the pawn");
        assert_eq!(quiet_extra_terms(&t, &cs, &[0; 6], KNIGHT, 19, &w), 0, "Nd3 is quiet and safe");
        assert_search_sound(SearchParams { order_check: 6000, threat_into_queen: 8000, threat_into_rook: 6000, threat_into_minor: 3000, ..d }, &classical(), "S3 ordering");
    }

    #[test]
    fn s4_capture_futility() {
        let d = SearchParams::default();
        assert_eq!(d.fpc_depth, 0);
        assert!(!capture_futile(&d, -2000, 0, 100, -16_000, 500), "off by default, whatever the margin");
        let on = SearchParams { fpc_depth: 5, fpc_base: 150, fpc_mult: 130, fpc_hist_div: 8, ..d };
        // eval + 150 + 130 * lmr_depth + victim + hist / 8 <= alpha
        assert!(capture_futile(&on, 0, 1, 100, 0, 380), "0 + 150 + 130 + 100 = 380 <= 380");
        assert!(!capture_futile(&on, 0, 1, 100, 0, 379));
        assert!(!capture_futile(&on, 0, 1, 100, 800, 380), "a good capture history keeps it");
        assert!(!capture_futile(&on, -5000, 6, 100, 0, 0), "deeper than fpc_depth");
        // gives_check: direct, discovered and castling checks; quiet non-checks.
        let b = Board::from_fen("4k3/8/8/8/8/8/3B4/R3K2R w KQ - 0 1").unwrap();
        for (uci, check) in [("a1a8", true), ("d2b4", false), ("e1g1", false), ("h1h8", true)] {
            let m = b.parse_uci(uci).unwrap();
            assert_eq!(b.gives_check(m), check, "{}", uci);
        }
        let disc = Board::from_fen("4k3/8/8/8/4N3/8/8/4R1K1 w - - 0 1").unwrap();
        assert!(disc.gives_check(disc.parse_uci("e4c5").unwrap()), "discovered check");
        let castle = Board::from_fen("5k2/8/8/8/8/8/8/4K2R w K - 0 1").unwrap();
        assert!(castle.gives_check(castle.parse_uci("e1g1").unwrap()), "the castling rook checks on f1");
        assert_search_sound(SearchParams { fpc_depth: 6, ..d }, &classical(), "fpc_depth=6");
        assert_search_sound(SearchParams { fpc_depth: 10, fpc_base: 0, fpc_mult: 40, fpc_hist_div: 32, ..d }, &classical(), "aggressive fpc");
    }

    #[test]
    fn n1_nnue_material_scale() {
        let start = Board::startpos();
        let d = SearchParams::default();
        assert_eq!((d.eval_mat_npm, d.eval_mat_pawn), (0, 0));
        for (fen, _, _) in PERFT_SUITE {
            for b in random_walk(fen, 30, 5) {
                for e in [-3000, -77, 0, 1, 250, EVAL_MAX] {
                    assert_eq!(nnue_material_scale(&b, e, 0, 0), e, "identity when off");
                    let s = nnue_material_scale(&b, e, 3, 8);
                    assert_eq!(nnue_material_scale(&b, -e, 3, 8), -s, "odd in e");
                    let m = Board::from_fen(&mirror_fen(&b.to_fen())).unwrap();
                    assert_eq!(nnue_material_scale(&m, e, 3, 8), s, "colour-symmetric");
                    assert!(s.abs() >= e.abs().min(EVAL_MAX) && s.abs() <= EVAL_MAX);
                }
            }
        }
        // Start position: npm 6200, 16 pawns: (1024 + 6200 * 3 / 64 + 16 * 8) / 1024 = 1442 / 1024.
        assert_eq!(nnue_material_scale(&start, 1000, 3, 8), 1408);
        let kk = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(nnue_material_scale(&kk, 123, 8, 32), 123, "bare kings are not scaled");
        // In search (NNUE only): sound with the scaling on.
        let q = Arc::new(QuantizedNet::from_f32(&NeuralNet::new_random()));
        assert_search_sound(SearchParams { eval_mat_npm: 3, eval_mat_pawn: 8, ..d }, &Evaluator::Nnue(q), "eval_mat 3 / 8");
    }

    #[test]
    fn t3_datagen_adjudication_options() {
        // Defaults are the 6.5 constants; options parse; adj=off disables both rules.
        let d = DatagenConfig::parse(&["datagen", "10", "500", "1"], 1).unwrap();
        assert_eq!((d.adj_win, d.adj_win_plies, d.adj_draw, d.adj_draw_plies, d.adj_draw_ply), (1000, 4, 10, 8, 80));
        assert_eq!((d.open_max, d.div_plies, d.div_pct, d.div_margin), (300, 8, 20, 40));
        assert_eq!(f64::from(d.div_pct) / 100.0, 0.20, "the same probability as the 6.5 constant");
        let c = DatagenConfig::parse(&["datagen", "10", "500", "1", "adj_win=1500", "adj_win_plies=6", "adj_draw=5", "adj_draw_plies=12", "adj_draw_ply=120", "open_max=200", "div_plies=4", "div_pct=50", "div_margin=20"], 1).unwrap();
        assert_eq!((c.adj_win, c.adj_win_plies, c.adj_draw, c.adj_draw_plies, c.adj_draw_ply), (1500, 6, 5, 12, 120));
        assert_eq!((c.open_max, c.div_plies, c.div_pct, c.div_margin), (200, 4, 50, 20));
        let off = DatagenConfig::parse(&["datagen", "10", "500", "1", "adj=off"], 1).unwrap();
        assert_eq!((off.adj_win_plies, off.adj_draw_plies), (0, 0));
        assert!(DatagenConfig::parse(&["datagen", "10", "500", "1", "adj=maybe"], 1).is_err());
        // The adjudication rule itself.
        let steps = |cfg: &DatagenConfig, scores: &[(i32, usize)]| -> Option<(f32, &'static str)> {
            let (mut w, mut dr) = (0, 0);
            scores.iter().find_map(|&(s, ply)| adjudicate(cfg, s, ply, &mut w, &mut dr))
        };
        // The win run counts |score| (6.5 behaviour, kept): the sign of the last score decides.
        assert_eq!(steps(&d, &[(1200, 10), (1100, 11), (-1300, 12), (1000, 13)]), Some((1.0, "white wins (adj)")));
        assert_eq!(steps(&d, &[(1200, 10), (1100, 11), (1300, 12), (1000, 13)]), Some((1.0, "white wins (adj)")));
        assert_eq!(steps(&d, &[(-1200, 10), (-1100, 11), (-1300, 12), (-1000, 13)]), Some((0.0, "black wins (adj)")));
        assert_eq!(steps(&d, &[(1200, 10), (1100, 11), (900, 12), (1000, 13), (1000, 14)]), None, "the run restarts below 1000");
        let quiet: Vec<(i32, usize)> = (0..8).map(|i| (3, 79 + i)).collect();
        assert_eq!(steps(&d, &quiet), None, "the first ply (79) is before the draw window");
        let quiet: Vec<(i32, usize)> = (0..8).map(|i| (3, 80 + i)).collect();
        assert_eq!(steps(&d, &quiet), Some((0.5, "draw (adj)")));
        assert_eq!(steps(&off, &quiet), None);
        assert_eq!(steps(&off, &[(30_000, 1); 20]), None);
        // Explicit default options reproduce the default datagen output byte for byte.
        let dir = scratch_dir("t3");
        let gen = |extra: &[&str], name: &str| {
            let mut t = vec!["datagen", "4", "300", "1", "seed=11"];
            t.extend_from_slice(extra);
            let mut cfg = DatagenConfig::parse(&t, 1).unwrap();
            cfg.out = Some(dir.join(name));
            cfg.stop_file = dir.join("STOP");
            run_datagen(cfg, &classical(), None).unwrap();
            fs::read(dir.join(name)).unwrap()
        };
        let a = gen(&[], "a.bin");
        let b = gen(&["adj=on", "adj_win=1000", "adj_win_plies=4", "adj_draw=10", "adj_draw_plies=8", "adj_draw_ply=80", "open_max=300", "div_plies=8", "div_pct=20", "div_margin=40"], "b.bin");
        assert_eq!(a, b);
        let c = gen(&["adj=off", "div_pct=0"], "c.bin");
        assert!(c.len() > 16 && read_all(&dir.join("c.bin")).iter().all(|r| r.in_check() == Some(false)));
        let _ = fs::remove_dir_all(&dir);
    }

    // ---------------- 6.7: frontier-audit items ----------------

    /// Killer / countermove table occupancy and node count after a depth-8 classical search of
    /// `b` with `p` (from the start position, quiet refutations near the root leave killers at
    /// plies 1-2).
    fn move_tables_after_search(b: &Board, p: SearchParams) -> (usize, usize, u64) {
        let sh = SharedState::new(Arc::new(TranspositionTable::new(8)), classical(), None, Arc::new(SearchSignals::new(false)), Arc::new(Tunables::new(p)));
        let mut ctx = SearchContext::new();
        search_sync(&sh, &mut ctx, b, &[b.h.key], &SearchLimits { print_info: false, ..SearchLimits::depth(8) });
        let killers = ctx.killers.iter().flatten().filter(|m| !m.is_none()).count();
        let counters = ctx.counter.iter().flatten().filter(|m| !m.is_none()).count();
        (killers, counters, sh.nodes.load(Ordering::Relaxed))
    }

    /// Card 21 (on since 2026-12-03): the four KNOWN ports equal side A of search-c21-clock / -2002a / -2002b, the
    /// se_tthist formula, each of the three new switches changes the search, and the search stays sound with all on.
    #[test]
    fn card21_ports_defaults_formula_and_soundness() {
        let d = SearchParams::default();
        assert_eq!((d.corr_pawn_q, d.corr_rep_draw, d.se_tthist, d.hist_eval_bump, d.lmp_ev_add), (1, 1, 32, 1, 256), "side A of card 21");
        assert_eq!([param_group("hist_eval_bump"), param_group("corr_pawn_q")], [Some("toggle"); 2]);
        assert!(param_group("se_tthist").is_some());
        // se_tthist_adjust: se_tthist / 64 cp per ply at full TT-move history, scaled by the history, 0 when off.
        assert_eq!([MAX_HISTORY, MAX_HISTORY / 2, 0, -MAX_HISTORY / 2, -MAX_HISTORY].map(|h| se_tthist_adjust(&d, 8, h)), [4, 2, 0, -2, -4]);
        assert_eq!((se_tthist_adjust(&d, 16, MAX_HISTORY), se_tthist_adjust(&SearchParams { se_tthist: 0, ..d }, 16, MAX_HISTORY)), (8, 0));
        assert_eq!(se_tthist_adjust(&SearchParams { se_tthist: -64, ..d }, 8, MAX_HISTORY), -8, "the other sign widens");
        // corr_pawn_q: a salt on the pawn slot only with queens on the board.
        let mut ctx = SearchContext::new();
        ctx.board = Board::from_fen(KIWIPETE).unwrap();
        assert_ne!(ctx.corr_queen_salt(&d), 0);
        assert_eq!(ctx.corr_queen_salt(&SearchParams { corr_pawn_q: 0, ..d }), 0);
        ctx.board = Board::from_fen("4k3/pppp4/8/8/8/8/PPPP4/4K3 w - - 0 1").unwrap();
        assert_eq!(ctx.corr_queen_salt(&d), 0, "no queens");
        // Each switched off on its own changes the search of a bench position and is sound; all on is deterministic and sound.
        let bench: Vec<Board> = BENCH_FENS.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        let base: Vec<_> = bench.iter().map(|b| move_tables_after_search(b, d).2).collect();
        for (what, p) in [
            ("hist_eval_bump", SearchParams { hist_eval_bump: 0, ..d }),
            ("corr_pawn_q", SearchParams { corr_pawn_q: 0, ..d }),
            ("se_tthist", SearchParams { se_tthist: 0, ..d }),
        ] {
            assert!(bench.iter().zip(&base).any(|(b, n0)| move_tables_after_search(b, p).2 != *n0), "{} changes the search", what);
            assert_search_sound(p, &classical(), what);
        }
        assert_eq!(move_tables_after_search(&bench[1], d), move_tables_after_search(&bench[1], d), "deterministic");
        assert_search_sound(d, &classical(), "card 21 on (defaults)");
    }

    /// `lmp_ev_add` (on, 256): no late-move pruning at nodes of depth <= lmp_ev_depth whose static eval is not below alpha.
    #[test]
    fn lmp_eval_add_lifts_the_late_move_limit_at_shallow_nodes_above_alpha() {
        let d = SearchParams::default();
        assert_eq!((d.lmp_ev_add, d.lmp_ev_depth), (256, 2), "on by default");
        let le = SearchParams { lmp_ev_add: 4, ..d };
        assert_eq!((lmp_eval_add(&le, 1, 10, 10), lmp_eval_add(&le, 2, 50, 10), lmp_eval_add(&le, 3, 50, 10)), (4, 4, 0), "depth limit");
        assert_eq!((lmp_eval_add(&le, 1, 9, 10), lmp_eval_add(&le, 1, SCORE_NONE, -EVAL_MAX)), (0, 0), "below alpha, in check");
        assert_eq!(lmp_eval_add(&SearchParams { lmp_ev_add: 0, ..d }, 1, 100, 0), 0, "off");
        assert!((1..=2).all(|dp| lmp_limit(d.lmp_base, dp, false) as i32 + lmp_eval_add(&d, dp, 0, 0) > MAX_MOVES as i32), "256 never reaches the limit");
        let off = SearchParams { lmp_ev_add: 0, ..d };
        let bench: Vec<Board> = BENCH_FENS.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        assert!(bench.iter().any(|b| move_tables_after_search(b, d).2 != move_tables_after_search(b, off).2), "changes the search");
        assert_eq!(move_tables_after_search(&bench[1], d), move_tables_after_search(&bench[1], d), "deterministic");
        assert!(param_group("lmp_ev_add").is_some() && param_group("lmp_ev_depth").is_some());
    }

    #[test]
    fn a8_check_extension_killer_and_counter_switches() {
        let d = SearchParams::default();
        assert_eq!((d.ext_check, d.mp_killers, d.mp_counter), (1, 1, 1), "on by default (6.6)");
        assert_eq!([param_group("ext_check"), param_group("mp_killers"), param_group("mp_counter")], [Some("toggle"); 3]);
        assert_eq!((param_group("ext_check_margin"), param_group("mp_see_hist_div")), (Some("extensions"), Some("pruning")), "toggles match exact names");
        // Check extension: in check and ply < 2 * root_depth + ext_check_margin (4).
        assert_eq!((check_extension(&d, true, 9, 3), check_extension(&d, true, 10, 3), check_extension(&d, false, 0, 3)), (1, 0, 0));
        assert_eq!(check_extension(&SearchParams { ext_check: 0, ..d }, true, 0, 10), 0);
        // The specials a node hands to its move picker.
        let b = Board::startpos();
        let (k0, k1, c) = (b.parse_uci("b1c3").unwrap(), b.parse_uci("g1f3").unwrap(), b.parse_uci("e2e4").unwrap());
        let mut ctx = SearchContext::new();
        ctx.begin_search(&b, &[b.h.key]);
        ctx.killers[3] = [k0, k1];
        ctx.cont_key[2] = Some((6 + KNIGHT, 21));
        ctx.counter[6 + KNIGHT][21] = c;
        assert_eq!(ctx.picker_specials(3, &d), ([k0, k1], c));
        assert_eq!(ctx.picker_specials(3, &SearchParams { mp_killers: 0, ..d }), ([Mv::NONE; 2], c));
        assert_eq!(ctx.picker_specials(3, &SearchParams { mp_counter: 0, ..d }), ([k0, k1], Mv::NONE));
        assert_eq!(ctx.picker_specials(0, &d).1, Mv::NONE, "no countermove at the root");
        // The picker tries the specials first (the start position has no captures); without them
        // it emits the same moves, each once.
        let order = |ctx: &mut SearchContext, (killers, counter): ([Mv; 2], Mv)| {
            let mut mp = MovePicker::new(3, Mv::NONE, killers, counter, d.mp_see_hist_div, Mv::NONE);
            let mut v = Vec::new();
            while let Some(m) = mp.next(ctx) {
                v.push(m);
            }
            v
        };
        let mut on = order(&mut ctx, ([k0, k1], c));
        let mut off = order(&mut ctx, ([Mv::NONE; 2], Mv::NONE));
        assert_eq!(on[..3], [k0, k1, c]);
        on.sort_by_key(|m| m.0);
        off.sort_by_key(|m| m.0);
        assert_eq!((on.len(), &on), (20, &off));
        // In search: switched off, the tables stay empty and the tree changes.
        let b = Board::startpos();
        let (k, cn, n) = move_tables_after_search(&b, d);
        assert!(k > 0 && cn > 0, "{} killers, {} countermoves", k, cn);
        let (k, cn, n_k) = move_tables_after_search(&b, SearchParams { mp_killers: 0, ..d });
        assert!(k == 0 && cn > 0 && n_k != n);
        let (k, cn, n_c) = move_tables_after_search(&b, SearchParams { mp_counter: 0, ..d });
        assert!(k > 0 && cn == 0 && n_c != n);
        assert_ne!(move_tables_after_search(&b, SearchParams { ext_check: 0, ..d }).2, n, "the check extension shapes the tree");
        assert_eq!(move_tables_after_search(&b, SearchParams { ext_check: 1, mp_killers: 1, mp_counter: 1, ..d }).2, n);
        assert_search_sound(SearchParams { ext_check: 0, ..d }, &classical(), "ext_check=0");
        assert_search_sound(SearchParams { mp_killers: 0, ..d }, &classical(), "mp_killers=0");
        assert_search_sound(SearchParams { mp_counter: 0, ..d }, &classical(), "mp_counter=0");
        assert_search_sound(SearchParams { ext_check: 0, mp_killers: 0, mp_counter: 0, ..d }, &classical(), "all three off");
    }

    #[test]
    fn a1_continuation_history_split_by_move_regime() {
        let d = SearchParams::default();
        assert_eq!((d.cont_split, param_group("cont_split")), (0, Some("toggle")));
        // Regime 0 rows are the 6.6 [piece][to] offsets; the four regimes never share a row.
        let mut rows = std::collections::HashSet::new();
        for reg in 0..CONT_REGIMES {
            for pc in 0..12 {
                for to in 0..64 {
                    let r = cont_row(reg, pc, to);
                    assert!((r as usize) < CONT_REGIMES * 12 * 64 && rows.insert(r));
                    if reg == 0 {
                        assert_eq!(r as usize, pc * 64 + to);
                    }
                }
            }
        }
        assert_eq!([cont_regime(false, false), cont_regime(true, false), cont_regime(false, true), cont_regime(true, true)], [0, 1, 2, 3]);
        // White Ra1 Ke1 Qh1, black Ke8 Nh8 Pa3: a quiet move, a capture, a quiet check, a capturing check.
        let b = Board::from_fen("4k2n/8/8/8/8/p7/8/R3K2Q w - - 0 1").unwrap();
        let cases = [("a1a2", 0), ("a1a3", 1), ("h1h5", 2), ("h1h8", 3)];
        for split in [false, true] {
            let mut ctx = SearchContext::new();
            ctx.begin_search(&b, &[b.h.key]);
            ctx.cont_split = split;
            ctx.cont_w = [64, 64, 32, 32];
            for (k, &(uci, reg)) in cases.iter().enumerate() {
                let m = b.parse_uci(uci).unwrap();
                let pc = b.mailbox[m.from()] as usize;
                ctx.do_move(0, m, Some((pc, m.to())));
                let want = if split { reg } else { 0 };
                assert_eq!(ctx.cont_idx[0], cont_row(want, pc, m.to()), "{} split {}", uci, split);
                // The reply's update lands in this regime's row only.
                ctx.update_cont(1, KNIGHT, 20 + k, 1000);
                assert!(cont_score_of(&ctx.cont_hist, &ctx.cont_idx, &ctx.cont_w, 1, KNIGHT, 20 + k) > 0);
                for other in 0..CONT_REGIMES {
                    let v = ctx.cont_hist[cont_row(other, pc, m.to()) as usize][KNIGHT][20 + k];
                    assert_eq!(v != 0, other == want, "{} regime {} split {}", uci, other, split);
                }
                ctx.undo_move(0);
            }
            assert!(ctx.board.h == b.h);
            // A null move keys nothing.
            ctx.do_move(0, Mv::NONE, None);
            assert_eq!((ctx.cont_idx[0], cont_score_of(&ctx.cont_hist, &ctx.cont_idx, &ctx.cont_w, 1, KNIGHT, 20)), (CONT_NONE, 0));
            ctx.undo_move(0);
        }
        // In search (Kiwipete: captures and checks key regimes 1-3): cont_split=0 is the default
        // tree, cont_split=1 a different, sound one.
        let kiwi = Board::from_fen(KIWIPETE).unwrap();
        let n = move_tables_after_search(&kiwi, d).2;
        assert_eq!(move_tables_after_search(&kiwi, SearchParams { cont_split: 0, ..d }).2, n);
        assert_ne!(move_tables_after_search(&kiwi, SearchParams { cont_split: 1, ..d }).2, n);
        assert_search_sound(SearchParams { cont_split: 1, ..d }, &classical(), "cont_split=1");
    }

    #[test]
    fn a5_multicut_value_and_negative_extension_sizes() {
        let d = SearchParams::default();
        assert_eq!((d.se_multicut_value, d.se_neg_ttbeta, d.se_neg_cut, d.se_neg_alpha_ext), (0, 1, 1, 1));
        assert_eq!(param_group("se_multicut_value"), Some("toggle"));
        assert_eq!((param_group("se_neg_ttbeta"), param_group("se_neg_alpha_ext"), param_group("se_neg_alpha")), (Some("extensions"), Some("extensions"), Some("toggle")));
        // Multi-cut value: s_beta by default; the exclusion score when on, except TB / mate scores.
        assert_eq!((multicut_value(&d, 180, 120), multicut_value(&d, MATE - 5, 120)), (120, 120));
        let mc = SearchParams { se_multicut_value: 1, ..d };
        assert_eq!((multicut_value(&mc, 180, 120), multicut_value(&mc, 120, 120)), (180, 120));
        assert_eq!((multicut_value(&mc, MATE - 5, 120), multicut_value(&mc, TB_WIN - 9, 120)), (120, 120), "decisive scores fall back to s_beta");
        // Defaults reproduce the 6.6 rule exactly: one ply when tt >= beta, at cut nodes, or (with
        // se_neg_alpha) when tt <= alpha.
        for neg_alpha in [0, 1] {
            let p = SearchParams { se_neg_alpha: neg_alpha, ..d };
            for tt in [-400, -60, -10, 0, 10, 60, 400] {
                for (alpha, beta) in [(-50, -49), (-20, 30), (0, 1), (5, 300)] {
                    for cut in [false, true] {
                        let old = if tt >= beta || cut || (neg_alpha != 0 && tt <= alpha) { -1 } else { 0 };
                        assert_eq!(singular_negative_ext(&p, tt, alpha, beta, cut), old, "tt {} [{}, {}] cut {} neg_alpha {}", tt, alpha, beta, cut, neg_alpha);
                    }
                }
            }
        }
        // Sizes: tt >= beta first, then cut nodes, then tt <= alpha.
        let sz = SearchParams { se_neg_ttbeta: 3, se_neg_cut: 2, se_neg_alpha_ext: 0, ..d };
        assert_eq!(singular_negative_ext(&sz, 50, 0, 40, true), -3, "tt >= beta wins over cut");
        assert_eq!(singular_negative_ext(&sz, 30, 0, 40, true), -2);
        assert_eq!(singular_negative_ext(&sz, -10, 0, 40, false), 0, "se_neg_alpha_ext 0");
        assert_eq!(singular_negative_ext(&SearchParams { se_neg_alpha_ext: 2, ..sz }, -10, 0, 40, false), -2);
        assert_eq!(singular_negative_ext(&sz, 20, 0, 40, false), 0, "inside the window, not a cut node");
        // In search.
        let kiwi = Board::from_fen(KIWIPETE).unwrap();
        let n = move_tables_after_search(&kiwi, d).2;
        assert_eq!(move_tables_after_search(&kiwi, SearchParams { se_multicut_value: 0, se_neg_ttbeta: 1, se_neg_cut: 1, se_neg_alpha_ext: 1, ..d }).2, n);
        assert_search_sound(mc, &classical(), "se_multicut_value=1");
        assert_search_sound(SearchParams { se_neg_ttbeta: 3, se_neg_cut: 2, ..d }, &classical(), "se_neg 3 / 2 / 1");
        assert_search_sound(SearchParams { se_neg_ttbeta: 0, se_neg_cut: 0, se_neg_alpha_ext: 3, ..mc }, &classical(), "se_neg 0 / 0 / 3, multicut value");
    }

    #[test]
    fn d_candidates_of_6_9_defaults_and_soundness() {
        let d = SearchParams::default();
        // D1-D3 stay off; D4 and D5 are on by default since 6.9 (2026-11-28).
        assert_eq!((d.fh_damp, d.lmr_cont_pct, d.hist_ed_w, d.pc_small_margin > 0), (0, 0, 0, true), "D1-D3 off, D4 on");
        assert_eq!(
            [param_group("fh_damp"), param_group("lmr_cont_pct"), param_group("hist_ed_w"), param_group("hist_ed_base"), param_group("pc_small_margin"), param_group("pc_small_depth")],
            [Some("toggle"), Some("lmr"), Some("history"), Some("history"), Some("pruning"), Some("pruning")]
        );
        let kiwi = Board::from_fen(KIWIPETE).unwrap();
        let n = move_tables_after_search(&kiwi, d).2;
        assert_eq!((d.qs_move_limit, param_group("qs_move_limit")), (2, Some("pruning")));
        let switched = [
            ("fh_damp=1", SearchParams { fh_damp: 1, ..d }),
            ("lmr_cont_pct=100", SearchParams { lmr_cont_pct: 100, ..d }),
            ("hist_ed_w=20", SearchParams { hist_ed_w: 20, ..d }),
            ("pc_small_margin=0", SearchParams { pc_small_margin: 0, ..d }),
            ("qs_move_limit=0", SearchParams { qs_move_limit: 0, ..d }),
        ];
        for (what, p) in switched {
            assert_search_sound(p, &classical(), what);
        }
        // D1-D3 switched on and D5 switched off change the depth-8 Kiwipete tree; D4 needs
        // in-check nodes whose TT capture holds a deep lower bound far above beta, which this
        // search may not meet. With lmp_ev_add on (2026-12-03) lmr_cont_pct leaves the Kiwipete count alone, so it is
        // checked on the bench positions.
        for i in [0, 2, 4] {
            let (what, p) = switched[i];
            assert_ne!(move_tables_after_search(&kiwi, p).2, n, "{} changes the search", what);
        }
        let (what, p) = switched[1];
        assert!(BENCH_FENS.iter().map(|f| Board::from_fen(f).unwrap()).any(|b| move_tables_after_search(&b, p).2 != move_tables_after_search(&b, d).2), "{} changes the search", what);
        // The razoring shape terms default to 0 (the linear 6.8.1 margin).
        assert_eq!((d.razor_base, d.razor_sq), (0, 0));
        // D6 and D7 are on by default since 6.9, D8 and D9 off: switching each is sound and
        // changes the tree.
        assert_eq!((d.rfp_quiet_tt, d.nmp_cut_only, d.lmr_deeper_thr, d.hist_fh_margin), (1, 1, 0, 0), "D6, D7 on; D8, D9 off");
        assert_eq!(
            [param_group("rfp_quiet_tt"), param_group("nmp_cut_only"), param_group("lmr_deeper_thr"), param_group("hist_fh_margin")],
            [Some("toggle"), Some("toggle"), Some("lmr"), Some("history")]
        );
        let more = [
            ("rfp_quiet_tt=0", SearchParams { rfp_quiet_tt: 0, ..d }),
            ("nmp_cut_only=0", SearchParams { nmp_cut_only: 0, ..d }),
            ("lmr_deeper_thr=1024", SearchParams { lmr_deeper_thr: 1024, ..d }),
            ("hist_fh_margin=80", SearchParams { hist_fh_margin: 80, ..d }),
        ];
        // Under the 6.9 defaults Kiwipete alone no longer shows every switch (its depth-8 tree is
        // the same with rfp_quiet_tt=0): each must change the search of at least one bench position.
        let bench: Vec<Board> = BENCH_FENS.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        let base: Vec<_> = bench.iter().map(|b| move_tables_after_search(b, d).2).collect();
        let changes = |p: SearchParams| bench.iter().zip(&base).any(|(b, n0)| move_tables_after_search(b, p).2 != *n0);
        for (what, p) in more {
            assert_search_sound(p, &classical(), what);
            assert!(changes(p), "{} changes the search", what);
        }
        // D10: the 6.8.1 reductions by default (the second move at PV nodes unreduced);
        // Stockfish's setting is sound and changes the tree. (LMR from depth 2 would change
        // nothing: a depth-2 reduction is capped at zero, the reduced search keeps depth 1.)
        assert_eq!((d.lmr_pv_second, param_group("lmr_pv_second")), (1, Some("toggle")), "default: the 6.8.1 tree");
        let p = SearchParams { lmr_pv_second: 0, ..d };
        assert_search_sound(p, &classical(), "lmr_pv_second=0");
        assert!(changes(p), "lmr_pv_second=0 changes the search");
        // D11-D14 (from Reckless, Stormphrax, Sirius): on by default since 6.9; switching each off
        // is sound and changes the depth-8 search of at least one bench position (Kiwipete alone
        // never reaches the LMP limit with a quiet direct check).
        assert_eq!((d.lmp_check_guard, d.fp_check_guard, d.recapture_ext, d.cont_sum_grav), (1, 1, 1, 1), "on by default since 6.9");
        for (what, p) in [
            ("lmp_check_guard", SearchParams { lmp_check_guard: 0, ..d }),
            ("fp_check_guard", SearchParams { fp_check_guard: 0, ..d }),
            ("recapture_ext", SearchParams { recapture_ext: 0, ..d }),
            ("cont_sum_grav", SearchParams { cont_sum_grav: 0, ..d }),
        ] {
            assert_eq!(param_group(what), Some("toggle"), "{}", what);
            assert_search_sound(p, &classical(), what);
            assert!(changes(p), "{}=0 changes the search", what);
        }
        // D15 fail-firm ProbCut, D16 history-scaled LMP limit (Reckless, Sirius) and T1 the
        // recapture time factor: on by default since 6.9; switching D15 or D16 off is sound and
        // D16 off changes the search. D15 only changes the value a ProbCut cutoff returns (still
        // a fail-high), so the trees differ rarely: 5 nodes in the depth-13 net2 bench of 6.8.1,
        // none in these depth-8 searches.
        assert_eq!((d.pc_firm, d.lmp_hist_div > 0, d.tm_recapture_pct), (1, true, 90), "on by default since 6.9");
        assert_eq!([param_group("pc_firm"), param_group("lmp_hist_div"), param_group("tm_recapture_pct")], [Some("toggle"), Some("pruning"), Some("time")]);
        assert_search_sound(SearchParams { pc_firm: 0, ..d }, &classical(), "pc_firm=0");
        let p = SearchParams { lmp_hist_div: 0, ..d };
        assert_search_sound(p, &classical(), "lmp_hist_div=0");
        assert!(changes(p), "lmp_hist_div=0 changes the search");
    }

    #[test]
    fn e1_optimism_switch() {
        // (Reckless's "no razoring with a quiet TT move" was tried as a D17 and dropped: here
        // razoring almost never meets a quiet TT move, so it changed no node of the net2 bench.)
        let d = SearchParams::default();
        assert_eq!(d.opt_scale, 0, "off by default: the 6.8.1 tree");
        assert_eq!([param_group("opt_scale"), param_group("opt_stretch"), param_group("opt_base")], [Some("eval"); 3]);
        let bench: Vec<Board> = BENCH_FENS.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        // E1 acts on NNUE evaluations only: deterministic with a (random) net, and it changes the
        // tree, since the root side's evaluations shift with the iteration scores.
        let net = Evaluator::Nnue(Arc::new(QuantizedNet::from_f32(&NeuralNet::new_random())));
        let run = |p: SearchParams, b: &Board| {
            let sh = SharedState::new(Arc::new(TranspositionTable::new(8)), net.clone(), None, Arc::new(SearchSignals::new(false)), Arc::new(Tunables::new(p)));
            let mut ctx = SearchContext::new();
            let r = search_sync(&sh, &mut ctx, b, &[b.h.key], &SearchLimits { print_info: false, ..SearchLimits::depth(8) });
            assert!(ctx.board.h == b.h, "root restored");
            (r.best, r.score, sh.nodes.load(Ordering::Relaxed))
        };
        let opt = SearchParams { opt_scale: 150, ..d };
        assert_eq!(run(opt, &bench[1]), run(opt, &bench[1]), "optimism keeps the search deterministic");
        assert!(bench.iter().any(|b| run(opt, b).2 != run(d, b).2), "optimism changes the search");
    }

    #[test]
    fn d18_d19_correction_candidates() {
        let d = SearchParams::default();
        assert_eq!((d.corr_rep_draw, d.corr_hm_buckets), (1, 0), "D18 on since 2026-12-03 (card 21), D19 off");
        assert_eq!([param_group("corr_rep_draw"), param_group("corr_hm_buckets")], [Some("toggle"); 2], "exact toggles, not tuned with the correction group");
        // D18 (upcoming repetitions teach the correction histories a draw): sound switched off, and
        // switching it off changes the search of at least one bench position.
        let p18 = SearchParams { corr_rep_draw: 0, ..d };
        assert_search_sound(p18, &classical(), "corr_rep_draw");
        let bench: Vec<Board> = BENCH_FENS.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        assert!(bench.iter().any(|b| move_tables_after_search(b, p18).2 != move_tables_after_search(b, d).2), "corr_rep_draw changes the search");
        // D19: the fifty-move bucket salts the pawn and non-pawn slots; fewer than 16 half-moves
        // keep the plain slots, so it only shows in long manoeuvring phases.
        let p19 = SearchParams { corr_hm_buckets: 1, ..d };
        let mut ctx = SearchContext::new();
        let salt = |ctx: &mut SearchContext, hm: u16, p: &SearchParams| {
            ctx.board.halfmoves = hm;
            ctx.corr_hm_salt(p)
        };
        assert_eq!((salt(&mut ctx, 0, &p19), salt(&mut ctx, 15, &p19), salt(&mut ctx, 60, &d)), (0, 0, 0));
        assert_ne!(salt(&mut ctx, 16, &p19), 0);
        assert_ne!(salt(&mut ctx, 16, &p19), salt(&mut ctx, 24, &p19));
        assert_eq!(salt(&mut ctx, 128, &p19), salt(&mut ctx, 300, &p19), "capped at bucket 15");
        assert_search_sound(p19, &classical(), "corr_hm_buckets");
        let late = Board::from_fen("8/5k2/6pr/8/1P6/2K5/R7/8 w - - 40 80").unwrap();
        assert_ne!(move_tables_after_search(&late, p19).2, move_tables_after_search(&late, d).2, "corr_hm_buckets changes a long-clock search");
    }

    #[test]
    fn d20_d23_reckless_candidates() {
        let d = SearchParams::default();
        // D20, D22 and D23 are on by default since 6.9; D21 stays off.
        assert_eq!((d.prior_cut_only, d.malus_decay, d.se_exact_pct < 100, d.qs_see_hist_div > 0), (1, 0, true, true), "D20, D22, D23 on; D21 off");
        assert_eq!(
            [param_group("prior_cut_only"), param_group("malus_decay"), param_group("se_exact_pct"), param_group("qs_see_hist_div")],
            [Some("toggle"), Some("history"), Some("extensions"), Some("pruning")]
        );
        let bench: Vec<Board> = BENCH_FENS.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        let base: Vec<_> = bench.iter().map(|b| move_tables_after_search(b, d).2).collect();
        for (what, p) in [
            ("prior_cut_only=0", SearchParams { prior_cut_only: 0, ..d }),
            ("malus_decay=45", SearchParams { malus_decay: 45, ..d }),
            ("se_exact_pct=100", SearchParams { se_exact_pct: 100, ..d }),
            ("qs_see_hist_div=0", SearchParams { qs_see_hist_div: 0, ..d }),
        ] {
            assert_search_sound(p, &classical(), what);
            assert!(bench.iter().zip(&base).any(|(b, n0)| move_tables_after_search(b, p).2 != *n0), "{} changes the search", what);
        }
    }

    #[test]
    fn d24_d26_corrplexity_and_fifty_key() {
        let d = SearchParams::default();
        assert_eq!((d.lmr_corr_w > 0, d.lmp_corr_thr, d.tt_fifty), (true, 30, 1), "on by default since 6.9");
        assert_eq!([param_group("lmr_corr_w"), param_group("lmp_corr_thr"), param_group("tt_fifty")], [Some("lmr"), Some("pruning"), Some("toggle")]);
        // D26: the salt is 0 below 16 half-moves and when off, one value per bucket of 8, capped.
        let off = SearchParams { tt_fifty: 0, ..d };
        assert_eq!((tt_fifty_salt(&d, 0), tt_fifty_salt(&d, 15), tt_fifty_salt(&off, 90)), (0, 0, 0));
        assert_ne!(tt_fifty_salt(&d, 16), 0);
        assert_ne!(tt_fifty_salt(&d, 16), tt_fifty_salt(&d, 24));
        assert_eq!(tt_fifty_salt(&d, 128), tt_fifty_salt(&d, 400));
        let bench: Vec<Board> = BENCH_FENS.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        let late = Board::from_fen("8/5k2/6pr/8/1P6/2K5/R7/8 w - - 40 80").unwrap();
        // Switching D25 off keeps every depth-8 classical tree here under the 6.9 defaults
        // (a correction above 30 cp at a non-improving node right at the LMP limit is rare in
        // them), so its check compares off with a threshold of 10: the switch is live.
        for (what, p, reference) in [
            ("lmr_corr_w=0", SearchParams { lmr_corr_w: 0, ..d }, d),
            ("lmp_corr_thr=0", SearchParams { lmp_corr_thr: 0, ..d }, SearchParams { lmp_corr_thr: 10, ..d }),
        ] {
            assert_search_sound(p, &classical(), what);
            let changed = bench.iter().chain(std::iter::once(&late)).any(|b| move_tables_after_search(b, p).2 != move_tables_after_search(b, reference).2);
            assert!(changed, "{} changes the search", what);
        }
        // D26 is invisible inside one fresh search: a position comes back at another half-move
        // count only through a repetition, which the plain key catches first. It acts across the
        // searches of a game, so it is checked that way: the same position searched at half-move
        // 0 (every node under 16, the plain key) and then at 40 (buckets 4-5 for the whole tree)
        // reuses the first search's TT entries only with tt_fifty=0.
        assert_search_sound(off, &classical(), "tt_fifty=0");
        let second_search_nodes = |p: SearchParams| {
            let sh = SharedState::new(Arc::new(TranspositionTable::new(8)), classical(), None, Arc::new(SearchSignals::new(false)), Arc::new(Tunables::new(p)));
            let mut ctx = SearchContext::new();
            let lim = SearchLimits { print_info: false, ..SearchLimits::depth(8) };
            let first = Board::from_fen("8/5k2/6pr/8/1P6/2K5/R7/8 w - - 0 80").unwrap();
            let later = Board::from_fen("8/5k2/6pr/8/1P6/2K5/R7/8 w - - 40 80").unwrap();
            search_sync(&sh, &mut ctx, &first, &[first.h.key], &lim);
            sh.nodes.store(0, Ordering::Relaxed);
            search_sync(&sh, &mut ctx, &later, &[later.h.key], &lim);
            sh.nodes.load(Ordering::Relaxed)
        };
        assert_ne!(second_search_nodes(d), second_search_nodes(off), "tt_fifty=0 changes the second search (it reuses the first one's entries)");
    }

    #[test]
    fn d27_offense_squares() {
        // White to move: Black has a knight on c6, a bishop on f6, a rook on a8, a queen on d8.
        let b = Board::from_fen("r2qk3/pp3ppp/2n2b2/8/8/8/PPP2PPP/R1BQKBNR w KQq - 0 1").unwrap();
        let t = b.threats(b.stm);
        let o = b.offense_squares(&t);
        let sq = |s: &str| (s.as_bytes()[1] - b'1') as usize * 8 + (s.as_bytes()[0] - b'a') as usize;
        let has = |set: u64, s: &str| set & bit(sq(s)) != 0;
        // Pawns on b5 or d5 would hit the c6 knight, and no black pawn covers either square.
        assert!(has(o[PAWN], "b5") && has(o[PAWN], "d5"));
        // Knights on e6 (hitting d8) and b6 (hitting a8) would stand on squares the f7 and a7
        // pawns cover; d5 hits the f6 bishop and is safe.
        assert!(!has(o[KNIGHT], "e6") && !has(o[KNIGHT], "b6") && has(o[KNIGHT], "d5"));
        // A bishop on b6 would hit d8 but the a7 pawn covers b6; c7 also hits d8 and is safe.
        assert!(!has(o[BISHOP], "b6") && has(o[BISHOP], "c7"));
        // A rook on the d-file hits the queen d8; d4 is covered by the c6 knight and the f6 bishop,
        // d3 by nothing.
        assert!(!has(o[ROOK], "d4"), "the c6 knight covers d4");
        assert!(has(o[ROOK], "d3"), "d3 sees d8 and no pawn or minor attacks it");
        // A queen on f4 hits the f6 bishop along the file, where the bishop cannot answer.
        assert!(has(o[QUEEN], "f4"));
        // Every set excludes squares the opponent's pawns attack.
        for role in [PAWN, KNIGHT, BISHOP, ROOK, QUEEN] {
            assert_eq!(o[role] & t.by_pawn, 0, "role {} avoids pawn attacks", role);
        }
        assert_eq!(o[KING], 0);
        // The switch: off by default (the 6.8.1 tree), on changes the search, still sound.
        let d = SearchParams::default();
        assert_eq!((d.order_offense, param_group("order_offense")), (0, Some("history")));
        let p = SearchParams { order_offense: 6000, ..d };
        assert_search_sound(p, &classical(), "order_offense");
        let bench: Vec<Board> = BENCH_FENS.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        assert!(bench.iter().any(|b| move_tables_after_search(b, p).2 != move_tables_after_search(b, d).2), "order_offense changes the search");
    }

    #[test]
    fn d28_d42_candidates() {
        let d = SearchParams::default();
        // Neutral by default: the 6.9 tree (the bench signatures are unchanged).
        assert_eq!(
            (d.lmr_alpha_raise, d.tt_cut_fh_deeper, d.tt_cut_node_depth, d.razor_all_only, d.se_formerpv_depth, d.se_nonttpv_red, d.qs_recap_keep, d.see_check_guard, d.nmp_ttcap_guard),
            (0, 0, 0, 0, 0, 0, 0, 0, 0)
        );
        assert_eq!(
            (d.tt_age_w, d.lmr_ttpv_val, d.lmr_ttpv_deep, d.lmr_cut_nott, d.prior_late_pct, d.prior_low_pct, d.prior_opp_pct, d.pc_hist_pct, d.hist_search_pct, d.asp_sq_div),
            (8, 0, 0, 0, 0, 0, 0, 0, 100, 0)
        );
        for t in ["tt_cut_fh_deeper", "razor_all_only", "qs_recap_keep", "see_check_guard", "nmp_ttcap_guard"] {
            assert_eq!(param_group(t), Some("toggle"), "{}", t);
        }
        assert_eq!(
            [
                param_group("lmr_alpha_raise"),
                param_group("tt_cut_node_depth"),
                param_group("se_formerpv_depth"),
                param_group("tt_age_w"),
                param_group("prior_late_pct"),
                param_group("pc_hist_pct"),
                param_group("hist_search_pct"),
                param_group("asp_sq_div")
            ],
            [Some("lmr"), Some("history"), Some("extensions"), Some("tt"), Some("history"), Some("pruning"), Some("history"), Some("window")]
        );
        // The LMR terms, in 1/1024 ply.
        let on = SearchParams { lmr_alpha_raise: 384, lmr_ttpv_val: 512, lmr_ttpv_deep: 256, lmr_cut_nott: 512, ..d };
        let quiet = LmrInputs { quiet: true, ..LmrInputs::default() };
        let base = lmr_reduction(&on, 4096, &quiet);
        assert_eq!(base, lmr_reduction(&d, 4096, &quiet), "no new term applies to a plain quiet move");
        assert_eq!(lmr_reduction(&on, 4096, &LmrInputs { alpha_raises: 2, ..quiet }), base + 768, "D28: per alpha raise");
        assert_eq!(lmr_reduction(&on, 4096, &LmrInputs { tt_above_alpha: true, tt_deep: true, ..quiet }), base, "D37 needs a TT-PV node");
        let ttpv = LmrInputs { tt_pv: true, ..quiet };
        assert_eq!(lmr_reduction(&on, 4096, &LmrInputs { tt_above_alpha: true, tt_deep: true, ..ttpv }), lmr_reduction(&on, 4096, &ttpv) - 768);
        let cut = LmrInputs { cut_node: true, ..quiet };
        assert_eq!(lmr_reduction(&on, 4096, &LmrInputs { no_tt_move: true, ..cut }), lmr_reduction(&on, 4096, &cut) + 512, "D38");
        assert_eq!(lmr_reduction(&on, 4096, &LmrInputs { no_tt_move: true, ..quiet }), base, "D38 only at cut nodes");
        // D46 / D47: a wide window reduces less, an expected all-node (neither PV nor cut) more.
        assert_eq!((d.lmr_depth_hoist, d.lmr_depth_off, d.lmr_wide_window, d.lmr_all_node, d.pv_shallower), (0, 0, 0, 0, 0));
        assert_eq!(
            [param_group("lmr_depth_hoist"), param_group("pv_shallower"), param_group("lmr_depth_off"), param_group("lmr_wide_window"), param_group("lmr_all_node")],
            [Some("toggle"), Some("toggle"), Some("lmr"), Some("lmr"), Some("lmr")]
        );
        let on2 = SearchParams { lmr_wide_window: 512, lmr_all_node: 384, ..d };
        let pv = LmrInputs { pv_node: true, ..quiet };
        assert_eq!(lmr_reduction(&on2, 4096, &pv), lmr_reduction(&d, 4096, &pv));
        assert_eq!(lmr_reduction(&on2, 4096, &LmrInputs { wide_window: true, ..pv }), lmr_reduction(&d, 4096, &pv) - 512);
        assert_eq!(lmr_reduction(&on2, 4096, &quiet), lmr_reduction(&d, 4096, &quiet) + 384, "all-node");
        assert_eq!(lmr_reduction(&on2, 4096, &cut), lmr_reduction(&d, 4096, &cut), "a cut node is no all-node");
        // Every switch is sound and changes the search somewhere.
        let nodes = |b: &Board, p: SearchParams, depth: i32| {
            let sh = SharedState::new(Arc::new(TranspositionTable::new(8)), classical(), None, Arc::new(SearchSignals::new(false)), Arc::new(Tunables::new(p)));
            let mut ctx = SearchContext::new();
            search_sync(&sh, &mut ctx, b, &[b.h.key], &SearchLimits { print_info: false, ..SearchLimits::depth(depth) });
            sh.nodes.load(Ordering::Relaxed)
        };
        let mut boards: Vec<Board> = BENCH_FENS.iter().map(|f| Board::from_fen(f).unwrap()).collect();
        // A rook up: a large score for the aspiration term (D42).
        boards.push(Board::from_fen("4k3/pppp1ppp/8/8/8/8/PPPP1PPP/R3K3 w Q - 0 1").unwrap());
        for (what, p) in [
            ("lmr_alpha_raise", SearchParams { lmr_alpha_raise: 384, ..d }),
            ("tt_cut_fh_deeper", SearchParams { tt_cut_fh_deeper: 1, ..d }),
            ("tt_cut_node_depth", SearchParams { tt_cut_node_depth: 5, ..d }),
            ("razor_all_only", SearchParams { razor_all_only: 1, ..d }),
            ("se_formerpv_depth", SearchParams { se_formerpv_depth: 1, ..d }),
            ("se_nonttpv_red", SearchParams { se_nonttpv_red: 1, ..d }),
            ("qs_recap_keep", SearchParams { qs_recap_keep: 1, ..d }),
            ("see_check_guard", SearchParams { see_check_guard: 1, ..d }),
            ("nmp_ttcap_guard", SearchParams { nmp_ttcap_guard: 1, ..d }),
            ("lmr_ttpv_val", SearchParams { lmr_ttpv_val: 512, ..d }),
            ("lmr_ttpv_deep", SearchParams { lmr_ttpv_deep: 512, ..d }),
            ("lmr_cut_nott", SearchParams { lmr_cut_nott: 512, ..d }),
            ("prior_late_pct", SearchParams { prior_late_pct: 50, ..d }),
            ("prior_low_pct", SearchParams { prior_low_pct: 50, ..d }),
            ("prior_opp_pct", SearchParams { prior_opp_pct: 50, ..d }),
            ("pc_hist_pct", SearchParams { pc_hist_pct: 100, ..d }),
            ("asp_sq_div", SearchParams { asp_sq_div: 12000, ..d }),
            ("qs_tt_quiet 1", SearchParams { qs_tt_quiet: 1, ..d }),
            ("qs_tt_quiet 2", SearchParams { qs_tt_quiet: 2, ..d }),
            ("lmr_depth_hoist", SearchParams { lmr_depth_hoist: 1, lmr_depth_off: -400, ..d }),
            ("lmr_wide_window", SearchParams { lmr_wide_window: 512, ..d }),
            ("lmr_all_node", SearchParams { lmr_all_node: 384, ..d }),
            ("pv_shallower", SearchParams { pv_shallower: 1, ..d }),
        ] {
            assert_search_sound(p, &classical(), what);
            assert!(boards.iter().any(|b| nodes(b, p, 10) != nodes(b, d, 10)), "{} changes the search", what);
        }
        // D36 and D41 act across searches: the second of two searches sharing a small TT and one
        // context (the first fills the table, the second replaces its entries / reads its
        // butterfly history).
        let second = |p: SearchParams| {
            let sh = SharedState::new(Arc::new(TranspositionTable::new(1)), classical(), None, Arc::new(SearchSignals::new(false)), Arc::new(Tunables::new(p)));
            let mut ctx = SearchContext::new();
            let limits = SearchLimits { print_info: false, ..SearchLimits::depth(11) };
            let a = Board::from_fen(KIWIPETE).unwrap();
            search_sync(&sh, &mut ctx, &a, &[a.h.key], &limits);
            let n1 = sh.nodes.load(Ordering::Relaxed);
            let mut b = a;
            b.make_move(b.parse_uci("e2a6").unwrap());
            let r = search_sync(&sh, &mut ctx, &b, &[a.h.key, b.h.key], &limits);
            (r.best, sh.nodes.load(Ordering::Relaxed) - n1)
        };
        let p = SearchParams { hist_search_pct: 75, ..d };
        assert_search_sound(p, &classical(), "hist_search_pct");
        assert_ne!(second(p).1, second(d).1, "hist_search_pct changes the second search");
        assert_eq!(second(d), second(d), "deterministic");
        // D36: one cluster holding three depth-20 entries of the previous search and three depth-5
        // entries of this one; a new position evicts a shallow current entry at the default weight
        // (20 - 8 > 5) and an old deep one at 64 (Integral's "always replace old entries").
        assert_search_sound(SearchParams { tt_age_w: 64, ..d }, &classical(), "tt_age_w");
        for (w, old_left) in [(8, 3), (64, 2)] {
            let tt = TranspositionTable::with_layout(1, true);
            tt.set_age_weight(w);
            // Keys whose top 14 bits are 5 share cluster 5 of the 16 384; the low 16 bits differ.
            let key = |n: u64| (5u64 << 50) | (n * 0x101);
            for n in 1..=3 {
                tt.store(key(n), 20, 0, 0, 0, Bound::Exact, 0, PvFlags::NONE);
            }
            tt.new_search();
            for n in 4..=7 {
                tt.store(key(n), 5, 0, 0, 0, Bound::Exact, 0, PvFlags::NONE);
            }
            assert_eq!(TT_COMPACT_SIZE, 6);
            assert_eq!((1..=3).filter(|&n| tt.probe(key(n), 0).is_some()).count(), old_left, "age weight {}", w);
            assert!(tt.probe(key(7), 0).is_some(), "the newest entry is stored");
        }
        // D43: off by default, never written while off, changes the search when on, and cleared
        // with the other tables.
        assert_eq!((d.corr_w_pair, d.corr_w_pair4, param_group("corr_w_pair"), param_group("corr_w_pair4")), (0, 0, Some("correction"), Some("correction")));
        assert_eq!((d.qs_tt_quiet, param_group("qs_tt_quiet")), (0, Some("pruning")), "D44 off by default");
        let on = SearchParams { corr_w_pair: 32, corr_w_pair4: 16, ..d };
        assert_search_sound(on, &classical(), "corr_w_pair");
        assert!(boards.iter().any(|b| nodes(b, on, 10) != nodes(b, d, 10)), "corr_w_pair changes the search");
        let run = |p: SearchParams| {
            let sh = SharedState::new(Arc::new(TranspositionTable::new(8)), classical(), None, Arc::new(SearchSignals::new(false)), Arc::new(Tunables::new(p)));
            let mut ctx = SearchContext::new();
            let b = Board::from_fen(KIWIPETE).unwrap();
            search_sync(&sh, &mut ctx, &b, &[b.h.key], &SearchLimits { print_info: false, ..SearchLimits::depth(9) });
            ctx
        };
        assert!(!run(d).pair_dirty, "the pair tables are untouched while off");
        let mut ctx = run(on);
        assert!(ctx.pair_dirty && ctx.pair_corr.iter().flatten().flatten().flatten().any(|&v| v != 0));
        ctx.clear();
        assert!(!ctx.pair_dirty && ctx.pair_corr.iter().flatten().flatten().flatten().all(|&v| v == 0) && ctx.pair_corr4.iter().flatten().flatten().flatten().all(|&v| v == 0));
    }

    #[test]
    fn s1_shared_correction_tables() {
        let d = SearchParams::default();
        assert_eq!((d.corr_shared, param_group("corr_shared")), (0, Some("toggle")), "off by default");
        let on = SearchParams { corr_shared: 1, ..d };
        let run = |p: SearchParams, shared: Option<Arc<SharedCorr>>, fen: &str| {
            let mut sh = SharedState::new(Arc::new(TranspositionTable::new(8)), classical(), None, Arc::new(SearchSignals::new(false)), Arc::new(Tunables::new(p)));
            sh.shared_corr = shared;
            let mut ctx = SearchContext::new();
            let b = Board::from_fen(fen).unwrap();
            let r = search_sync(&sh, &mut ctx, &b, &[b.h.key], &SearchLimits { print_info: false, ..SearchLimits::depth(9) });
            (r.best, r.score, sh.nodes.load(Ordering::Relaxed))
        };
        for fen in [KIWIPETE, BENCH_FENS[2], BENCH_FENS[5]] {
            // One thread: the shared tables are just this thread's tables, so nothing changes.
            let sc = Arc::new(SharedCorr::new());
            assert_eq!(run(on, Some(Arc::clone(&sc)), fen), run(d, None, fen), "{}", fen);
            assert!(sc.tables.iter().flatten().any(|e| e.load(Ordering::Relaxed) != 0), "the shared tables are written");
            // With the switch off the shared tables are ignored.
            let unused = Arc::new(SharedCorr::new());
            assert_eq!(run(d, Some(Arc::clone(&unused)), fen), run(d, None, fen));
            assert!(unused.tables.iter().flatten().all(|e| e.load(Ordering::Relaxed) == 0));
            sc.clear();
            assert!(sc.tables.iter().flatten().all(|e| e.load(Ordering::Relaxed) == 0), "clear empties them");
        }
    }

    #[test]
    fn netavg_takes_the_element_wise_mean() {
        let a = NeuralNet::new_random();
        let mut b = a.clone();
        for t in b.tensors_mut() {
            t.iter_mut().for_each(|v| *v += 1.0);
        }
        let avg = NeuralNet::average(&[a.clone(), b.clone()]).expect("same architecture");
        for (t, (x, y)) in avg.tensors().iter().zip(a.tensors().iter().zip(b.tensors())) {
            for i in (0..t.len()).step_by(997) {
                assert!((t[i] - (x[i] + y[i]) / 2.0).abs() < 1e-6);
            }
        }
        assert_eq!(avg.eval_k4, a.eval_k4);
        let mut other_k = a.clone();
        other_k.eval_k4 = a.eval_k4.wrapping_add(4);
        assert!(NeuralNet::average(&[a.clone(), other_k]).is_none(), "different output scales are not averaged");
        assert!(NeuralNet::average(&[]).is_none());
    }

    /// #13: FENs whose castling rights or en passant square don't fit the board are read without
    /// them; #8: the moves are played up to the first illegal one. Either way the engine never
    /// searches the previous command's position.
    #[test]
    fn position_repairs_fens_and_stops_at_an_illegal_move() {
        let parse = |s: &str| parse_position(&s.split_whitespace().collect::<Vec<_>>(), false);
        for (fen, read_as) in [
            ("4k3/8/8/8/8/8/8/R3K2R w Kk - 0 1", "4k3/8/8/8/8/8/8/R3K2R w K - 0 1"),
            ("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1", "4k3/8/8/8/8/8/8/4K3 w - - 0 1"),
            ("r3k3/8/8/8/8/8/8/4K2R w KQkq - 0 1", "r3k3/8/8/8/8/8/8/4K2R w Kq - 0 1"),
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e3 0 1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            ("4k3/8/8/8/8/8/8/R3K2R w KQ e6 0 1", "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1"),
        ] {
            let p = parse(&format!("position fen {}", fen)).unwrap_or_else(|e| panic!("{}: {}", fen, e));
            let want = Board::from_fen(read_as).unwrap();
            assert_eq!((p.board.to_fen(), p.hashes, p.notes.len()), (want.to_fen(), vec![want.h.key], 1), "{}", fen);
        }
        // a FEN that fits needs no note; one that can't be read at all is still an error
        assert!(parse("position fen rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap().notes.is_empty());
        assert!(parse("position fen 8/8/8/8/8/8/8/8 w - - 0 1").is_err());
        // the issue's reproduction: e1e3 is illegal, so the position is the one after 1. e4 e5
        let p = parse("position startpos moves e2e4 e7e5 e1e3").unwrap();
        let want = parse("position startpos moves e2e4 e7e5").unwrap().board;
        assert_eq!((p.board.h.key, p.hashes.len(), p.notes.len()), (want.h.key, 3, 1));
        let mut engine = Engine::new(1, false);
        engine.handle(&["position", "startpos", "moves", "e2e4"]);
        engine.handle(&["position", "fen", "4k3/8/8/8/8/8/8/R3K2R", "w", "Kk", "-", "0", "1"]);
        assert_eq!(engine.pos.to_fen(), "4k3/8/8/8/8/8/8/R3K2R w K - 0 1", "not the position after 1. e4");
        // upper-case promotion letters, as some GUIs send them
        let p = parse("position fen 7k/4P3/8/8/8/8/8/4K3 w - - 0 1 moves e7e8Q").unwrap();
        assert_eq!((p.board.to_fen().split(' ').next().unwrap(), p.notes.len()), ("4Q2k/8/8/8/8/8/8/4K3", 0));
    }

    #[test]
    fn position_reports_the_last_capture_square() {
        let cap = |s: &str| parse_position(&s.split_whitespace().collect::<Vec<_>>(), false).unwrap().capture_sq;
        assert_eq!(cap("position startpos"), None);
        assert_eq!(cap("position startpos moves e2e4 d7d5"), None);
        assert_eq!(cap("position startpos moves e2e4 d7d5 e4d5"), Some(35), "exd5 captured on d5");
        assert_eq!(cap("position startpos moves e2e4 d7d5 e4d5 d8d5 g1f3"), None, "the last move was quiet");
        assert_eq!(cap("position startpos moves e2e4 a7a6 e4e5 d7d5 e5d6"), Some(43), "en passant: the capturing pawn's square");
    }

    #[test]
    fn direct_checks_are_checks() {
        // Every move flagged as a direct check gives check; the positions hold direct checks by
        // every piece type, promotions, a discovered check and castling.
        let fens = [
            KIWIPETE,
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
            "4k3/1P6/8/8/8/8/6B1/R3K2R w KQ - 0 1",
            "8/8/8/3k4/8/8/2N1R3/4K3 w - - 0 1",
            "3k4/8/8/8/8/8/R7/3K4 w - - 0 1",
        ];
        let mut direct = 0;
        for fen in fens {
            let b = Board::from_fen(fen).unwrap();
            let cs = b.check_squares();
            for &m in b.gen_legal().as_slice() {
                if b.is_direct_check(m, &cs) {
                    assert!(b.gives_check(m), "{} in {} flagged as a direct check", m.to_uci(), fen);
                    direct += 1;
                }
            }
        }
        assert!(direct >= 8, "the positions hold direct checks ({} found)", direct);
        // A knight leaving the e-file uncovers the rook's check: a check, but not a direct one
        // (Nc5, for example; Nd6 and Nf6 are both).
        let b = Board::from_fen("4k3/8/8/8/4N3/8/8/4RK2 w - - 0 1").unwrap();
        let cs = b.check_squares();
        for &m in b.gen_legal().as_slice() {
            if b.mailbox[m.from()] as usize % 6 == KNIGHT && b.gives_check(m) && !b.is_direct_check(m, &cs) {
                return; // a discovered check (the e-file opens) that is not counted as direct
            }
        }
        panic!("the knight's discovered checks on the e-file were not found");
    }

    #[test]
    fn b3_ft_clip_option_parses_and_round_trips() {
        let d = TrainConfig::parse(&["train"]).unwrap();
        assert_eq!(d.ft_clip, FT_CLIP);
        assert!(!d.to_args().iter().any(|a| a.starts_with("ft_clip=")), "default arguments are those of 6.6");
        let c = TrainConfig::parse(&["train", "4", "0.5", "fresh", "ft_clip=3.0"]).unwrap();
        assert_eq!(c.ft_clip, 3.0);
        let args = c.to_args();
        assert!(args.contains(&"ft_clip=3".to_string()));
        let toks: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        assert_eq!(TrainConfig::parse(&toks).unwrap().ft_clip, 3.0, "checkpoint arguments keep ft_clip");
        // A 6.6 checkpoint's arguments (no ft_clip) continue at the default.
        let old: Vec<String> = d.to_args();
        let toks: Vec<&str> = old.iter().map(|s| s.as_str()).collect();
        assert_eq!(TrainConfig::parse(&toks).unwrap().ft_clip, FT_CLIP);
        for ok in ["0.1", "1.98", "2.5", "3.89"] {
            assert!(TrainConfig::parse(&["train", &format!("ft_clip={}", ok)]).is_ok(), "{}", ok);
        }
        for bad in ["0", "-1", "0.05", "3.9", "4", "abc", "NaN", "inf"] {
            assert!(TrainConfig::parse(&["train", &format!("ft_clip={}", bad)]).is_err(), "{}", bad);
        }
        assert!((FT_CLIP_MAX - 992.0 / 255.0).abs() < 1e-6 && FT_CLIP_MAX >= 3.89);
    }

    #[test]
    fn b3_ft_clip_trains_qat_exact_and_checkpoints() {
        let recs = labelled_recs();
        // Every FT weight starts beyond the default clip (folded sums of 5.2 clamp in quantisation),
        // with hashed signs: some accumulator lanes stay inside (0, 255), so gradients flow at
        // every FT width (a periodic pattern saturates every lane when the width divides it).
        let mut net = NeuralNet::new_random();
        for (i, w) in net.ft_w.iter_mut().enumerate() {
            *w = if (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 63 == 0 { -2.6 } else { 2.6 };
        }
        let start = net.ft_w.clone();
        let train = |clip: f32| {
            let mut t = Trainer::new(net.clone(), 128);
            for c in recs.chunks(128).take(4) {
                t.train_batch(c, &StepParams { ft_clip: clip, ..StepParams::simple(1e-4, 1.0) });
            }
            t
        };
        let changed = |t: &Trainer| -> Vec<f32> { t.net.ft_w.iter().zip(&start).filter(|(a, b)| a != b).map(|(a, _)| a.abs()).collect() };
        let t_def = train(FT_CLIP);
        let moved = changed(&t_def);
        assert!(!moved.is_empty() && moved.iter().all(|&w| w <= FT_CLIP), "default: touched rows clip to 1.98");
        let t3 = train(3.0);
        let moved = changed(&t3);
        assert!(!moved.is_empty() && moved.iter().all(|&w| w <= 3.0) && moved.iter().any(|&w| w > FT_CLIP + 0.5), "ft_clip 3.0 keeps them above 1.98");
        // QAT exactness: the trainer's integer cache is the engine's network, clamps included.
        let q = QuantizedNet::from_f32(&t3.net);
        assert!(t3.q.ft[..] == q.ft_w[..] && q.ft_w.iter().all(|&w| i32::from(w).abs() <= FT_QUANT_LIMIT));
        assert!(q.ft_w.iter().any(|&w| i32::from(w).abs() == FT_QUANT_LIMIT), "folded sums beyond the limit clamp");
        let mut f = Forward::new();
        for r in recs.iter().step_by(5) {
            let b = r.to_board().unwrap();
            let s = r.to_sample(1.0, &t3.net.arch).unwrap();
            qat_forward(&t3.q, &s, &mut f);
            let mut acc = Accumulator::EMPTY;
            q.refresh_from_board(&mut acc, &b);
            let cp = ((f.z * EVAL_SCALE) as i32).clamp(-EVAL_MAX, EVAL_MAX);
            assert!((cp - nnue_eval(&q, &acc, &b)).abs() <= 1, "QAT {} vs engine {} at {}", cp, nnue_eval(&q, &acc, &b), b.to_fen());
        }
        // The checkpoint of an ft_clip run continues with it.
        let dir = scratch_dir("ftclip");
        let data = dir.join("d.bin");
        write_recs(&data, DATA_VERSION, &recs);
        let mut c = TrainConfig::parse(&["train", "2", "0.7", "fresh", "batch=64", "buffer=192", "block=24", "val=60", "ckpt_mins=0", "ft_clip=2.75"]).unwrap();
        c.files = vec![data];
        c.ckpt = dir.join("t.ckpt");
        c.best_out = dir.join("best.bin").to_string_lossy().to_string();
        c.latest_out = dir.join("latest.bin").to_string_lossy().to_string();
        c.quiet = true;
        c.max_buffers = 1;
        train_network(&c, None).unwrap();
        let (cfg, t, _, _) = load_checkpoint(&c.ckpt).unwrap();
        assert_eq!(cfg.ft_clip, 2.75);
        assert!(t.net.ft_w.iter().all(|w| w.abs() <= 2.75));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn c4_snapshot_options_parse() {
        let d = TrainConfig::parse(&["train"]).unwrap();
        assert!(!d.save_epochs && d.snap_dir.is_none() && d.snapshot_path(1).is_none());
        assert!(!d.to_args().iter().any(|a| a.starts_with("save_epochs=") || a.starts_with("snap_dir=")), "default arguments are those of 6.6");
        let c = TrainConfig::parse(&["train", "save_epochs=1", "out=nets/run7.bin"]).unwrap();
        assert_eq!(c.snapshot_path(1), Some(PathBuf::from("nets").join("run7_ep01.bin")), "next to the output net by default");
        assert_eq!(c.snapshot_path(12), Some(PathBuf::from("nets").join("run7_ep12.bin")));
        let plain = TrainConfig::parse(&["train", "save_epochs=1"]).unwrap();
        assert_eq!(plain.snapshot_path(3), Some(PathBuf::from("brain_ep03.bin")));
        let s = TrainConfig::parse(&["train", "save_epochs=1", "snap_dir=snaps", "out=x/y.bin"]).unwrap();
        assert_eq!(s.snapshot_path(2), Some(PathBuf::from("snaps").join("y_ep02.bin")));
        let args = s.to_args();
        let toks: Vec<&str> = args.iter().map(|a| a.as_str()).collect();
        let back = TrainConfig::parse(&toks).unwrap();
        assert!(back.save_epochs && back.snap_dir == Some(PathBuf::from("snaps")), "checkpoint arguments keep both");
        assert!(TrainConfig::parse(&["train", "save_epochs=2"]).is_err() && TrainConfig::parse(&["train", "save_epochs=yes"]).is_err());
        assert!(TrainConfig::parse(&["train", "snap_dir=snaps"]).unwrap().snapshot_path(1).is_none(), "snap_dir alone saves nothing");
    }

    #[test]
    fn best_net_is_chosen_at_the_final_lambda() {
        let dir = scratch_dir("best_at_lambda_end");
        let recs = labelled_recs();
        let data = dir.join("d.bin");
        write_recs(&data, DATA_VERSION, &recs);
        let mut c = TrainConfig::parse(&["train", "3", "1.0", "fresh", "lambda_end=0", "batch=64", "buffer=192", "block=24", "val=60", "ckpt_mins=0", "save_epochs=1"]).unwrap();
        c.files = vec![data.clone()];
        c.ckpt = dir.join("t.ckpt");
        c.best_out = dir.join("net.bin").to_string_lossy().to_string();
        c.latest_out = dir.join("net_latest.bin").to_string_lossy().to_string();
        c.quiet = true;
        train_network(&c, None).unwrap();
        let obj = Objective::best_selection(&c);
        let constant = TrainConfig::parse(&["train", "2", "0.7"]).unwrap();
        assert_eq!((obj.lambda, Objective::best_selection(&constant).lambda), (0.0, 0.7), "the final lambda; a constant lambda is itself");
        // The run's validation set and every epoch net's loss on it at the final lambda: the best
        // net is the first epoch net with the lowest of them (strict improvement only).
        let val = collect_validation(std::slice::from_ref(&data), validation_threshold_for(SampleReader::count(&data), c.val), c.val, &c.filter);
        assert!(!val.is_empty());
        let losses: Vec<f64> = (1..=3)
            .map(|e| {
                let n = NeuralNet::load(&c.snapshot_path(e).unwrap().to_string_lossy()).unwrap();
                validation_stats_obj(&QCache::new(&n), &val, &obj).loss
            })
            .collect();
        let best_epoch = (1..3).fold(0, |b, i| if losses[i] < losses[b] { i } else { b }) + 1;
        assert_eq!(fs::read(&c.best_out).unwrap(), fs::read(c.snapshot_path(best_epoch).unwrap()).unwrap(), "best is epoch {} of {:?}", best_epoch, losses);
    }

    #[test]
    fn c4_epoch_snapshots_train_and_load() {
        let dir = scratch_dir("snapshots");
        let recs = labelled_recs();
        let data = dir.join("d.bin");
        write_recs(&data, DATA_VERSION, &recs);
        let run = |name: &str, extra: &[&str]| {
            let mut t = vec!["train", "2", "0.7", "fresh", "batch=64", "buffer=192", "block=24", "val=60", "ckpt_mins=0"];
            t.extend_from_slice(extra);
            let mut c = TrainConfig::parse(&t).unwrap();
            c.files = vec![data.clone()];
            let sub = dir.join(name);
            fs::create_dir_all(&sub).unwrap();
            c.ckpt = sub.join("t.ckpt");
            c.best_out = sub.join("net.bin").to_string_lossy().to_string();
            c.latest_out = sub.join("net_latest.bin").to_string_lossy().to_string();
            c.quiet = true;
            train_network(&c, None).unwrap();
            (c, sub)
        };
        // Off (the default): the run writes exactly the 6.6 files.
        let (_, off) = run("off", &[]);
        let mut names: Vec<String> = fs::read_dir(&off).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names, ["net.bin", "net_latest.bin"]);
        // On, into a directory of its own.
        let snaps = dir.join("on").join("snaps");
        let (c, _) = run("on", &["save_epochs=1", &format!("snap_dir={}", snaps.display())]);
        let (e1, e2) = (snaps.join("net_ep01.bin"), snaps.join("net_ep02.bin"));
        assert_eq!((c.snapshot_path(1).unwrap(), c.snapshot_path(2).unwrap()), (e1.clone(), e2.clone()));
        let n1 = NeuralNet::load(&e1.to_string_lossy()).unwrap();
        let n2 = NeuralNet::load(&e2.to_string_lossy()).unwrap();
        assert!(n1.arch == c.arch && n2.arch == c.arch && n1.tensors() != n2.tensors(), "two different, valid epoch nets");
        assert_eq!(fs::read(&e2).unwrap(), fs::read(&c.latest_out).unwrap(), "the last snapshot is the final net");
        let best = fs::read(&c.best_out).unwrap();
        assert!(best == fs::read(&e1).unwrap() || best == fs::read(&e2).unwrap(), "brain.bin is one of the epoch nets");
        assert!(!snaps.join("net_ep03.bin").exists());
        // Loaded like brain.bin, each snapshot is the engine's integer net: the QAT forward of the
        // same weights and the engine's incremental evaluation agree.
        for n in [&n1, &n2] {
            let q = QuantizedNet::from_f32(n);
            let qc = QCache::new(n);
            let mut f = Forward::new();
            for r in recs.iter().step_by(9) {
                let b = r.to_board().unwrap();
                qat_forward(&qc, &r.to_sample(0.7, &n.arch).unwrap(), &mut f);
                let mut acc = Accumulator::EMPTY;
                FinnyTable::new().refresh_full(&q, &mut acc, &b);
                let cp = ((f.z * EVAL_SCALE) as i32).clamp(-EVAL_MAX, EVAL_MAX);
                assert!((cp - nnue_eval(&q, &acc, &b)).abs() <= 1);
            }
            let ev = Evaluator::Nnue(Arc::new(q));
            let b = Board::from_fen(KIWIPETE).unwrap();
            let sh = SharedState::new(Arc::new(TranspositionTable::new(1)), ev, None, Arc::new(SearchSignals::new(false)), Tunables::defaults());
            let r = search_sync(&sh, &mut SearchContext::new(), &b, &[b.h.key], &SearchLimits { print_info: false, ..SearchLimits::depth(4) });
            assert!(r.best.is_some());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    // ---------------- 6.8: training pipeline ----------------

    #[test]
    fn b2_wdl_scale_target_and_datacalib_fit() {
        // Option: 0 (off) or [10, 10000]; only a non-default value enters checkpoint arguments.
        assert_eq!((parse_wdl_scale("0"), parse_wdl_scale("352.5")), (Ok(0.0), Ok(352.5)));
        for bad in ["-1", "5", "20000", "abc", "inf", "NaN"] {
            assert!(parse_wdl_scale(bad).is_err(), "{}", bad);
        }
        let d = TrainConfig::parse(&["train"]).unwrap();
        assert!(d.wdl_scale == 0.0 && !d.to_args().iter().any(|a| a.starts_with("wdl_scale=")));
        let c = TrainConfig::parse(&["train", "wdl_scale=340"]).unwrap();
        let args = c.to_args();
        let toks: Vec<&str> = args.iter().map(|a| a.as_str()).collect();
        assert_eq!(TrainConfig::parse(&toks).unwrap().wdl_scale, 340.0, "checkpoint arguments keep it");
        assert!(TrainConfig::parse(&["train", "wdl_scale=-1"]).is_err());
        // The target: off is the 6.7 expression bit for bit; on, sigmoid(score / K).
        assert_eq!(scaled_score(123.0, 0.0).to_bits(), 123.0f32.to_bits());
        assert_eq!(scaled_score(400.0, 200.0), 800.0);
        let arch = NetArch::default();
        for (fen, _, _) in PERFT_SUITE {
            for (i, b) in random_walk(fen, 20, 9).iter().enumerate() {
                let r = PosRec::from_board(b, (i as i32 * 97) % 1400 - 700, [0.0, 0.5, 1.0][i % 3]);
                let (Some(plain), Some(off)) = (r.to_sample(0.7, &arch), {
                    let mut s = Box::new(TrainSample::EMPTY);
                    r.fill_sample_obj(&Objective { lambda: 0.7, wdl_scale: 0.0, loss_pow: 2.0 }, &arch, &mut s).then_some(s)
                }) else { continue };
                assert_eq!(plain.target.to_bits(), off.target.to_bits());
                let mut on = Box::new(TrainSample::EMPTY);
                assert!(r.fill_sample_obj(&Objective { lambda: 0.7, wdl_scale: 250.0, loss_pow: 2.0 }, &arch, &mut on));
                let want = 0.7 * sigmoid(r.undamped_score() as f32 / 250.0) + 0.3 * f32::from(r.result) * 0.5;
                assert!((on.target - want).abs() < 1e-6, "{} vs {}", on.target, want);
            }
        }
        // datacalib recovers the K that generated the results.
        let dir = scratch_dir("datacalib");
        let b = Board::startpos();
        let mut rng = SeedRng(7);
        let k_true = 280.0f64;
        let recs: Vec<PosRec> = (0..200_000)
            .map(|_| {
                let s = rng.below(2401) as i32 - 1200;
                let p = 1.0 / (1.0 + (-f64::from(s) / k_true).exp());
                let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
                let won = u < p;
                PosRec::from_board(&b, s, if won { 1.0 } else { 0.0 })
            })
            .collect();
        let f = dir.join("c.bin");
        write_recs(&f, DATA_VERSION, &recs);
        let c = data_calib(std::slice::from_ref(&f), u64::MAX, &RecordFilter::default()).unwrap();
        assert_eq!(c.n, 200_000);
        assert!((c.k - k_true).abs() < 0.05 * k_true, "fitted K {}", c.k);
        assert!(c.mse_k <= c.mse_400);
        let filled: Vec<&CalibBin> = c.bins.iter().filter(|b| b.n > 1000).collect();
        assert!(filled.windows(2).all(|w| w[0].result < w[1].result), "mean result rises with the score");
        assert_eq!(data_calib(&[f], 5000, &RecordFilter::default()).unwrap().n, 5000, "max= caps the sample");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn c3_eval_gap_filter_in_datagen_and_datafilter() {
        assert_eq!((parse_eval_gap("0"), parse_eval_gap("150")), (Ok(0), Ok(150)));
        assert!(parse_eval_gap("-5").is_err() && parse_eval_gap("x").is_err());
        assert!(eval_gap_ok(900, -900, 0), "0 = off");
        assert!(eval_gap_ok(130, 30, 100) && !eval_gap_ok(131, 30, 100) && eval_gap_ok(-70, 30, 100));
        let d = DatagenConfig::parse(&["datagen", "4", "300", "1"], 1).unwrap();
        assert_eq!(d.max_eval_gap, 0);
        assert_eq!(DatagenConfig::parse(&["datagen", "4", "300", "1", "max_eval_gap=80"], 1).unwrap().max_eval_gap, 80);
        assert!(DatagenConfig::parse(&["datagen", "4", "300", "1", "max_eval_gap=-5"], 1).is_err());
        // filter_game counts eval-gap drops separately and keeps the others.
        let b = Board::startpos();
        let quiet = b.parse_uci("e2e4").unwrap();
        let cand = |score, static_eval| Candidate { board: b, score, best: quiet, ply: 12, in_check: false, static_eval };
        let game = GameRecord { candidates: vec![cand(40, 30), cand(300, 20), cand(-250, 10), cand(15, 15)], white_result: 0.5, plies: 4, reason: "test" };
        let cfg = DatagenConfig { max_eval_gap: 100, dedup_mb: 0, ..d.clone() };
        let (c, mut out, mut txt) = (DatagenCounters::default(), Vec::new(), Vec::new());
        filter_game(&game, &cfg, None, &c, &mut out, &mut txt);
        assert_eq!((c.written.load(Ordering::Relaxed), c.skip_gap.load(Ordering::Relaxed), out.len()), (2, 2, 2 * V3_RECORD));
        let (c0, mut out0) = (DatagenCounters::default(), Vec::new());
        filter_game(&game, &DatagenConfig { dedup_mb: 0, ..d }, None, &c0, &mut out0, &mut txt);
        assert_eq!((c0.written.load(Ordering::Relaxed), c0.skip_gap.load(Ordering::Relaxed)), (4, 0), "off by default");
        // datagen: explicit max_eval_gap=0 is the default output byte for byte; a gap drops some.
        let dir = scratch_dir("c3");
        let gen = |extra: &[&str], name: &str| {
            let mut t = vec!["datagen", "4", "300", "1", "seed=21"];
            t.extend_from_slice(extra);
            let mut cfg = DatagenConfig::parse(&t, 1).unwrap();
            cfg.out = Some(dir.join(name));
            cfg.stop_file = dir.join("STOP");
            run_datagen(cfg, &classical(), None).unwrap();
            read_all(&dir.join(name))
        };
        let (a, z, g) = (gen(&[], "a.bin"), gen(&["max_eval_gap=0"], "z.bin"), gen(&["max_eval_gap=25"], "g.bin"));
        assert!(a == z && !a.is_empty());
        assert!(g.len() < a.len(), "a 25 cp gap drops positions ({} of {})", g.len(), a.len());
        // datafilter: score = static eval + offset; exactly the offsets above the gap are dropped.
        let ev = classical();
        let mut recs = Vec::new();
        for (fen, _, _) in PERFT_SUITE {
            for (i, bd) in random_walk(fen, 30, 4).iter().enumerate() {
                let mut r = PosRec::from_board(bd, 0, 0.5);
                let Some(rb) = r.to_board() else { continue };
                let off = [0, 30, -60, 200, -400][i % 5];
                r.score = (evaluate_static(&rb, &ev) + off) as i16;
                recs.push((r, off));
            }
        }
        let src = dir.join("in.bin");
        write_recs(&src, DATA_VERSION, &recs.iter().map(|(r, _)| *r).collect::<Vec<_>>());
        let gap = EvalGapFilter { max_gap: 100, eval: &ev };
        let st = data_filter(&src, &dir.join("out.bin"), &RecordFilter::default(), 0, Some(&gap)).unwrap();
        let kept = read_all(&dir.join("out.bin"));
        let want: Vec<PosRec> = recs.iter().filter(|(_, o)| o.abs() <= 100).map(|(r, _)| *r).collect();
        assert_eq!(kept, want);
        assert_eq!((st.gap_rejected as usize, st.written as usize), (recs.len() - want.len(), want.len()));
        let off = data_filter(&src, &dir.join("all.bin"), &RecordFilter::default(), 0, Some(&EvalGapFilter { max_gap: 0, eval: &ev })).unwrap();
        assert_eq!((off.gap_rejected, off.written as usize), (0, recs.len()), "max_eval_gap 0 keeps everything");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn c5_wsd_schedule_and_loss_exponent() {
        // WSD: linear warm-up, the peak, then a linear decay over the last decay_frac of the run.
        let (peak, min) = (1e-3f32, 1e-5f32);
        let w = LrSchedule::Wsd { decay_frac: 0.2 };
        let lr = |s: u64| schedule_lr(w, s, 110, 10, peak, min, 0.0);
        assert_eq!((lr(0), lr(9)), (peak / 10.0, peak));
        assert!((10..90).all(|s| lr(s) == peak), "stable phase");
        assert!((lr(90) - (peak + (min - peak) / 20.0)).abs() < 1e-9);
        assert!((90..109).all(|s| lr(s + 1) < lr(s)), "decaying");
        assert_eq!((lr(109), lr(500)), (min, min));
        // Cosine and step are unchanged (6.7 formulas).
        let cos = |s: u64| schedule_lr(LrSchedule::Cosine, s, 110, 10, peak, min, 0.0);
        assert_eq!(cos(10), peak);
        assert!((cos(60) - (min + 0.5 * (peak - min))).abs() < 1e-9 && cos(110) == min);
        assert_eq!(schedule_lr(LrSchedule::Step { every: 4, gamma: 0.5 }, 50, 110, 10, peak, min, 8.5), peak * 0.25);
        // Options and checkpoint arguments.
        let d = TrainConfig::parse(&["train"]).unwrap();
        assert!(d.sched == LrSchedule::Cosine && d.loss_pow == 2.0);
        assert!(d.to_args().contains(&"sched=cosine".to_string()) && !d.to_args().iter().any(|a| a.starts_with("loss_pow=") || a.starts_with("decay_frac=")));
        let c = TrainConfig::parse(&["train", "sched=wsd", "decay_frac=0.3", "warmup=50", "loss_pow=2.4"]).unwrap();
        assert!(c.sched == LrSchedule::Wsd { decay_frac: 0.3 } && c.loss_pow == 2.4 && c.warmup == 50);
        let args = c.to_args();
        let toks: Vec<&str> = args.iter().map(|a| a.as_str()).collect();
        let back = TrainConfig::parse(&toks).unwrap();
        assert!(back.sched == c.sched && back.loss_pow == 2.4, "checkpoint arguments keep both");
        // 6.7 checkpoint arguments (no loss_pow / decay_frac) continue at the defaults.
        let old = d.to_args();
        let toks: Vec<&str> = old.iter().map(|a| a.as_str()).collect();
        let o = TrainConfig::parse(&toks).unwrap();
        assert!(o.sched == LrSchedule::Cosine && o.loss_pow == 2.0);
        for bad in [&["train", "sched=unknown"][..], &["train", "loss_pow=0"], &["train", "loss_pow=1"], &["train", "loss_pow=5"], &["train", "loss_pow=x"], &["train", "sched=wsd", "decay_frac=0"], &["train", "decay_frac=1.5"]] {
            assert!(TrainConfig::parse(bad).is_err(), "{:?}", bad);
        }
        // The loss: p = 2 is the 6.7 squared error bit for bit; other exponents have the gradient
        // of |d|^p (central differences), and stay finite at the extremes.
        for &(pr, t) in &[(0.3f32, 0.7f32), (0.9, 0.1), (0.55, 0.5), (1.0, 0.0), (0.0, 1.0)] {
            let (l, g) = loss_and_grad(pr, t, 2.0);
            assert_eq!((l.to_bits(), g.to_bits()), (((pr - t) * (pr - t)).to_bits(), (2.0 * (pr - t)).to_bits()));
            for p in [1.5f32, 2.4, 2.6, 4.0] {
                let (l, g) = loss_and_grad(pr, t, p);
                assert!(l.is_finite() && g.is_finite());
                let h = 1e-3f64;
                let f = |x: f64| (x - f64::from(t)).abs().powf(f64::from(p));
                let num = (f(f64::from(pr) + h) - f(f64::from(pr) - h)) / (2.0 * h);
                assert!((f64::from(g) - num).abs() < 2e-3 * num.abs().max(1.0), "p {} pred {} target {}: {} vs {}", p, pr, t, g, num);
            }
        }
        assert_eq!(loss_and_grad(0.4, 0.4, 2.4), (0.0, 0.0), "no NaN at d = 0");
        // A few optimizer steps with loss_pow 2.4 lower the loss and keep every weight finite.
        let recs = labelled_recs();
        let mut t = Trainer::new(NeuralNet::new_random(), 256);
        let sp = StepParams { loss_pow: 2.4, ..StepParams::simple(2e-3, 1.0) };
        let first = t.train_batch(&recs[..256], &sp).0;
        for _ in 0..6 {
            for c in recs.chunks(256) {
                t.train_batch(c, &sp);
            }
        }
        let last = t.train_batch(&recs[..256], &sp).0;
        assert!(last < first, "{} -> {}", first, last);
        assert!(t.net.tensors().iter().all(|x| x.iter().all(|w| w.is_finite())));
    }

    #[test]
    fn c7_validation_breakdown_by_bucket_phase_and_outcome() {
        let phase = |fen: &str| PosRec::from_board(&Board::from_fen(fen).unwrap(), 0, 0.5).game_phase();
        assert_eq!(phase("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), Some(0), "24 = opening");
        assert_eq!(phase("r2qk2r/ppp2ppp/2n5/8/8/2N5/PPP2PPP/R2QK2R w KQkq - 0 1"), Some(1), "R R Q N each side: 18 = middlegame");
        assert_eq!(phase("4k3/pp6/8/8/8/8/PP6/3QK3 w - - 0 1"), Some(2), "a queen: 4 = endgame");
        // The breakdown re-adds to the overall loss; counts cover every valid record.
        let recs = labelled_recs();
        let arch = NetArch { scheme: BucketScheme::PieceCountQueen, ..NetArch::default() };
        let t = Trainer::new(NeuralNet::new_random_arch(arch), 64);
        let vs = validation_stats(&t.q, &recs, 0.6);
        let n: u64 = vs.bucket_n.iter().sum();
        let valid = recs.iter().filter(|r| r.to_sample(0.6, &arch).is_some()).count() as u64;
        assert_eq!((n, vs.phase_n.iter().sum::<u64>()), (valid, valid));
        assert!(vs.bucket_n.iter().filter(|&&c| c > 0).count() > 3, "several stacks in use");
        let re = |l: &[f64], c: &[u64]| l.iter().zip(c).filter(|(_, &c)| c > 0).map(|(l, &c)| l * c as f64).sum::<f64>() / n as f64;
        assert!((re(&vs.bucket_loss, &vs.bucket_n) - vs.loss).abs() < 1e-9 * vs.loss.max(1.0));
        assert!((re(&vs.phase_loss, &vs.phase_n) - vs.loss).abs() < 1e-9 * vs.loss.max(1.0));
        assert!((0.0..=1.0).contains(&vs.result_acc) && vs.result_mse.is_finite());
        assert!(vs.breakdown().contains("opening") && vs.breakdown().contains("outcome accuracy"));
        // Thread-count independent, bit for bit.
        let in_pool = |k: usize| rayon::ThreadPoolBuilder::new().num_threads(k).build().unwrap().install(|| validation_stats(&t.q, &recs, 0.6));
        let (a, b) = (in_pool(1), in_pool(7));
        assert_eq!((a.loss.to_bits(), a.cp_rmse.to_bits(), a.result_acc.to_bits()), (b.loss.to_bits(), b.cp_rmse.to_bits(), b.result_acc.to_bits()));
        assert_eq!((a.loss.to_bits(), a.bucket_n, a.phase_n), (vs.loss.to_bits(), vs.bucket_n, vs.phase_n));
        assert!(validation_stats(&t.q, &[], 0.6).loss.is_nan());
    }

    // ---------------- 6.8: trainer kernels, determinism, pipeline, corrupt inputs ----------------

    fn rand_f32s(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
        let mut r = SeedRng(seed);
        (0..n).map(|_| lo + (hi - lo) * ((r.next_u64() >> 40) as f32 / (1u64 << 24) as f32)).collect()
    }

    /// Every trainer kernel against a plain scalar reference, bit for bit (in native builds the
    /// kernels are the AVX2 versions; portable builds compare the scalar code with itself).
    #[test]
    fn trainer_kernels_match_scalar_references() {
        let n = 1032;
        let (a, b) = (rand_f32s(n, 1, -3.0, 3.0), rand_f32s(n, 2, -3.0, 3.0));
        let mut d = a.clone();
        add_row_f32(&mut d, &b);
        assert!(d.iter().zip(a.iter().zip(&b)).all(|(&d, (&x, &y))| d.to_bits() == (x + y).to_bits()), "add_row_f32");
        let mut d = a.clone();
        axpy(&mut d, 0.37, &b);
        assert!(d.iter().zip(a.iter().zip(&b)).all(|(&d, (&x, &y))| d.to_bits() == (x + 0.37 * y).to_bits()), "axpy");
        // Integer-valued dot products (the dense head) are exact in any summation order.
        let ia: Vec<f32> = (0..n).map(|i| ((i * 37) % 255) as f32 - 127.0).collect();
        let ib: Vec<f32> = (0..n).map(|i| ((i * 91) % 255) as f32 - 127.0).collect();
        let exact: f64 = ia.iter().zip(&ib).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
        assert_eq!(f64::from(dot_f32(&ia, &ib)), exact, "dot_f32");
        assert_eq!(dot_l1(&ia[..L1_IN.min(n)], &ib[..L1_IN.min(n)]), ia[..L1_IN.min(n)].iter().zip(&ib).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum::<f64>());
        let mut acc = [0i32; HIDDEN_SIZE];
        let row16: Vec<i16> = (0..HIDDEN_SIZE).map(|i| (i as i16).wrapping_mul(613) % 992).collect();
        let row8: Vec<i8> = (0..HIDDEN_SIZE).map(|i| ((i * 29) % 255) as i8).collect();
        acc_i16(&mut acc, &row16);
        acc_i8(&mut acc, &row8);
        assert!(acc.iter().enumerate().all(|(i, &v)| v == i32::from(row16[i]) + i32::from(row8[i])), "acc_i16 / acc_i8");
        let mut c = [0f32; HIDDEN_SIZE];
        for (i, v) in c.iter_mut().enumerate() {
            *v = ((i * 53) % 256) as f32;
        }
        let mut x = vec![0f32; PAIR_SIZE];
        pairwise_f32(&c, &mut x);
        let inv = 1.0 / (1 << PAIR_SHIFT) as f32;
        assert!(x.iter().enumerate().all(|(i, &v)| v.to_bits() == (c[i] * c[i + PAIR_SIZE] * inv).floor().to_bits()), "pairwise_f32");
        let y: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 301.0).collect();
        let mut h = vec![0f32; 64];
        crelu_shift_f32(&y, &mut h);
        assert!(h.iter().zip(&y).all(|(&h, &y)| h.to_bits() == (y * (1.0 / 64.0)).floor().clamp(0.0, QH as f32).to_bits()), "crelu_shift_f32");
        // Adam: the vector path (first 1000 values) and the scalar tail equal the scalar step.
        let len = 1003;
        let (w0, m0, v0) = (rand_f32s(len, 3, -2.0, 2.0), rand_f32s(len, 4, -0.1, 0.1), rand_f32s(len, 5, 0.0, 0.01));
        let g = rand_f32s(len, 6, -50.0, 50.0);
        let bc = (1.0 - ADAM_BETA1.powi(5), 1.0 - ADAM_BETA2.powi(5));
        let (mut w1, mut m1, mut v1) = (w0.clone(), m0.clone(), v0.clone());
        adam_update(&mut w1, &mut m1, &mut v1, &g, 1.0 / 64.0, 3e-3, bc, 1.98, 1e-4);
        let (mut w2, mut m2, mut v2) = (w0, m0, v0);
        adam_update_scalar(&mut w2, &mut m2, &mut v2, &g, 1.0 / 64.0, 3e-3, bc, 1.98, 1e-4);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!((bits(&w1), bits(&m1), bits(&v1)), (bits(&w2), bits(&m2), bits(&v2)), "adam vector == scalar");
        assert!(w1.iter().all(|w| w.abs() <= 1.98));
        prefetch_bytes(std::ptr::null::<u8>(), 4096); // a hint: never faults
    }

    /// Bit-exact QAT: the trainer's integer output (before the f32 cp conversion) equals the
    /// engine's on every architecture this build supports (run per FT width by the matrix).
    #[test]
    fn qat_integer_output_matches_engine_on_every_arch() {
        let d = NetArch::default();
        let arches = [
            d,
            NetArch { act: Activation::SCReLU, ..d },
            NetArch { act: Activation::Dual, ..d },
            NetArch { scheme: BucketScheme::PhasePawns, ..d },
            NetArch { scheme: BucketScheme::PieceCountQueen, ..d },
            NetArch { scheme: BucketScheme::PieceCountStructure, act: Activation::SCReLU, ..d },
            NetArch { pawns: true, ..d },
            NetArch { threats: true, ..d },
            NetArch { threats: true, tdrop: 1 | 2, ..d },
            NetArch { threats: true, tdrop: 1 | 2, xw: 1, ..d },
            NetArch { threats: true, tdrop: 1 | 2 | TDROP_DEFENCES, xw: 1, ..d },
            NetArch { threats: true, pawns: true, xw: 2, ..d },
            NetArch { threats: true, tdrop: TDROP_MASK, act: Activation::Dual, ..d },
            NetArch { threats: true, pawns: true, act: Activation::Dual, scheme: BucketScheme::PieceCountQueen, tdrop: 0, xw: 0 },
        ];
        for arch in arches {
            let mut net = NeuralNet::new_random_arch(arch);
            net.l3_w.iter_mut().for_each(|w| *w *= 3.0);
            let (q, qc) = (QuantizedNet::from_f32(&net), QCache::new(&net));
            let mut f = Forward::new();
            let mut n = 0;
            for (fen, _, _) in PERFT_SUITE {
                for b in random_walk(fen, 24, 13) {
                    let Some(s) = PosRec::from_board(&b, 0, 0.5).to_sample(0.5, &arch) else { continue };
                    qat_forward(&qc, &s, &mut f);
                    let mut acc = Accumulator::EMPTY;
                    q.refresh_from_board(&mut acc, &b);
                    let bk = output_bucket_for(&b, arch.scheme);
                    assert_eq!(bk, s.bucket as usize);
                    let engine = i64::from(q.forward_mlp(&acc, b.stm, bk)) + (i64::from(acc.psqt[b.stm][bk]) - i64::from(acc.psqt[1 - b.stm][bk])) / 2;
                    assert_eq!(f.out_int, engine, "{} at {}", arch.describe(), b.to_fen());
                    assert_eq!((engine * EVAL_SCALE as i64 / Q_OUT).clamp(-(EVAL_MAX as i64), EVAL_MAX as i64) as i32, nnue_eval(&q, &acc, &b));
                    n += 1;
                }
            }
            assert!(n > 100);
        }
    }

    /// net7rwx's threat recipe (threats kt,ka, `xfac=disp`, `wd_xrow`): the real row, its class-pair row and its
    /// disp row are each kept within half the i8 limit, so their sum can reach 1.5 x the limit. The trainer's QAT
    /// forward clamps that sum exactly as the engine does when it loads the exported net: same i8 rows, same output.
    #[test]
    fn qat_clamps_the_folded_threat_sum_as_the_engine_does() {
        let arch = NetArch { threats: true, tdrop: 3, ..NetArch::default() };
        let mut spec = FactorSpec::default();
        spec.parse_option("xfac", "disp").unwrap();
        let mut t = Trainer::with_factors(NeuralNet::new_random_arch(arch), 128, spec);
        (t.ext.wd_row, t.ext.wd_xrow) = (0.04, 0.04);
        // Training at a large rate keeps every term within half the limit.
        let (l, lim) = (arch.layout(), arch.threat_limit());
        let half = lim as f32 / QA as f32 / 2.0;
        let recs = synthetic_records(256, 7);
        for c in recs.chunks(128).cycle().take(6) {
            t.train_batch(c, &StepParams::simple(5e-2, 0.7));
        }
        let (nt, nf) = (l.threat_features(), l.features());
        let fac = t.fac.as_ref().unwrap();
        // xfac=disp alone would let the real rows use the whole range (wide_x); wd_xrow turns that off in every step.
        assert!(fac.x.len() == 1 && fac.wide_x);
        let within = |v: &[f32]| v.iter().all(|w| w.abs() <= half * (1.0 + 1e-6));
        assert!(within(&t.net.x_w[..nt * HIDDEN_SIZE]) && within(&t.net.x_w[nf * HIDDEN_SIZE..]) && within(&fac.x[0].w));
        // Every term at a multiple of 1/256 within half the limit (sums exact in f32): lane 0 all at +63/256, lane 1
        // all at -63/256 (sum 1.48 x the limit), the other lanes random.
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut set = |v: &mut [f32]| {
            for row in v.chunks_mut(HIDDEN_SIZE) {
                for (j, w) in row.iter_mut().enumerate() {
                    let m = match j {
                        0 => 63,
                        1 => -63,
                        _ => (xorshift(&mut s) % 127) as i32 - 63,
                    };
                    *w = m as f32 / 256.0;
                }
            }
        };
        assert!(63.0 / 256.0 <= half);
        set(&mut t.net.x_w[..nt * HIDDEN_SIZE]);
        set(&mut t.net.x_w[nf * HIDDEN_SIZE..]);
        set(&mut t.fac.as_mut().unwrap().x[0].w);
        t.q.refresh_with(&t.net, t.fac.as_deref());
        // The trainer's rows: the clamped sum of the three terms.
        let fac = t.fac.as_ref().unwrap();
        let (mut clamped, mut members) = (0, 0);
        for f in 0..nt {
            let mut sum = [0f32; HIDDEN_SIZE];
            fac.sum_row(&t.net.x_w, f, l.factor_row(f), &fac.x, &mut sum);
            members += usize::from(fac.x[0].map[f] != u32::MAX);
            for (j, &v) in sum.iter().enumerate() {
                let exact = (v * QA as f32).round() as i32;
                clamped += usize::from(exact.abs() > lim);
                assert_eq!(i32::from(t.q.x[f * HIDDEN_SIZE + j]), exact.clamp(-lim, lim));
            }
            assert_eq!(t.q.x[f * HIDDEN_SIZE], lim as i8);
            assert_eq!(t.q.x[f * HIDDEN_SIZE + 1], -lim as i8);
        }
        assert_eq!(members, nt);
        assert!(clamped > 2 * nt, "{} clamped lanes", clamped);
        // The exported net, loaded the way the engine loads EvalFile, has the same i8 rows and the same output.
        let path = std::env::temp_dir().join(format!("rnnue_clamp_{}.bin", std::process::id()));
        let p = path.to_str().unwrap();
        t.folded_net().save(p).unwrap();
        let (_, ev) = load_evaluator(p);
        let _ = fs::remove_file(p);
        let Evaluator::Nnue(q) = ev else { panic!("the exported net did not load") };
        assert!(q.x_w[..nt * HIDDEN_SIZE] == t.q.x[..nt * HIDDEN_SIZE]);
        let mut f = Forward::new();
        let mut n = 0;
        for (fen, _, _) in PERFT_SUITE {
            for b in random_walk(fen, 24, 13) {
                let Some(smp) = PosRec::from_board(&b, 0, 0.5).to_sample(0.5, &arch) else { continue };
                qat_forward(&t.q, &smp, &mut f);
                let mut acc = Accumulator::EMPTY;
                q.refresh_from_board(&mut acc, &b);
                let bk = output_bucket_for(&b, arch.scheme);
                let engine = i64::from(q.forward_mlp(&acc, b.stm, bk)) + (i64::from(acc.psqt[b.stm][bk]) - i64::from(acc.psqt[1 - b.stm][bk])) / 2;
                assert_eq!(f.out_int, engine, "{}", b.to_fen());
                n += 1;
            }
        }
        assert!(n > 100);
        println!("clamp test: {} threat rows, {} of {} lanes clamped (sum beyond +-{}), {} positions with equal QAT and engine output", nt, clamped, nt * HIDDEN_SIZE, lim, n);
    }

    /// `train continue` with `xfac=disp`, `wd_row` and `wd_xrow`: the checkpoint keeps the unfolded rows and the level
    /// (rows and Adam moments), so an interrupted and continued run ends bit-identical to the uninterrupted one.
    #[test]
    fn xfac_run_continued_equals_the_uninterrupted_run() {
        let dir = scratch_dir("xfac_ckpt");
        let data = dir.join("d.bin");
        write_recs(&data, DATA_VERSION_V4, &synthetic_records(4096, 11));
        let base = |name: &str| {
            let opts = ["train", "2", "0.7", "fresh", "batch=64", "buffer=256", "block=16", "val=40", "ckpt_mins=0", "lr=5e-3", "threats=1", "tdrop=kt,ka", "wd_row=0.3", "xfac=disp", "wd_xrow=0.3"];
            let mut c = TrainConfig::parse(&opts).unwrap();
            c.files = vec![data.clone()];
            c.ckpt = dir.join(format!("{}.ckpt", name));
            c.best_out = dir.join(format!("{}.bin", name)).to_string_lossy().to_string();
            c.latest_out = dir.join(format!("{}_latest.bin", name)).to_string_lossy().to_string();
            c.quiet = true;
            c
        };
        let full = train_network(&base("full"), None).unwrap();
        let mut part = base("part");
        part.max_buffers = 2;
        train_network(&part, None).unwrap();
        let (ck, t, _, _) = load_checkpoint(&part.ckpt).unwrap();
        assert!(ck.fac.any() && ck.ext.wd_row == 0.3 && ck.ext.wd_xrow == 0.3);
        assert!(t.fac.as_ref().unwrap().x[0].w.iter().any(|&w| w != 0.0), "the level is stored, not restarted at zero");
        let resumed = train_network(&TrainConfig { cont: true, ..base("part") }, None).unwrap();
        assert!(full.tensors() == resumed.tensors(), "continued run equals the uninterrupted run");
    }

    /// The optimizer is deterministic across thread counts and stays finite under extreme
    /// scores, a maximal FT clip, a steep wdl_scale and non-quadratic losses.
    #[test]
    fn trainer_determinism_across_threads_and_extremes() {
        let recs = labelled_recs();
        let digest_with = |threads: usize, arch: NetArch| {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let mut t = Trainer::new(NeuralNet::new_random_arch(arch), 128);
                for c in recs.chunks(128).take(4) {
                    t.train_batch(c, &StepParams { clip: 0.5, ..StepParams::simple(2e-3, 0.8) });
                }
                (t.net_digest(), validation_stats(&t.q, &recs, 0.8).loss.to_bits())
            })
        };
        for arch in [NetArch::default(), arch_x()] {
            let one = digest_with(1, arch);
            assert_eq!(one, digest_with(3, arch), "{}", arch.describe());
            assert_eq!(one, digest_with(8, arch), "{}", arch.describe());
        }
        assert_eq!((train_slots(1), train_slots(16), train_slots(17), train_slots(32)), (16, 16, 32, 32));
        assert!(train_threads(0) >= 1 && train_threads(5) == 5 && physical_cores() <= std::thread::available_parallelism().map_or(1, |n| n.get()));
        // Extremes: decisive scores everywhere, wins and losses against them.
        let b = Board::startpos();
        let mut wild: Vec<PosRec> = recs.iter().enumerate().map(|(i, r)| PosRec { score: if i % 2 == 0 { EVAL_MAX as i16 } else { -(EVAL_MAX as i16) }, result: (i % 3) as u8, ..*r }).collect();
        wild.push(PosRec::from_board(&b, 32_000, 0.0));
        for (p, wdl) in [(2.0f32, 0.0f32), (1.5, 10.0), (2.6, 150.0), (4.0, 0.0)] {
            let mut t = Trainer::new(NeuralNet::new_random(), 256);
            let sp = StepParams { ft_clip: FT_CLIP_MAX, wdl_scale: wdl, loss_pow: p, clip: 0.0, ..StepParams::simple(5e-2, 0.9) };
            for _ in 0..3 {
                for c in wild.chunks(256) {
                    let (l, n) = t.train_batch(c, &sp);
                    assert!(l.is_finite() && n > 0, "loss_pow {} wdl {}", p, wdl);
                }
            }
            assert!(t.net.tensors().iter().all(|x| x.iter().all(|w| w.is_finite())), "loss_pow {} wdl {}", p, wdl);
            assert!(t.net.ft_w.iter().all(|w| w.abs() <= FT_CLIP_MAX));
            let vs = validation_stats_obj(&t.q, &wild, &Objective { lambda: 0.9, wdl_scale: wdl, loss_pow: p });
            assert!(vs.loss.is_finite() && vs.result_mse.is_finite());
        }
        // trainbench: equal digests at different thread counts, a positive rate.
        let tb = |threads: usize| {
            let cfg = TrainBenchConfig { batch: 512, batches: 2, warmup: 1, positions: 2048, threads, ..TrainBenchConfig::parse(&["trainbench"]).unwrap() };
            run_trainbench(&cfg).unwrap()
        };
        let (r1, r4) = (tb(1), tb(4));
        assert!(r1.digest == r4.digest && r1.positions_per_sec > 0.0 && r4.threads == 4);
        assert!(TrainBenchConfig::parse(&["trainbench", "bogus=1"]).is_err() && TrainBenchConfig::parse(&["trainbench", "lr=-1"]).is_err());
    }

    /// datagen -> datainfo / datacalib -> datafilter (eval gap) -> datashuffle -> rescore ->
    /// train (wsd, loss_pow, wdl_scale, snapshots) -> checkpoint continue -> export_raw /
    /// import_raw -> the engine's EvalFile and import_raw commands, every step checked.
    #[test]
    fn pipeline_end_to_end_68() {
        let dir = scratch_dir("pipeline68");
        let ev = classical();
        let mut g = DatagenConfig::parse(&["datagen", "8", "300", "1", "seed=5", "format=v4"], 1).unwrap();
        g.out = Some(dir.join("d.bin"));
        g.stop_file = dir.join("STOP");
        run_datagen(g, &ev, None).unwrap();
        let info = data_info(&dir.join("d.bin"), 1 << 20).unwrap();
        assert!(info.format == Some(DataFormat::V4) && info.valid > 100 && info.torn_bytes == 0);
        let cal = data_calib(&[dir.join("d.bin")], u64::MAX, &RecordFilter::default()).unwrap();
        assert!(cal.n > 100 && (20.0..=5000.0).contains(&cal.k));
        let fs_ = data_filter(&dir.join("d.bin"), &dir.join("f.bin"), &RecordFilter::default(), 0, Some(&EvalGapFilter { max_gap: 400, eval: &ev })).unwrap();
        assert!(fs_.written > 0 && fs_.written + fs_.gap_rejected == fs_.read);
        let sh = data_shuffle(&[dir.join("f.bin")], &dir.join("s.bin"), 1, 3).unwrap();
        assert_eq!(sh.written, fs_.written);
        let rc = RescoreConfig { input: dir.join("s.bin"), output: dir.join("r.bin"), nodes: 150, threads: 2, hash_mb: 1, block: 64, quiet: true };
        let rs = run_rescore(&rc, &ev, None).unwrap();
        assert_eq!(rs.rescored + rs.skipped + rs.invalid, sh.written);
        let data = dir.join("r.bin");
        assert_eq!(read_all(&data).len() as u64, sh.written);
        // Training with every 6.8 option, then the same run interrupted and continued.
        let base = |name: &str| {
            let mut c = TrainConfig::parse(&["train", "2", "0.7", "fresh", "batch=64", "buffer=128", "block=16", "val=40", "ckpt_mins=0", "sched=wsd", "decay_frac=0.5", "warmup=2", "loss_pow=2.3", "wdl_scale=150", "save_epochs=1"]).unwrap();
            c.files = vec![data.clone()];
            c.ckpt = dir.join(format!("{}.ckpt", name));
            c.best_out = dir.join(format!("{}.bin", name)).to_string_lossy().to_string();
            c.latest_out = dir.join(format!("{}_latest.bin", name)).to_string_lossy().to_string();
            c.quiet = true;
            c
        };
        let full = train_network(&base("full"), None).unwrap();
        assert!(dir.join("full_ep01.bin").exists() && dir.join("full_ep02.bin").exists());
        let mut part = base("part");
        part.max_buffers = 2;
        train_network(&part, None).unwrap();
        let (ck, _, _, _) = load_checkpoint(&part.ckpt).unwrap();
        assert!(ck.sched == LrSchedule::Wsd { decay_frac: 0.5 } && ck.loss_pow == 2.3 && ck.wdl_scale == 150.0 && ck.save_epochs);
        let resumed = train_network(&TrainConfig { cont: true, ..base("part") }, None).unwrap();
        assert!(full.tensors() == resumed.tensors(), "continued run equals the uninterrupted run");
        assert_eq!(fs::read(dir.join("full.bin")).unwrap(), fs::read(dir.join("part.bin")).unwrap());
        // Raw export / import keeps the integer net; the engine loads it like EvalFile. The
        // wdl_scale=150 run stored K = 150 in its nets; raw files carry weights only, so the
        // imported net gets its K back with netscale.
        let net = NeuralNet::load(&dir.join("full.bin").to_string_lossy()).unwrap();
        assert_eq!(net.eval_k4, eval_k4_of(150.0));
        let raw = dir.join("full.raw");
        net.export_raw(&raw.to_string_lossy()).unwrap();
        let back = NeuralNet::import_raw(&raw.to_string_lossy(), net.arch).unwrap();
        let (q1, q2) = (QuantizedNet::from_f32(&net), QuantizedNet::from_f32(&back));
        assert!(q1.ft_w[..] == q2.ft_w[..] && q1.l1_w[..] == q2.l1_w[..] && q1.psqt[..] == q2.psqt[..]);
        let mut engine = Engine::new(1, false);
        let path = dir.join("full.bin").to_string_lossy().to_string();
        engine.handle(&["setoption", "name", "EvalFile", "value", &path]);
        let imported = dir.join("imported.bin").to_string_lossy().to_string();
        engine.handle(&["import_raw", &raw.to_string_lossy(), &imported]);
        assert_eq!(NeuralNet::load(&imported).unwrap().eval_k4, 0);
        engine.handle(&["netscale", &imported, &imported, "150"]);
        let via_import = Evaluator::Nnue(Arc::new(QuantizedNet::from_f32(&NeuralNet::load(&imported).unwrap())));
        let mine = Evaluator::Nnue(Arc::new(q1));
        for (fen, _, _) in PERFT_SUITE {
            for b in random_walk(fen, 12, 2) {
                let e = evaluate_static(&b, &mine);
                assert_eq!((evaluate_static(&b, &engine.evaluator), evaluate_static(&b, &via_import)), (e, e), "{}", b.to_fen());
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Corrupt or truncated inputs and invalid options give errors, never panics.
    #[test]
    fn corrupt_inputs_fail_cleanly() {
        let dir = scratch_dir("corrupt68");
        let w = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            fs::write(&p, bytes).unwrap();
            p
        };
        // Data files.
        assert!(SampleReader::open(&w("empty.bin", &[])).is_err());
        assert!(SampleReader::open(&w("short.bin", b"RNNUEDAT\x03\x00")).is_err(), "truncated header");
        let mut bad_ver = DATA_MAGIC.to_vec();
        bad_ver.extend_from_slice(&9u32.to_le_bytes());
        bad_ver.extend_from_slice(&32u32.to_le_bytes());
        assert!(SampleReader::open(&w("v9.bin", &bad_ver)).is_err(), "unknown version");
        assert!(SampleReader::open(&w("junk.bin", &[7u8; 100])).is_err(), "no header, not legacy-sized");
        let mut torn = Vec::new();
        write_data_header(&mut torn).unwrap();
        PosRec::from_board(&Board::startpos(), 12, 0.5).encode(&mut torn);
        torn.extend_from_slice(&[1u8; 16]);
        let tp = w("torn.bin", &torn);
        let info = data_info(&tp, 100).unwrap();
        assert_eq!((info.records, info.valid, info.torn_bytes), (1, 1, 16));
        let mut garbage = Vec::new();
        write_data_header(&mut garbage).unwrap();
        garbage.extend_from_slice(&[0xFFu8; 64]);
        let gp = w("garbage_recs.bin", &garbage);
        assert_eq!(read_all(&gp).len(), 0, "undecodable records are skipped");
        assert_eq!(data_calib(std::slice::from_ref(&gp), 10, &RecordFilter::default()).unwrap().n, 0);
        assert!(data_filter(&gp, &dir.join("gf.bin"), &RecordFilter::default(), 0, None).unwrap().written == 0);
        // Networks: bad magic, truncated headers, another FT width, short payload, NaN weights.
        let ld = |p: &Path| NeuralNet::load(&p.to_string_lossy()).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(ld(&w("n1.bin", b"NOTANET.")).contains("no RNNUENET header"));
        assert!(ld(&w("n2.bin", b"RNNUENET\x05\x00\x00\x00\x01")).contains("truncated v5 header"));
        let good = dir.join("good.bin");
        NeuralNet::new_random().save(&good.to_string_lossy()).unwrap();
        let mut bytes = fs::read(&good).unwrap();
        let mut width = bytes.clone();
        width[8 + 4 * 3..8 + 4 * 4].copy_from_slice(&(HIDDEN_SIZE as u32 * 2).to_le_bytes());
        assert!(ld(&w("n3.bin", &width)).contains("FT width"));
        let short = &bytes[..bytes.len() - 4];
        assert!(ld(&w("n4.bin", short)).contains("payload"));
        let n = bytes.len();
        bytes[n - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(ld(&w("n5.bin", &bytes)).contains("non-finite"));
        assert!(NeuralNet::import_raw(&w("r.raw", &[0u8; 40]).to_string_lossy(), NetArch::default()).is_err());
        // Checkpoints.
        assert!(load_checkpoint(&w("c1.ckpt", b"RNNUECKP")).is_err());
        assert!(load_checkpoint(&w("c2.ckpt", &[0u8; 64])).is_err());
        // Options.
        for bad in [
            &["train", "wdl_scale=-1"][..],
            &["train", "loss_pow=0"],
            &["train", "sched=unknown"],
            &["train", "ft_clip=5"],
            &["train", "ft_clip=-1"],
            &["train", "save_epochs=2"],
            &["train", "decay_frac=0"],
            &["train", "threads=x"],
            &["train", "buckets=xx"],
            &["train", "tdrop=kt"],
            &["train", "xw=half"],
            &["train", "threats=1", "xw=third"],
            &["train", "nonsense=1"],
        ] {
            assert!(TrainConfig::parse(bad).is_err(), "{:?}", bad);
        }
        assert!(DatagenConfig::parse(&["datagen", "1", "1", "1", "max_eval_gap=-5"], 1).is_err());
        assert!(DatagenConfig::parse(&["datagen", "1", "1", "1", "format=v9"], 1).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// Search regression guard: the bench signatures of the 6.9 defaults (2026-11-28, search values tuned 2026-11-30, lmp_ev_add and card 21 on 2026-12-03; classical
    /// everywhere, the seven deterministic random test nets in 2x1024 builds). All are computed
    /// before the comparison, so a change shows every new value at once.
    #[test]
    fn bench_signatures_match_6_9() {
        let tt = Arc::new(TranspositionTable::with_layout(16, true));
        let tune = Tunables::defaults();
        let expected: u64 = fs::read_to_string("scripts/bench_signature.txt").unwrap().trim().parse().unwrap();
        let classical_nodes = run_bench(BENCH_DEPTH, &tt, &classical(), &tune).0;
        let (mut got, mut want) = (Vec::new(), Vec::new());
        if HIDDEN_SIZE == 1024 {
            let d = NetArch::default();
            let nets = [
                (d, 4_022_069u64),
                (NetArch { act: Activation::SCReLU, ..d }, 3_149_935),
                (NetArch { act: Activation::Dual, ..d }, 2_080_475),
                (NetArch { pawns: true, ..d }, 3_292_644),
                (NetArch { threats: true, ..d }, 2_676_471),
                (NetArch { threats: true, pawns: true, ..d }, 2_614_243),
                (NetArch { threats: true, pawns: true, act: Activation::Dual, scheme: BucketScheme::PieceCountQueen, tdrop: 0, xw: 0 }, 2_266_976),
            ];
            for (arch, nodes) in nets {
                let ev = Evaluator::Nnue(Arc::new(QuantizedNet::from_f32(&NeuralNet::new_random_arch(arch))));
                got.push(run_bench(BENCH_DEPTH, &tt, &ev, &tune).0);
                want.push(nodes);
            }
        }
        assert_eq!((classical_nodes, got), (expected, want), "classical, then the random nets in the order above");
    }

    /// `cargo test --release -- --ignored bench_extra_update_costs --nocapture`: per-step cost of
    /// the threat / pawn-pair accumulator update on random game positions (profiling aid).
    #[test]
    #[ignore]
    fn bench_extra_update_costs() {
        let net = NeuralNet::new_random_arch(arch_x());
        let q = QuantizedNet::from_f32(&net);
        let l = net.arch.layout();
        let mut cases = Vec::new();
        for (fen, _, _) in PERFT_SUITE {
            for w in random_walk(fen, 60, 3).windows(2) {
                if let Some(m) = w[0].gen_legal().as_slice().iter().copied().find(|&m| {
                    let mut c = w[0];
                    c.make_move(m);
                    c.h == w[1].h
                }) {
                    cases.push((w[0], m, w[1]));
                }
            }
        }
        let reps = 2000;
        let mut scratch = Board::empty();
        let mut d = PairDelta::new();
        let (mut adds, mut subs) = ([0u32; MAX_DELTA_PAIRS], [0u32; MAX_DELTA_PAIRS]);
        let (mut pairs, mut rows) = (0usize, 0usize);
        let t = Instant::now();
        for _ in 0..reps {
            for (b, m, _) in &cases {
                move_pair_delta(b, *m, l, &mut scratch, &mut d);
                pairs += d.n;
            }
        }
        let per_delta = t.elapsed().as_nanos() as f64 / (reps * cases.len()) as f64;
        let t = Instant::now();
        for _ in 0..reps {
            for (b, m, a) in &cases {
                move_pair_delta(b, *m, l, &mut scratch, &mut d);
                for persp in [WHITE, BLACK] {
                    let (na, ns) = delta_features(&d, persp, a.king_sq(persp), l, &mut adds, &mut subs);
                    rows += na + ns;
                }
            }
        }
        let per_features = t.elapsed().as_nanos() as f64 / (reps * cases.len()) as f64 - per_delta;
        let (src, mut dst) = (AccVec::ZERO, AccVec::ZERO);
        let t = Instant::now();
        let mut k = 0usize;
        for _ in 0..reps {
            for (b, m, a) in &cases {
                move_pair_delta(b, *m, l, &mut scratch, &mut d);
                for persp in [WHITE, BLACK] {
                    let (na, ns) = delta_features(&d, persp, a.king_sq(persp), l, &mut adds, &mut subs);
                    q.x_update(&mut dst, &src, &adds[..na], &subs[..ns]);
                    k += usize::from(dst.0[k % HIDDEN_SIZE] == 1);
                }
            }
        }
        let per_update = t.elapsed().as_nanos() as f64 / (reps * cases.len()) as f64 - per_delta - per_features;
        let n = (reps * cases.len()) as f64;
        println!(
            "{} moves: pair delta {:.0} ns ({:.1} pairs) | feature mapping x2 {:.0} ns ({:.1} rows) | x_update x2 {:.0} ns | {}",
            cases.len(), per_delta, pairs as f64 / n, per_features, rows as f64 / (2.0 * n), per_update, k % 2
        );
    }
}
