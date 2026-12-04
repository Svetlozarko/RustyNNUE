//! Data tooling: `rescore` (resumable fixed-node re-search of stored positions), `datainfo`,
//! `datacalib` (win-probability calibration of the scores), `datamerge`, `datashuffle`
//! (external shuffle in bounded memory) and `datafilter`.

use crate::*;

// ==========================================
// RESCORE
// ==========================================

#[derive(Clone, Debug)]
pub(crate) struct RescoreConfig {
    pub(crate) input: PathBuf,
    pub(crate) output: PathBuf,
    pub(crate) nodes: u64,
    pub(crate) threads: usize,
    pub(crate) hash_mb: usize,
    /// Records per work block (each block is appended and synced as a whole).
    pub(crate) block: usize,
    pub(crate) quiet: bool,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct RescoreStats {
    pub(crate) skipped: u64,
    pub(crate) rescored: u64,
    pub(crate) invalid: u64,
    pub(crate) tb_results: u64,
}

/// One worker's private search state: a TT and a context, both reset before every position
/// so a position's new score depends only on the position, the evaluator and the node count
/// (never on thread scheduling, block boundaries or a resume point).
pub(crate) struct RescoreWorker {
    pub(crate) sh: SharedState,
    pub(crate) ctx: SearchContext,
}

impl RescoreWorker {
    pub(crate) fn new(eval: &Evaluator, syzygy: Option<Syzygy>, hash_mb: usize) -> Self {
        let sh = SharedState::new(Arc::new(TranspositionTable::new(hash_mb)), eval.clone(), syzygy, Arc::new(SearchSignals::new(false)), Tunables::defaults());
        Self { sh, ctx: SearchContext::new() }
    }

    /// A fresh fixed-node search of `board` (soft limit `nodes`, hard 4x) from an empty TT and
    /// context.
    pub(crate) fn search(&mut self, board: &Board, nodes: u64) -> ThreadResult {
        self.sh.tt.clear_sequential();
        self.ctx.clear();
        self.sh.signals.stop.store(false, Ordering::Relaxed);
        self.sh.nodes.store(0, Ordering::Relaxed);
        let limits = SearchLimits::nodes(nodes, nodes * 4);
        search_sync(&self.sh, &mut self.ctx, board, &[board.h.key], &limits)
    }

    /// The re-searched record for `raw` (input format `fmt`) in output version `ver`; invalid
    /// or score-less records become 32 zero bytes, which every reader skips, so input and
    /// output records stay in 1:1 correspondence (the resume point is a record count).
    pub(crate) fn rescore(&mut self, fmt: DataFormat, raw: &[u8], nodes: u64, ver: u32, out: &mut Vec<u8>, stats: &mut RescoreStats) {
        let rec = decode_record(fmt, raw).filter(|r| !r.target.is_finite());
        let board = rec.and_then(|r| r.to_board());
        let (Some(mut rec), Some(board)) = (rec, board) else {
            out.extend_from_slice(&[0u8; V3_RECORD]);
            stats.invalid += 1;
            return;
        };
        let r = self.search(&board, nodes);
        if r.best.is_some() {
            rec.score = r.score.clamp(-EVAL_MAX, EVAL_MAX) as i16;
            stats.rescored += 1;
        } else {
            stats.skipped += 1; // no legal move: keep the stored score
        }
        if let Some(v) = self.sh.syzygy.as_ref().and_then(|sz| sz.result_50(&board)) {
            rec.result = (v + 1) as u8;
            stats.tb_results += 1;
        }
        rec.encode_as(ver, out);
    }
}

/// `genopenings` settings (see `run_gen_openings`).
#[derive(Clone, Debug)]
pub(crate) struct OpeningsConfig {
    pub(crate) output: PathBuf,
    /// Polyglot book for the first plies; `None` starts from the built-in ECO seed lines.
    pub(crate) book: Option<String>,
    pub(crate) count: usize,
    /// Book walk length in plies (walks that leave the book earlier are dropped).
    pub(crate) min_plies: usize,
    pub(crate) max_plies: usize,
    /// Plausible plies added after the start, each a uniform pick among the moves a probe search
    /// of `probe_nodes` scores within `margin` cp of the best one.
    pub(crate) extra_min: usize,
    pub(crate) extra_max: usize,
    pub(crate) margin: i32,
    pub(crate) probe_nodes: u64,
    /// Kept positions score within +-max_cp in a search of `nodes`.
    pub(crate) max_cp: i32,
    pub(crate) nodes: u64,
    pub(crate) seed: u64,
    pub(crate) threads: usize,
}

/// Walk `i` of a run (deterministic in the seed and `i`): the start, a book walk or one of the
/// ECO seed lines, then the plausible extra plies. `None` when the walk left the book too early
/// or ran out of legal moves.
fn opening_walk(cfg: &OpeningsConfig, book: Option<&PolyglotBook>, i: u64, probe: &mut RescoreWorker) -> Option<Board> {
    let mut rng = SeedRng(cfg.seed ^ splitmix64(i.wrapping_add(1)));
    let span = |rng: &mut SeedRng, a: usize, b: usize| a.min(b) + rng.below((a.max(b) - a.min(b) + 1) as u64) as usize;
    let mut b = match book {
        Some(book) => {
            let target = span(&mut rng, cfg.min_plies, cfg.max_plies);
            let mut b = Board::startpos();
            let mut plies = 0;
            while plies < target {
                let Some(m) = book.probe_with(&b, &mut rng) else { break };
                b.make_move(m);
                plies += 1;
            }
            if plies < cfg.min_plies.min(cfg.max_plies) {
                return None;
            }
            b
        }
        None => seed_opening(rng.below(SEED_OPENINGS.len() as u64) as usize)?,
    };
    for _ in 0..span(&mut rng, cfg.extra_min, cfg.extra_max) {
        let legal = b.gen_legal();
        let scored: Vec<(Mv, i32)> = legal
            .as_slice()
            .iter()
            .map(|&m| {
                let mut c = b;
                c.make_move(m);
                let s = if c.has_legal_move() {
                    -probe.search(&c, cfg.probe_nodes).score
                } else if c.in_check() {
                    MATE
                } else {
                    0
                };
                (m, s)
            })
            .collect();
        let best = scored.iter().map(|x| x.1).max()?;
        let near: Vec<Mv> = scored.iter().filter(|x| x.1 >= best - cfg.margin).map(|x| x.0).collect();
        b.make_move(near[rng.below(near.len() as u64) as usize]);
    }
    Some(b)
}

/// `genopenings <out.epd> [count=] [book=] [min_plies=] [max_plies=] [extra_min=] [extra_max=]
/// [margin=] [probe_nodes=] [max_cp=] [nodes=] [seed=] [threads=]`: balanced, human-like starting
/// positions for rating gauntlets. Each walk starts from one of the ECO seed lines (or walks a
/// Polyglot book) and adds plausible plies (random among the near-best moves of a short search);
/// it is kept when the position is new, not in check, not a dead draw and a search of `nodes`
/// scores it within +-max_cp. Unbalanced test books (UHO) make most games decisive and so stretch
/// every Elo gap; a rating estimate against list engines needs balanced positions like these.
/// The file depends only on the settings (walk i always gives the same position). Returns
/// (written, walks).
pub(crate) fn run_gen_openings(cfg: &OpeningsConfig, eval: &Evaluator) -> io::Result<(usize, usize)> {
    let book = match &cfg.book {
        Some(path) => Some(PolyglotBook::load(path).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("cannot load the Polyglot book {}", path)))?),
        None => None,
    };
    let mut workers: Vec<Mutex<(RescoreWorker, RescoreWorker)>> =
        (0..cfg.threads.max(1)).map(|_| Mutex::new((RescoreWorker::new(eval, None, 1), RescoreWorker::new(eval, None, 16)))).collect();
    let max_walks = cfg.count.saturating_mul(50).max(1000);
    let mut seen = std::collections::HashSet::new();
    let mut fens = Vec::with_capacity(cfg.count);
    let mut walks = 0usize;
    while fens.len() < cfg.count && walks < max_walks {
        let n = (2 * (cfg.count - fens.len())).clamp(64, 4096).min(max_walks - walks);
        let next = AtomicUsize::new(0);
        let mut results: Vec<(usize, u64, String)> = Vec::new();
        std::thread::scope(|s| {
            let handles: Vec<_> = workers
                .iter_mut()
                .map(|w| {
                    let (next, book) = (&next, book.as_ref());
                    std::thread::Builder::new()
                        .stack_size(SEARCH_THREAD_STACK)
                        .spawn_scoped(s, move || {
                            let (probe, check) = w.get_mut().unwrap_or_else(|p| p.into_inner());
                            let mut out = Vec::new();
                            loop {
                                let k = next.fetch_add(1, Ordering::Relaxed);
                                if k >= n {
                                    break;
                                }
                                let Some(b) = opening_walk(cfg, book, (walks + k) as u64, probe) else { continue };
                                if b.in_check() || !b.has_legal_move() || b.insufficient_material() {
                                    continue;
                                }
                                let r = check.search(&b, cfg.nodes);
                                if r.best.is_some() && r.score.abs() <= cfg.max_cp {
                                    out.push((k, b.h.key, b.to_fen()));
                                }
                            }
                            out
                        })
                        .expect("spawn openings worker")
                })
                .collect();
            for h in handles {
                results.extend(h.join().expect("openings worker panicked"));
            }
        });
        results.sort_unstable_by_key(|r| r.0);
        for (_, key, fen) in results {
            if fens.len() < cfg.count && seen.insert(key) {
                fens.push(fen);
            }
        }
        walks += n;
    }
    let mut w = BufWriter::new(File::create(&cfg.output)?);
    for f in &fens {
        writeln!(w, "{}", f)?;
    }
    w.flush()?;
    Ok((fens.len(), walks))
}

/// `rescore <in.bin> <out.bin> <nodes> [threads]`: every record is re-searched at a fixed node
/// count (soft limit `nodes`, hard 4x) with the current evaluator; the score is replaced and
/// result, half-move clock, pieces (and the v4 ply) are kept. With Syzygy tables the result is
/// replaced by the 50-move-consistent tablebase result. If `out.bin` exists the run continues
/// after its last complete record.
pub(crate) fn run_rescore(cfg: &RescoreConfig, eval: &Evaluator, syzygy: Option<Syzygy>) -> io::Result<RescoreStats> {
    let mut reader = SampleReader::open(&cfg.input)?;
    let ver = reader.format.out_version();
    let mut writer = if cfg.output.exists() {
        let w = DataWriter::open_append(&cfg.output)?;
        if w.version != ver {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{} is data v{}, input needs v{}", cfg.output.display(), w.version, ver)));
        }
        w
    } else {
        DataWriter::create(&cfg.output, ver)?
    };
    let done = writer.records.min(reader.total);
    reader.skip(done)?;
    let total = reader.total;
    let threads = cfg.threads.max(1);
    let mut workers: Vec<Mutex<RescoreWorker>> = (0..threads).map(|_| Mutex::new(RescoreWorker::new(eval, syzygy.clone(), cfg.hash_mb))).collect();
    if !cfg.quiet {
        println!(
            "[RESCORE] {} -> {} | {} records ({} already done) | {} nodes | {} threads | hash {} MB | eval {} | syzygy {}",
            cfg.input.display(),
            cfg.output.display(),
            total,
            done,
            cfg.nodes,
            threads,
            cfg.hash_mb,
            eval.name(),
            syzygy.as_ref().map_or("off".to_string(), |s| format!("{}-man", s.max_pieces))
        );
    }
    let (start, mut processed) = (Instant::now(), 0u64);
    let mut stats = RescoreStats::default();
    let mut raw = Vec::new();
    let rec_size = reader.record;
    let fmt = reader.format;
    let mut last_report = Instant::now();
    loop {
        raw.clear();
        let n = reader.read_raw(cfg.block.max(1), &mut raw)?;
        if n == 0 {
            break;
        }
        let next = AtomicUsize::new(0);
        let mut results: Vec<(usize, [u8; V3_RECORD])> = Vec::with_capacity(n);
        let mut block_stats = Vec::new();
        std::thread::scope(|s| {
            let handles: Vec<_> = workers
                .iter_mut()
                .map(|w| {
                    let (next, raw) = (&next, &raw);
                    std::thread::Builder::new()
                        .stack_size(SEARCH_THREAD_STACK)
                        .spawn_scoped(s, move || {
                            let w = w.get_mut().unwrap_or_else(|p| p.into_inner());
                            let (mut out, mut st, mut buf) = (Vec::new(), RescoreStats::default(), Vec::with_capacity(V3_RECORD));
                            loop {
                                let i = next.fetch_add(1, Ordering::Relaxed);
                                if i >= n {
                                    break;
                                }
                                buf.clear();
                                w.rescore(fmt, &raw[i * rec_size..(i + 1) * rec_size], cfg.nodes, ver, &mut buf, &mut st);
                                let mut rec = [0u8; V3_RECORD];
                                rec.copy_from_slice(&buf);
                                out.push((i, rec));
                            }
                            (out, st)
                        })
                        .expect("spawn rescore worker")
                })
                .collect();
            for h in handles {
                let (out, st) = h.join().expect("rescore worker panicked");
                results.extend(out);
                block_stats.push(st);
            }
        });
        results.sort_unstable_by_key(|r| r.0);
        let mut bytes = Vec::with_capacity(n * V3_RECORD);
        for (_, r) in &results {
            bytes.extend_from_slice(r);
        }
        writer.append(&bytes)?;
        writer.sync()?;
        for st in block_stats {
            stats.rescored += st.rescored;
            stats.skipped += st.skipped;
            stats.invalid += st.invalid;
            stats.tb_results += st.tb_results;
        }
        processed += n as u64;
        if !cfg.quiet && (last_report.elapsed() >= Duration::from_secs(10) || reader.remaining == 0) {
            last_report = Instant::now();
            let secs = start.elapsed().as_secs_f64().max(1e-3);
            let pps = processed as f64 / secs;
            println!(
                "[RESCORE] {}/{} records | {:.0} pos/s | invalid {} | tb {} | ETA {}",
                done + processed,
                total,
                pps,
                stats.invalid,
                stats.tb_results,
                format_duration(reader.remaining as f64 / pps.max(1e-9))
            );
            let _ = io::stdout().flush();
        }
    }
    if !cfg.quiet {
        println!("[RESCORE] done: {} rescored, {} invalid, {} kept (no legal move), {} tablebase results in {:.0}s", stats.rescored, stats.invalid, stats.skipped, stats.tb_results, start.elapsed().as_secs_f64());
    }
    Ok(stats)
}

// ==========================================
// DATAINFO
// ==========================================

/// |score| bin upper bounds of the `datainfo` histogram (cp).
pub(crate) const SCORE_BINS: [i32; 9] = [25, 50, 100, 200, 400, 800, 1500, 3000, i32::MAX];

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DataInfo {
    pub(crate) format: Option<DataFormat>,
    pub(crate) records: u64,
    pub(crate) valid: u64,
    pub(crate) torn_bytes: u64,
    pub(crate) results: [u64; 3],
    pub(crate) white_results: [u64; 3],
    pub(crate) stm_white: u64,
    pub(crate) score_bins: [u64; 9],
    pub(crate) score_abs_sum: u64,
    pub(crate) halfmove_bins: [u64; 11],
    pub(crate) pieces: [u64; 33],
    pub(crate) ply_bins: [u64; 9],
    pub(crate) ply_known: u64,
    pub(crate) sample: u64,
    pub(crate) sample_distinct: u64,
}

impl Default for DataInfo {
    fn default() -> Self {
        Self {
            format: None,
            records: 0,
            valid: 0,
            torn_bytes: 0,
            results: [0; 3],
            white_results: [0; 3],
            stm_white: 0,
            score_bins: [0; 9],
            score_abs_sum: 0,
            halfmove_bins: [0; 11],
            pieces: [0; 33],
            ply_bins: [0; 9],
            ply_known: 0,
            sample: 0,
            sample_distinct: 0,
        }
    }
}

impl DataInfo {
    pub(crate) fn dup_rate(&self) -> f64 {
        if self.sample == 0 {
            0.0
        } else {
            1.0 - self.sample_distinct as f64 / self.sample as f64
        }
    }

    fn add(&mut self, r: &PosRec, sample_thr: u64, sample: &mut Vec<u64>) {
        self.valid += 1;
        self.results[usize::from(r.result.min(2))] += 1;
        let white = r.stm == 0;
        self.stm_white += u64::from(white);
        self.white_results[usize::from(if white { r.result.min(2) } else { 2 - r.result.min(2) })] += 1;
        let a = i32::from(r.score).abs();
        self.score_abs_sum += a as u64;
        self.score_bins[SCORE_BINS.iter().position(|&b| a < b).unwrap_or(8)] += 1;
        self.halfmove_bins[usize::from(r.halfmoves.min(100) / 10)] += 1;
        self.pieces[r.occ.count_ones().min(32) as usize] += 1;
        if r.ply != PLY_UNKNOWN {
            self.ply_known += 1;
            self.ply_bins[[8usize, 16, 32, 64, 96, 128, 192, 256].iter().position(|&b| usize::from(r.ply) < b).unwrap_or(8)] += 1;
        }
        let h = r.split_hash();
        if h <= sample_thr {
            sample.push(h);
        }
    }
}

/// Statistics of one data file. The duplicate rate is measured on a hash-selected sample of
/// about `sample_target` positions: every copy of a position falls into the sample or none
/// does, so the in-sample duplicate rate is an unbiased estimate of the file's.
pub(crate) fn data_info(path: &Path, sample_target: u64) -> io::Result<DataInfo> {
    let mut reader = SampleReader::open(path)?;
    let len = fs::metadata(path)?.len();
    let header = if reader.format == DataFormat::Legacy { 0 } else { DATA_HEADER_BYTES as u64 };
    let mut info = DataInfo { format: Some(reader.format), records: reader.total, torn_bytes: len - header - reader.total * reader.record as u64, ..DataInfo::default() };
    let frac = (sample_target as f64 / reader.total.max(1) as f64).min(1.0);
    let thr = if frac >= 1.0 { u64::MAX } else { (frac * u64::MAX as f64) as u64 };
    let mut sample = Vec::new();
    let mut chunk = Vec::new();
    while reader.read_chunk(1 << 20, &mut chunk)? > 0 {
        for r in &chunk {
            info.add(r, thr, &mut sample);
        }
        chunk.clear();
    }
    info.sample = sample.len() as u64;
    sample.sort_unstable();
    sample.dedup();
    info.sample_distinct = sample.len() as u64;
    Ok(info)
}

/// Prints a `data_info` summary (`datainfo` command).
pub(crate) fn print_data_info(path: &Path, i: &DataInfo) {
    let pct = |x: u64, n: u64| 100.0 * x as f64 / n.max(1) as f64;
    println!("datainfo {} | format {:?} | {} records, {} valid, {} trailing torn bytes", path.display(), i.format, i.records, i.valid, i.torn_bytes);
    println!(
        "  results (side to move) W/D/L {:.1}% / {:.1}% / {:.1}% | white W/D/L {:.1}% / {:.1}% / {:.1}% | white to move {:.1}%",
        pct(i.results[2], i.valid),
        pct(i.results[1], i.valid),
        pct(i.results[0], i.valid),
        pct(i.white_results[2], i.valid),
        pct(i.white_results[1], i.valid),
        pct(i.white_results[0], i.valid),
        pct(i.stm_white, i.valid)
    );
    let mut lo = 0;
    let mut s = String::new();
    for (b, &n) in SCORE_BINS.iter().zip(&i.score_bins) {
        s.push_str(&format!(" [{},{}) {:.1}%", lo, if *b == i32::MAX { "inf".to_string() } else { b.to_string() }, pct(n, i.valid)));
        lo = *b;
    }
    println!("  |score| histogram:{} | mean |score| {:.0} cp", s, i.score_abs_sum as f64 / i.valid.max(1) as f64);
    let hm: Vec<String> = i.halfmove_bins.iter().enumerate().map(|(k, &n)| format!("{}{} {:.1}%", k * 10, if k < 10 { "-" } else { "" }, pct(n, i.valid))).collect();
    println!("  halfmove clock: {}", hm.join(" "));
    let pc: Vec<String> = (2..=32).filter(|&k| i.pieces[k] > 0).map(|k| format!("{}:{:.1}%", k, pct(i.pieces[k], i.valid))).collect();
    println!("  piece count: {}", pc.join(" "));
    if i.ply_known > 0 {
        let names = ["<8", "<16", "<32", "<64", "<96", "<128", "<192", "<256", ">=256"];
        let pl: Vec<String> = names.iter().zip(&i.ply_bins).map(|(n, &c)| format!("{} {:.1}%", n, pct(c, i.ply_known))).collect();
        println!("  game ply ({} records): {}", i.ply_known, pl.join(" "));
    }
    println!("  duplicates: {:.2}% (hash sample of {} positions, {} distinct)", 100.0 * i.dup_rate(), i.sample, i.sample_distinct);
}

// ==========================================
// FILTER / MERGE / SHUFFLE
// ==========================================

/// Record filter used by `datafilter` and the trainer's load-time skip filters.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RecordFilter {
    pub(crate) score_cap: i32,
    pub(crate) min_hm: u8,
    pub(crate) max_hm: u8,
    pub(crate) min_pieces: u32,
    pub(crate) max_pieces: u32,
    pub(crate) skip_check: bool,
    /// Minimum game ply; records without a ply (v3) always pass.
    pub(crate) min_ply: u16,
}

impl Default for RecordFilter {
    fn default() -> Self {
        Self { score_cap: EVAL_MAX, min_hm: 0, max_hm: 100, min_pieces: 2, max_pieces: 32, skip_check: false, min_ply: 0 }
    }
}

impl RecordFilter {
    #[inline]
    pub(crate) fn accepts(&self, r: &PosRec) -> bool {
        let pieces = r.occ.count_ones();
        i32::from(r.score).abs() <= self.score_cap
            && (self.min_hm..=self.max_hm).contains(&r.halfmoves)
            && (self.min_pieces..=self.max_pieces).contains(&pieces)
            && (r.ply == PLY_UNKNOWN || r.ply >= self.min_ply)
            && (!self.skip_check || r.in_check() == Some(false))
    }

    /// Parses `key=value` options (unknown keys are returned for the caller to handle).
    pub(crate) fn parse_option(&mut self, k: &str, v: &str) -> Result<bool, String> {
        let n = || v.parse::<i64>().map_err(|_| format!("bad value '{}' for {}", v, k));
        match k {
            "score_cap" => self.score_cap = n()?.clamp(0, i64::from(EVAL_MAX)) as i32,
            "min_hm" => self.min_hm = n()?.clamp(0, 100) as u8,
            "max_hm" => self.max_hm = n()?.clamp(0, 100) as u8,
            "min_pieces" => self.min_pieces = n()?.clamp(2, 32) as u32,
            "max_pieces" => self.max_pieces = n()?.clamp(2, 32) as u32,
            "skip_check" | "no_check" => self.skip_check = n()? != 0,
            "min_ply" => self.min_ply = n()?.clamp(0, i64::from(u16::MAX - 1)) as u16,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct FilterStats {
    pub(crate) read: u64,
    pub(crate) invalid: u64,
    pub(crate) rejected: u64,
    /// C3: dropped by `max_eval_gap` (including positions that cannot be rebuilt to evaluate).
    pub(crate) gap_rejected: u64,
    pub(crate) duplicates: u64,
    pub(crate) written: u64,
}

/// Output version for a set of inputs: v4 when any input is v4 (v3 records get an unknown
/// ply), v3 otherwise.
pub(crate) fn merged_version(paths: &[PathBuf]) -> io::Result<u32> {
    let mut v = DATA_VERSION;
    for p in paths {
        v = v.max(SampleReader::open(p)?.format.out_version());
    }
    Ok(v)
}

// ==========================================
// DATACALIB: score -> result calibration (B2)
// ==========================================

/// Score-bin edges of the `datacalib` table (cp, side to move).
pub(crate) const CALIB_EDGES: [i32; 14] = [-1000, -600, -400, -250, -150, -75, -25, 25, 75, 150, 250, 400, 600, 1000];

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CalibBin {
    pub(crate) lo: i32,
    pub(crate) hi: i32,
    pub(crate) n: u64,
    /// Mean game result (side to move) of the bin.
    pub(crate) result: f64,
    /// Mean sigmoid(score / 400) and sigmoid(score / K) of the bin.
    pub(crate) pred_400: f64,
    pub(crate) pred_k: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Calibration {
    pub(crate) n: u64,
    /// The K minimising the mean squared error of sigmoid(score / K) against the game result:
    /// the `wdl_scale` of `train`.
    pub(crate) k: f64,
    pub(crate) mse_400: f64,
    pub(crate) mse_k: f64,
    pub(crate) bins: Vec<CalibBin>,
}

/// Mean (sigmoid(s / k) - r)^2, summed in fixed chunk order (deterministic).
pub(crate) fn calib_mse(pairs: &[(f32, f32)], k: f64) -> f64 {
    let parts: Vec<f64> = pairs
        .par_chunks(1 << 16)
        .map(|c| c.iter().map(|&(s, r)| (1.0 / (1.0 + (-f64::from(s) / k).exp()) - f64::from(r)).powi(2)).sum::<f64>())
        .collect();
    parts.iter().sum::<f64>() / pairs.len().max(1) as f64
}

/// Fits K on (score, result) pairs: a log-spaced scan of [20, 5000], then golden-section
/// refinement around the best grid point.
pub(crate) fn fit_wdl_scale(pairs: &[(f32, f32)]) -> f64 {
    if pairs.is_empty() {
        return f64::from(EVAL_SCALE);
    }
    let grid: Vec<f64> = (0..=64).map(|i| 20.0 * (5000.0f64 / 20.0).powf(f64::from(i) / 64.0)).collect();
    let best = (0..grid.len()).min_by(|&a, &b| calib_mse(pairs, grid[a]).total_cmp(&calib_mse(pairs, grid[b]))).unwrap_or(0);
    let (mut lo, mut hi) = (grid[best.saturating_sub(1)], grid[(best + 1).min(grid.len() - 1)]);
    let phi = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..60 {
        let (a, b) = (hi - phi * (hi - lo), lo + phi * (hi - lo));
        if calib_mse(pairs, a) <= calib_mse(pairs, b) {
            hi = b;
        } else {
            lo = a;
        }
    }
    (lo + hi) / 2.0
}

/// `datacalib <file...> [max=N] [filters]`: reads up to `max` accepted records with a score and
/// a result (|undamped score| < the filter's score cap, default 3000: decisive scores carry no
/// calibration information), fits K and tabulates mean result against score bins.
pub(crate) fn data_calib(paths: &[PathBuf], max: u64, filter: &RecordFilter) -> io::Result<Calibration> {
    let cap = filter.score_cap.min(3000);
    let mut pairs: Vec<(f32, f32)> = Vec::new();
    let mut chunk = Vec::new();
    'files: for p in paths {
        let mut r = SampleReader::open(p)?;
        while r.read_chunk(1 << 20, &mut chunk)? > 0 {
            for rec in chunk.drain(..) {
                if rec.target.is_finite() || !filter.accepts(&rec) {
                    continue;
                }
                let s = rec.undamped_score();
                if s.abs() >= cap {
                    continue;
                }
                pairs.push((s as f32, f32::from(rec.result) * 0.5));
                if pairs.len() as u64 >= max {
                    break 'files;
                }
            }
        }
    }
    let k = fit_wdl_scale(&pairs);
    let sig = |s: f32, k: f64| 1.0 / (1.0 + (-f64::from(s) / k).exp());
    let mut bins: Vec<CalibBin> = (0..=CALIB_EDGES.len())
        .map(|i| CalibBin { lo: if i == 0 { i32::MIN } else { CALIB_EDGES[i - 1] }, hi: CALIB_EDGES.get(i).copied().unwrap_or(i32::MAX), n: 0, result: 0.0, pred_400: 0.0, pred_k: 0.0 })
        .collect();
    for &(s, r) in &pairs {
        let b = &mut bins[CALIB_EDGES.partition_point(|&e| e <= s as i32)];
        b.n += 1;
        b.result += f64::from(r);
        b.pred_400 += sig(s, f64::from(EVAL_SCALE));
        b.pred_k += sig(s, k);
    }
    for b in &mut bins {
        let n = b.n.max(1) as f64;
        b.result /= n;
        b.pred_400 /= n;
        b.pred_k /= n;
    }
    Ok(Calibration { n: pairs.len() as u64, k, mse_400: calib_mse(&pairs, f64::from(EVAL_SCALE)), mse_k: calib_mse(&pairs, k), bins })
}

/// Prints a `data_calib` result: the fitted K, the MSE at K = 400 and at K, and the score-bin
/// table (`datacalib` command).
pub(crate) fn print_calibration(c: &Calibration) {
    println!(
        "datacalib | {} positions | fitted K {:.1} (train wdl_scale={:.0}) | MSE vs result: K=400 {:.6}, K={:.0} {:.6}",
        c.n, c.k, c.k, c.mse_400, c.k, c.mse_k
    );
    println!("  score bin (cp, stm)      positions   result   sigmoid(s/400)   sigmoid(s/K)");
    for b in &c.bins {
        let edge = |x: i32| if x == i32::MIN { "-inf".to_string() } else if x == i32::MAX { "inf".to_string() } else { x.to_string() };
        println!("  [{:>5}, {:>5})  {:>14}   {:>6.3}   {:>14.3}   {:>12.3}", edge(b.lo), edge(b.hi), b.n, b.result, b.pred_400, b.pred_k);
    }
}

/// Streams every input record through `keep` into `out` (written via `<out>.tmp` + rename).
pub(crate) fn stream_records(inputs: &[PathBuf], out: &Path, mut keep: impl FnMut(&PosRec) -> bool) -> io::Result<FilterStats> {
    stream_record_chunks(inputs, out, |chunk, mask| mask.extend(chunk.iter().map(&mut keep)))
}

/// `stream_records` with a whole-chunk decision: `keep(chunk, mask)` pushes one flag per record
/// of `chunk` (so a chunk can be judged in parallel), records are written in input order.
pub(crate) fn stream_record_chunks(inputs: &[PathBuf], out: &Path, mut keep: impl FnMut(&[PosRec], &mut Vec<bool>)) -> io::Result<FilterStats> {
    let ver = merged_version(inputs)?;
    let tmp = out.with_extension("tmp");
    let mut stats = FilterStats::default();
    {
        let mut w = DataWriter::create(&tmp, ver)?;
        let mut buf = Vec::with_capacity(1 << 22);
        let mut chunk = Vec::new();
        let mut mask = Vec::new();
        for p in inputs {
            let mut r = SampleReader::open(p)?;
            loop {
                chunk.clear();
                let n = r.read_chunk(1 << 20, &mut chunk)?;
                if n == 0 {
                    break;
                }
                stats.read += n as u64;
                stats.invalid += (n - chunk.len()) as u64;
                buf.clear();
                mask.clear();
                keep(&chunk, &mut mask);
                debug_assert_eq!(mask.len(), chunk.len());
                for (rec, _) in chunk.iter().zip(&mask).filter(|(_, &k)| k) {
                    rec.encode_as(ver, &mut buf);
                    stats.written += 1;
                }
                w.append(&buf)?;
            }
        }
        w.sync()?;
    }
    fs::rename(&tmp, out)?;
    Ok(stats)
}

/// C3: the eval-gap filter of `datafilter`: records whose stored search score and the static
/// eval of `eval` differ by more than `max_gap` cp are dropped (0 = off).
pub(crate) struct EvalGapFilter<'a> {
    pub(crate) max_gap: i32,
    pub(crate) eval: &'a Evaluator,
}

/// `datafilter <in> <out> [options]`: the record filters, then the optional eval-gap filter
/// (static evals of a chunk computed in parallel), then the duplicate table, in record order.
pub(crate) fn data_filter(input: &Path, out: &Path, f: &RecordFilter, dedup_mb: usize, gap: Option<&EvalGapFilter>) -> io::Result<FilterStats> {
    let dedup = DedupTable::new(dedup_mb);
    let (mut rejected, mut gap_rejected, mut dups) = (0u64, 0u64, 0u64);
    let mut gap_ok = Vec::new();
    let mut stats = stream_record_chunks(&[input.to_path_buf()], out, |chunk, mask| {
        gap_ok.clear();
        match gap.filter(|g| g.max_gap > 0) {
            Some(g) => chunk
                .par_iter()
                .map(|r| f.accepts(r) && r.to_board().is_some_and(|b| eval_gap_ok(i32::from(r.score), evaluate_static(&b, g.eval), g.max_gap)))
                .collect_into_vec(&mut gap_ok),
            None => gap_ok.resize(chunk.len(), true),
        }
        for (r, &ok) in chunk.iter().zip(&gap_ok) {
            mask.push(if !f.accepts(r) {
                rejected += 1;
                false
            } else if !ok {
                gap_rejected += 1;
                false
            } else if dedup.as_ref().is_some_and(|d| d.seen(r.split_hash())) {
                dups += 1;
                false
            } else {
                true
            });
        }
    })?;
    stats.rejected = rejected;
    stats.gap_rejected = gap_rejected;
    stats.duplicates = dups;
    Ok(stats)
}

/// `datamerge <in...> <out>`: concatenation in input order (invalid / torn records dropped).
pub(crate) fn data_merge(inputs: &[PathBuf], out: &Path) -> io::Result<FilterStats> {
    stream_records(inputs, out, |_| true)
}

/// `datashuffle <in...> <out> [mem=MB] [seed=N]`: external shuffle in bounded memory. Pass 1
/// deals every record to one of K temporary bucket files at random (K chosen so one bucket
/// fits in about half of `mem_mb`); pass 2 loads, shuffles and appends one bucket at a time.
/// The result is a uniformly random permutation (records of a bucket are uniform among
/// themselves and buckets are an unbiased random partition), reproducible for a given seed.
pub(crate) fn data_shuffle(inputs: &[PathBuf], out: &Path, mem_mb: usize, seed: u64) -> io::Result<FilterStats> {
    let ver = merged_version(inputs)?;
    let total: u64 = inputs.iter().map(|p| SampleReader::count(p)).sum();
    let bucket_records = ((mem_mb.max(1) as u64 * 1024 * 1024 / 2) / V3_RECORD as u64).max(1024);
    let k = total.div_ceil(bucket_records).clamp(1, 4096) as usize;
    let dir = out.parent().filter(|d| !d.as_os_str().is_empty()).map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let stem = out.file_name().map_or_else(|| "shuffle".to_string(), |n| n.to_string_lossy().to_string());
    let bucket_path = |i: usize| dir.join(format!("{}.shuf{}.tmp", stem, i));
    let mut rng = SeedRng(splitmix64(seed));
    let mut stats = FilterStats::default();
    {
        let mut buckets: Vec<BufWriter<File>> = (0..k).map(|i| File::create(bucket_path(i)).map(|f| BufWriter::with_capacity(64 << 10, f))).collect::<io::Result<_>>()?;
        let mut chunk = Vec::new();
        let mut enc = Vec::with_capacity(V3_RECORD);
        for p in inputs {
            let mut r = SampleReader::open(p)?;
            loop {
                chunk.clear();
                let n = r.read_chunk(1 << 20, &mut chunk)?;
                if n == 0 {
                    break;
                }
                stats.read += n as u64;
                stats.invalid += (n - chunk.len()) as u64;
                for rec in &chunk {
                    enc.clear();
                    rec.encode_as(ver, &mut enc);
                    buckets[rng.below(k as u64) as usize].write_all(&enc)?;
                }
            }
        }
        for b in &mut buckets {
            b.flush()?;
        }
    }
    let tmp = out.with_extension("tmp");
    {
        let mut w = DataWriter::create(&tmp, ver)?;
        for i in 0..k {
            let bytes = fs::read(bucket_path(i))?;
            let mut recs: Vec<[u8; V3_RECORD]> = bytes.as_chunks::<V3_RECORD>().0.to_vec();
            drop(bytes);
            rng.shuffle(&mut recs);
            let flat: Vec<u8> = recs.iter().flatten().copied().collect();
            w.append(&flat)?;
            stats.written += recs.len() as u64;
            fs::remove_file(bucket_path(i))?;
        }
        w.sync()?;
    }
    fs::rename(&tmp, out)?;
    Ok(stats)
}
