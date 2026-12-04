//! Self-play data generation: opening sources (large EPD books with seeded selection without
//! replacement, built-in ECO seeds, DFRC-style starts), diversification, adjudication
//! (including 50-move-correct Syzygy results), write-time filters with a bounded duplicate
//! table, and crash-safe, resumable, append-only output with a graceful `STOP` file.

use crate::*;

// ==========================================
// SELF-PLAY DATA GENERATION
// ==========================================

pub(crate) const MAX_GAME_PLIES: usize = 400;
// Defaults of the adjudication / opening / diversification options (T3; `DatagenConfig`).
pub(crate) const OPENING_MAX_ABS_SCORE: i32 = 300;
pub(crate) const WIN_ADJ_SCORE: i32 = 1000;
pub(crate) const WIN_ADJ_PLIES: u32 = 4;
pub(crate) const DRAW_ADJ_SCORE: i32 = 10;
pub(crate) const DRAW_ADJ_PLIES: u32 = 8;
pub(crate) const DRAW_ADJ_MIN_PLY: usize = 80;
/// Plies at the start of a game in which a near-best random move may replace the search move.
pub(crate) const DIVERSIFY_PLIES: usize = 8;
/// Probability (in %) of trying such a random move.
pub(crate) const DIVERSIFY_PCT: u32 = 20;
pub(crate) const DIVERSIFY_MARGIN: i32 = 40;
/// Name of the file whose presence stops `datagen` gracefully between games.
pub(crate) const STOP_FILE: &str = "STOP";

/// Built-in diverse opening seeds (ECO A00-E99 main lines, UCI notation) used when no EPD book
/// is given; each game adds random plies on top so lines never collapse.
pub(crate) const SEED_OPENINGS: [&str; 44] = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6",          // C70 Ruy Lopez
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5",          // C50 Italian
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4",          // C45 Scotch
    "e2e4 e7e5 g1f3 g8f6",                    // C42 Petrov
    "e2e4 e7e5 b1c3 g8f6",                    // C26 Vienna
    "e2e4 e7e5 f2f4 e5f4",                    // C33 King's Gambit
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6", // B90 Najdorf complex
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4",     // B32 Open Sicilian
    "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4",     // B40 Sicilian Taimanov/Kan
    "e2e4 c7c5 b1c3 b8c6 g2g3",               // B23 Closed Sicilian
    "e2e4 c7c5 c2c3 g8f6 e4e5",               // B22 Alapin
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6",          // C11 French Classical
    "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5",          // C02 French Advance
    "e2e4 e7e6 d2d4 d7d5 b1d2 c7c5",          // C07 French Tarrasch
    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5",          // B12 Caro-Kann Advance
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5", // B18 Caro-Kann Classical
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6",          // B07 Pirc
    "e2e4 g7g6 d2d4 f8g7 b1c3 d7d6",          // B06 Modern
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5",          // B01 Scandinavian
    "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6",          // B03 Alekhine
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5",     // D50 QGD
    "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3",     // D20 QGA
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3",     // D10 Slav
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6", // D43 Semi-Slav
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6", // E90 King's Indian
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5",          // D80 Grunfeld
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4",          // E20 Nimzo-Indian
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6",          // E12 Queen's Indian
    "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5",          // E01 Catalan
    "d2d4 g8f6 c2c4 c7c5 d4d5 b7b5",          // A57 Benko
    "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6",          // A60 Modern Benoni
    "d2d4 f7f5 g2g3 g8f6 f1g2 g7g6",          // A87 Dutch Leningrad
    "d2d4 g8f6 g1f3 e7e6 c1g5",               // A46 Torre
    "d2d4 d7d5 g1f3 g8f6 c1f4",               // D02 London
    "d2d4 g8f6 c2c4 e7e5 d4e5 f6g4",          // A51 Budapest
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6",          // A29 English Four Knights
    "c2c4 c7c5 g1f3 g8f6 b1c3 b8c6",          // A34 Symmetrical English
    "c2c4 g8f6 b1c3 e7e6 e2e4",               // A18 Mikenas
    "g1f3 d7d5 g2g3 g8f6 f1g2 c7c6",          // A06 Reti
    "g1f3 g8f6 c2c4 b7b6 g2g3 c8b7",          // A15 Reti / English hybrid
    "f2f4 d7d5 g1f3 g8f6 e2e3",               // A03 Bird
    "b2b3 e7e5 c1b2 b8c6",                    // A01 Nimzo-Larsen
    "e2e4 e7e5 g1f3 d7d6 d2d4",               // C41 Philidor
    "e2e4 b8c6 d2d4 d7d5",                    // B00 Nimzowitsch Defence
];

/// Plays a seed line from the start position; illegal lines (never expected) yield None.
pub(crate) fn seed_opening(i: usize) -> Option<Board> {
    let mut b = Board::startpos();
    for mv in SEED_OPENINGS[i % SEED_OPENINGS.len()].split_whitespace() {
        let m = b.parse_uci(mv)?;
        b.make_move(m);
    }
    Some(b)
}

// ---------------------------------------------------------------------------------------
// Opening sources
// ---------------------------------------------------------------------------------------

/// Seeded bijection on [0, n) (4-round Feistel network on the smallest even bit width that
/// covers n, with cycle walking): game i of a run gets opening `perm_index(i % n, n, key)`, so
/// every opening is used once before any is repeated, in an order fixed by the seed.
pub(crate) fn perm_index(i: u64, n: u64, key: u64) -> u64 {
    debug_assert!(i < n);
    let bits = 64 - (n - 1).max(1).leading_zeros();
    let h = bits.div_ceil(2);
    let mask = (1u64 << h) - 1;
    let mut x = i;
    loop {
        let (mut l, mut r) = (x >> h, x & mask);
        for round in 0..4u64 {
            let f = splitmix64(r ^ key ^ (round << 56)) & mask;
            (l, r) = (r, l ^ f);
        }
        x = (l << h) | r;
        if x < n {
            return x;
        }
    }
}

/// Random access to a (possibly huge) EPD book without loading it: one pass records the byte
/// offset of every opening line (4 bytes per line: a u32 offset relative to a u64 base per
/// block of 65 536 lines); lines are read on demand with one seek each.
pub(crate) struct EpdBook {
    pub(crate) path: PathBuf,
    pub(crate) block_base: Vec<u64>,
    pub(crate) rel: Vec<u32>,
}

pub(crate) const EPD_BLOCK: usize = 1 << 16;

impl EpdBook {
    pub(crate) fn open(path: &Path) -> io::Result<Self> {
        let mut f = BufReader::with_capacity(8 << 20, File::open(path)?);
        let (mut block_base, mut rel) = (Vec::new(), Vec::new());
        let mut line = Vec::with_capacity(256);
        let mut pos = 0u64;
        loop {
            line.clear();
            let n = f.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            let t = line.iter().position(|c| !c.is_ascii_whitespace());
            if let Some(first) = t.map(|i| line[i]) {
                if first != b'#' && first != b';' {
                    if rel.len().is_multiple_of(EPD_BLOCK) {
                        block_base.push(pos);
                    }
                    let base = *block_base.last().unwrap_or(&0);
                    let off = u32::try_from(pos - base).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "EPD block over 4 GB"))?;
                    rel.push(off);
                }
            }
            pos += n as u64;
        }
        Ok(Self { path: path.to_path_buf(), block_base, rel })
    }

    pub(crate) fn len(&self) -> u64 {
        self.rel.len() as u64
    }

    /// Line `i` (0-based among opening lines) read through `file`.
    pub(crate) fn line(&self, file: &mut File, i: u64) -> Option<String> {
        let i = usize::try_from(i).ok()?;
        let off = self.block_base[i / EPD_BLOCK] + u64::from(*self.rel.get(i)?);
        file.seek(io::SeekFrom::Start(off)).ok()?;
        let mut buf = Vec::with_capacity(160);
        BufReader::with_capacity(512, &mut *file).read_until(b'\n', &mut buf).ok()?;
        Some(String::from_utf8_lossy(&buf).trim().to_string())
    }

    /// The position of an EPD / FEN line (operations after ';' and extra fields ignored).
    pub(crate) fn parse_line(t: &str) -> Option<Board> {
        let fields: Vec<&str> = t.split(';').next()?.split_whitespace().collect();
        let fen6 = fields.iter().take(6).copied().collect::<Vec<_>>().join(" ");
        board_from_fen_checked(&fen6).or_else(|| {
            let fen4 = fields.iter().take(4).copied().collect::<Vec<_>>().join(" ");
            board_from_fen_checked(&format!("{} 0 1", fen4))
        })
    }
}

/// One DFRC-style back rank (Chess960 rules: bishops on opposite colours, king between the
/// rooks) as six-role codes for files a-h.
pub(crate) fn chess960_rank(rng: &mut SeedRng) -> [usize; 8] {
    let mut rank = [usize::MAX; 8];
    rank[2 * rng.below(4) as usize] = BISHOP; // dark square (a1 is dark)
    rank[2 * rng.below(4) as usize + 1] = BISHOP;
    let mut place = |rng: &mut SeedRng, role: usize| {
        let free: Vec<usize> = (0..8).filter(|&f| rank[f] == usize::MAX).collect();
        rank[free[rng.below(free.len() as u64) as usize]] = role;
    };
    place(rng, QUEEN);
    place(rng, KNIGHT);
    place(rng, KNIGHT);
    // The three remaining files take rook, king, rook in order: the king stands between.
    let free: Vec<usize> = (0..8).filter(|&f| rank[f] == usize::MAX).collect();
    for (f, role) in free.into_iter().zip([ROOK, KING, ROOK]) {
        rank[f] = role;
    }
    rank
}

/// A double-Fischer-random start position (independent back ranks for both sides) with all four
/// Chess960 castling rights.
pub(crate) fn dfrc_start(rng: &mut SeedRng) -> Board {
    let (w, b) = (chess960_rank(rng), chess960_rank(rng));
    let row = |r: &[usize; 8], upper: bool| -> String {
        r.iter().map(|&role| {
            let c = b"pnbrqk"[role] as char;
            if upper { c.to_ascii_uppercase() } else { c }
        }).collect()
    };
    // Castling rights on both rooks of both sides, as Shredder-FEN file letters.
    let rook_files = |r: &[usize; 8], upper: bool| -> String {
        (0..8).filter(|&f| r[f] == ROOK).map(|f| {
            let c = (b'a' + f as u8) as char;
            if upper { c.to_ascii_uppercase() } else { c }
        }).collect()
    };
    let fen = format!("{}/pppppppp/8/8/8/8/PPPPPPPP/{} w {}{} - 0 1", row(&b, false), row(&w, true), rook_files(&w, true), rook_files(&b, false));
    let mut board = Board::from_fen(&fen).expect("DFRC start positions are legal");
    board.chess960 = true;
    board
}

pub(crate) enum OpeningSource {
    Epd(EpdBook),
    Builtin,
}

// ---------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DatagenConfig {
    pub(crate) games: usize,
    pub(crate) soft_nodes: u64,
    pub(crate) hard_nodes: u64,
    pub(crate) threads: usize,
    pub(crate) save_txt: bool,
    /// Output file (default: the next free `training_data_genN.bin`).
    pub(crate) out: Option<PathBuf>,
    /// Append to `out` (or to the newest generation file) instead of starting a new file.
    pub(crate) resume: bool,
    /// Complete games reach the file (and the disk) at least this often.
    pub(crate) flush_secs: u64,
    pub(crate) hash_mb: usize,
    /// EPD opening book (default `openings.epd` when present, else the built-in seeds).
    pub(crate) book: Option<PathBuf>,
    pub(crate) seed: Option<u64>,
    /// Random plies on top of every opening; `None` keeps the source defaults (EPD 0-2, ECO seed
    /// 2-5, start position 8-10).
    pub(crate) rplies: Option<(usize, usize)>,
    /// Percentage of games started from a DFRC position (Chess960 castling rights).
    pub(crate) dfrc_pct: u32,
    /// Positions before this game ply are not written.
    pub(crate) min_ply: usize,
    /// Positions whose |search score| exceeds this are not written.
    pub(crate) score_cap: i32,
    /// Duplicate table size in MB (8 bytes per entry, lossy); 0 disables write-time dedup.
    pub(crate) dedup_mb: usize,
    /// Output data version: 3 (default) or 4 (adds the game ply).
    pub(crate) format: u32,
    pub(crate) stop_file: PathBuf,
    /// Win adjudication: |white score| >= `adj_win` for `adj_win_plies` consecutive plies (0
    /// plies: never).
    pub(crate) adj_win: i32,
    pub(crate) adj_win_plies: u32,
    /// Draw adjudication from game ply `adj_draw_ply` on: |score| <= `adj_draw` for
    /// `adj_draw_plies` consecutive plies (0 plies: never).
    pub(crate) adj_draw: i32,
    pub(crate) adj_draw_plies: u32,
    pub(crate) adj_draw_ply: usize,
    /// Balanced-opening filter: a game starts only if |probe score| <= `open_max`.
    pub(crate) open_max: i32,
    /// Early-game diversification: in the first `div_plies` plies, with probability `div_pct` %,
    /// a random move costing at most `div_margin` cp in a verification search replaces the
    /// search move.
    pub(crate) div_plies: usize,
    pub(crate) div_pct: u32,
    pub(crate) div_margin: i32,
    /// C3: positions whose search score and static eval differ by more than this are not
    /// written (tactical positions the static eval cannot see); 0 = off (6.7).
    pub(crate) max_eval_gap: i32,
}

impl DatagenConfig {
    pub(crate) fn new(games: usize, soft_nodes: u64, threads: usize) -> Self {
        Self {
            games,
            soft_nodes: soft_nodes.max(1),
            hard_nodes: soft_nodes.max(1) * 4,
            threads: threads.max(1),
            save_txt: false,
            out: None,
            resume: false,
            flush_secs: 30,
            hash_mb: DATAGEN_TT_MB,
            book: None,
            seed: None,
            rplies: None,
            dfrc_pct: 0,
            min_ply: 0,
            score_cap: 3000,
            dedup_mb: 64,
            format: DATA_VERSION,
            stop_file: PathBuf::from(STOP_FILE),
            adj_win: WIN_ADJ_SCORE,
            adj_win_plies: WIN_ADJ_PLIES,
            adj_draw: DRAW_ADJ_SCORE,
            adj_draw_plies: DRAW_ADJ_PLIES,
            adj_draw_ply: DRAW_ADJ_MIN_PLY,
            open_max: OPENING_MAX_ABS_SCORE,
            div_plies: DIVERSIFY_PLIES,
            div_pct: DIVERSIFY_PCT,
            div_margin: DIVERSIFY_MARGIN,
            max_eval_gap: 0,
        }
    }

    /// One-line description of the adjudication / opening / diversification settings.
    pub(crate) fn adjudication_summary(&self) -> String {
        let win = if self.adj_win_plies > 0 { format!("win {} cp x{}", self.adj_win, self.adj_win_plies) } else { "win off".to_string() };
        let draw = if self.adj_draw_plies > 0 { format!("draw {} cp x{} from ply {}", self.adj_draw, self.adj_draw_plies, self.adj_draw_ply) } else { "draw off".to_string() };
        format!("adjudication {} / {} | open_max {} | diversify {} % in {} plies within {} cp", win, draw, self.open_max, self.div_pct, self.div_plies, self.div_margin)
    }

    /// `datagen <games> <soft_nodes> [threads] [key=value ...] [resume]`; see TESTING.md.
    pub(crate) fn parse(tokens: &[&str], default_threads: usize) -> Result<Self, String> {
        let num = |i: usize| tokens.get(i).filter(|t| !t.contains('=') && **t != "resume");
        let games = num(1).map_or(Ok(1000), |s| s.parse().map_err(|_| format!("bad game count '{}'", s)))?;
        let soft: u64 = num(2).map_or(Ok(5000), |s| s.parse().map_err(|_| format!("bad node count '{}'", s)))?;
        let threads = num(3).map_or(Ok(default_threads), |s| s.parse().map_err(|_| format!("bad thread count '{}'", s)))?;
        let mut c = Self::new(games, soft, threads);
        for t in tokens.iter().skip(1) {
            if *t == "resume" {
                c.resume = true;
                continue;
            }
            let Some((k, v)) = t.split_once('=') else { continue };
            let n = || v.parse::<u64>().map_err(|_| format!("bad value '{}' for {}", v, k));
            match k {
                "out" => c.out = Some(PathBuf::from(v)),
                "hard" => c.hard_nodes = n()?.max(c.soft_nodes),
                "flush" => c.flush_secs = n()?.max(1),
                "hash" => c.hash_mb = n()?.clamp(1, 4096) as usize,
                "book" => c.book = Some(PathBuf::from(v)),
                "seed" => c.seed = Some(n()?),
                "rplies" => {
                    let (lo, hi) = v.split_once('-').unwrap_or((v, v));
                    let p = |s: &str| s.parse::<usize>().map_err(|_| format!("bad rplies '{}'", v));
                    let (lo, hi) = (p(lo)?, p(hi)?);
                    if lo > hi || hi > 40 {
                        return Err(format!("rplies '{}' must be lo-hi with lo <= hi <= 40", v));
                    }
                    c.rplies = Some((lo, hi));
                }
                "dfrc" => c.dfrc_pct = n()?.min(100) as u32,
                "min_ply" => c.min_ply = n()? as usize,
                "score_cap" => c.score_cap = n()?.clamp(1, EVAL_MAX as u64) as i32,
                "dedup" => c.dedup_mb = n()?.min(65_536) as usize,
                "adj" => match v {
                    "off" | "0" => (c.adj_win_plies, c.adj_draw_plies) = (0, 0),
                    "on" | "1" => (c.adj_win_plies, c.adj_draw_plies) = (WIN_ADJ_PLIES, DRAW_ADJ_PLIES),
                    _ => return Err(format!("adj '{}' must be on or off", v)),
                },
                "adj_win" => c.adj_win = n()?.clamp(1, EVAL_MAX as u64) as i32,
                "adj_win_plies" => c.adj_win_plies = n()?.min(400) as u32,
                "adj_draw" => c.adj_draw = n()?.min(EVAL_MAX as u64) as i32,
                "adj_draw_plies" => c.adj_draw_plies = n()?.min(400) as u32,
                "adj_draw_ply" => c.adj_draw_ply = n()?.min(MAX_GAME_PLIES as u64) as usize,
                "open_max" => c.open_max = n()?.min(EVAL_MAX as u64) as i32,
                "div_plies" => c.div_plies = n()?.min(MAX_GAME_PLIES as u64) as usize,
                "div_pct" => c.div_pct = n()?.min(100) as u32,
                "div_margin" => c.div_margin = n()?.min(EVAL_MAX as u64) as i32,
                "max_eval_gap" => c.max_eval_gap = parse_eval_gap(v)?,
                "format" => {
                    c.format = match v {
                        "v3" | "3" => DATA_VERSION,
                        "v4" | "4" => DATA_VERSION_V4,
                        _ => return Err(format!("format '{}' must be v3 or v4", v)),
                    }
                }
                _ => return Err(format!("unknown datagen option '{}'", k)),
            }
        }
        Ok(c)
    }
}

// ---------------------------------------------------------------------------------------
// Playing one game
// ---------------------------------------------------------------------------------------

/// One searched position of a game, before the write-time filters.
#[derive(Clone, Copy)]
pub(crate) struct Candidate {
    pub(crate) board: Board,
    pub(crate) score: i32,
    pub(crate) best: Mv,
    pub(crate) ply: usize,
    pub(crate) in_check: bool,
    /// Static eval of `board` (side to move), computed only while `max_eval_gap` is on.
    pub(crate) static_eval: i32,
}

/// C3: `max_eval_gap=<cp>` (datagen / datafilter): 0 = off, else the largest accepted
/// |search score - static eval|.
pub(crate) fn parse_eval_gap(v: &str) -> Result<i32, String> {
    match v.parse::<i64>() {
        Ok(x) if x >= 0 => Ok(x.min(i64::from(EVAL_MAX)) as i32),
        Ok(_) => Err(format!("max_eval_gap={} must be >= 0 (0 = off)", v)),
        Err(_) => Err(format!("bad value '{}' for max_eval_gap", v)),
    }
}

/// C3: the search score and the static eval agree within `max_gap` (always true when 0).
#[inline]
pub(crate) fn eval_gap_ok(score: i32, static_eval: i32, max_gap: i32) -> bool {
    max_gap == 0 || (score - static_eval).abs() <= max_gap
}

pub(crate) struct GameRecord {
    pub(crate) candidates: Vec<Candidate>,
    pub(crate) white_result: f32,
    pub(crate) plies: usize,
    pub(crate) reason: &'static str,
}

pub(crate) fn is_threefold(hashes: &[u64], halfmoves: u16) -> bool {
    let Some(&cur) = hashes.last() else {
        return false;
    };
    let last = hashes.len() - 1;
    let lo = last.saturating_sub(halfmoves as usize);
    let mut count = 1;
    let mut i = last;
    while i >= lo + 2 {
        i -= 2;
        if hashes[i] == cur {
            count += 1;
            if count >= 3 {
                return true;
            }
        }
    }
    false
}

pub(crate) fn datagen_search(sh: &SharedState, ctx: &mut SearchContext, pos: &Board, hashes: &[u64], soft: u64, hard: u64) -> ThreadResult {
    sh.signals.stop.store(false, Ordering::Relaxed);
    sh.nodes.store(0, Ordering::Relaxed);
    let limits = SearchLimits::nodes(soft, hard);
    let allowed = pos.gen_legal().as_slice().to_vec();
    Searcher::new(sh, ctx, &limits, 0).iterate(pos, hashes, &allowed)
}

/// Everything a worker needs to pick openings.
pub(crate) struct OpeningPicker<'a> {
    pub(crate) source: &'a OpeningSource,
    pub(crate) file: Option<File>,
    pub(crate) counter: &'a AtomicU64,
    pub(crate) seed: u64,
}

impl OpeningPicker<'_> {
    /// The next opening (+ the number of random plies to add) for a game using `rng`.
    pub(crate) fn next(&mut self, rng: &mut SeedRng, cfg: &DatagenConfig) -> (Board, usize) {
        let rp = |rng: &mut SeedRng, lo: usize, hi: usize| {
            let (lo, hi) = cfg.rplies.unwrap_or((lo, hi));
            lo + rng.below((hi - lo + 1) as u64) as usize
        };
        if cfg.dfrc_pct > 0 && rng.below(100) < u64::from(cfg.dfrc_pct) {
            return (dfrc_start(rng), rp(rng, 2, 4));
        }
        match (self.source, self.file.as_mut()) {
            (OpeningSource::Epd(book), Some(file)) if book.len() > 0 => {
                for _ in 0..16 {
                    let k = self.counter.fetch_add(1, Ordering::Relaxed);
                    let n = book.len();
                    let idx = perm_index(k % n, n, self.seed ^ splitmix64(k / n));
                    if let Some(b) = book.line(file, idx).as_deref().and_then(EpdBook::parse_line) {
                        return (b, rp(rng, 0, 2));
                    }
                }
                (Board::startpos(), rp(rng, 8, 10))
            }
            _ => {
                if rng.below(2) == 0 {
                    if let Some(b) = seed_opening(rng.below(SEED_OPENINGS.len() as u64) as usize) {
                        return (b, rp(rng, 2, 5));
                    }
                }
                (Board::startpos(), rp(rng, 8, 10))
            }
        }
    }
}

/// One adjudication step (T3) after the search at game ply `ply`: a win once |white score| >=
/// `adj_win` for `adj_win_plies` consecutive plies, a draw once |white score| <= `adj_draw` for
/// `adj_draw_plies` consecutive plies from ply `adj_draw_ply` on; 0 plies disable a rule. Returns
/// the white result and the reason.
pub(crate) fn adjudicate(cfg: &DatagenConfig, white_score: i32, ply: usize, win_run: &mut u32, draw_run: &mut u32) -> Option<(f32, &'static str)> {
    if cfg.adj_win_plies > 0 {
        if white_score.abs() >= cfg.adj_win {
            *win_run += 1;
            if *win_run >= cfg.adj_win_plies {
                return Some(if white_score > 0 { (1.0, "white wins (adj)") } else { (0.0, "black wins (adj)") });
            }
        } else {
            *win_run = 0;
        }
    }
    if cfg.adj_draw_plies > 0 {
        if ply >= cfg.adj_draw_ply && white_score.abs() <= cfg.adj_draw {
            *draw_run += 1;
            if *draw_run >= cfg.adj_draw_plies {
                return Some((0.5, "draw (adj)"));
            }
        } else {
            *draw_run = 0;
        }
    }
    None
}

pub(crate) fn play_selfplay_game(sh: &SharedState, ctx: &mut SearchContext, picker: &mut OpeningPicker, rng: &mut SeedRng, cfg: &DatagenConfig) -> Option<GameRecord> {
    for _attempt in 0..64 {
        let (mut pos, random_plies) = picker.next(rng, cfg);
        let mut ok = true;
        for _ in 0..random_plies {
            let legal = pos.gen_legal();
            if legal.len == 0 {
                ok = false;
                break;
            }
            pos.make_move(legal.mv[rng.below(legal.len as u64) as usize]);
        }
        if !ok || !pos.has_legal_move() || pos.insufficient_material() {
            continue;
        }
        sh.tt.new_search();
        ctx.age_histories();
        let mut hashes = vec![pos.h.key];
        let probe = datagen_search(sh, ctx, &pos, &hashes, cfg.soft_nodes / 2, cfg.hard_nodes / 2);
        if probe.best.is_none() || probe.score.abs() > cfg.open_max {
            continue; // balanced-opening filter
        }

        let mut candidates: Vec<Candidate> = Vec::with_capacity(160);
        let (mut win_run, mut draw_run, mut ply) = (0u32, 0u32, 0usize);
        let (white_result, reason): (f32, &'static str) = loop {
            if !pos.has_legal_move() {
                break if pos.in_check() {
                    if pos.stm == WHITE { (0.0, "black mates") } else { (1.0, "white mates") }
                } else {
                    (0.5, "stalemate")
                };
            }
            if pos.insufficient_material() {
                break (0.5, "insufficient");
            }
            if pos.halfmoves >= 100 {
                break (0.5, "50-move");
            }
            if is_threefold(&hashes, pos.halfmoves) {
                break (0.5, "3-fold");
            }
            if ply >= MAX_GAME_PLIES {
                break (0.5, "max plies");
            }
            // Tablebase adjudication with the result that holds under the 50-move rule from
            // the actual clock, so every recorded position carries a WDL-consistent result.
            if let Some(stm_res) = sh.syzygy.as_ref().and_then(|sz| sz.result_50(&pos)) {
                let w = if pos.stm == WHITE { stm_res } else { -stm_res };
                break (0.5 + 0.5 * w as f32, "syzygy");
            }
            // +-25% node variance per move decorrelates games that reach the same position.
            let jitter = 0.75 + 0.5 * (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            let soft = ((cfg.soft_nodes as f64 * jitter) as u64).max(1);
            let r = datagen_search(sh, ctx, &pos, &hashes, soft, cfg.hard_nodes.max(soft));
            let Some(mut best) = r.best else {
                break (0.5, "no move");
            };
            let score = r.score;
            let static_eval = if cfg.max_eval_gap > 0 { evaluate_static(&pos, &sh.eval) } else { 0 };
            candidates.push(Candidate { board: pos, score, best, ply, in_check: pos.in_check(), static_eval });
            let white_score = if pos.stm == WHITE { score } else { -score };
            if let Some(r) = adjudicate(cfg, white_score, ply, &mut win_run, &mut draw_run) {
                break r;
            }
            // Early-game diversification: occasionally play a random legal move instead, if a
            // short verification search shows it costs at most `div_margin`.
            if ply < cfg.div_plies && score.abs() < 500 && (rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64) < f64::from(cfg.div_pct) / 100.0 {
                let legal = pos.gen_legal();
                let alt = legal.mv[rng.below(legal.len as u64) as usize];
                if alt != best {
                    let mut child = pos;
                    child.make_move(alt);
                    let mut ch = hashes.clone();
                    ch.push(child.h.key);
                    let v = datagen_search(sh, ctx, &child, &ch, cfg.soft_nodes / 4 + 1, cfg.hard_nodes / 4 + 1);
                    if v.best.is_some() && -v.score >= score - cfg.div_margin {
                        best = alt;
                    }
                }
            }
            pos.make_move(best);
            hashes.push(pos.h.key);
            ply += 1;
        };
        return Some(GameRecord { candidates, white_result, plies: ply, reason });
    }
    None
}

// ---------------------------------------------------------------------------------------
// Write-time filters, duplicate table, counters
// ---------------------------------------------------------------------------------------

/// Lossy, lock-free duplicate filter: a direct-mapped table of 64-bit position hashes. A hit
/// is always a true duplicate (up to 64-bit hash collisions); evicted entries can let a repeat
/// through, so memory stays bounded however long the run is.
pub(crate) struct DedupTable {
    pub(crate) slots: Vec<AtomicU64>,
}

impl DedupTable {
    pub(crate) fn new(mb: usize) -> Option<Self> {
        if mb == 0 {
            return None;
        }
        let n = (mb * 1024 * 1024 / 8).next_power_of_two() / 2;
        Some(Self { slots: (0..n.max(1024)).map(|_| AtomicU64::new(0)).collect() })
    }

    /// Records `h` and reports whether it was already present.
    #[inline]
    pub(crate) fn seen(&self, h: u64) -> bool {
        let h = h | 1; // 0 marks an empty slot
        let slot = &self.slots[(h >> 17) as usize & (self.slots.len() - 1)];
        slot.swap(h, Ordering::Relaxed) == h
    }
}

#[derive(Default)]
pub(crate) struct DatagenCounters {
    pub(crate) games: AtomicU64,
    pub(crate) searched: AtomicU64,
    pub(crate) written: AtomicU64,
    pub(crate) skip_check: AtomicU64,
    pub(crate) skip_noisy: AtomicU64,
    pub(crate) skip_mate: AtomicU64,
    pub(crate) skip_cap: AtomicU64,
    pub(crate) skip_ply: AtomicU64,
    pub(crate) skip_dup: AtomicU64,
    /// C3: dropped by `max_eval_gap`.
    pub(crate) skip_gap: AtomicU64,
    pub(crate) wdl: [AtomicU64; 3],
}

/// Applies the write-time filters to one game's positions and encodes the survivors.
pub(crate) fn filter_game(game: &GameRecord, cfg: &DatagenConfig, dedup: Option<&DedupTable>, c: &DatagenCounters, out: &mut Vec<u8>, txt: &mut Vec<String>) {
    for cand in &game.candidates {
        c.searched.fetch_add(1, Ordering::Relaxed);
        let skip = if cand.in_check {
            &c.skip_check
        } else if cand.best.is_capture() || cand.best.promo().is_some() {
            &c.skip_noisy
        } else if cand.score.abs() >= TB_WIN_IN_MAX {
            &c.skip_mate
        } else if cand.score.abs() > cfg.score_cap {
            &c.skip_cap
        } else if !eval_gap_ok(cand.score, cand.static_eval, cfg.max_eval_gap) {
            &c.skip_gap
        } else if cand.ply < cfg.min_ply {
            &c.skip_ply
        } else {
            let stm_result = if cand.board.stm == WHITE { game.white_result } else { 1.0 - game.white_result };
            let mut rec = PosRec::from_board(&cand.board, cand.score, stm_result);
            rec.ply = cand.ply.min(PLY_UNKNOWN as usize - 1) as u16;
            if dedup.is_some_and(|d| d.seen(rec.split_hash())) {
                &c.skip_dup
            } else {
                rec.encode_as(cfg.format, out);
                if cfg.save_txt {
                    let ws = if cand.board.stm == WHITE { cand.score } else { -cand.score };
                    txt.push(format!("{} | {} | {:.1}", cand.board.to_fen(), ws, game.white_result));
                }
                c.written.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        };
        skip.fetch_add(1, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------------------
// Output: crash-safe shared writer
// ---------------------------------------------------------------------------------------

pub(crate) fn next_datagen_base() -> String {
    (1usize..)
        .map(|i| format!("training_data_gen{}", i))
        .find(|base| {
            ![format!("{}.bin", base), format!("{}.txt", base), format!("{}.txt.bin", base)]
                .iter()
                .any(|p| fs::metadata(p).map(|m| m.len() > 0).unwrap_or(false))
        })
        .expect("unbounded range")
}

/// The newest existing `training_data_genN.bin` (for `resume` without `out=`).
pub(crate) fn last_datagen_file() -> Option<PathBuf> {
    (1usize..).map(|i| PathBuf::from(format!("training_data_gen{}.bin", i))).take_while(|p| p.exists()).last()
}

pub(crate) struct WriterState {
    pub(crate) data: DataWriter,
    pub(crate) pending: Vec<u8>,
    pub(crate) txt: Option<BufWriter<File>>,
    pub(crate) last_sync: Instant,
}

impl WriterState {
    /// Moves the pending complete games into the file; with `sync`, also to the disk.
    pub(crate) fn flush(&mut self, sync: bool) -> io::Result<()> {
        if !self.pending.is_empty() {
            self.data.append(&self.pending)?;
            self.pending.clear();
        }
        if let Some(t) = self.txt.as_mut() {
            t.flush()?;
        }
        if sync {
            self.data.sync()?;
            self.last_sync = Instant::now();
        }
        Ok(())
    }
}

pub(crate) const PENDING_FLUSH_BYTES: usize = 1 << 20;

#[derive(Debug, Default)]
pub(crate) struct DatagenSummary {
    pub(crate) path: PathBuf,
    pub(crate) games: u64,
    pub(crate) written: u64,
    pub(crate) records_in_file: u64,
    pub(crate) stopped: bool,
}

pub(crate) fn run_datagen(cfg: DatagenConfig, eval: &Evaluator, syzygy: Option<Syzygy>) -> Option<DatagenSummary> {
    if cfg.stop_file.exists() {
        println!("[DATAGEN] {} exists in the working directory — remove it to start", cfg.stop_file.display());
        return None;
    }
    let path = match (&cfg.out, cfg.resume) {
        (Some(p), _) => p.clone(),
        (None, true) => last_datagen_file().unwrap_or_else(|| PathBuf::from(format!("{}.bin", next_datagen_base()))),
        (None, false) => PathBuf::from(format!("{}.bin", next_datagen_base())),
    };
    let data = if cfg.resume && path.exists() {
        DataWriter::open_append(&path)
    } else {
        DataWriter::create(&path, cfg.format)
    };
    let data = match data {
        Ok(d) => d,
        Err(e) => {
            println!("[DATAGEN] cannot open {}: {}", path.display(), e);
            return None;
        }
    };
    if data.version != cfg.format {
        println!("[DATAGEN] {} is data v{}; appending in that format", path.display(), data.version);
    }
    let cfg = DatagenConfig { format: data.version, ..cfg };
    let existing = data.records;
    let dedup = DedupTable::new(cfg.dedup_mb);
    if let (Some(d), true) = (&dedup, existing > 0) {
        // Resume: re-seed the duplicate table with what the file already holds.
        if let Ok(mut r) = SampleReader::open(&path) {
            let mut chunk = Vec::new();
            while r.read_chunk(1 << 20, &mut chunk).unwrap_or(0) > 0 {
                chunk.par_iter().for_each(|rec| {
                    d.seen(rec.split_hash());
                });
                chunk.clear();
            }
        }
    }
    let txt = if cfg.save_txt {
        let txt_path = path.with_extension("txt");
        OpenOptions::new().create(true).append(true).open(&txt_path).ok().map(|f| BufWriter::with_capacity(4 << 20, f))
    } else {
        None
    };
    let book_path = cfg.book.clone().or_else(|| Path::new("openings.epd").exists().then(|| PathBuf::from("openings.epd")));
    let source = match &book_path {
        Some(p) => match EpdBook::open(p) {
            Ok(b) if b.len() > 0 => OpeningSource::Epd(b),
            Ok(_) => {
                println!("[DATAGEN] {} has no opening lines; using the built-in seeds", p.display());
                OpeningSource::Builtin
            }
            Err(e) => {
                println!("[DATAGEN] cannot read {}: {}; using the built-in seeds", p.display(), e);
                OpeningSource::Builtin
            }
        },
        None => OpeningSource::Builtin,
    };
    let seed = cfg.seed.unwrap_or_else(|| SeedRng::from_time().next_u64());
    let writer = Mutex::new(WriterState { data, pending: Vec::with_capacity(2 * PENDING_FLUSH_BYTES), txt, last_sync: Instant::now() });
    println!(
        "[DATAGEN] {} games | {} threads | {} soft / {} hard nodes | hash {} MB/thread | eval {} | openings: {} | dfrc {}% | syzygy: {} | filters: score_cap {} min_ply {} dedup {}{} | data v{} -> {} ({}) | seed {}",
        cfg.games,
        cfg.threads,
        cfg.soft_nodes,
        cfg.hard_nodes,
        cfg.hash_mb,
        eval.name(),
        match &source {
            OpeningSource::Epd(b) => format!("{} ({} lines, {} random plies)", b.path.display(), b.len(), cfg.rplies.map_or("0-2".to_string(), |(a, b)| format!("{}-{}", a, b))),
            OpeningSource::Builtin => format!("{} ECO seeds / startpos + random plies", SEED_OPENINGS.len()),
        },
        cfg.dfrc_pct,
        syzygy.as_ref().map_or("off".to_string(), |s| format!("{}-man", s.max_pieces)),
        cfg.score_cap,
        cfg.min_ply,
        if cfg.dedup_mb > 0 { format!("{} MB", cfg.dedup_mb) } else { "off".to_string() },
        if cfg.max_eval_gap > 0 { format!(" max_eval_gap {}", cfg.max_eval_gap) } else { String::new() },
        cfg.format,
        path.display(),
        if existing > 0 { format!("resuming after {} records", existing) } else { "new file".to_string() },
        seed
    );
    println!("[DATAGEN] {}", cfg.adjudication_summary());
    let _ = io::stdout().flush();

    let start = Instant::now();
    let next_game = AtomicUsize::new(0);
    let opening_counter = AtomicU64::new(0);
    let counters = DatagenCounters::default();
    let stop = AtomicBool::new(false);
    let finished = AtomicBool::new(false);
    let report_every = if cfg.games >= 100_000 { 1000 } else { (cfg.games / 10).clamp(1, 100) };

    std::thread::scope(|s| {
        // Flusher: complete games reach the disk at least every `flush_secs` seconds.
        s.spawn(|| {
            while !finished.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(200));
                let mut w = writer.lock().unwrap_or_else(|p| p.into_inner());
                if w.last_sync.elapsed() >= Duration::from_secs(cfg.flush_secs) {
                    if let Err(e) = w.flush(true) {
                        println!("[DATAGEN] write error: {}", e);
                    }
                }
            }
        });
        let mut workers = Vec::new();
        for tid in 0..cfg.threads {
            let (source, counters, writer, next_game, opening_counter, stop, cfg, dedup) =
                (&source, &counters, &writer, &next_game, &opening_counter, &stop, &cfg, dedup.as_ref());
            let syzygy = syzygy.clone();
            let spawned = std::thread::Builder::new().stack_size(SEARCH_THREAD_STACK).spawn_scoped(s, move || {
                let sh = SharedState::new(
                    Arc::new(TranspositionTable::new(cfg.hash_mb)),
                    eval.clone(),
                    syzygy,
                    Arc::new(SearchSignals::new(false)),
                    Tunables::defaults(),
                );
                let mut ctx = SearchContext::new();
                let file = match source {
                    OpeningSource::Epd(b) => File::open(&b.path).ok(),
                    OpeningSource::Builtin => None,
                };
                let mut picker = OpeningPicker { source, file, counter: opening_counter, seed };
                let (mut buf, mut lines) = (Vec::with_capacity(256 * V3_RECORD), Vec::new());
                loop {
                    if stop.load(Ordering::Relaxed) || cfg.stop_file.exists() {
                        stop.store(true, Ordering::Relaxed);
                        break;
                    }
                    let gi = next_game.fetch_add(1, Ordering::Relaxed);
                    if gi >= cfg.games {
                        break;
                    }
                    let mut rng = SeedRng(splitmix64(seed ^ (gi as u64).wrapping_mul(0x9E37_79B9) ^ (tid as u64) << 48));
                    let Some(game) = play_selfplay_game(&sh, &mut ctx, &mut picker, &mut rng, cfg) else {
                        continue;
                    };
                    buf.clear();
                    lines.clear();
                    filter_game(&game, cfg, dedup, counters, &mut buf, &mut lines);
                    {
                        let mut w = writer.lock().unwrap_or_else(|p| p.into_inner());
                        w.pending.extend_from_slice(&buf);
                        if let Some(t) = w.txt.as_mut() {
                            for line in &lines {
                                let _ = writeln!(t, "{}", line);
                            }
                        }
                        if w.pending.len() >= PENDING_FLUSH_BYTES {
                            if let Err(e) = w.flush(false) {
                                println!("[DATAGEN] write error: {}", e);
                            }
                        }
                    }
                    counters.wdl[((game.white_result * 2.0).round() as usize).min(2)].fetch_add(1, Ordering::Relaxed);
                    let done = counters.games.fetch_add(1, Ordering::Relaxed) + 1;
                    if done.is_multiple_of(report_every as u64) || done == cfg.games as u64 {
                        print_progress(counters, cfg, done, start, &game);
                    }
                }
            });
            match spawned {
                Ok(h) => workers.push(h),
                Err(e) => println!("[DATAGEN] could not spawn worker: {}", e),
            }
        }
        for h in workers {
            let _ = h.join();
        }
        finished.store(true, Ordering::Release);
    });

    let mut w = writer.into_inner().unwrap_or_else(|p| p.into_inner());
    if let Err(e) = w.flush(true) {
        println!("[DATAGEN] final write failed: {}", e);
    }
    let stopped = stop.load(Ordering::Relaxed);
    let summary = DatagenSummary {
        path: path.clone(),
        games: counters.games.load(Ordering::Relaxed),
        written: counters.written.load(Ordering::Relaxed),
        records_in_file: w.data.records,
        stopped,
    };
    println!(
        "[DATAGEN] {}: {} games, {} positions written ({} in file) -> {} in {:.0}s{}",
        if summary.stopped { "stopped" } else { "done" },
        summary.games,
        summary.written,
        summary.records_in_file,
        summary.path.display(),
        start.elapsed().as_secs_f64(),
        if summary.stopped { format!(" ({} found; resume with `datagen ... out={} resume`)", cfg.stop_file.display(), path.display()) } else { String::new() }
    );
    Some(summary)
}

pub(crate) fn print_progress(c: &DatagenCounters, cfg: &DatagenConfig, done: u64, start: Instant, last: &GameRecord) {
    let secs = start.elapsed().as_secs_f64().max(1e-3);
    let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let gps = done as f64 / secs;
    let eta = (cfg.games as u64).saturating_sub(done) as f64 / gps.max(1e-9);
    println!(
        "[DATAGEN] {}/{} games | last {} plies, {} | W/D/L {}/{}/{} | written {} of {} ({:.1}/game) | skipped check {} noisy {} mate {} cap {} ply {} dup {}{} | {:.2} games/s {:.0} pos/s | ETA {}",
        done,
        cfg.games,
        last.plies,
        last.reason,
        ld(&c.wdl[2]),
        ld(&c.wdl[1]),
        ld(&c.wdl[0]),
        ld(&c.written),
        ld(&c.searched),
        ld(&c.written) as f64 / done.max(1) as f64,
        ld(&c.skip_check),
        ld(&c.skip_noisy),
        ld(&c.skip_mate),
        ld(&c.skip_cap),
        ld(&c.skip_ply),
        ld(&c.skip_dup),
        if cfg.max_eval_gap > 0 { format!(" gap {}", ld(&c.skip_gap)) } else { String::new() },
        gps,
        ld(&c.written) as f64 / secs,
        format_duration(eta)
    );
    let _ = io::stdout().flush();
}

/// "1d 02h 03m" / "4h 05m" / "6m 07s".
pub(crate) fn format_duration(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    let (d, h, m, sec) = (s / 86_400, s / 3600 % 24, s / 60 % 60, s % 60);
    if d > 0 {
        format!("{}d {:02}h {:02}m", d, h, m)
    } else if h > 0 {
        format!("{}h {:02}m", h, m)
    } else {
        format!("{}m {:02}s", m, sec)
    }
}
