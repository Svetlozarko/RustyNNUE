//! Search: lock-free signals and limits, `SharedState`, the per-thread `SearchContext`
//! (histories, correction tables, board stack, move arena), the staged `MovePicker` and the
//! `Searcher` (qsearch, alpha-beta, root search, iterative deepening, time scaling).

use crate::*;

// ==========================================
// LOCK-FREE SEARCH SIGNALS & TIMING
// ==========================================

pub(crate) struct SearchTiming {
    pub(crate) start: Instant,
    /// Offset in ms from `start` when `ponderhit` arrived, or `u64::MAX` while still pondering.
    pub(crate) ponderhit_offset_ms: AtomicU64,
}

impl SearchTiming {
    pub(crate) fn new() -> Self {
        Self {
            start: Instant::now(),
            ponderhit_offset_ms: AtomicU64::new(u64::MAX),
        }
    }

    pub(crate) fn record_ponderhit(&self) {
        let now = self.start.elapsed().as_millis() as u64;
        let _ = self.ponderhit_offset_ms.compare_exchange(
            u64::MAX,
            now,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// Time that counts against our clock (time spent pondering before ponderhit is free).
    #[inline(always)]
    pub(crate) fn active_elapsed(&self) -> Duration {
        let now = self.start.elapsed().as_millis() as u64;
        let hit = self.ponderhit_offset_ms.load(Ordering::Acquire);
        Duration::from_millis(if hit == u64::MAX {
            now
        } else {
            now.saturating_sub(hit)
        })
    }
}

pub(crate) struct SearchSignals {
    pub(crate) stop: AtomicBool,
    pub(crate) ponder: AtomicBool,
    /// Suppresses the final `bestmove` line (search torn down by `position`/`ucinewgame`/`quit`).
    pub(crate) silent: AtomicBool,
    pub(crate) timing: SearchTiming,
    /// Wakes the main search thread waiting for `stop` / `ponderhit` (never touched in search).
    pub(crate) wake: Mutex<()>,
    pub(crate) wake_cv: Condvar,
}

impl SearchSignals {
    pub(crate) fn new(ponder: bool) -> Self {
        Self {
            stop: AtomicBool::new(false),
            ponder: AtomicBool::new(ponder),
            silent: AtomicBool::new(false),
            timing: SearchTiming::new(),
            wake: Mutex::new(()),
            wake_cv: Condvar::new(),
        }
    }

    /// Call after changing `stop` / `ponder`. Taking the mutex orders the flag store before
    /// the waiter's re-check, so a wake-up can never be lost.
    pub(crate) fn notify(&self) {
        let _g = self.wake.lock().unwrap_or_else(|p| p.into_inner());
        self.wake_cv.notify_all();
    }

    /// Blocks while the search must not report yet (pondering, or `go infinite`).
    pub(crate) fn wait_released(&self, infinite: bool) {
        let mut g = self.wake.lock().unwrap_or_else(|p| p.into_inner());
        while !self.stop.load(Ordering::Acquire) && (infinite || self.ponder.load(Ordering::Acquire)) {
            g = match self.wake_cv.wait_timeout(g, Duration::from_millis(50)) {
                Ok((g, _)) => g,
                Err(p) => p.into_inner().0,
            };
        }
    }
}

#[derive(Clone)]
pub(crate) struct SearchLimits {
    pub(crate) soft_time: Option<Duration>,
    pub(crate) hard_time: Option<Duration>,
    pub(crate) max_depth: i32,
    pub(crate) max_nodes: u64,
    pub(crate) soft_nodes: u64,
    pub(crate) infinite: bool,
    pub(crate) print_info: bool,
    /// The square the game's last move captured on (from `position ... moves`), for the
    /// recapture time factor (`tm_recapture_pct`).
    pub(crate) recapture_sq: Option<usize>,
}

impl SearchLimits {
    pub(crate) fn depth(depth: i32) -> Self {
        Self {
            soft_time: None,
            hard_time: None,
            max_depth: depth,
            max_nodes: 0,
            soft_nodes: 0,
            infinite: false,
            print_info: true,
            recapture_sq: None,
        }
    }

    pub(crate) fn nodes(soft: u64, hard: u64) -> Self {
        Self {
            soft_time: None,
            hard_time: None,
            max_depth: (MAX_PLY - 4) as i32,
            max_nodes: hard,
            soft_nodes: soft,
            infinite: false,
            print_info: false,
            recapture_sq: None,
        }
    }
}

/// One completed iteration of one thread (recorded only when `SharedState::iter_log` is on).
#[derive(Clone, Copy, Debug)]
pub(crate) struct IterRecord {
    pub(crate) tid: usize,
    pub(crate) depth: i32,
    pub(crate) secs: f64,
    /// All threads' nodes at that moment.
    pub(crate) total_nodes: u64,
    /// This thread's own nodes so far in this search.
    pub(crate) thread_nodes: u64,
}

/// Everything search threads share. Nothing in here is locked inside `alphabeta`. The counters
/// every thread writes live on their own 128-byte blocks, away from the read-mostly pointers
/// that every node reads (TT, evaluator, signals).
/// S1 (`corr_shared`): the structural correction tables (pawn, white / black non-pawn, minor,
/// major, in `corr_indices` order) shared by every search thread, so Lazy SMP helpers learn one
/// correction; the search controller keeps them across searches, like the TT. Entries are i16
/// behind relaxed atomics (plain loads and stores on x86-64): two threads updating one entry at
/// the same moment may lose an update, which only adds noise to an exponential average.
pub(crate) struct SharedCorr {
    pub(crate) tables: [Vec<AtomicI16>; 5],
}

impl SharedCorr {
    pub(crate) fn new() -> Self {
        Self { tables: std::array::from_fn(|_| (0..2 * CORR_HIST_SIZE).map(|_| AtomicI16::new(0)).collect()) }
    }

    #[inline(always)]
    pub(crate) fn get(&self, table: usize, stm: usize, i: usize) -> i32 {
        i32::from(self.tables[table][stm * CORR_HIST_SIZE + i].load(Ordering::Relaxed))
    }

    #[inline(always)]
    pub(crate) fn blend(&self, table: usize, stm: usize, i: usize, scaled: i32, w: i32) {
        let e = &self.tables[table][stm * CORR_HIST_SIZE + i];
        let mut v = e.load(Ordering::Relaxed);
        corr_blend(&mut v, scaled, w);
        e.store(v, Ordering::Relaxed);
    }

    pub(crate) fn clear(&self) {
        self.tables.iter().flatten().for_each(|e| e.store(0, Ordering::Relaxed));
    }
}

pub(crate) struct SharedState {
    pub(crate) tt: Arc<TranspositionTable>,
    pub(crate) eval: Evaluator,
    pub(crate) syzygy: Option<Syzygy>,
    pub(crate) signals: Arc<SearchSignals>,
    /// Immutable snapshot of the tunable parameters (+ derived LMR table) for this search.
    pub(crate) tune: Arc<Tunables>,
    /// Iteration log for `smpbench` (None in normal searches: no lock is ever taken).
    pub(crate) iter_log: Option<Arc<Mutex<Vec<IterRecord>>>>,
    pub(crate) nodes: CachePadded<AtomicU64>,
    pub(crate) tbhits: CachePadded<AtomicU64>,
    /// S1: the controller's shared correction tables (used when `corr_shared` is on).
    pub(crate) shared_corr: Option<Arc<SharedCorr>>,
}

impl SharedState {
    pub(crate) fn new(tt: Arc<TranspositionTable>, eval: Evaluator, syzygy: Option<Syzygy>, signals: Arc<SearchSignals>, tune: Arc<Tunables>) -> Self {
        Self { tt, eval, syzygy, signals, tune, iter_log: None, nodes: CachePadded(AtomicU64::new(0)), tbhits: CachePadded(AtomicU64::new(0)), shared_corr: None }
    }
}

// ==========================================
// PER-THREAD SEARCH CONTEXT (persistent across searches)
// ==========================================

#[inline(always)]
pub(crate) fn hist_gravity(entry: &mut i32, bonus: i32) {
    *entry = gravity(*entry, bonus);
}

/// The history-gravity update: `e + b - e * |b| / MAX_HISTORY` with `b` clamped to
/// +-MAX_HISTORY. For |e| <= MAX_HISTORY the result stays within +-MAX_HISTORY, so tables can
/// store entries as i16 (`hist_gravity16`) with exactly the same values as i32 storage.
#[inline(always)]
pub(crate) fn gravity(e: i32, bonus: i32) -> i32 {
    let b = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);
    e + b - e * b.abs() / MAX_HISTORY
}

/// `hist_gravity` on an i16 table entry (computed in i32; the result always fits, see `gravity`).
#[inline(always)]
pub(crate) fn hist_gravity16(entry: &mut i16, bonus: i32) {
    let v = gravity(i32::from(*entry), bonus);
    debug_assert!(v.abs() <= MAX_HISTORY);
    *entry = v as i16;
}

/// Continuation-history plies and their weights (divisors).
/// Continuation-history plies (opponent reply, own follow-up, 4 and 6 plies back). Their
/// weights (in 1/64) are tunable: `cont1_w`, `cont2_w`, `cont4_w`, `cont6_w`.
pub(crate) const CONT_BACK: [usize; 4] = [1, 2, 4, 6];
pub(crate) type ContWeights = [i32; 4];

// History and correction entries are bounded by +-16_384 (`gravity`, `corr_blend`), so every
// table stores i16: half the cache footprint of i32 with exactly the same values.
pub(crate) type CorrTable = [[i16; CORR_HIST_SIZE]; 2];
/// Butterfly history indexed [stm][from attacked][to attacked][from][to] (see `Threats`).
pub(crate) type Butterfly = [[[[[i16; 64]; 64]; 2]; 2]; 2];
/// Continuation-history regimes of the keying move (A1 `cont_split`): quiet or capture, giving no
/// check or check. With the split off every move keys regime 0.
pub(crate) const CONT_REGIMES: usize = 4;
/// Continuation history: one [role][to] block per keying move, at row `cont_row(regime, piece,
/// to)`. Regime 0 is the 6.6 table [piece][to][role][to] at the same offsets.
pub(crate) type ContHist = [[[i16; 64]; 6]; CONT_REGIMES * 12 * 64];
/// `cont_idx` of a ply without a keying move (null move, root).
pub(crate) const CONT_NONE: u32 = u32::MAX;

/// Continuation-history row keyed by a move of `piece` (0..12) to `to` in `regime`.
#[inline(always)]
pub(crate) fn cont_row(regime: usize, piece: usize, to: usize) -> u32 {
    debug_assert!(regime < CONT_REGIMES && piece < 12 && to < 64);
    ((regime * 12 + piece) * 64 + to) as u32
}

/// A1: regime of a keying move, 1 for a capture plus 2 when it gives check.
#[inline(always)]
pub(crate) fn cont_regime(capture: bool, gives_check: bool) -> usize {
    usize::from(capture) + 2 * usize::from(gives_check)
}
/// Low-ply history: plies below LOW_PLY, cleared at the start of every search.
pub(crate) const LOW_PLY: usize = 4;
pub(crate) type LowPlyHist = [[[i16; 64]; 64]; LOW_PLY];
/// Continuation correction history [stm][previous move piece][previous move to].
pub(crate) type ContCorr = [[[i16; 64]; 12]; 2];
/// D43: continuation correction keyed by two moves (Stockfish's continuationCorrectionHistory):
/// [piece][to] of an earlier move of the side to move x [piece][to] of the last move. The piece
/// colours fix the side to move, so there is no stm dimension.
pub(crate) type PairCorr = [[[[i16; 64]; 12]; 64]; 12];
/// Capture history [mover][to][captured role][target square attacked by the opponent].
pub(crate) type CapHist = [[[[i16; 2]; 6]; 64]; 12];
/// Pawn-structure history buckets (pawn hash & (PAWN_HIST_SIZE - 1)).
pub(crate) const PAWN_HIST_SIZE: usize = 512;
/// Pawn-structure history [pawn bucket][piece][to] (entries stay within +-MAX_HISTORY).
pub(crate) type PawnHist = [[[i16; 64]; 12]; PAWN_HIST_SIZE];

/// Quiet-ordering weights copied from `SearchParams` at the start of every search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OrderWeights {
    pub(crate) lowply: i32,
    pub(crate) threat_queen: i32,
    pub(crate) threat_rook: i32,
    pub(crate) threat_minor: i32,
    pub(crate) pawnhist: i32,
    /// Capture history is split by whether the target square is attacked (`caphist_threat`).
    pub(crate) cap_threat: bool,
    /// Capture-history divisor in capture ordering (`mp_caphist_div`).
    pub(crate) cap_div: i32,
    /// S3: quiet check bonus and moving-into-threat maluses; `extra` is set when any is non-zero
    /// (ordering skips the terms entirely otherwise).
    pub(crate) check: i32,
    pub(crate) into_queen: i32,
    pub(crate) into_rook: i32,
    pub(crate) into_minor: i32,
    /// D27: bonus for a quiet move onto a safe square from which it attacks a more valuable
    /// piece (`order_offense`).
    pub(crate) offense: i32,
    pub(crate) extra: bool,
}

impl OrderWeights {
    pub(crate) fn from_params(p: &SearchParams) -> Self {
        Self {
            lowply: p.lowply_w,
            threat_queen: p.threat_queen,
            threat_rook: p.threat_rook,
            threat_minor: p.threat_minor,
            pawnhist: p.pawnhist_w,
            cap_threat: p.caphist_threat != 0,
            cap_div: p.mp_caphist_div.max(1),
            check: p.order_check,
            into_queen: p.threat_into_queen,
            into_rook: p.threat_into_rook,
            into_minor: p.threat_into_minor,
            offense: p.order_offense,
            extra: p.order_check != 0 || p.threat_into_queen != 0 || p.threat_into_rook != 0 || p.threat_into_minor != 0 || p.order_offense != 0,
        }
    }
}

/// Capture-history slot of a capture onto `to`: 1 when the opponent attacks the square.
#[inline(always)]
pub(crate) fn cap_threat_idx(t: &Threats, to: usize, enabled: bool) -> usize {
    usize::from(enabled && t.all & bit(to) != 0)
}

#[inline(always)]
pub(crate) fn pawn_bucket(pawn_key: u64) -> usize {
    pawn_key as usize & (PAWN_HIST_SIZE - 1)
}

/// Butterfly threat index of a move: (from square attacked, to square attacked).
#[inline(always)]
pub(crate) fn threat_idx(t: &Threats, from: usize, to: usize) -> (usize, usize) {
    (usize::from(t.all & bit(from) != 0), usize::from(t.all & bit(to) != 0))
}

/// Ordering bonus for a quiet move that takes a piece attacked by a lesser piece to a square
/// that lesser piece class does not attack (queen vs rook-or-less, rook vs minor-or-less,
/// minor vs pawn).
#[inline(always)]
pub(crate) fn escape_bonus(t: &Threats, role: usize, from: usize, to: usize, w: &OrderWeights) -> i32 {
    let (f, d) = (bit(from), bit(to));
    match role {
        QUEEN if t.by_rook & f != 0 && t.by_rook & d == 0 => w.threat_queen,
        ROOK if t.by_minor & f != 0 && t.by_minor & d == 0 => w.threat_rook,
        KNIGHT | BISHOP if t.by_pawn & f != 0 && t.by_pawn & d == 0 => w.threat_minor,
        _ => 0,
    }
}

/// S3: quiet-ordering terms beyond the histories. A move to a square from which the piece directly
/// checks the enemy king (`checks`, from `Board::check_squares`) gets `order_check`; a queen /
/// rook / minor moving onto a square attacked by a rook-or-less / minor-or-less / pawn loses
/// `threat_into_queen` / `threat_into_rook` / `threat_into_minor`. All weights 0 by default.
#[inline(always)]
pub(crate) fn quiet_extra_terms(t: &Threats, checks: &[u64; 6], offense: &[u64; 6], role: usize, to: usize, w: &OrderWeights) -> i32 {
    let d = bit(to);
    let check = if checks[role] & d != 0 { w.check } else { 0 };
    let attack = if offense[role] & d != 0 { w.offense } else { 0 };
    let into = match role {
        QUEEN if t.by_rook & d != 0 => w.into_queen,
        ROOK if t.by_minor & d != 0 => w.into_rook,
        KNIGHT | BISHOP if t.by_pawn & d != 0 => w.into_minor,
        _ => 0,
    };
    check + attack - into
}

/// Read-only view of the quiet-move histories: lets the move picker score quiets while it
/// writes its arena slot.
#[derive(Clone, Copy)]
pub(crate) struct QuietTables<'a> {
    pub(crate) butterfly: &'a Butterfly,
    pub(crate) pawn_hist: &'a PawnHist,
    pub(crate) cont_hist: &'a ContHist,
    pub(crate) low_ply: &'a LowPlyHist,
    pub(crate) cont_idx: &'a [u32; STACK_SIZE],
    pub(crate) cont_w: &'a ContWeights,
    pub(crate) order_w: &'a OrderWeights,
    pub(crate) threats: &'a [Threats; STACK_SIZE],
    /// Direct-check squares per ply (valid where the S3 check bonus is on).
    pub(crate) checks: &'a [[u64; 6]; STACK_SIZE],
    /// Offense squares per ply (valid where the D27 bonus is on).
    pub(crate) offense: &'a [[u64; 6]; STACK_SIZE],
}

impl QuietTables<'_> {
    /// History value of a quiet move: threat-indexed butterfly, pawn-structure history and
    /// weighted continuation histories (drives LMR, history and futility pruning).
    #[inline(always)]
    pub(crate) fn hist(&self, b: &Board, ply: usize, m: Mv) -> i32 {
        let (from, to) = (m.from(), m.to());
        let p12 = b.mailbox[from] as usize;
        let (fa, ta) = threat_idx(&self.threats[ply], from, to);
        let pawn = i32::from(self.pawn_hist[pawn_bucket(b.h.pawn)][p12][to]) * self.order_w.pawnhist / 64;
        i32::from(self.butterfly[b.stm][fa][ta][from][to]) + pawn + cont_score_of(self.cont_hist, self.cont_idx, self.cont_w, ply, p12 % 6, to)
    }

    /// Ordering score: `hist` plus low-ply history and the threat-escape bonus.
    #[inline(always)]
    pub(crate) fn order(&self, b: &Board, ply: usize, m: Mv) -> i32 {
        let (from, to) = (m.from(), m.to());
        let role = b.mailbox[from] as usize % 6;
        let low = if ply < LOW_PLY { i32::from(self.low_ply[ply][from][to]) * self.order_w.lowply / (16 * (1 + ply as i32)) } else { 0 };
        let extra = if self.order_w.extra { quiet_extra_terms(&self.threats[ply], &self.checks[ply], &self.offense[ply], role, to, self.order_w) } else { 0 };
        self.hist(b, ply, m) + low + escape_bonus(&self.threats[ply], role, from, to, self.order_w) + extra
    }
}

/// Exponential blend used by every correction table (entries bounded by +-16_384).
#[inline(always)]
pub(crate) fn corr_blend(e: &mut i16, scaled: i32, w: i32) {
    *e = ((i32::from(*e) * (256 - w) + scaled * w) / 256).clamp(-16_384, 16_384) as i16;
}

/// Feature-transformer delta of one search ply, recorded at make time so accumulators can be
/// brought up to date lazily (only when a node is actually evaluated) without board copies.
#[derive(Clone, Copy)]
pub(crate) struct Dirty {
    pub(crate) adds: [(u8, u8); 2], // (piece12, square)
    pub(crate) subs: [(u8, u8); 2],
    pub(crate) na: u8,
    pub(crate) ns: u8,
    pub(crate) ksq: [u8; 2],         // king squares *after* the move
    pub(crate) refresh: [bool; 2],   // this perspective's king changed Finny state: replay impossible
    /// This perspective's king crossed the d/e files: its extra (threat / pawn-pair) features
    /// are re-oriented, so the extra accumulator is refreshed instead of replayed.
    pub(crate) xrefresh: [bool; 2],
}

impl Dirty {
    pub(crate) const ROOT: Dirty = Dirty { adds: [(0, 0); 2], subs: [(0, 0); 2], na: 0, ns: 0, ksq: [0; 2], refresh: [true; 2], xrefresh: [true; 2] };
}

/// Ply-indexed move-generation arena. Keeps the 256-move buffers and their scores off the
/// recursive call frames: each ply owns one slot, and a slot is only reused by a nested search
/// at the same ply before that ply has generated anything (see `alphabeta`).
pub(crate) struct MoveArena {
    pub(crate) moves: Box<[MoveBuf; STACK_SIZE]>,
    pub(crate) scores: Box<[[i32; MAX_MOVES]; STACK_SIZE]>,
}

impl MoveArena {
    pub(crate) fn new() -> Self {
        Self { moves: heap_array(MoveBuf::new()), scores: heap_array([0; MAX_MOVES]) }
    }

    /// Selection step: moves the best-scored entry of [lo, hi) to `lo` and returns it (the
    /// first entry with the maximum score, see `first_max_index`).
    #[inline(always)]
    pub(crate) fn select(&mut self, ply: usize, lo: usize, hi: usize) -> (Mv, i32) {
        debug_assert!(ply < STACK_SIZE && lo < hi && hi <= self.moves[ply].len && hi <= MAX_MOVES);
        let buf = &mut self.moves[ply];
        let sc = &mut self.scores[ply];
        let bi = lo + first_max_index(&sc[lo..hi]);
        // SAFETY: lo <= bi < hi <= buf.len <= MAX_MOVES, the length of both `buf.mv` and `sc`.
        unsafe {
            let bs = *sc.get_unchecked(bi);
            let m = *buf.mv.get_unchecked(bi);
            *buf.mv.get_unchecked_mut(bi) = *buf.mv.get_unchecked(lo);
            *buf.mv.get_unchecked_mut(lo) = m;
            *sc.get_unchecked_mut(bi) = *sc.get_unchecked(lo);
            *sc.get_unchecked_mut(lo) = bs;
            (m, bs)
        }
    }
}

/// Index of the first maximum of a non-empty slice (the selection order of the move picker:
/// a later entry replaces the best only when strictly greater).
#[inline(always)]
pub(crate) fn first_max_index(s: &[i32]) -> usize {
    debug_assert!(!s.is_empty());
    #[cfg(target_arch = "x86_64")]
    if s.len() >= 8 && has_avx2() {
        // SAFETY: AVX2 is available (checked) and the slice holds at least 8 entries.
        return unsafe { first_max_index_avx2(s) };
    }
    first_max_index_scalar(s)
}

pub(crate) fn first_max_index_scalar(s: &[i32]) -> usize {
    let (mut bi, mut bs) = (0, s[0]);
    for (i, &v) in s.iter().enumerate().skip(1) {
        if v > bs {
            bs = v;
            bi = i;
        }
    }
    bi
}

/// Two passes: the maximum by 8-lane `max`, then the first lane equal to it.
///
/// # Safety
/// The CPU supports AVX2 and `s.len() >= 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn first_max_index_avx2(s: &[i32]) -> usize {
    use std::arch::x86_64::*;
    let (n, p) = (s.len(), s.as_ptr());
    debug_assert!(n >= 8);
    // SAFETY: every 8-lane load starts at i with i + 8 <= n; the tails are read through the slice.
    unsafe {
        let mut m = _mm256_loadu_si256(p as *const __m256i);
        let mut i = 8;
        while i + 8 <= n {
            m = _mm256_max_epi32(m, _mm256_loadu_si256(p.add(i) as *const __m256i));
            i += 8;
        }
        let h = _mm_max_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
        let h = _mm_max_epi32(h, _mm_shuffle_epi32(h, 0b01_00_11_10));
        let h = _mm_max_epi32(h, _mm_shuffle_epi32(h, 0b10_11_00_01));
        let mut best = _mm_cvtsi128_si32(h);
        for &v in &s[i..] {
            best = best.max(v);
        }
        let bv = _mm256_set1_epi32(best);
        let mut j = 0;
        while j + 8 <= n {
            let eq = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_loadu_si256(p.add(j) as *const __m256i), bv)));
            if eq != 0 {
                return j + eq.trailing_zeros() as usize;
            }
            j += 8;
        }
        j + s[j..].iter().position(|&v| v == best).unwrap_or(0)
    }
}

pub(crate) struct SearchContext {
    pub(crate) butterfly: Box<Butterfly>,
    pub(crate) cap_hist: Box<CapHist>,
    pub(crate) pawn_hist: Box<PawnHist>,
    pub(crate) cont_hist: Box<ContHist>,
    pub(crate) low_ply: Box<LowPlyHist>,
    pub(crate) cont_corr: Box<ContCorr>,
    /// Continuation correction keyed by the side to move's own previous move (2 plies back).
    pub(crate) cont_corr2: Box<ContCorr>,
    /// D43: two-move continuation corrections, the move 2 plies back x the last move and the
    /// move 4 plies back x the last move, used and updated only while `corr_w_pair` /
    /// `corr_w_pair4` are on; `pair_dirty` records whether they were ever written, so contexts
    /// that never use them (rescore, datagen) never clear or scale their 2.4 MB.
    pub(crate) pair_corr: Box<PairCorr>,
    pub(crate) pair_corr4: Box<PairCorr>,
    pub(crate) pair_dirty: bool,
    /// Reduction (plies) applied to the search of the child of each ply (hindsight depth).
    pub(crate) reductions: Box<[i32; STACK_SIZE]>,
    /// D39: the move number (1-based) of the move each ply's node made last.
    pub(crate) move_cnt: Box<[u16; STACK_SIZE]>,
    /// How often the TT move turned out best (gravity-bounded, per thread).
    pub(crate) tt_move_hist: i32,
    /// Enemy attacks of the node at each ply, computed lazily (`ensure_threats`) the first
    /// time a quiet move needs them, and cached by position key.
    pub(crate) threats: Box<[Threats; STACK_SIZE]>,
    pub(crate) threats_key: Box<[u64; STACK_SIZE]>,
    /// Direct-check squares per ply (S3), computed with the threats while `order_check` is on.
    pub(crate) checks: Box<[[u64; 6]; STACK_SIZE]>,
    pub(crate) checks_key: Box<[u64; STACK_SIZE]>,
    /// D27 offense squares per ply, computed with the threats while `order_offense` is on.
    pub(crate) offense: Box<[[u64; 6]; STACK_SIZE]>,
    pub(crate) offense_key: Box<[u64; STACK_SIZE]>,
    /// Fail-highs counted per ply; node `ply` resets `ply + 2` (its grandchildren level).
    pub(crate) cutoff_cnt: Box<[u32; STACK_SIZE]>,
    pub(crate) order_w: OrderWeights,
    pub(crate) counter: Box<[[Mv; 64]; 12]>,
    pub(crate) killers: Box<[[Mv; 2]; STACK_SIZE]>,
    pub(crate) pawn_corr: Box<CorrTable>,
    /// S1: the shared correction tables this search uses instead of the four below (set per
    /// search when `corr_shared` is on).
    pub(crate) shared_corr: Option<Arc<SharedCorr>>,
    pub(crate) np_corr: Box<[CorrTable; 2]>, // [piece colour][stm][idx]
    pub(crate) minor_corr: Box<CorrTable>,
    pub(crate) major_corr: Box<CorrTable>,
    pub(crate) static_eval: Box<[i32; STACK_SIZE]>,
    pub(crate) cont_key: Box<[Option<(usize, usize)>; STACK_SIZE]>,
    /// Continuation-history row (`cont_row`) of the move made at each ply; CONT_NONE for null
    /// moves and the root.
    pub(crate) cont_idx: Box<[u32; STACK_SIZE]>,
    /// A1: rows also keyed by the regime of the move (`cont_split`), set per search.
    pub(crate) cont_split: bool,
    /// D14: continuation-history updates use one gravity term from the summed score
    /// (`cont_sum_grav`), set per search.
    pub(crate) cont_sum_grav: bool,
    pub(crate) double_ext: Box<[u8; STACK_SIZE]>,
    /// Sticky TT-PV flag per ply (PV node, or the TT says the position was on a PV).
    pub(crate) tt_pv: Box<[bool; STACK_SIZE]>,
    pub(crate) null_floor: Box<[usize; STACK_SIZE]>,
    pub(crate) moves: Box<[Mv; STACK_SIZE]>,
    /// Continuation-history weights (1/64) for CONT_BACK, set from SearchParams per search.
    pub(crate) cont_w: ContWeights,
    /// The single per-thread search position, updated with make/unmake.
    pub(crate) board: Board,
    pub(crate) undo: Box<[UndoInfo; STACK_SIZE]>,
    pub(crate) dirty: Box<[Dirty; STACK_SIZE]>,
    pub(crate) arena: MoveArena,
    pub(crate) acc: Box<[Accumulator; STACK_SIZE]>,
    pub(crate) finny: FinnyTable,
    /// The board before the move of each ply, recorded only while the network has extra
    /// blocks (`track_x`): the lazy replay rebuilds that ply's threat / pawn-pair delta from it.
    pub(crate) xboards: Box<[Board; STACK_SIZE]>,
    pub(crate) track_x: bool,
    /// Per ply and perspective: the ply whose extra accumulator is current for this ply (a ply
    /// whose delta is empty shares its ancestor's accumulator instead of copying it).
    pub(crate) x_at: Box<[[u8; 2]; STACK_SIZE]>,
    pub(crate) xtmp: Box<[[u32; MAX_DELTA_PAIRS]; 2]>,
    /// `eval_refresh_src` of this search.
    pub(crate) refresh_src: bool,
    /// The pieces at every ply whose move changed a king's Finny state, and per perspective whether a descendant
    /// asked for the HalfKA / threat accumulator of that ply before (`eval_refresh_src`).
    pub(crate) src_pieces: Box<[[u64; 12]; STACK_SIZE]>,
    pub(crate) src_asked: Box<[[[bool; 2]; 2]; STACK_SIZE]>,
    pub(crate) pair_delta: Box<PairDelta>,
    pub(crate) scratch: Board,
    pub(crate) pv: Box<[[Mv; STACK_SIZE]; STACK_SIZE]>,
    pub(crate) pv_len: Box<[usize; STACK_SIZE]>,
    pub(crate) hist: Vec<u64>,
    pub(crate) root_idx: usize,
}

#[inline(always)]
pub(crate) fn cont_score_of(cont_hist: &ContHist, cont_idx: &[u32; STACK_SIZE], w: &ContWeights, ply: usize, role: usize, to: usize) -> i32 {
    let mut s = 0;
    for (&back, &wt) in CONT_BACK.iter().zip(w) {
        if ply >= back {
            let row = cont_idx[ply - back];
            if row != CONT_NONE {
                s += i32::from(cont_hist[row as usize][role][to]) * wt / 64;
            }
        }
    }
    s
}

/// Capture ordering score: MVV * 8 plus capture history / `cap_div`.
#[inline(always)]
pub(crate) fn noisy_score_of(cap_hist: &CapHist, b: &Board, m: Mv, t: &Threats, cap_threat: bool, cap_div: i32) -> i32 {
    let mover = b.mailbox[m.from()] as usize;
    let captured = b.captured_role(m);
    let value = captured.map_or(0, |r| ORDER_VALUE[r]) + if m.promo() == Some(QUEEN) { 800 } else { 0 };
    value * 8 + i32::from(cap_hist[mover][m.to()][captured.unwrap_or(PAWN)][cap_threat_idx(t, m.to(), cap_threat)]) / cap_div
}

impl SearchContext {
    pub(crate) fn new() -> Self {
        let blank = Board::empty();
        Self {
            butterfly: heap_array([[[[0; 64]; 64]; 2]; 2]),
            cap_hist: heap_array([[[0; 2]; 6]; 64]),
            pawn_hist: heap_array([[0; 64]; 12]),
            cont_hist: heap_array([[0; 64]; 6]),
            low_ply: heap_array([[0; 64]; 64]),
            cont_corr: heap_array([[0; 64]; 12]),
            cont_corr2: heap_array([[0; 64]; 12]),
            pair_corr: heap_array([[[0; 64]; 12]; 64]),
            pair_corr4: heap_array([[[0; 64]; 12]; 64]),
            pair_dirty: false,
            reductions: heap_array(0),
            move_cnt: heap_array(0),
            tt_move_hist: 0,
            threats: heap_array(Threats::default()),
            threats_key: heap_array(0),
            checks: heap_array([0; 6]),
            checks_key: heap_array(0),
            offense: heap_array([0; 6]),
            offense_key: heap_array(0),
            cutoff_cnt: heap_array(0),
            order_w: OrderWeights::from_params(&SearchParams::default()),
            counter: heap_array([Mv::NONE; 64]),
            killers: heap_array([Mv::NONE; 2]),
            pawn_corr: heap_array([0; CORR_HIST_SIZE]),
            shared_corr: None,
            np_corr: heap_array([[0; CORR_HIST_SIZE]; 2]),
            minor_corr: heap_array([0; CORR_HIST_SIZE]),
            major_corr: heap_array([0; CORR_HIST_SIZE]),
            static_eval: heap_array(SCORE_NONE),
            cont_key: heap_array(None),
            cont_idx: heap_array(CONT_NONE),
            cont_split: false,
            cont_sum_grav: false,
            double_ext: heap_array(0),
            tt_pv: heap_array(false),
            null_floor: heap_array(0),
            moves: heap_array(Mv::NONE),
            cont_w: [64, 64, 32, 32],
            board: blank,
            undo: heap_array(UndoInfo { captured: NO_PIECE, castling: 0, ep: NO_SQ, halfmoves: 0, h: blank.h }),
            dirty: heap_array(Dirty::ROOT),
            arena: MoveArena::new(),
            acc: heap_array(Accumulator::EMPTY),
            finny: FinnyTable::new(),
            xboards: heap_array(blank),
            track_x: false,
            x_at: heap_array([0; 2]),
            xtmp: Box::new([[0; MAX_DELTA_PAIRS]; 2]),
            refresh_src: false,
            src_pieces: heap_array([0; 12]),
            src_asked: heap_array([[false; 2]; 2]),
            pair_delta: Box::new(PairDelta::new()),
            scratch: blank,
            pv: heap_array([Mv::NONE; STACK_SIZE]),
            pv_len: heap_array(0),
            hist: Vec::with_capacity(1024),
            root_idx: 0,
        }
    }

    pub(crate) fn corr_tables_mut(&mut self) -> [&mut CorrTable; 5] {
        let [w, b] = &mut *self.np_corr;
        [&mut *self.pawn_corr, w, b, &mut *self.minor_corr, &mut *self.major_corr]
    }

    /// Scales every history/correction table by `num/den` (0/1 clears).
    pub(crate) fn scale_tables(&mut self, num: i32, den: i32) {
        if self.pair_dirty {
            let g = |v: &mut i16| *v = (i32::from(*v) * num / den) as i16;
            self.pair_corr.iter_mut().flatten().flatten().flatten().for_each(g);
            self.pair_corr4.iter_mut().flatten().flatten().flatten().for_each(g);
            self.pair_dirty = num != 0;
        }
        if num == 0 {
            // Clearing is a plain memset (rescore resets the context before every position).
            self.butterfly.iter_mut().flatten().flatten().flatten().for_each(|r| r.fill(0));
            self.cap_hist.iter_mut().flatten().flatten().for_each(|r| r.fill(0));
            self.pawn_hist.iter_mut().flatten().for_each(|r| r.fill(0));
            self.cont_hist.iter_mut().flatten().for_each(|r| r.fill(0));
            self.low_ply.iter_mut().flatten().for_each(|r| r.fill(0));
            self.cont_corr.iter_mut().flatten().for_each(|r| r.fill(0));
            self.cont_corr2.iter_mut().flatten().for_each(|r| r.fill(0));
            self.tt_move_hist = 0;
            for t in self.corr_tables_mut() {
                t.iter_mut().for_each(|r| r.fill(0));
            }
            return;
        }
        let f = |v: &mut i16| *v = (i32::from(*v) * num / den) as i16;
        self.butterfly.iter_mut().flatten().flatten().flatten().flatten().for_each(f);
        self.cap_hist.iter_mut().flatten().flatten().flatten().for_each(f);
        self.pawn_hist.iter_mut().flatten().flatten().for_each(f);
        self.cont_hist.iter_mut().flatten().flatten().for_each(f);
        self.low_ply.iter_mut().flatten().flatten().for_each(f);
        self.cont_corr.iter_mut().flatten().flatten().for_each(f);
        self.cont_corr2.iter_mut().flatten().flatten().for_each(f);
        self.tt_move_hist = self.tt_move_hist * num / den;
        for t in self.corr_tables_mut() {
            t.iter_mut().flatten().for_each(f);
        }
    }

    /// D41: scales the butterfly history alone by `num/den` (the start of every search).
    pub(crate) fn scale_butterfly(&mut self, num: i32, den: i32) {
        self.butterfly.iter_mut().flatten().flatten().flatten().flatten().for_each(|v| *v = (i32::from(*v) * num / den) as i16);
    }

    /// Full reset (ucinewgame / new network).
    pub(crate) fn clear(&mut self) {
        self.scale_tables(0, 1);
        self.counter.iter_mut().flatten().for_each(|m| *m = Mv::NONE);
        self.killers.iter_mut().for_each(|k| *k = [Mv::NONE; 2]);
        self.finny.clear();
    }

    /// Between self-play games: halve every history and correction table, clear move tables.
    pub(crate) fn age_histories(&mut self) {
        self.scale_tables(1, 2);
        self.counter.iter_mut().flatten().for_each(|m| *m = Mv::NONE);
        self.killers.iter_mut().for_each(|k| *k = [Mv::NONE; 2]);
    }

    pub(crate) fn begin_search(&mut self, root: &Board, game_hashes: &[u64]) {
        self.hist.clear();
        self.hist.extend_from_slice(game_hashes);
        if self.hist.last() != Some(&root.h.key) {
            self.hist.push(root.h.key);
        }
        self.root_idx = self.hist.len() - 1;
        self.hist.resize(self.root_idx + STACK_SIZE + 2, 0);
        self.board = *root;
        self.moves[0] = Mv::NONE;
        self.cont_key[0] = None;
        self.cont_idx[0] = CONT_NONE;
        self.null_floor[0] = 0;
        self.double_ext[0] = 0;
        self.dirty[0] = Dirty::ROOT;
        self.static_eval.fill(SCORE_NONE);
        self.acc[0].valid = [false; 2];
        self.acc[0].x_valid = [false; 2];
        self.pv_len.fill(0);
        self.killers.iter_mut().for_each(|k| *k = [Mv::NONE; 2]);
        self.cutoff_cnt.fill(0);
        self.threats[0] = root.threats(root.stm);
        self.threats_key[0] = root.h.key;
        self.low_ply.iter_mut().flatten().flatten().for_each(|v| *v = 0);
    }

    /// Makes `threats[ply]` describe the current board. Captures-only nodes never pay for it;
    /// the key cache is exact because the threats depend only on the position.
    #[inline(always)]
    pub(crate) fn ensure_threats(&mut self, ply: usize) {
        let key = self.board.h.key;
        if self.threats_key[ply] != key {
            self.threats[ply] = self.board.threats(self.board.stm);
            self.threats_key[ply] = key;
        }
        if self.order_w.check != 0 && self.checks_key[ply] != key {
            self.checks[ply] = self.board.check_squares();
            self.checks_key[ply] = key;
        }
        if self.order_w.offense != 0 && self.offense_key[ply] != key {
            self.offense[ply] = self.board.offense_squares(&self.threats[ply]);
            self.offense_key[ply] = key;
        }
    }

    /// A8: the killers and the countermove the move picker tries at `ply` before the other quiets
    /// (LMR also treats them as special); `Mv::NONE` where `mp_killers` / `mp_counter` are off.
    #[inline(always)]
    pub(crate) fn picker_specials(&self, ply: usize, p: &SearchParams) -> ([Mv; 2], Mv) {
        let killers = if p.mp_killers != 0 { self.killers[ply] } else { [Mv::NONE; 2] };
        let counter = if p.mp_counter != 0 && ply > 0 {
            self.cont_key[ply - 1].map_or(Mv::NONE, |(pc, t)| self.counter[pc][t])
        } else {
            Mv::NONE
        };
        (killers, counter)
    }

    /// Read-only quiet-history view (see `QuietTables`).
    #[inline(always)]
    pub(crate) fn quiet(&self) -> QuietTables<'_> {
        QuietTables {
            butterfly: &self.butterfly,
            pawn_hist: &self.pawn_hist,
            cont_hist: &self.cont_hist,
            low_ply: &self.low_ply,
            cont_idx: &self.cont_idx,
            cont_w: &self.cont_w,
            order_w: &self.order_w,
            threats: &self.threats,
            checks: &self.checks,
            offense: &self.offense,
        }
    }

    /// Disjoint borrows for move scoring: the arena (written) next to the board, capture history
    /// and quiet histories (read).
    #[inline(always)]
    pub(crate) fn split_for_scoring(&mut self) -> (&mut MoveArena, &Board, &CapHist, QuietTables<'_>) {
        let SearchContext { arena, board, cap_hist, butterfly, pawn_hist, cont_hist, low_ply, cont_idx, cont_w, order_w, threats, checks, offense, .. } = self;
        (arena, board, cap_hist, QuietTables { butterfly, pawn_hist, cont_hist, low_ply, cont_idx, cont_w, order_w, threats, checks, offense })
    }

    /// Upcoming repetition (Stockfish's has_game_cycle with cuckoo tables): the side to move
    /// has a reversible move that recreates a position already on the search path strictly
    /// after the root, the opponent's moves in between cancelling out. Never scans past an
    /// irreversible move or a null move, and never into the game history before the root.
    pub(crate) fn has_game_cycle(&self, ply: usize, key: u64, halfmoves: u16) -> bool {
        let cur = self.root_idx + ply;
        let from_null = cur - self.null_floor[ply].min(cur);
        let end = usize::from(halfmoves).min(from_null).min(ply.saturating_sub(1));
        if end < 3 {
            return false;
        }
        let occ = self.board.occ[2];
        let mut other = key ^ self.hist[cur - 1] ^ ZOB.side;
        let mut i = 3;
        while i <= end {
            other ^= self.hist[cur - i + 1] ^ self.hist[cur - i] ^ ZOB.side;
            if other == 0 {
                if let Some((s1, s2)) = CUCKOO.lookup(key ^ self.hist[cur - i]) {
                    if between(s1, s2) & occ == 0 {
                        return true;
                    }
                }
            }
            i += 2;
        }
        false
    }

    #[inline(always)]
    pub(crate) fn set_key(&mut self, ply: usize, key: u64) {
        self.hist[self.root_idx + ply] = key;
    }

    /// 2-fold inside the search tree, 3-fold when the earlier occurrences are in the game
    /// history; never scans past an irreversible move (halfmoves) or a null move.
    #[inline(always)]
    pub(crate) fn is_repetition(&self, ply: usize, key: u64, halfmoves: u16) -> bool {
        let cur = self.root_idx + ply;
        if cur < 2 {
            return false;
        }
        let lo = cur.saturating_sub(halfmoves as usize).max(self.null_floor[ply]);
        let mut i = cur - 2;
        let mut count = 0;
        while i >= lo {
            if self.hist[i] == key {
                if i > self.root_idx {
                    return true;
                }
                count += 1;
                if count >= 2 {
                    return true;
                }
            }
            if i < 2 {
                break;
            }
            i -= 2;
        }
        false
    }

    /// Zero-copy make: plays `m` (or a null move for `Mv::NONE`) on the thread's board, records
    /// the undo state and the NNUE delta for ply + 1.
    #[inline(always)]
    pub(crate) fn do_move(&mut self, ply: usize, m: Mv, cont: Option<(usize, usize)>) {
        let c = ply + 1;
        debug_assert!(c < STACK_SIZE);
        let mut d = Dirty { refresh: [false; 2], xrefresh: [false; 2], ..Dirty::ROOT };
        if self.track_x {
            self.xboards[ply] = self.board;
        }
        if m.is_none() {
            self.undo[ply] = self.board.make_null();
        } else {
            let b = &self.board;
            let (adds, na, subs, ns) = move_deltas(b, m);
            for (dst, &(p, sq)) in d.adds.iter_mut().zip(&adds[..na]) {
                *dst = (p as u8, sq as u8);
            }
            for (dst, &(p, sq)) in d.subs.iter_mut().zip(&subs[..ns]) {
                *dst = (p as u8, sq as u8);
            }
            d.na = na as u8;
            d.ns = ns as u8;
            let us = b.stm;
            if b.mailbox[m.from()] as usize % 6 == KING {
                d.refresh[us] = king_finny_state(m.from(), us) != king_finny_state(m.to(), us);
                d.xrefresh[us] = persp_mirror(m.from()) != persp_mirror(m.to());
            }
            self.undo[ply] = self.board.make_move(m);
        }
        d.ksq = [self.board.king_sq(WHITE) as u8, self.board.king_sq(BLACK) as u8];
        if self.refresh_src && (d.refresh[WHITE] || d.refresh[BLACK]) {
            self.src_pieces[c] = self.board.pieces;
            self.src_asked[c] = [[false; 2]; 2];
        }
        self.dirty[c] = d;
        self.moves[ply] = m;
        self.cont_key[ply] = cont;
        self.cont_idx[ply] = match cont {
            Some((pc, t)) => cont_row(if self.cont_split { cont_regime(m.is_capture(), self.board.in_check()) } else { 0 }, pc, t),
            None => CONT_NONE,
        };
        self.acc[c].valid = [false; 2];
        self.acc[c].x_valid = [false; 2];
        self.null_floor[c] = if m.is_none() { self.root_idx + c } else { self.null_floor[ply] };
        self.double_ext[c] = self.double_ext[ply];
    }

    #[inline(always)]
    pub(crate) fn undo_move(&mut self, ply: usize) {
        let m = self.moves[ply];
        if m.is_none() {
            self.board.unmake_null(&self.undo[ply]);
        } else {
            self.board.unmake_move(m, &self.undo[ply]);
        }
    }

    /// Lazily brings acc[ply] up to date for the current board (which must be the position at
    /// `ply`). Each perspective walks back to its last valid accumulator and replays the
    /// recorded deltas; if its king changed Finny state on the way, it is refreshed from the
    /// Finny table using the current board instead.
    pub(crate) fn ensure_accumulator(&mut self, ply: usize, net: &QuantizedNet) {
        for persp in [WHITE, BLACK] {
            if self.acc[ply].valid[persp] {
                continue;
            }
            let mut q = ply;
            let base = loop {
                if self.acc[q].valid[persp] {
                    break Some(q);
                }
                if q == 0 || self.dirty[q].refresh[persp] {
                    break None;
                }
                q -= 1;
            };
            let mut base = base;
            if base.is_none() && self.refresh_src && q > 0 && q < ply && std::mem::replace(&mut self.src_asked[q][0][persp], true) {
                // The second descendant that needs it: build the accumulator where the king moved, the replay
                // and everything else below start from it.
                let SearchContext { finny, acc, src_pieces, dirty, .. } = self;
                finny.refresh_pieces(net, &mut acc[q], &src_pieces[q], dirty[q].ksq[persp] as usize, persp);
                base = Some(q);
            }
            match base {
                None => {
                    let SearchContext { finny, acc, board, .. } = self;
                    finny.refresh_side(net, &mut acc[ply], board, persp);
                }
                Some(base) => {
                    for p in base + 1..=ply {
                        let d = self.dirty[p];
                        let ksq = d.ksq[persp] as usize;
                        let mut fa = [0usize; 2];
                        let mut fs = [0usize; 2];
                        for (f, &(pc, sq)) in fa.iter_mut().zip(&d.adds[..d.na as usize]) {
                            *f = feature_index(persp, ksq, pc as usize, sq as usize);
                        }
                        for (f, &(pc, sq)) in fs.iter_mut().zip(&d.subs[..d.ns as usize]) {
                            *f = feature_index(persp, ksq, pc as usize, sq as usize);
                        }
                        let (lo, hi) = self.acc.split_at_mut(p);
                        let (prev, cur) = (&lo[p - 1], &mut hi[0]);
                        net.update_copy(&mut cur.v[persp], &prev.v[persp], &fa[..d.na as usize], &fs[..d.ns as usize]);
                        net.psqt_update(&mut cur.psqt[persp], &prev.psqt[persp], &fa[..d.na as usize], &fs[..d.ns as usize]);
                        cur.valid[persp] = true;
                    }
                }
            }
        }
        if net.arch.has_extra() {
            self.ensure_extra(ply, net);
        }
    }

    /// The extra (threat / pawn-pair) half of `ensure_accumulator`. Each perspective walks back
    /// to its last valid extra accumulator; the pair delta of every ply in between is rebuilt
    /// once from the recorded board before the move and mapped to both perspectives that need
    /// it. A perspective whose king crossed the d/e files on the way is refreshed from the
    /// current board.
    pub(crate) fn ensure_extra(&mut self, ply: usize, net: &QuantizedNet) {
        let layout = net.arch.layout();
        let mut from = [usize::MAX; 2];
        for persp in [WHITE, BLACK] {
            if self.acc[ply].x_valid[persp] {
                continue;
            }
            let mut q = ply;
            let base = loop {
                if self.acc[q].x_valid[persp] {
                    break Some(q);
                }
                if q == 0 || self.dirty[q].xrefresh[persp] {
                    break None;
                }
                q -= 1;
            };
            let mut base = base;
            if base.is_none() && self.refresh_src && q > 0 && q < ply && std::mem::replace(&mut self.src_asked[q][1][persp], true) {
                net.x_refresh(&mut self.acc[q].x[persp], &self.xboards[q], persp, FeatureScope::Search);
                self.acc[q].x_valid[persp] = true;
                self.x_at[q][persp] = q as u8;
                base = Some(q);
            }
            match base {
                Some(b) => from[persp] = b,
                None => {
                    net.x_refresh(&mut self.acc[ply].x[persp], &self.board, persp, FeatureScope::Search);
                    self.acc[ply].x_valid[persp] = true;
                    self.x_at[ply][persp] = ply as u8;
                }
            }
        }
        let lo = from[0].min(from[1]);
        if lo == usize::MAX {
            return;
        }
        let SearchContext { xboards, moves, pair_delta, scratch, xtmp, dirty, acc, x_at, .. } = self;
        for p in lo + 1..=ply {
            move_pair_delta(&xboards[p - 1], moves[p - 1], layout, scratch, pair_delta);
            for persp in [WHITE, BLACK] {
                if from[persp] == usize::MAX || p <= from[persp] {
                    continue;
                }
                let [ta, ts] = &mut **xtmp;
                let (na, ns) = delta_features(pair_delta, persp, dirty[p].ksq[persp] as usize, layout, ta, ts);
                let src = usize::from(x_at[p - 1][persp]);
                if na + ns == 0 {
                    x_at[p][persp] = src as u8;
                } else {
                    let (lo_acc, hi_acc) = acc.split_at_mut(p);
                    net.x_update(&mut hi_acc[0].x[persp], &lo_acc[src].x[persp], &ta[..na], &ts[..ns]);
                    x_at[p][persp] = p as u8;
                }
                acc[p].x_valid[persp] = true;
            }
        }
    }

    #[inline(always)]
    pub(crate) fn update_cont(&mut self, ply: usize, role: usize, to: usize, bonus: i32) {
        // D14: one gravity term for every entry, from the weighted sum the move ordering reads
        // (an entry can no longer saturate on its own while the others disagree).
        let sum = self.cont_sum_grav.then(|| i64::from(cont_score_of(&self.cont_hist, &self.cont_idx, &self.cont_w, ply, role, to)));
        for (&back, &wt) in CONT_BACK.iter().zip(&self.cont_w) {
            if ply >= back {
                let row = self.cont_idx[ply - back];
                if row != CONT_NONE {
                    let e = &mut self.cont_hist[row as usize][role][to];
                    match sum {
                        None => hist_gravity16(e, bonus * wt / 64),
                        Some(s) => {
                            let b = i64::from((bonus * wt / 64).clamp(-MAX_HISTORY, MAX_HISTORY));
                            let max = i64::from(MAX_HISTORY);
                            *e = (i64::from(*e) + b - s * b.abs() / max).clamp(-max, max) as i16;
                        }
                    }
                }
            }
        }
    }

    /// History update for a quiet move at `ply`: butterfly under this ply's threats, low-ply
    /// history near the root, and the continuation histories.
    #[inline(always)]
    pub(crate) fn update_quiet(&mut self, ply: usize, stm: usize, from: usize, to: usize, role: usize, bonus: i32) {
        let (fa, ta) = threat_idx(&self.threats[ply], from, to);
        hist_gravity16(&mut self.butterfly[stm][fa][ta][from][to], bonus);
        hist_gravity16(&mut self.pawn_hist[pawn_bucket(self.board.h.pawn)][stm * 6 + role][to], bonus);
        if ply < LOW_PLY {
            hist_gravity16(&mut self.low_ply[ply][from][to], bonus);
        }
        self.update_cont(ply, role, to, bonus);
    }

    /// Correction-table slots of the position `h` (pawn, white / black non-pawn, minor, major);
    /// `hm_salt` (D19, see `corr_hm_salt`) moves the pawn and non-pawn slots by fifty-move bucket.
    #[inline(always)]
    pub(crate) fn corr_indices(h: &Hashes, hm_salt: u64, queen_salt: u64) -> [usize; 5] {
        let m = CORR_HIST_SIZE - 1;
        [
            (h.pawn ^ hm_salt ^ queen_salt) as usize & m,
            (h.non_pawn[WHITE] ^ hm_salt) as usize & m,
            (h.non_pawn[BLACK] ^ hm_salt) as usize & m,
            h.minor as usize & m,
            h.major as usize & m,
        ]
    }

    /// D19 (`corr_hm_buckets`): the fifty-move bucket of the position, (halfmoves - 8) / 8 capped
    /// at 15 (Reckless #934), as a salt for the pawn and non-pawn correction slots. Bucket 0
    /// (fewer than 16 half-moves, nearly every position) keeps the plain slots.
    #[inline(always)]
    pub(crate) fn corr_queen_salt(&self, p: &SearchParams) -> u64 {
        // KNOWN (Stockfish 7f531dc, GPL-3): the pawn correction keeps apart positions with and
        // without queens; here by a salt on the pawn slot, so both share one table.
        if p.corr_pawn_q != 0 && self.board.role_bb(QUEEN) != 0 {
            0x5851_F42D_4C95_7F2D
        } else {
            0
        }
    }

    pub(crate) fn corr_hm_salt(&self, p: &SearchParams) -> u64 {
        if p.corr_hm_buckets == 0 {
            return 0;
        }
        let bucket = (self.board.halfmoves.saturating_sub(8) / 8).min(15) as u64;
        bucket.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    /// The previous move's (piece, to) at `ply`, which keys the continuation correction.
    #[inline(always)]
    pub(crate) fn prev_move_key(&self, ply: usize) -> Option<(usize, usize)> {
        if ply > 0 {
            self.cont_key[ply - 1]
        } else {
            None
        }
    }

    /// D43: the side to move's move 4 plies back.
    #[inline(always)]
    pub(crate) fn prev4_move_key(&self, ply: usize) -> Option<(usize, usize)> {
        if ply > 3 {
            self.cont_key[ply - 4]
        } else {
            None
        }
    }

    /// D43: the two-move correction entries of the node at `ply` (move 2 plies back x last move,
    /// move 4 plies back x last move), when those moves exist.
    #[inline(always)]
    pub(crate) fn pair_corr_values(&self, ply: usize) -> (i32, i32) {
        let Some((p1, t1)) = self.prev_move_key(ply) else { return (0, 0) };
        let a = self.prev2_move_key(ply).map_or(0, |(p2, t2)| i32::from(self.pair_corr[p2][t2][p1][t1]));
        let b = self.prev4_move_key(ply).map_or(0, |(p4, t4)| i32::from(self.pair_corr4[p4][t4][p1][t1]));
        (a, b)
    }

    /// The side to move's own previous move (2 plies back), keying the 2-ply correction.
    #[inline(always)]
    pub(crate) fn prev2_move_key(&self, ply: usize) -> Option<(usize, usize)> {
        if ply > 1 {
            self.cont_key[ply - 2]
        } else {
            None
        }
    }

    /// The node at `ply` failed low, so the parent's quiet move refuted it: `bonus` goes to the
    /// parent's butterfly history (when the parent's threats are known) and its continuation
    /// histories.
    pub(crate) fn reward_prior_quiet(&mut self, ply: usize, bonus: i32) {
        debug_assert!(ply > 0);
        let m = self.moves[ply - 1];
        if m.is_none() || m.is_noisy() {
            return;
        }
        let Some((pc, to)) = self.cont_key[ply - 1] else { return };
        let from = m.from();
        if self.threats_key[ply - 1] == self.hist[self.root_idx + ply - 1] {
            let (fa, ta) = threat_idx(&self.threats[ply - 1], from, to);
            hist_gravity16(&mut self.butterfly[pc / 6][fa][ta][from][to], bonus);
        }
        self.update_cont(ply - 1, pc % 6, to, bonus);
    }

    /// D3: `bonus` for the parent's quiet move in its butterfly history only (when the parent's
    /// threats are known): the static-eval swing that move caused, Stockfish's
    /// eval-difference ordering. Null moves, captures and promotions are skipped.
    pub(crate) fn reward_prior_butterfly(&mut self, ply: usize, bonus: i32) {
        debug_assert!(ply > 0);
        let m = self.moves[ply - 1];
        if m.is_none() || m.is_noisy() {
            return;
        }
        let Some((pc, to)) = self.cont_key[ply - 1] else { return };
        let from = m.from();
        if self.threats_key[ply - 1] == self.hist[self.root_idx + ply - 1] {
            let (fa, ta) = threat_idx(&self.threats[ply - 1], from, to);
            hist_gravity16(&mut self.butterfly[pc / 6][fa][ta][from][to], bonus);
        }
    }

    /// Multi-source correction of the raw (TT-stored) static eval of the current board at
    /// `ply`: pawn, per-colour non-pawn, minor and major piece structure plus the continuation
    /// correction of the previous move, with tunable weights. Entries are bounded by +-16_384
    /// and weights by 192, so the i32 sum cannot overflow.
    #[inline(always)]
    pub(crate) fn corrected_eval(&self, raw: i32, ply: usize, p: &SearchParams) -> i32 {
        let stm = self.board.stm;
        let i = Self::corr_indices(&self.board.h, self.corr_hm_salt(p), self.corr_queen_salt(p));
        let cont = self.prev_move_key(ply).map_or(0, |(pc, to)| i32::from(self.cont_corr[stm][pc][to]));
        let cont2 = self.prev2_move_key(ply).map_or(0, |(pc, to)| i32::from(self.cont_corr2[stm][pc][to]));
        let [pawn, np_w, np_b, minor, major] = match &self.shared_corr {
            Some(sc) => std::array::from_fn(|k| sc.get(k, stm, i[k])),
            None => [
                i32::from(self.pawn_corr[stm][i[0]]),
                i32::from(self.np_corr[WHITE][stm][i[1]]),
                i32::from(self.np_corr[BLACK][stm][i[2]]),
                i32::from(self.minor_corr[stm][i[3]]),
                i32::from(self.major_corr[stm][i[4]]),
            ],
        };
        let mut sum = p.corr_w_pawn * pawn
            + p.corr_w_np * (np_w + np_b)
            + p.corr_w_minor * minor
            + p.corr_w_major * major
            + p.corr_w_cont * cont
            + p.corr_w_cont2 * cont2;
        if p.corr_w_pair != 0 || p.corr_w_pair4 != 0 {
            let (a, b) = self.pair_corr_values(ply);
            sum += p.corr_w_pair * a + p.corr_w_pair4 * b;
        }
        (raw + sum / (256 * p.corr_div)).clamp(-EVAL_MAX, EVAL_MAX)
    }

    /// Moves every correction table of the current board at `ply` towards `diff` (search score
    /// minus corrected static eval), weighted by depth.
    pub(crate) fn update_correction(&mut self, ply: usize, depth: i32, diff: i32, p: &SearchParams) {
        let stm = self.board.stm;
        let idx = Self::corr_indices(&self.board.h, self.corr_hm_salt(p), self.corr_queen_salt(p));
        let w = depth.clamp(1, p.corr_max_depth);
        let scaled = (diff * 256).clamp(-32_768, 32_768);
        if let Some(sc) = &self.shared_corr {
            for (k, i) in idx.into_iter().enumerate() {
                sc.blend(k, stm, i, scaled, w);
            }
        } else {
            for (t, i) in self.corr_tables_mut().into_iter().zip(idx) {
                corr_blend(&mut t[stm][i], scaled, w);
            }
        }
        if let Some((pc, to)) = self.prev_move_key(ply) {
            corr_blend(&mut self.cont_corr[stm][pc][to], scaled, w);
        }
        if let Some((pc, to)) = self.prev2_move_key(ply) {
            corr_blend(&mut self.cont_corr2[stm][pc][to], scaled, w);
        }
        if p.corr_w_pair != 0 || p.corr_w_pair4 != 0 {
            if let Some((p1, t1)) = self.prev_move_key(ply) {
                if let Some((p2, t2)) = self.prev2_move_key(ply) {
                    corr_blend(&mut self.pair_corr[p2][t2][p1][t1], scaled, w);
                    self.pair_dirty = true;
                }
                if let Some((p4, t4)) = self.prev4_move_key(ply) {
                    corr_blend(&mut self.pair_corr4[p4][t4][p1][t1], scaled, w);
                    self.pair_dirty = true;
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn update_pv(&mut self, ply: usize, m: Mv) {
        self.pv[ply][ply] = m;
        let child_len = self.pv_len[ply + 1].max(ply + 1);
        for i in ply + 1..child_len {
            self.pv[ply][i] = self.pv[ply + 1][i];
        }
        self.pv_len[ply] = child_len;
    }
}

// ==========================================
// STAGED PSEUDO-LEGAL MOVE PICKER
// ==========================================
//
// TT move -> generate+score noisy -> good noisy -> killer 1 -> killer 2 -> countermove ->
// generate+score quiets -> quiets -> bad noisy. Quiet moves are only generated if the search
// actually gets that far; legality is checked by the caller when a move is picked.

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    TtMove,
    GenNoisy,
    GoodNoisy,
    Killer1,
    Killer2,
    Counter,
    GenQuiet,
    Quiet,
    BadNoisy,
    Done,
}

pub(crate) const GOOD_NOISY: i32 = 1 << 24;

/// Staged picker whose move list and scores live in `ctx.arena` slot `ply`; the picker itself
/// is a few dozen bytes of cursor state on the call frame.
pub(crate) struct MovePicker {
    pub(crate) ply: usize,
    pub(crate) stage: Stage,
    pub(crate) cur: usize,     // next unpicked noisy index (good noisy are selected to the front)
    pub(crate) n_noisy: usize,
    pub(crate) q_cur: usize,   // next unpicked quiet index
    pub(crate) q_end: usize,
    pub(crate) tt_move: Mv,
    pub(crate) killers: [Mv; 2],
    pub(crate) counter: Mv,
    pub(crate) specials: [Mv; 4],
    pub(crate) n_specials: usize,
    pub(crate) skip_quiets: bool,
    pub(crate) see_hist_div: i32,
    /// Never emitted from any stage (the singular-search exclusion).
    pub(crate) excluded: Mv,
}

impl MovePicker {
    pub(crate) fn new(ply: usize, tt_move: Mv, killers: [Mv; 2], counter: Mv, see_hist_div: i32, excluded: Mv) -> Self {
        Self {
            ply,
            stage: Stage::TtMove,
            cur: 0,
            n_noisy: 0,
            q_cur: 0,
            q_end: 0,
            tt_move,
            killers,
            counter,
            specials: [Mv::NONE; 4],
            n_specials: 0,
            skip_quiets: false,
            see_hist_div: see_hist_div.max(1),
            excluded,
        }
    }

    /// True until the picker has written anything into its arena slot.
    #[inline(always)]
    pub(crate) fn arena_untouched(&self) -> bool {
        matches!(self.stage, Stage::TtMove | Stage::GenNoisy)
    }

    /// Already emitted as a special (TT / killer / counter) or excluded: never emit again.
    #[inline(always)]
    pub(crate) fn is_special(&self, m: Mv) -> bool {
        (!self.excluded.is_none() && m == self.excluded) || self.specials[..self.n_specials].contains(&m)
    }

    #[inline(always)]
    pub(crate) fn take_special(&mut self, m: Mv) -> Option<Mv> {
        self.specials[self.n_specials] = m;
        self.n_specials += 1;
        Some(m)
    }

    pub(crate) fn next(&mut self, ctx: &mut SearchContext) -> Option<Mv> {
        let ply = self.ply;
        loop {
            if (self.stage == Stage::GenQuiet && !self.skip_quiets) || (self.stage == Stage::GenNoisy && ctx.order_w.cap_threat) {
                ctx.ensure_threats(ply);
            }
            // Disjoint field borrows: the board and histories are read while the arena is written.
            let (arena, b, cap_hist, qt) = ctx.split_for_scoring();
            match self.stage {
                Stage::TtMove => {
                    self.stage = Stage::GenNoisy;
                    if !self.is_special(self.tt_move) && b.is_pseudo_legal(self.tt_move) {
                        return self.take_special(self.tt_move);
                    }
                }
                Stage::GenNoisy => {
                    let buf = &mut arena.moves[ply];
                    buf.len = 0;
                    b.gen_noisy(buf);
                    self.n_noisy = buf.len;
                    let sc = &mut arena.scores[ply];
                    let (t, ct) = (&qt.threats[ply], qt.order_w.cap_threat);
                    for (slot, &m) in sc.iter_mut().zip(&buf.mv[..self.n_noisy]) {
                        let base = noisy_score_of(cap_hist, b, m, t, ct, qt.order_w.cap_div);
                        let under = matches!(m.promo(), Some(r) if r != QUEEN);
                        // Captures with a strong capture history may lose a little material
                        // and still be tried early (the threshold is never positive-only).
                        let ch = i32::from(cap_hist[b.mailbox[m.from()] as usize][m.to()][b.captured_role(m).unwrap_or(PAWN)][cap_threat_idx(t, m.to(), ct)]);
                        *slot = if under {
                            -GOOD_NOISY + base
                        } else if b.see_ge(m, -(ch / self.see_hist_div).max(0)) {
                            GOOD_NOISY + base
                        } else {
                            base - GOOD_NOISY / 2
                        };
                    }
                    self.cur = 0;
                    self.stage = Stage::GoodNoisy;
                }
                Stage::GoodNoisy => {
                    while self.cur < self.n_noisy {
                        let (m, s) = arena.select(ply, self.cur, self.n_noisy);
                        if s < GOOD_NOISY / 2 {
                            break; // the rest is bad noisy; left in place for BadNoisy
                        }
                        self.cur += 1;
                        if !self.is_special(m) {
                            return Some(m);
                        }
                    }
                    self.stage = Stage::Killer1;
                }
                Stage::Killer1 | Stage::Killer2 | Stage::Counter => {
                    let m = match self.stage {
                        Stage::Killer1 => self.killers[0],
                        Stage::Killer2 => self.killers[1],
                        _ => self.counter,
                    };
                    self.stage = match self.stage {
                        Stage::Killer1 => Stage::Killer2,
                        Stage::Killer2 => Stage::Counter,
                        _ => Stage::GenQuiet,
                    };
                    if !self.skip_quiets && !m.is_none() && !m.is_noisy() && !self.is_special(m) && b.is_pseudo_legal(m) {
                        return self.take_special(m);
                    }
                }
                Stage::GenQuiet => {
                    self.stage = Stage::Quiet;
                    let buf = &mut arena.moves[ply];
                    self.q_cur = self.n_noisy;
                    if !self.skip_quiets {
                        b.gen_quiet(buf);
                        let sc = &mut arena.scores[ply];
                        for (slot, &m) in sc[self.n_noisy..buf.len].iter_mut().zip(&buf.mv[self.n_noisy..buf.len]) {
                            *slot = qt.order(b, ply, m);
                        }
                    }
                    self.q_end = buf.len;
                }
                Stage::Quiet => {
                    while !self.skip_quiets && self.q_cur < self.q_end {
                        let (m, _) = arena.select(ply, self.q_cur, self.q_end);
                        self.q_cur += 1;
                        if !self.is_special(m) {
                            return Some(m);
                        }
                    }
                    self.stage = Stage::BadNoisy;
                }
                Stage::BadNoisy => {
                    while self.cur < self.n_noisy {
                        let (m, _) = arena.select(ply, self.cur, self.n_noisy);
                        self.cur += 1;
                        if !self.is_special(m) {
                            return Some(m);
                        }
                    }
                    self.stage = Stage::Done;
                }
                Stage::Done => return None,
            }
        }
    }
}

// ==========================================
// ALPHA-BETA SEARCH
// ==========================================

#[derive(Clone)]
pub(crate) struct RootMove {
    pub(crate) mv: Mv,
    pub(crate) score: i32,
    pub(crate) prev_score: i32,
    pub(crate) nodes: u64,
    pub(crate) pv: Vec<Mv>,
}

#[derive(Clone)]
pub(crate) struct ThreadResult {
    pub(crate) depth: i32,
    pub(crate) score: i32,
    pub(crate) best: Option<Mv>,
    pub(crate) pv: Vec<Mv>,
    /// Nodes this thread searched (vote weight / tie-break).
    pub(crate) nodes: u64,
}

impl ThreadResult {
    pub(crate) fn empty() -> Self {
        Self {
            depth: 0,
            score: -INF,
            best: None,
            pv: Vec::new(),
            nodes: 0,
        }
    }
}

/// Lazy SMP skip blocks: helper i skips iteration d when ((d + phase) / size) is odd, so
/// helpers spread over different depths (combined with per-thread window / RFP / LMR offsets).
pub(crate) const SMP_SKIP_SIZE: [i32; 20] = [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
pub(crate) const SMP_SKIP_PHASE: [i32; 20] = [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7];

#[inline(always)]
pub(crate) fn helper_skips(tid: usize, depth: i32) -> bool {
    if tid == 0 {
        return false;
    }
    let i = (tid - 1) % SMP_SKIP_SIZE.len();
    ((depth + SMP_SKIP_PHASE[i]) / SMP_SKIP_SIZE[i]) % 2 != 0
}

/// Check extension (A8 switch `ext_check`): one ply for a node in check while
/// ply < 2 * root_depth + ext_check_margin.
#[inline(always)]
pub(crate) fn check_extension(p: &SearchParams, in_check: bool, ply: usize, root_depth: i32) -> i32 {
    i32::from(in_check && p.ext_check != 0 && (ply as i32) < 2 * root_depth + p.ext_check_margin)
}

/// Reverse-futility margin: scales linearly with depth, shrinks when improving or at cut
/// nodes, widens on TT-PV positions, with the correction-history magnitude and near the
/// 50-move limit.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn rfp_margin(
    p: &SearchParams,
    thread_offset: i32,
    depth: i32,
    improving: bool,
    cut_node: bool,
    tt_pv: bool,
    corr_margin: i32,
    halfmoves: u16,
    opp_worsening: bool,
) -> i32 {
    let per_ply = (p.rfp_mult + thread_offset + p.rfp_ttpv * i32::from(tt_pv)
        - p.rfp_improving * i32::from(improving)
        - p.rfp_cutnode * i32::from(cut_node)
        - p.rfp_worsening * i32::from(opp_worsening))
    .max(10);
    let fifty = (i32::from(halfmoves) - p.fifty_start).max(0) * p.fifty_rfp;
    per_ply * depth + corr_margin + fifty
}

/// ProbCut candidates: legal-or-not captures that can reach `threshold` by SEE, in a private
/// stack buffer ordered by MVV + capture history. It never touches the ply's move arena, so
/// ProbCut and the MovePicker of the same node cannot alias.
pub(crate) const PROBCUT_MAX: usize = 64;

pub(crate) fn probcut_candidates(b: &Board, cap_hist: &CapHist, t: &Threats, cap_threat: bool, cap_div: i32, threshold: i32) -> ([Mv; PROBCUT_MAX], usize) {
    let mut all = MoveBuf::new();
    b.gen_noisy(&mut all);
    let mut moves = [Mv::NONE; PROBCUT_MAX];
    let mut scores = [0i32; PROBCUT_MAX];
    let mut n = 0;
    for &m in all.as_slice() {
        if n == PROBCUT_MAX {
            break;
        }
        if m.is_capture() && b.see_ge(m, threshold) {
            moves[n] = m;
            scores[n] = noisy_score_of(cap_hist, b, m, t, cap_threat, cap_div);
            n += 1;
        }
    }
    // Insertion sort, best first (n <= 64, usually < 8).
    for i in 1..n {
        let (m, s) = (moves[i], scores[i]);
        let mut j = i;
        while j > 0 && scores[j - 1] < s {
            moves[j] = moves[j - 1];
            scores[j] = scores[j - 1];
            j -= 1;
        }
        moves[j] = m;
        scores[j] = s;
    }
    (moves, n)
}

/// Singular-search beta: the TT score minus a depth-scaled margin (in 1/64 cp per ply), wider
/// on TT-PV positions searched off the PV.
#[inline(always)]
pub(crate) fn singular_beta(p: &SearchParams, tt_score: i32, depth: i32, tt_pv: bool, pv_node: bool, exact: bool) -> i32 {
    // D22: an exact TT bound (every move was searched) needs less margin (Reckless #821).
    let base = if exact { p.se_margin_base * p.se_exact_pct / 100 } else { p.se_margin_base };
    tt_score - (base + p.se_margin_ttpv * i32::from(tt_pv && !pv_node)) * depth / 64
}

/// Integral #252 as an idea (no licence there, so no code read): the singular margin
/// (1/64 cp per ply) shrinks by `se_tthist` when TT moves have been best (TT-move history at its
/// maximum) and widens as much when they have not. 0 = off.
#[inline(always)]
pub(crate) fn se_tthist_adjust(p: &SearchParams, depth: i32, tt_move_hist: i32) -> i32 {
    (i64::from(p.se_tthist) * i64::from(tt_move_hist) / i64::from(MAX_HISTORY)) as i32 * depth / 64
}

/// Double / triple singular-extension margins: base, plus a TT-PV term and a depth term
/// (depth * se_*_depth / 16); a capture TT move needs `se_triple_cap` more for a triple.
#[inline(always)]
pub(crate) fn singular_margins(p: &SearchParams, depth: i32, tt_pv: bool, tt_capture: bool) -> (i32, i32) {
    let tp = i32::from(tt_pv);
    let double = p.se_double_margin + p.se_double_ttpv * tp + p.se_double_depth * depth / 16;
    let triple = p.se_triple_margin + p.se_triple_ttpv * tp + p.se_triple_depth * depth / 16 + if tt_capture { p.se_triple_cap } else { 0 };
    (double, triple)
}

/// Extension of a singular TT move (the exclusion search returned `s < s_beta`): 1, plus one
/// below `s_beta - double margin`, plus one more below `s_beta - triple margin` (see
/// `singular_margins`). Double and triple extensions only off the PV and while the line has
/// used fewer than `se_double_max` of them.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn singular_extension(p: &SearchParams, s: i32, s_beta: i32, pv_node: bool, tt_capture: bool, double_ext: u8, depth: i32, tt_pv: bool) -> i32 {
    debug_assert!(s < s_beta);
    let mut ext = 1;
    if !pv_node && i32::from(double_ext) < p.se_double_max {
        let (dm, tm) = singular_margins(p, depth, tt_pv, tt_capture);
        ext += i32::from(s < s_beta - dm);
        ext += i32::from(s < s_beta - tm);
    }
    ext
}

/// Multi-cut: the exclusion search failed high (`s >= s_beta`) with `s_beta >= beta`, so other
/// moves refute too. Returns `s_beta` (6.6), or with `se_multicut_value` (A5) the exclusion score
/// itself (a fail-high bound, never below beta) unless it is a TB / mate score.
#[inline(always)]
pub(crate) fn multicut_value(p: &SearchParams, s: i32, s_beta: i32) -> i32 {
    debug_assert!(s >= s_beta);
    if p.se_multicut_value != 0 && s.abs() < TB_WIN_IN_MAX {
        s
    } else {
        s_beta
    }
}

/// A5: depth change of a TT move that is not singular when no multi-cut applies:
/// `-se_neg_ttbeta` when the TT score is at least beta, else `-se_neg_cut` at cut nodes, else
/// `-se_neg_alpha_ext` when `se_neg_alpha` is on and the TT score is at most alpha, else 0. The
/// defaults (one ply in every case) are the 6.6 negative extension.
#[inline(always)]
pub(crate) fn singular_negative_ext(p: &SearchParams, tt_score: i32, alpha: i32, beta: i32, cut_node: bool) -> i32 {
    if tt_score >= beta {
        -p.se_neg_ttbeta
    } else if cut_node {
        -p.se_neg_cut
    } else if p.se_neg_alpha != 0 && tt_score <= alpha {
        -p.se_neg_alpha_ext
    } else {
        0
    }
}

/// LMR adjustment shared by quiet and noisy moves, in 1/1024 ply: TT-PV positions reduce less,
/// cut nodes off the TT-PV reduce more, and so do nodes whose child level already produced more
/// than `lmr_cutoff_cnt` fail-highs.
#[inline(always)]
pub(crate) fn lmr_tt_adjust(p: &SearchParams, tt_pv: bool, cut_node: bool, child_cutoffs: u32) -> i32 {
    -p.lmr_ttpv * i32::from(tt_pv) + p.lmr_cut_nonpv * i32::from(cut_node && !tt_pv) + p.lmr_cutoff_w * i32::from(child_cutoffs > p.lmr_cutoff_cnt.max(0) as u32)
}

/// Everything a move's late-move reduction depends on.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LmrInputs {
    pub(crate) quiet: bool,
    pub(crate) pv_node: bool,
    pub(crate) cut_node: bool,
    pub(crate) improving: bool,
    pub(crate) tt_capture: bool,
    /// Killer or countermove.
    pub(crate) special: bool,
    pub(crate) hist: i32,
    pub(crate) tt_pv: bool,
    pub(crate) child_cutoffs: u32,
    /// Gives check or escapes one.
    pub(crate) check: bool,
    /// Lazy SMP diversity: this helper reduces late quiets one ply more.
    pub(crate) helper_extra: bool,
    /// The node has a TT move and this is another move.
    pub(crate) after_tt_move: bool,
    pub(crate) tt_move_hist: i32,
    pub(crate) opp_worsening: bool,
    /// |corrected - raw static eval| of the node in cp ("corrplexity", D24).
    pub(crate) corr: i32,
    /// D28: how often the node has raised alpha before this move.
    pub(crate) alpha_raises: i32,
    /// D37: the TT score is above alpha / the TT entry is at least as deep as the node.
    pub(crate) tt_above_alpha: bool,
    pub(crate) tt_deep: bool,
    /// D38: the node has no TT move.
    pub(crate) no_tt_move: bool,
    /// D46: the node's window is wider than 33/128 of the root's aspiration window.
    pub(crate) wide_window: bool,
}

/// History term of a reduction in 1/1024 ply: hist / div plies, clamped to +-lmr_hist_max
/// (whole plies with `lmr_int`).
#[inline(always)]
pub(crate) fn lmr_hist_term(p: &SearchParams, hist: i32, div: i32) -> i32 {
    let div = div.max(1);
    if p.lmr_int != 0 {
        let lim = p.lmr_hist_max / 1024;
        (hist / div).clamp(-lim, lim) * 1024
    } else {
        (i64::from(hist) * 1024 / i64::from(div)).clamp(-i64::from(p.lmr_hist_max), i64::from(p.lmr_hist_max)) as i32
    }
}

/// Late-move reduction in 1/1024 ply before clamping; `table` is `Tunables::lmr[d][m]`. The
/// caller clamps to [0, new_depth - 1] plies and truncates to whole plies.
#[inline(always)]
pub(crate) fn lmr_reduction(p: &SearchParams, table: i32, x: &LmrInputs) -> i32 {
    let b = |c: bool| i32::from(c);
    let mut r = if x.quiet {
        table + p.lmr_nonpv * b(!x.pv_node) + p.lmr_cut * b(x.cut_node) - p.lmr_improving * b(x.improving) + p.lmr_ttcap * b(x.tt_capture)
            - p.lmr_killer * b(x.special)
            - lmr_hist_term(p, x.hist - p.lmr_hist_offset, p.lmr_hist_div)
            + 1024 * b(x.helper_extra)
    } else {
        // Captures: a fraction of the quiet reduction, steered by capture history.
        table * p.lmr_cap_pct / 100 + p.lmr_cut * b(x.cut_node) - lmr_hist_term(p, x.hist, p.lmr_cap_div)
    };
    r += lmr_tt_adjust(p, x.tt_pv, x.cut_node, x.child_cutoffs);
    r -= p.lmr_check * b(x.check);
    if x.after_tt_move {
        r += (i64::from(p.lmr_tthist) * i64::from(x.tt_move_hist) / i64::from(MAX_HISTORY)) as i32;
    }
    // D28: every earlier alpha raise makes the later moves less likely to matter (Viridithas).
    r += p.lmr_alpha_raise * x.alpha_raises;
    // D37: TT-PV nodes whose TT entry still looks good (above alpha) or deep reduce less.
    r -= p.lmr_ttpv_val * b(x.tt_pv && x.tt_above_alpha) + p.lmr_ttpv_deep * b(x.tt_pv && x.tt_deep);
    // D38: a cut node without a TT move reduces more (Stockfish's IIR-like LMR term).
    r += p.lmr_cut_nott * b(x.cut_node && x.no_tt_move);
    // D46: a window that is wide next to the root's reduces less (Reckless #1044); D47: expected
    // all-nodes reduce more (Reckless #1022).
    r -= p.lmr_wide_window * b(x.wide_window);
    r += p.lmr_all_node * b(!x.pv_node && !x.cut_node);
    // D24: a node whose correction history moved the eval far is less certain: reduce less
    // (Stockfish: correction magnitude in LMR).
    r - p.lmr_worsening * b(x.opp_worsening) - x.corr * p.lmr_corr_w
}

/// A reduction in 1/1024 ply clamped to [0, max_plies] and truncated to whole plies.
#[inline(always)]
pub(crate) fn lmr_plies(r: i32, max_plies: i32) -> i32 {
    r.clamp(0, max_plies.max(0) * 1024) / 1024
}

/// Capture futility (S4): at lmr depth <= `fpc_depth` a capture whose static eval (with the
/// correction margin) plus `fpc_base + fpc_mult * lmr_depth`, the victim's value and capture
/// history / `fpc_hist_div` cannot reach alpha is not searched. The caller exempts positions in
/// check, promotions and checking moves. `fpc_depth` = 0 (the default) disables it.
#[inline(always)]
pub(crate) fn capture_futile(p: &SearchParams, eval: i32, lmr_depth: i32, victim: i32, hist: i32, alpha: i32) -> bool {
    p.fpc_depth > 0 && lmr_depth <= p.fpc_depth && eval + p.fpc_base + p.fpc_mult * lmr_depth + victim + hist / p.fpc_hist_div.max(1) <= alpha
}

/// History bonus for the quiet TT move of a TT fail-high cutoff (S2): `tt_cut_bonus_pct` % of
/// the depth bonus from depth `tt_cut_min_depth` on; 0 when the percentage is 0 (the default).
#[inline(always)]
pub(crate) fn tt_cut_bonus(p: &SearchParams, depth: i32, depth_bonus: i32) -> i32 {
    if p.tt_cut_bonus_pct <= 0 || depth < p.tt_cut_min_depth {
        0
    } else {
        depth_bonus * p.tt_cut_bonus_pct / 100
    }
}

/// Depth of the root search of an aspiration attempt after `fail_highs` consecutive fail-highs
/// (S1, `asp_fh_red`): `red` plies less per fail-high, never below 1. `red` = 0 searches the
/// iteration depth, as 6.5 did.
#[inline(always)]
pub(crate) fn aspiration_depth(depth: i32, fail_highs: i32, red: i32) -> i32 {
    (depth - red.max(0) * fail_highs.max(0)).clamp(1, depth.max(1))
}

/// Depth of the full-depth re-search after a reduced search failed high: one ply deeper when
/// the score beat the best so far by `deeper_margin + 2 * new_depth`, one ply shallower when
/// it is within `shallower_margin` of it.
#[inline(always)]
pub(crate) fn research_depth(p: &SearchParams, new_depth: i32, score: i32, best_score: i32) -> i32 {
    let deeper = score > best_score + p.deeper_margin + 2 * new_depth;
    let shallower = score < best_score + p.shallower_margin;
    new_depth + i32::from(deeper) - i32::from(shallower)
}

/// `lmp_ev_add`: at nodes of depth <= lmp_ev_depth whose static eval is not below alpha, the late-move limit
/// grows by this many moves (on 60 positions late-move pruning was wrong in 4.6 +- 0.4 % of the cases there, 0.3 % elsewhere).
#[inline(always)]
pub(crate) fn lmp_eval_add(p: &SearchParams, depth: i32, static_eval: i32, alpha: i32) -> i32 {
    if p.lmp_ev_add != 0 && depth <= p.lmp_ev_depth && static_eval != SCORE_NONE && static_eval >= alpha {
        p.lmp_ev_add
    } else {
        0
    }
}

#[inline(always)]
pub(crate) fn lmp_limit(base: i32, depth: i32, improving: bool) -> usize {
    let full = base + depth * depth;
    (if improving { full } else { full / 2 }).max(2) as usize
}

#[inline(always)]
pub(crate) fn tt_cutoff(t: &TTHit, alpha: i32, beta: i32) -> bool {
    match t.bound {
        Bound::Exact => true,
        Bound::Lower => t.score >= beta,
        Bound::Upper => t.score <= alpha,
        Bound::None => false,
    }
}

pub(crate) struct Searcher<'a> {
    pub(crate) sh: &'a SharedState,
    pub(crate) ctx: &'a mut SearchContext,
    pub(crate) limits: &'a SearchLimits,
    /// The shared, never-written parameters (`sh.tune.p`). A reference, not a copy: `alphabeta`
    /// binds it once per node, and read-only cache lines are shared by every core without traffic.
    pub(crate) p: &'a SearchParams,
    pub(crate) lmr_table: &'a [[i32; 64]; 64],
    pub(crate) tid: usize,
    pub(crate) nodes: u64,
    pub(crate) flushed: u64,
    pub(crate) seldepth: usize,
    pub(crate) root_depth: i32,
    pub(crate) nmp_min_ply: usize,
    pub(crate) stopped: bool,
    // Lazy SMP diversity: small per-thread offsets to pruning, reductions and windows.
    pub(crate) rfp_offset: i32,
    pub(crate) lmr_offset: i32,
    pub(crate) asp_offset: i32,
    /// Root best-move changes in the current iteration, and their half-decayed sum.
    pub(crate) best_changes: u32,
    pub(crate) instability: f64,
    /// Best move of the last completed iteration (mid-iteration stop test).
    pub(crate) committed_best: Mv,
    /// E1 optimism (`opt_scale`): running average of the iteration scores (SCORE_NONE before
    /// the first), the optimism it gives the root side, and that side.
    pub(crate) avg_score: i32,
    pub(crate) optimism: i32,
    pub(crate) root_stm: usize,
    /// D42 (`asp_sq_div`): running average of the iteration scores for the aspiration window.
    pub(crate) asp_avg: i32,
    /// D44 (`qs_tt_quiet`): quiet non-evasions on the current quiescence line (at most one).
    pub(crate) qs_quiets: u32,
    /// D46: width of the current root window (beta - alpha of the aspiration attempt).
    pub(crate) root_delta: i32,
}

impl<'a> Searcher<'a> {
    pub(crate) fn new(sh: &'a SharedState, ctx: &'a mut SearchContext, limits: &'a SearchLimits, tid: usize) -> Self {
        Self {
            sh,
            ctx,
            limits,
            p: &sh.tune.p,
            lmr_table: &sh.tune.lmr,
            tid,
            nodes: 0,
            flushed: 0,
            seldepth: 0,
            root_depth: 1,
            nmp_min_ply: 0,
            stopped: false,
            rfp_offset: (tid % 3) as i32 * 6,
            lmr_offset: i32::from(tid % 4 == 3),
            asp_offset: 4 * (tid % 4) as i32,
            best_changes: 0,
            instability: 0.0,
            committed_best: Mv::NONE,
            avg_score: SCORE_NONE,
            optimism: 0,
            root_stm: WHITE,
            asp_avg: SCORE_NONE,
            qs_quiets: 0,
            root_delta: 2 * INF,
        }
    }

    /// Lazy SMP depth skipping for helpers (`smp_skip` = 1, the 6.4 skip blocks); the final
    /// iteration is never skipped.
    #[inline(always)]
    pub(crate) fn skips_iteration(&self, iter_depth: i32, max_depth: i32) -> bool {
        self.p.smp_skip == 1 && iter_depth < max_depth && helper_skips(self.tid, iter_depth)
    }

    /// Depth searched in iteration `iter_depth`: with `smp_skip` = 2 odd helpers search one ply
    /// deeper than the iteration (never beyond `max_depth`); otherwise the iteration depth.
    #[inline(always)]
    pub(crate) fn iteration_depth(&self, iter_depth: i32, max_depth: i32) -> i32 {
        if self.p.smp_skip == 2 && self.tid % 2 == 1 {
            (iter_depth + 1).min(max_depth)
        } else {
            iter_depth
        }
    }

    /// Draw score with a +-draw_jitter wobble from the node counter (Stockfish's value_draw):
    /// keeps the search from settling into a repetition it cannot tell apart from an equal
    /// position.
    #[inline(always)]
    pub(crate) fn draw_score(&self) -> i32 {
        self.p.draw_jitter * ((self.nodes & 2) as i32 - 1)
    }

    #[inline(always)]
    pub(crate) fn lmr(&self, depth: i32, move_count: usize) -> i32 {
        self.lmr_table[depth.clamp(0, 63) as usize][move_count.min(63)]
    }

    #[inline(always)]
    pub(crate) fn history_bonus(&self, depth: i32) -> i32 {
        (self.p.hist_bonus_mult * depth * depth + self.p.hist_bonus_lin * depth).min(self.p.hist_bonus_max)
    }

    pub(crate) fn flush_nodes(&mut self) -> u64 {
        let delta = self.nodes - self.flushed;
        self.flushed = self.nodes;
        self.sh.nodes.fetch_add(delta, Ordering::Relaxed) + delta
    }

    #[cold]
    pub(crate) fn check_stop(&mut self) {
        let sig = &self.sh.signals;
        if sig.stop.load(Ordering::Relaxed) {
            self.stopped = true;
            return;
        }
        let total = self.flush_nodes();
        if self.limits.max_nodes > 0 && total >= self.limits.max_nodes {
            sig.stop.store(true, Ordering::Relaxed);
            self.stopped = true;
            return;
        }
        if self.tid == 0 {
            if let Some(hard) = self.limits.hard_time {
                if !sig.ponder.load(Ordering::Relaxed) && sig.timing.active_elapsed() >= hard {
                    sig.stop.store(true, Ordering::Relaxed);
                    self.stopped = true;
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn tick(&mut self) -> bool {
        self.nodes += 1;
        if self.nodes & 1023 == 0 {
            self.check_stop();
        }
        self.stopped
    }

    pub(crate) fn evaluate(&mut self, ply: usize) -> i32 {
        let sh = self.sh;
        match &sh.eval {
            Evaluator::Nnue(net) => {
                self.ctx.ensure_accumulator(ply, net);
                let ctx = &*self.ctx;
                let [xw, xb] = ctx.x_at[ply];
                let xs = [&ctx.acc[usize::from(xw)].x[WHITE], &ctx.acc[usize::from(xb)].x[BLACK]];
                let raw = nnue_eval_x(net, &ctx.acc[ply], xs, &ctx.board);
                let mut e = nnue_material_scale(&ctx.board, raw, self.p.eval_mat_npm, self.p.eval_mat_pawn);
                // E1: the root side's optimism, worth more with more material on the board.
                if self.optimism != 0 {
                    let opt = if ctx.board.stm == self.root_stm { self.optimism } else { -self.optimism };
                    e = (e + opt * (self.p.opt_base + non_pawn_material(&ctx.board)) / 32768).clamp(-EVAL_MAX, EVAL_MAX);
                }
                finalize_nnue(&ctx.board, e)
            }
            Evaluator::Classical(p) => {
                let b = &self.ctx.board;
                let w = classical_eval_white(b, p);
                finalize_classical(b, if b.stm == WHITE { w } else { -w })
            }
        }
    }

    #[inline(always)]
    pub(crate) fn tt_eval_or_compute(&mut self, tt: Option<TTHit>, ply: usize) -> i32 {
        match tt {
            Some(t) if t.eval.abs() <= EVAL_MAX => t.eval,
            _ => self.evaluate(ply),
        }
    }

    /// Plays `m` on the thread board, prefetches the child's TT bucket and, for captures,
    /// promotions and king moves, the NNUE feature rows the lazy replay will read.
    #[inline(always)]
    pub(crate) fn make(&mut self, ply: usize, m: Mv, cont: Option<(usize, usize)>) {
        self.ctx.do_move(ply, m, cont);
        self.sh.tt.prefetch(self.ctx.board.h.key ^ tt_fifty_salt(self.p, self.ctx.board.halfmoves));
        if let Evaluator::Nnue(net) = &self.sh.eval {
            if !m.is_none() && (m.is_capture() || m.promo().is_some() || self.ctx.board.mailbox[m.to()] as usize % 6 == KING) {
                let d = &self.ctx.dirty[ply + 1];
                for persp in [WHITE, BLACK] {
                    if d.refresh[persp] {
                        continue; // the Finny refresh reads a different row set
                    }
                    let ksq = d.ksq[persp] as usize;
                    for &(p, sq) in d.adds[..d.na as usize].iter().chain(&d.subs[..d.ns as usize]) {
                        net.prefetch_feature(feature_index(persp, ksq, p as usize, sq as usize));
                    }
                }
            }
        }
    }

    pub(crate) fn qsearch(&mut self, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        if self.tick() {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        let checkers = self.ctx.board.checkers();
        let in_check = checkers != 0;
        if ply >= MAX_PLY - 1 {
            return if in_check { 0 } else { self.evaluate(ply) };
        }
        if self.ctx.board.insufficient_material() {
            return 0;
        }
        let halfmoves = self.ctx.board.halfmoves;
        // 50-move rule, unless the side to move is checkmated (mate takes precedence).
        if halfmoves >= 100 && (!in_check || self.ctx.board.has_legal_move()) {
            return 0;
        }
        let sh = self.sh;
        let pv_node = beta - alpha > 1;
        let key = self.ctx.board.h.key ^ tt_fifty_salt(self.p, halfmoves);

        let tt = sh.tt.probe(key, ply);
        if let Some(t) = tt {
            // Same 50-move guard as the main search: near the limit a stored score may hide
            // a draw that the clock is about to force.
            if !pv_node && halfmoves < 90 && tt_cutoff(&t, alpha, beta) {
                return t.score;
            }
        }

        let mut raw_eval = SCORE_NONE;
        let mut best;
        let stand_pat;
        let mut corr_mag = 0;
        if in_check {
            best = -INF;
            stand_pat = -INF;
        } else {
            raw_eval = self.tt_eval_or_compute(tt, ply);
            let mut sp = self.ctx.corrected_eval(raw_eval, ply, self.p);
            corr_mag = (sp - raw_eval).abs();
            if let Some(t) = tt {
                if t.score.abs() < TB_WIN_IN_MAX
                    && ((t.bound == Bound::Lower && t.score > sp) || (t.bound == Bound::Upper && t.score < sp))
                {
                    sp = t.score;
                }
            }
            stand_pat = sp;
            if stand_pat >= beta {
                if tt.is_none() {
                    sh.tt.store(key, 0, ply, stand_pat, raw_eval, Bound::Lower, 0, PvFlags::NONE);
                }
                // Off the PV a non-decisive stand-pat cutoff returns a value between the stand
                // pat and beta (still a fail-high).
                return if self.p.qs_sp_blend != 0 && !pv_node && stand_pat.abs() < TB_WIN_IN_MAX { (stand_pat + beta) / 2 } else { stand_pat };
            }
            alpha = alpha.max(stand_pat);
            best = stand_pat;
        }

        // Generate into this ply's arena slot (children only touch slots > ply). In check all
        // evasions are generated; quiet evasions are ordered by butterfly + continuation
        // history so the most plausible escapes are tried before the evasion cap applies.
        let tt_move = Mv(tt.map_or(0, |t| t.mv));
        let evasion_threat = self.p.qs_evasion_threat;
        // D44: the TT has a quiet best move here from a bound that is not a fail-low (Integral
        // #238): search it too (1), or every quiet move (2). Once per quiescence line.
        let tt_quiet = self.p.qs_tt_quiet > 0
            && !in_check
            && !pv_node
            && self.qs_quiets == 0
            && !tt_move.is_none()
            && !tt_move.is_noisy()
            && tt.is_some_and(|t| t.bound != Bound::Upper)
            && self.ctx.board.is_pseudo_legal(tt_move);
        let all_quiets = tt_quiet && self.p.qs_tt_quiet >= 2;
        let n = {
            let (arena, b, _, _) = self.ctx.split_for_scoring();
            let buf = &mut arena.moves[ply];
            buf.len = 0;
            b.gen_noisy(buf);
            if in_check || all_quiets {
                b.gen_quiet(buf);
            } else if tt_quiet {
                buf.push(tt_move);
            }
            buf.len
        };
        // Qsearch never updates capture history, so the threat map (for the capture-history
        // slot and the evasion order) is only built when there is something to order.
        let cap_threat = self.ctx.order_w.cap_threat && n >= 2;
        if in_check || cap_threat || all_quiets {
            self.ctx.ensure_threats(ply);
        }
        {
            let (arena, b, cap_hist, qt) = self.ctx.split_for_scoring();
            let buf = &arena.moves[ply];
            let sc = &mut arena.scores[ply];
            let t = &qt.threats[ply];
            for (slot, &m) in sc.iter_mut().zip(buf.as_slice()) {
                *slot = if m == tt_move {
                    1 << 26
                } else if m.is_noisy() {
                    (1 << 20) + noisy_score_of(cap_hist, b, m, t, cap_threat, qt.order_w.cap_div)
                } else {
                    // Quiet evasions: blocks on squares the opponent attacks come later.
                    let unsafe_block = b.mailbox[m.from()] as usize % 6 != KING && t.all & bit(m.to()) != 0;
                    qt.order(b, ply, m) - if unsafe_block { evasion_threat } else { 0 }
                };
            }
        }

        let pinned = self.ctx.board.pinned();
        let mut legal = 0usize;
        let mut quiet_evasions = 0;
        let mut best_move = 0u16;
        // D5: the last move's target square (a recapture there is never move-count pruned).
        let qs_limit = self.p.qs_move_limit.max(0) as usize;
        let prev_to = if ply > 0 && !self.ctx.moves[ply - 1].is_none() { self.ctx.moves[ply - 1].to() } else { 64 };
        let qs_npm = qs_limit > 0 && !in_check && self.ctx.board.has_non_pawn_material(self.ctx.board.stm);
        for i in 0..n {
            let (m, _) = self.ctx.arena.select(ply, i, n);
            let b = &self.ctx.board;
            if !b.is_legal(m, checkers, pinned) {
                continue;
            }
            legal += 1;
            // D33: a capture on the last move's square is never pruned (Sirius #268).
            let recap_kept = self.p.qs_recap_keep != 0 && m.to() == prev_to;
            if !in_check && !recap_kept {
                if qs_npm && legal > qs_limit && best > -TB_WIN_IN_MAX && m.promo().is_none() && m.to() != prev_to && !b.gives_check(m) {
                    continue;
                }
                if m.promo().is_none() {
                    let futility = stand_pat + b.captured_role(m).map_or(0, |r| ORDER_VALUE[r]) + self.p.qs_futility + corr_mag * self.p.qs_corr_pct / 100;
                    if futility <= alpha {
                        best = best.max(futility);
                        continue;
                    }
                }
                // D23: a capture with good capture history may lose more material in SEE
                // (Reckless #1113, history / 48).
                let see_hist = if self.p.qs_see_hist_div > 0 && m.is_noisy() {
                    let th = cap_threat_idx(&self.ctx.threats[ply], m.to(), cap_threat);
                    i32::from(self.ctx.cap_hist[b.mailbox[m.from()] as usize][m.to()][b.captured_role(m).unwrap_or(PAWN)][th]) / self.p.qs_see_hist_div
                } else {
                    0
                };
                if !b.see_ge(m, -self.p.qs_see_margin - see_hist) {
                    continue;
                }
            } else if !m.is_noisy() {
                // Only cap quiet evasions once a non-losing line exists; until then every
                // evasion is searched, so a mate escape is never pruned away.
                if quiet_evasions >= self.p.qs_evasions && best > -TB_WIN_IN_MAX {
                    continue;
                }
                quiet_evasions += 1;
            }
            // D44: a quiet move out of check uses up the line's one quiet.
            let quiet_line = !in_check && !m.is_noisy();
            self.qs_quiets += u32::from(quiet_line);
            self.make(ply, m, None);
            let score = -self.qsearch(ply + 1, -beta, -alpha);
            self.ctx.undo_move(ply);
            self.qs_quiets -= u32::from(quiet_line);
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    best_move = m.0;
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }
        if in_check && legal == 0 {
            return -MATE + ply as i32;
        }
        debug_assert!(best > -INF, "a legal evasion was always searched");
        if best > beta && best.abs() < TB_WIN_IN_MAX && self.p.qs_sp_blend != 0 && !pv_node {
            best = (best + beta) / 2;
        }
        let bound = if best >= beta { Bound::Lower } else { Bound::Upper };
        sh.tt.store(key, 0, ply, best, raw_eval, bound, best_move, PvFlags::sticky(tt.is_some_and(|t| t.pv)));
        best
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alphabeta(&mut self, mut depth: i32, ply: usize, mut alpha: i32, mut beta: i32, cut_node: bool, excluded: Mv) -> i32 {
        let sh = self.sh;
        let p = self.p;
        let pv_node = beta - alpha > 1;
        self.ctx.pv_len[ply] = ply;
        let checkers = self.ctx.board.checkers();
        let in_check = checkers != 0;
        depth += check_extension(p, in_check, ply, self.root_depth);
        if depth <= 0 {
            return self.qsearch(ply, alpha, beta);
        }
        if self.tick() {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        if ply >= MAX_PLY - 1 {
            return if in_check { 0 } else { self.evaluate(ply) };
        }
        let key = self.ctx.board.h.key;
        let halfmoves = self.ctx.board.halfmoves;
        let stm = self.ctx.board.stm;
        // TT accesses use the salted key (D26); repetition detection keeps the position key.
        let tt_key = key ^ tt_fifty_salt(p, halfmoves);

        // ---- Draws & mate-distance pruning: always before any TT cutoff ----
        if excluded.is_none() {
            if self.ctx.board.insufficient_material() {
                return 0;
            }
            if halfmoves >= 100 && (!in_check || self.ctx.board.has_legal_move()) {
                return self.draw_score();
            }
            if self.ctx.is_repetition(ply, key, halfmoves) {
                return self.draw_score();
            }
            // Upcoming repetition: one reversible move recreates a position of the search path,
            // so the side to move can claim at least a draw.
            if p.cuckoo != 0 && ply > 0 {
                let draw = self.draw_score();
                if alpha < draw && self.ctx.has_game_cycle(ply, key, halfmoves) {
                    // D18: the correction histories learn this node's draw score as exact
                    // (Integral #241: +3.4 at 40+0.4).
                    if p.corr_rep_draw != 0 && !in_check {
                        let raw = self.evaluate(ply);
                        let static_eval = self.ctx.corrected_eval(raw, ply, p);
                        self.ctx.update_correction(ply, depth, draw - static_eval, p);
                    }
                    alpha = draw;
                    if alpha >= beta {
                        return alpha;
                    }
                }
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }
        self.ctx.set_key(ply, key);
        let alpha_orig = alpha;

        // ---- Transposition table (never consulted for cutoffs in singular searches) ----
        let tt = if excluded.is_none() { sh.tt.probe(tt_key, ply) } else { None };
        let tt_move = Mv(tt.map_or(0, |t| t.mv));
        // Sticky TT-PV (Stockfish's ttPv): set on PV nodes and on positions the TT remembers as
        // PV. A singular search (no TT probe) inherits the flag of its own node. It widens RFP
        // margins, reduces less in LMR, and scales the singular margin.
        let tt_pv = if excluded.is_none() { pv_node || tt.is_some_and(|t| t.pv) } else { self.ctx.tt_pv[ply] };
        self.ctx.tt_pv[ply] = tt_pv;
        // Near the 50-move limit a stored score may hide a draw the clock is about to force:
        // from `fifty_start` the entry must be deeper, and from 90 half-moves it is never used.
        let near_fifty = i32::from(halfmoves) >= p.fifty_start;
        if let Some(t) = tt {
            // D29: a fail-high entry must be deeper than the node (Stockfish, Obsidian).
            let need = depth + if near_fifty { p.fifty_tt_depth } else { 0 } + i32::from(p.tt_cut_fh_deeper != 0 && t.score >= beta);
            // D30: at shallow depth only the bound the node type expects cuts (Stockfish).
            let node_ok = depth > p.tt_cut_node_depth || cut_node == (t.score >= beta);
            if !pv_node && t.depth >= need && halfmoves < 90 && node_ok && tt_cutoff(&t, alpha, beta) {
                // S2: a fail-high cutoff teaches the quiet histories its TT move.
                if p.tt_cut_bonus_pct > 0 && t.score >= beta {
                    let bonus = tt_cut_bonus(p, depth, self.history_bonus(depth));
                    if bonus > 0 && !tt_move.is_noisy() && self.ctx.board.is_pseudo_legal(tt_move) {
                        let (from, to) = (tt_move.from(), tt_move.to());
                        let role = self.ctx.board.mailbox[from] as usize % 6;
                        self.ctx.ensure_threats(ply);
                        self.ctx.update_quiet(ply, stm, from, to, role, bonus);
                    }
                }
                return t.score;
            }
        }

        // ---- Syzygy WDL right after zeroing moves ----
        if excluded.is_none() && halfmoves == 0 {
            if let Some(sz) = &sh.syzygy {
                if let Some(wdl) = sz.wdl(&self.ctx.board) {
                    sh.tbhits.fetch_add(1, Ordering::Relaxed);
                    let (score, bound) = match wdl {
                        Wdl::Win => (TB_WIN - ply as i32, Bound::Lower),
                        Wdl::Loss => (-TB_WIN + ply as i32, Bound::Upper),
                        _ => (0, Bound::Exact),
                    };
                    if bound == Bound::Exact
                        || (bound == Bound::Lower && score >= beta)
                        || (bound == Bound::Upper && score <= alpha)
                    {
                        sh.tt.store(tt_key, (depth + 6).min(MAX_PLY as i32), ply, score, SCORE_NONE, bound, 0, PvFlags::sticky(tt_pv));
                        return score;
                    }
                }
            }
        }

        // ---- Static evaluation ----
        let raw_eval;
        let static_eval;
        let mut eval;
        if in_check {
            raw_eval = SCORE_NONE;
            static_eval = SCORE_NONE;
            eval = SCORE_NONE;
        } else if !excluded.is_none() {
            static_eval = self.ctx.static_eval[ply];
            raw_eval = static_eval;
            eval = static_eval;
        } else {
            raw_eval = self.tt_eval_or_compute(tt, ply);
            static_eval = self.ctx.corrected_eval(raw_eval, ply, p);
            eval = static_eval;
            match tt {
                Some(t) => {
                    if !near_fifty
                        && t.score.abs() < TB_WIN_IN_MAX
                        && ((t.bound == Bound::Lower && t.score > eval)
                            || (t.bound == Bound::Upper && t.score < eval)
                            || t.bound == Bound::Exact)
                    {
                        eval = t.score;
                    }
                }
                None => sh.tt.store(tt_key, 0, ply, 0, raw_eval, Bound::None, 0, PvFlags::sticky(tt_pv)),
            }
        }
        self.ctx.static_eval[ply] = static_eval;
        // D3: the opponent's last quiet move learns from the static-eval swing it caused (its
        // own eval before the move against ours after it). Only on a node's first visit (no TT
        // entry yet), as Stockfish does: re-searches and later iterations would otherwise pile
        // the same bonus onto the same move.
        if p.hist_ed_w > 0 && excluded.is_none() && !in_check && ply > 0 && tt.is_none() {
            let prev = self.ctx.static_eval[ply - 1];
            if prev != SCORE_NONE && prev.abs() < TB_WIN_IN_MAX && static_eval.abs() < TB_WIN_IN_MAX {
                let bonus = (-p.hist_ed_w * (prev + static_eval)).clamp(p.hist_ed_lo, p.hist_ed_hi) + p.hist_ed_base;
                self.ctx.reward_prior_butterfly(ply, bonus);
            }
        }
        // Structural correction magnitude: positions the correction histories disagree with
        // the raw evaluation on get slightly wider pruning margins.
        let corr_mag = if in_check || !excluded.is_none() { 0 } else { (static_eval - raw_eval).abs() };
        let corr_margin = corr_mag * p.corr_margin_pct / 100;
        let improving = !in_check && ply >= 2 && {
            let prev = if self.ctx.static_eval[ply - 2] != SCORE_NONE {
                self.ctx.static_eval[ply - 2]
            } else if ply >= 4 {
                self.ctx.static_eval[ply - 4]
            } else {
                SCORE_NONE
            };
            prev != SCORE_NONE && static_eval > prev
        };
        self.ctx.killers[ply + 2] = [Mv::NONE; 2];
        self.ctx.cutoff_cnt[ply + 2] = 0;
        // The opponent's last move worsened their own static eval.
        let opp_worsening = !in_check && ply > 0 && self.ctx.static_eval[ply - 1] != SCORE_NONE && static_eval > -self.ctx.static_eval[ply - 1];
        // ---- Hindsight depth adjustment from the parent's reduction ----
        if excluded.is_none() && !in_check && ply > 0 {
            let prior_r = self.ctx.reductions[ply - 1];
            if p.hd_ext_r > 0 && prior_r >= p.hd_ext_r && !opp_worsening && (ply as i32) + depth < 2 * self.root_depth + p.ext_margin {
                depth += 1;
            }
            if p.hd_red_sum > 0
                && p.hd_red_r > 0
                && prior_r >= p.hd_red_r
                && depth >= 2
                && self.ctx.static_eval[ply - 1] != SCORE_NONE
                && static_eval + self.ctx.static_eval[ply - 1] > p.hd_red_sum
            {
                depth -= 1;
            }
        }

        // ---- Whole-node pruning ----
        if !pv_node && !in_check && excluded.is_none() {
            // Reverse futility pruning
            let margin = rfp_margin(p, self.rfp_offset, depth, improving, cut_node, tt_pv, corr_margin, halfmoves, opp_worsening);
            // D6: optionally never with a quiet TT move.
            let rfp_tt_ok = p.rfp_quiet_tt == 0 || tt_move.is_none() || tt_move.is_noisy();
            if depth <= p.rfp_depth && eval < TB_WIN_IN_MAX && beta > -TB_WIN_IN_MAX && eval - margin >= beta && rfp_tt_ok {
                return (eval + beta) / 2;
            }
            // Razoring (D31: optionally only at expected all-nodes)
            if depth <= p.razor_depth
                && (p.razor_all_only == 0 || !cut_node)
                && alpha < TB_WIN_IN_MAX
                && eval + p.razor_base + p.razor_mult * depth + p.razor_sq * depth * depth <= alpha
            {
                let q = self.qsearch(ply, alpha, alpha + 1);
                if q <= alpha {
                    return q;
                }
            }
            // Null-move pruning: not after a null move, not when the TT already proves a
            // fail-low, not without non-pawn material (zugzwang), verified at high depth.
            let after_null = ply > 0 && self.ctx.moves[ply - 1].is_none();
            let tt_fail_low = tt.is_some_and(|t| t.bound == Bound::Upper && t.score < beta);
            // D35: a lower-bound TT move that wins a knight or more is a threat the null move
            // would ignore (Reckless #671, from Seer).
            let tt_wins_piece = p.nmp_ttcap_guard != 0
                && tt.is_some_and(|t| t.bound == Bound::Lower)
                && tt_move.is_capture()
                && self.ctx.board.captured_role(tt_move).is_some_and(|r| r != PAWN);
            if !after_null
                && !tt_wins_piece
                && (p.nmp_cut_only == 0 || cut_node)
                && ply >= self.nmp_min_ply
                && depth >= p.nmp_min_depth
                && eval >= beta
                && static_eval >= beta
                && beta > -TB_WIN_IN_MAX
                && !tt_fail_low
                && halfmoves < 90
                && self.ctx.board.has_non_pawn_material(stm)
            {
                let r = p.nmp_base + depth / p.nmp_depth_div + ((eval - beta) / p.nmp_eval_div).min(p.nmp_eval_max);
                self.ctx.reductions[ply] = 0;
                self.make(ply, Mv::NONE, None);
                let score = -self.alphabeta(depth - r, ply + 1, -beta, -beta + 1, !cut_node, Mv::NONE);
                self.ctx.undo_move(ply);
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    // Never return an unproven mate from a null-move search.
                    let score = if score >= TB_WIN_IN_MAX { beta } else { score };
                    if depth < p.nmp_verify_depth || self.nmp_min_ply > 0 {
                        return score;
                    }
                    self.nmp_min_ply = ply + (3 * (depth - r) / 4).max(0) as usize;
                    let v = self.alphabeta(depth - r, ply, beta - 1, beta, false, Mv::NONE);
                    self.nmp_min_ply = 0;
                    if self.stopped {
                        return 0;
                    }
                    if v >= beta {
                        return score;
                    }
                }
            }
            // ProbCut, gated by the TT. Candidates live in a private stack buffer (see
            // `probcut_candidates`), filtered by SEE >= pc_beta - static_eval and ordered by
            // MVV + capture history, then verified with qsearch and a reduced search.
            let pc_beta = beta + p.pc_margin - p.pc_improving * i32::from(improving);
            let tt_blocks = tt.is_some_and(|t| t.bound != Bound::None && t.depth >= depth - p.pc_tt_depth && t.score < pc_beta);
            if depth >= p.pc_depth && beta.abs() < TB_WIN_IN_MAX && !tt_blocks {
                let cap_threat = self.ctx.order_w.cap_threat;
                if cap_threat {
                    self.ctx.ensure_threats(ply);
                }
                self.ctx.reductions[ply] = 0;
                let (pc_moves, n) = probcut_candidates(&self.ctx.board, &self.ctx.cap_hist, &self.ctx.threats[ply], cap_threat, self.ctx.order_w.cap_div, pc_beta - static_eval);
                let pinned = self.ctx.board.pinned();
                for &m in &pc_moves[..n] {
                    let b = &self.ctx.board;
                    if !b.is_legal(m, checkers, pinned) {
                        continue;
                    }
                    let cont = Some((b.mailbox[m.from()] as usize, m.to()));
                    self.make(ply, m, cont);
                    let mut score = -self.qsearch(ply + 1, -pc_beta, -pc_beta + 1);
                    if score >= pc_beta && !self.stopped {
                        score = -self.alphabeta(depth - p.pc_red, ply + 1, -pc_beta, -pc_beta + 1, !cut_node, Mv::NONE);
                    }
                    self.ctx.undo_move(ply);
                    if self.stopped {
                        return 0;
                    }
                    if score >= pc_beta {
                        sh.tt.store(tt_key, depth - p.pc_red + 1, ply, score, raw_eval, Bound::Lower, m.0, PvFlags::sticky(tt_pv));
                        // D40: the capture that settled the node learns it (Stockfish 69ad466).
                        if p.pc_hist_pct > 0 {
                            let b = &self.ctx.board;
                            let (p12, victim) = (b.mailbox[m.from()] as usize, b.captured_role(m).unwrap_or(PAWN));
                            let th = cap_threat_idx(&self.ctx.threats[ply], m.to(), cap_threat);
                            let bonus = self.history_bonus(depth - p.pc_red + 1) * p.pc_hist_pct / 100;
                            hist_gravity16(&mut self.ctx.cap_hist[p12][m.to()][victim][th], bonus);
                        }
                        // D15: fail-firm ProbCut, a non-decisive score pulled a quarter of the way
                        // to beta (Reckless #759).
                        return if p.pc_firm != 0 && score.abs() < TB_WIN_IN_MAX { (3 * score + beta) / 4 } else { score };
                    }
                }
            }
        }

        // ---- Internal iterative reduction ----
        if (pv_node || cut_node) && depth >= p.iir_depth && tt_move.is_none() && excluded.is_none() {
            depth -= 1;
        }

        // D4: small ProbCut in check (whole-node pruning skips checked nodes): a TT capture with
        // a deep enough lower bound far above beta settles a non-PV node.
        if p.pc_small_margin > 0 && in_check && !pv_node && excluded.is_none() && !tt_move.is_none() && tt_move.is_noisy() {
            if let Some(t) = tt {
                let pc_small_beta = beta + p.pc_small_margin;
                if matches!(t.bound, Bound::Lower | Bound::Exact)
                    && t.depth >= depth - p.pc_small_depth
                    && t.score >= pc_small_beta
                    && t.score.abs() < TB_WIN_IN_MAX
                    && beta.abs() < TB_WIN_IN_MAX
                {
                    return pc_small_beta;
                }
            }
        }

        // ---- Move loop ----
        let (killers, counter) = self.ctx.picker_specials(ply, p);
        let mut picker = MovePicker::new(ply, tt_move, killers, counter, p.mp_see_hist_div, excluded);
        let tt_capture = !tt_move.is_none() && tt_move.is_noisy();
        let pinned = self.ctx.board.pinned();
        let has_npm = self.ctx.board.has_non_pawn_material(stm);
        // D11 / D12 / D34: the squares from which each piece type would give direct check.
        let guards = p.lmp_check_guard != 0 || p.fp_check_guard != 0 || p.see_check_guard != 0;
        let check_sq = if guards { self.ctx.board.check_squares() } else { [0; 6] };
        // D32: singular searches start deeper at former-PV nodes, shallower off the TT-PV.
        let se_min_depth = p.se_depth + p.se_formerpv_depth * i32::from(tt_pv && !pv_node) - p.se_nonttpv_red * i32::from(!tt_pv);
        // D28: alpha raises so far (each makes the later moves reduce more).
        let mut alpha_raises = 0i32;

        let mut best_score = -INF;
        let mut best_move = Mv::NONE;
        let mut move_count = 0usize;
        let mut quiets_tried = [(0usize, 0usize, 0usize); 64];
        let mut n_quiets = 0usize;
        let mut caps_tried = [(0usize, 0usize, 0usize, 0usize); 32];
        let mut n_caps = 0usize;
        let cap_threat = self.ctx.order_w.cap_threat;
        let (mut tt_searched, mut tt_failed_low) = (false, false);

        while let Some(m) = picker.next(self.ctx) {
            debug_assert!(excluded.is_none() || m != excluded, "the picker filters the excluded move");
            if !self.ctx.board.is_legal(m, checkers, pinned) {
                continue;
            }
            move_count += 1;
            let quiet = !m.is_noisy();
            if quiet || cap_threat {
                self.ctx.ensure_threats(ply);
            }
            let b = &self.ctx.board;
            let (from, to) = (m.from(), m.to());
            let p12 = b.mailbox[from] as usize;
            let role = p12 % 6;
            let victim = b.captured_role(m).unwrap_or(PAWN);
            let th = cap_threat_idx(&self.ctx.threats[ply], to, cap_threat);
            let hist = if quiet { self.ctx.quiet().hist(b, ply, m) } else { i32::from(self.ctx.cap_hist[p12][to][victim][th]) };
            // Everything this move's late-move reduction depends on; `check` gets the gives-check
            // part once the move is made.
            let mut lx = LmrInputs {
                quiet,
                pv_node,
                cut_node,
                improving,
                tt_capture,
                special: m == killers[0] || m == killers[1] || m == counter,
                hist,
                tt_pv,
                child_cutoffs: self.ctx.cutoff_cnt[ply + 1],
                check: in_check,
                helper_extra: move_count > 10 && self.lmr_offset != 0,
                after_tt_move: !tt_move.is_none() && m != tt_move,
                tt_move_hist: self.ctx.tt_move_hist,
                opp_worsening,
                corr: corr_mag,
                alpha_raises,
                tt_above_alpha: tt.is_some_and(|t| t.score > alpha),
                tt_deep: tt.is_some_and(|t| t.depth >= depth),
                no_tt_move: tt_move.is_none(),
                wide_window: i64::from(beta - alpha) * 128 > 33 * i64::from(self.root_delta),
            };

            // Move-level pruning. Nothing is pruned until a non-losing score exists
            // (best_score > -TB_WIN_IN_MAX), so the first legal move, forced mates and only
            // moves are always searched.
            if best_score > -TB_WIN_IN_MAX && has_npm {
                // D45: the pruning depth from the move's full reduction (Viridithas #455).
                let lmr_depth = if p.lmr_depth_hoist != 0 {
                    (depth - 1 - (lmr_reduction(p, self.lmr(depth, move_count), &lx) + p.lmr_depth_off) / 1024).clamp(0, depth)
                } else {
                    (depth - 1 - self.lmr(depth, move_count) / 1024).max(0)
                };
                if quiet {
                    // D11 / D12 / D34: a quiet direct check that LMP / futility / SEE pruning keeps.
                    let direct_check = guards && b.is_direct_check(m, &check_sq);
                    let lmp_keeps = p.lmp_check_guard != 0 && direct_check;
                    let fp_keeps = p.fp_check_guard != 0 && direct_check;
                    let see_keeps = p.see_check_guard != 0 && direct_check;
                    // D16: the LMP limit moves with the move's quiet history (Sirius #354).
                    let lmp_hist = if p.lmp_hist_div > 0 { hist / p.lmp_hist_div } else { 0 };
                    // D25: a large correction counts as improving for LMP (Sirius #342).
                    let lmp_improving = improving || (p.lmp_corr_thr > 0 && corr_mag > p.lmp_corr_thr);
                    if !pv_node && !in_check && !lmp_keeps && move_count as i32 >= lmp_limit(p.lmp_base, depth, lmp_improving) as i32 + lmp_hist + lmp_eval_add(p, depth, static_eval, alpha) {
                        picker.skip_quiets = true;
                        continue;
                    }
                    if !pv_node && lmr_depth <= p.hp_depth && hist < -p.hp_mult * depth {
                        continue;
                    }
                    if !in_check
                        && lmr_depth <= p.fp_depth
                        && static_eval + p.fp_base + p.fp_mult * lmr_depth + hist / p.fp_hist_div + corr_margin <= alpha
                        && !fp_keeps
                    {
                        picker.skip_quiets = true;
                        continue;
                    }
                    if !see_keeps && !b.see_ge(m, -p.see_quiet * lmr_depth * lmr_depth) {
                        continue;
                    }
                } else {
                    // S4: capture futility (checks the move for check only when it would prune).
                    if p.fpc_depth > 0
                        && !in_check
                        && m.promo().is_none()
                        && capture_futile(p, static_eval + corr_margin, lmr_depth, b.captured_role(m).map_or(0, |r| ORDER_VALUE[r]), hist, alpha)
                        && !b.gives_check(m)
                    {
                        continue;
                    }
                    if depth <= p.see_noisy_depth && !b.see_ge(m, -p.see_noisy * depth - hist / p.see_cap_hist_div) {
                        continue;
                    }
                }
            }

            // Singular / double / negative extensions and multi-cut. The TT move is always
            // returned by the TtMove stage, before this ply's arena slot is written, so the
            // nested search at the same ply may use the slot freely.
            let mut ext = 0;
            // Extension budget: no positive extension once the line is already far deeper than
            // the iteration (long forcing sequences cannot blow up the tree).
            let may_extend = (ply as i32) + depth <= 2 * self.root_depth + p.ext_margin;
            let mut singular_ran = false;
            if ply > 0 && excluded.is_none() && depth >= se_min_depth && m == tt_move && (ply as i32) < 2 * self.root_depth {
                if let Some(t) = tt {
                    if t.depth >= depth - p.se_tt_depth_margin
                        && matches!(t.bound, Bound::Lower | Bound::Exact)
                        && t.score.abs() < TB_WIN_IN_MAX
                    {
                        debug_assert!(picker.arena_untouched());
                        singular_ran = true;
                        let s_beta = singular_beta(p, t.score, depth, tt_pv, pv_node, t.bound == Bound::Exact) + se_tthist_adjust(p, depth, self.ctx.tt_move_hist);
                        let s = self.alphabeta((depth - 1) / 2, ply, s_beta - 1, s_beta, cut_node, m);
                        if self.stopped {
                            return 0;
                        }
                        if s < s_beta {
                            ext = singular_extension(p, s, s_beta, pv_node, tt_capture, self.ctx.double_ext[ply], depth, tt_pv);
                        } else if s_beta >= beta {
                            return multicut_value(p, s, s_beta);
                        } else {
                            ext = singular_negative_ext(p, t.score, alpha, beta, cut_node);
                        }
                    }
                }
            }
            // D13: at a PV node a noisy TT move that recaptures on the square the previous move
            // captured on is extended one ply, unless a singular search already decided.
            if p.recapture_ext != 0 && !singular_ran && pv_node && ply > 0 && m == tt_move && m.is_noisy() {
                let prev = self.ctx.moves[ply - 1];
                if !prev.is_none() && prev.to() == m.to() && self.ctx.undo[ply - 1].captured != NO_PIECE {
                    ext = 1;
                }
            }

            if !may_extend {
                ext = ext.min(0);
            }
            self.ctx.move_cnt[ply] = move_count.min(usize::from(u16::MAX)) as u16;
            self.make(ply, m, Some((p12, to)));
            if ext >= 2 {
                self.ctx.double_ext[ply + 1] = self.ctx.double_ext[ply + 1].saturating_add((ext - 1) as u8);
            }
            // Never search past the stack: depth + ply stays below MAX_PLY.
            let depth_cap = MAX_PLY as i32 - 2 - ply as i32;
            let mut new_depth = (depth - 1 + ext).min(depth_cap);
            let gives_check = self.ctx.board.in_check();

            let mut score;
            let mut lmr_research: Option<i32> = None;
            if move_count == 1 {
                self.ctx.reductions[ply] = 0;
                score = -self.alphabeta(new_depth, ply + 1, -beta, -alpha, !pv_node && !cut_node, Mv::NONE);
            } else {
                let mut r = 0;
                if depth >= 3 && move_count > 1 + usize::from(pv_node && p.lmr_pv_second != 0) {
                    lx.check = gives_check || in_check;
                    let raw = lmr_reduction(p, self.lmr(depth, move_count), &lx);
                    r = lmr_plies(raw, new_depth - 1);
                    // D8: a clearly negative reduction at a PV or cut node searches one ply deeper.
                    if p.lmr_deeper_thr > 0 && raw <= -p.lmr_deeper_thr && (pv_node || cut_node) && may_extend && new_depth < depth_cap {
                        r = -1;
                    }
                }
                let reduced = new_depth - r;
                self.ctx.reductions[ply] = r;
                score = -self.alphabeta(reduced, ply + 1, -alpha - 1, -alpha, true, Mv::NONE);
                if score > alpha && r > 0 && !self.stopped {
                    new_depth = research_depth(p, new_depth, score, best_score).min(depth_cap);
                    if new_depth > reduced {
                        self.ctx.reductions[ply] = 0;
                        score = -self.alphabeta(new_depth, ply + 1, -alpha - 1, -alpha, !cut_node, Mv::NONE);
                        lmr_research = Some(score);
                    }
                } else if p.pv_shallower != 0 && pv_node && r == 0 && new_depth > 1 && score > alpha && score < best_score + p.shallower_margin {
                    // D48: an unreduced move that only just beat the best gets a shallower PV
                    // re-search (Stockfish c19a6ea).
                    new_depth -= 1;
                }
                if pv_node && score > alpha && score < beta && !self.stopped {
                    self.ctx.reductions[ply] = 0;
                    score = -self.alphabeta(new_depth, ply + 1, -beta, -alpha, false, Mv::NONE);
                }
            }
            self.ctx.undo_move(ply);
            if self.stopped {
                return 0;
            }
            // D2: a quiet move's continuation histories learn from the full-depth re-search
            // that followed its reduced fail-high.
            if let Some(rs) = lmr_research {
                if quiet && p.lmr_cont_pct > 0 {
                    let b = self.history_bonus(new_depth) * p.lmr_cont_pct / 100;
                    let bonus = if rs >= beta {
                        b
                    } else if rs <= alpha {
                        -b
                    } else {
                        0
                    };
                    if bonus != 0 {
                        self.ctx.update_cont(ply, role, to, bonus);
                    }
                }
            }
            if m == tt_move {
                tt_searched = true;
                tt_failed_low = score <= alpha;
            }

            if score > best_score {
                best_score = score;
                if score > alpha {
                    best_move = m;
                    if pv_node {
                        self.ctx.update_pv(ply, m);
                    }
                    if score < beta && quiet {
                        // Alpha raise without cutoff: a smaller bonus sharpens PV ordering for
                        // the next iteration.
                        let small = self.history_bonus(depth) / p.alpha_hist_div;
                        self.ctx.update_quiet(ply, stm, from, to, role, small);
                    }
                    if score >= beta {
                        // KNOWN (Stockfish cc5e425, GPL-3): when the static eval did not foresee the
                        // best score, the stats are updated as one ply deeper.
                        let hd = depth + i32::from(p.hist_eval_bump != 0 && !in_check && static_eval <= score);
                        let mut bonus = self.history_bonus(hd);
                        // D9: a fail-high far above beta rewards the best move as one ply deeper.
                        let mut best_bonus = if p.hist_fh_margin > 0 && score > beta + p.hist_fh_margin { self.history_bonus(hd + 1) } else { bonus };
                        // A quiet move that rescued a node whose static eval was at or below
                        // alpha is especially valuable.
                        if quiet && !in_check && static_eval <= alpha {
                            bonus += bonus * p.hist_low_eval_pct / 100;
                            best_bonus += best_bonus * p.hist_low_eval_pct / 100;
                        }
                        if quiet {
                            self.ctx.update_quiet(ply, stm, from, to, role, best_bonus);
                            for (i, &(f, t, r)) in quiets_tried[..n_quiets].iter().enumerate() {
                                // D21: the malus shrinks with the move's place in the order,
                                // (1024 / (1024 + malus_decay * i))^2 (Reckless #1038).
                                let malus = if p.malus_decay > 0 {
                                    let denom = 1024 + p.malus_decay * i as i32;
                                    bonus * (1024 * 1024 / (denom * denom / 1024)) / 1024
                                } else {
                                    bonus
                                };
                                self.ctx.update_quiet(ply, stm, f, t, r, -malus);
                            }
                            if p.mp_killers != 0 && self.ctx.killers[ply][0] != m {
                                self.ctx.killers[ply][1] = self.ctx.killers[ply][0];
                                self.ctx.killers[ply][0] = m;
                            }
                            if p.mp_counter != 0 && ply > 0 {
                                if let Some((pc, t)) = self.ctx.cont_key[ply - 1] {
                                    self.ctx.counter[pc][t] = m;
                                }
                            }
                        } else if m.is_capture() {
                            hist_gravity16(&mut self.ctx.cap_hist[p12][to][victim][th], best_bonus);
                        }
                        // Capture malus on every fail-high, quiet or noisy.
                        for &(pc, t, v, tth) in &caps_tried[..n_caps] {
                            hist_gravity16(&mut self.ctx.cap_hist[pc][t][v][tth], -bonus);
                        }
                        self.ctx.cutoff_cnt[ply] += u32::from(ext < 2 || pv_node);
                        break;
                    }
                    alpha = score;
                    alpha_raises += 1;
                }
            }
            if quiet {
                if n_quiets < quiets_tried.len() {
                    quiets_tried[n_quiets] = (from, to, role);
                    n_quiets += 1;
                }
            } else if m.is_capture() && n_caps < caps_tried.len() {
                caps_tried[n_caps] = (p12, to, victim, th);
                n_caps += 1;
            }
        }

        if move_count == 0 {
            return if !excluded.is_none() {
                alpha
            } else if in_check {
                -MATE + ply as i32
            } else {
                0
            };
        }
        debug_assert!(best_score > -INF, "the first legal move is never pruned");
        // D1: fail-high damping: a non-decisive fail-high is pulled towards beta, the more the
        // shallower the node.
        if p.fh_damp != 0 && best_score >= beta && best_score.abs() < TB_WIN_IN_MAX && beta.abs() < TB_WIN_IN_MAX {
            best_score = (best_score * depth + beta) / (depth + 1);
        }

        if excluded.is_none() {
            // TT-move history, and an extra malus for a quiet TT move that failed low.
            if tt_searched {
                let good = best_move == tt_move;
                let b = self.history_bonus(depth);
                hist_gravity(&mut self.ctx.tt_move_hist, if good { b } else { -b });
                if tt_failed_low && !good && !tt_move.is_noisy() && p.ttmove_malus > 0 {
                    let role = self.ctx.board.mailbox[tt_move.from()] as usize % 6;
                    self.ctx.ensure_threats(ply);
                    self.ctx.update_quiet(ply, stm, tt_move.from(), tt_move.to(), role, -b * p.ttmove_malus / 100);
                }
            }
            // Every move failed low: the parent's quiet move was good for the parent.
            // (D20: optionally only at cut and PV nodes, where the fail-low was unexpected.)
            if best_score <= alpha_orig && ply > 0 && p.prior_bonus > 0 && (p.prior_cut_only == 0 || cut_node || pv_node) {
                // D39: Stockfish's prior-countermove terms: the parent's move came late, this
                // node fails far below its own static eval, or far below the negated parent eval.
                let parent_eval = self.ctx.static_eval[ply - 1];
                let pct = p.prior_bonus
                    + p.prior_late_pct * i32::from(self.ctx.move_cnt[ply - 1] > 9)
                    + p.prior_low_pct * i32::from(!in_check && best_score <= static_eval - 106)
                    + p.prior_opp_pct * i32::from(parent_eval != SCORE_NONE && best_score <= -parent_eval - 68);
                self.ctx.reward_prior_quiet(ply, self.history_bonus(depth) * pct / 100);
            }
            let bound = if best_score >= beta {
                Bound::Lower
            } else if pv_node && !best_move.is_none() {
                Bound::Exact
            } else {
                Bound::Upper
            };
            if !in_check
                && (best_move.is_none() || !best_move.is_noisy())
                && best_score.abs() < TB_WIN_IN_MAX
                && !(bound == Bound::Lower && best_score <= static_eval)
                && !(bound == Bound::Upper && best_score >= static_eval)
            {
                self.ctx.update_correction(ply, depth, best_score - static_eval, p);
            }
            sh.tt.store(tt_key, depth, ply, best_score, raw_eval, bound, best_move.0, PvFlags { node: pv_node, sticky: tt_pv });
        }
        best_score
    }

    // ==========================================
    // ROOT SEARCH + ITERATIVE DEEPENING WITH ASPIRATION WINDOWS
    // ==========================================

    pub(crate) fn search_root(&mut self, root_moves: &mut [RootMove], depth: i32, mut alpha: i32, beta: i32) -> i32 {
        self.root_delta = (beta - alpha).max(1);
        let mut best = -INF;
        self.ctx.pv_len[0] = 0;
        self.ctx.cutoff_cnt[1] = 0;
        self.ctx.cutoff_cnt[2] = 0;
        // Set once the previous best move loses its place or fails low in this pass.
        let mut challenged = false;
        for i in 0..root_moves.len() {
            let m = root_moves[i].mv;
            let p12 = self.ctx.board.mailbox[m.from()] as usize;
            let quiet = !m.is_noisy();
            let hist = if quiet { self.ctx.quiet().hist(&self.ctx.board, 0, m) } else { 0 };
            self.ctx.move_cnt[0] = (i + 1).min(usize::from(u16::MAX)) as u16;
            self.make(0, m, Some((p12, m.to())));
            let gives_check = self.ctx.board.in_check();
            let before = self.nodes;
            let mut score;
            if i == 0 {
                self.ctx.reductions[0] = 0;
                score = -self.alphabeta(depth - 1, 1, -beta, -alpha, false, Mv::NONE);
            } else {
                // Root LMR mirrors the interior: log-log base minus one (PV node), history
                // adjusted for quiets, never for checks or captures.
                let r = if depth >= 3 && i >= 3 && quiet && !gives_check {
                    lmr_plies(self.lmr(depth, i + 1) - 1024 - lmr_hist_term(self.p, hist, self.p.lmr_hist_div), depth - 2)
                } else {
                    0
                };
                self.ctx.reductions[0] = r;
                score = -self.alphabeta(depth - 1 - r, 1, -alpha - 1, -alpha, true, Mv::NONE);
                if score > alpha && r > 0 && !self.stopped {
                    self.ctx.reductions[0] = 0;
                    score = -self.alphabeta(depth - 1, 1, -alpha - 1, -alpha, false, Mv::NONE);
                }
                if score > alpha && score < beta && !self.stopped {
                    self.ctx.reductions[0] = 0;
                    score = -self.alphabeta(depth - 1, 1, -beta, -alpha, false, Mv::NONE);
                }
            }
            self.ctx.undo_move(0);
            root_moves[i].nodes += self.nodes - before;
            if self.stopped {
                break;
            }
            if i == 0 || score > alpha {
                let mut pv = vec![m];
                for &pm in self.ctx.pv[1].iter().take(self.ctx.pv_len[1]).skip(1) {
                    if pm.is_none() {
                        break;
                    }
                    pv.push(pm);
                }
                root_moves[i].score = score;
                root_moves[i].pv = pv;
            }
            best = best.max(score);
            if i == 0 && score <= alpha {
                challenged = true;
            }
            if score > alpha {
                if i > 0 {
                    self.best_changes += 1;
                    challenged = true;
                }
                alpha = score;
                if score >= beta {
                    break;
                }
            }
            if i > 0 && !challenged && self.dominant_stop(root_moves) {
                self.sh.signals.stop.store(true, Ordering::Relaxed);
                self.stopped = true;
                break;
            }
        }
        best
    }

    /// Mid-iteration soft stop (main thread only): the previous iteration's best move is still
    /// unchallenged in this iteration, holds at least `tm_dominate_pct` % of all root nodes,
    /// and `tm_dominate_soft_pct` % of the soft budget is gone. Finishing the iteration would
    /// almost surely confirm the same move, so its time is saved; the last completed iteration
    /// stands.
    pub(crate) fn dominant_stop(&self, root_moves: &[RootMove]) -> bool {
        if self.tid != 0 || self.root_depth < 6 || self.limits.infinite {
            return false;
        }
        let Some(soft) = self.limits.soft_time else {
            return false;
        };
        let sig = &self.sh.signals;
        if sig.ponder.load(Ordering::Relaxed) {
            return false;
        }
        root_dominates(root_moves, self.committed_best, self.p.tm_dominate_pct)
            && sig.timing.active_elapsed() >= soft.mul_f64(f64::from(self.p.tm_dominate_soft_pct) / 100.0)
    }

    pub(crate) fn order_root_moves(&self, root: &Board, moves: &[Mv]) -> Vec<RootMove> {
        let tt_move = self.sh.tt.probe(root.h.key ^ tt_fifty_salt(self.p, root.halfmoves), 0).map_or(0, |t| t.mv);
        let mut scored: Vec<(i32, RootMove)> = moves
            .iter()
            .map(|&m| {
                let s = if m.0 == tt_move {
                    1 << 28
                } else if m.is_noisy() {
                    (1 << 20) + noisy_score_of(&self.ctx.cap_hist, root, m, &self.ctx.threats[0], self.ctx.order_w.cap_threat, self.ctx.order_w.cap_div) + if root.see_ge(m, 0) { 1 << 22 } else { 0 }
                } else {
                    self.ctx.quiet().order(root, 0, m)
                };
                (s, RootMove { mv: m, score: -INF, prev_score: -INF, nodes: 0, pv: Vec::new() })
            })
            .collect();
        scored.sort_by_key(|e| std::cmp::Reverse(e.0));
        scored.into_iter().map(|(_, rm)| rm).collect()
    }

    pub(crate) fn iterate(&mut self, root: &Board, game_hashes: &[u64], allowed: &[Mv]) -> ThreadResult {
        let sh = self.sh;
        self.ctx.begin_search(root, game_hashes);
        self.ctx.cont_w = [self.p.cont1_w, self.p.cont2_w, self.p.cont4_w, self.p.cont6_w];
        self.ctx.cont_split = self.p.cont_split != 0;
        self.ctx.cont_sum_grav = self.p.cont_sum_grav != 0;
        self.ctx.shared_corr = if self.p.corr_shared != 0 { sh.shared_corr.clone() } else { None };
        self.ctx.order_w = OrderWeights::from_params(self.p);
        // D36: the TT replacement penalty per generation of age.
        sh.tt.set_age_weight(self.p.tt_age_w);
        // D41: the butterfly history of earlier searches counts for less in this one.
        if self.p.hist_search_pct < 100 {
            self.ctx.scale_butterfly(self.p.hist_search_pct, 100);
        }
        self.best_changes = 0;
        self.instability = 0.0;
        self.committed_best = Mv::NONE;
        self.avg_score = SCORE_NONE;
        self.asp_avg = SCORE_NONE;
        self.optimism = 0;
        self.root_stm = root.stm;
        self.ctx.track_x = false;
        self.ctx.refresh_src = self.p.eval_refresh_src != 0;
        if let Evaluator::Nnue(net) = &sh.eval {
            self.ctx.track_x = net.arch.has_extra();
            let SearchContext { finny, acc, x_at, .. } = &mut *self.ctx;
            finny.refresh_full(net, &mut acc[0], root);
            x_at[0] = [0; 2];
        }
        debug_assert!(self.ctx.board.h == root.h);
        // The root's threats are set by begin_search; this adds its check squares when S3 is on.
        self.ctx.ensure_threats(0);
        let mut root_moves = self.order_root_moves(root, allowed);
        let mut result = ThreadResult::empty();
        let Some(first) = root_moves.first() else {
            return result;
        };
        result.best = Some(first.mv);
        result.pv = vec![first.mv];
        let mut stability = 0u32;
        let mut prev_best: Option<Mv> = None;
        let mut prev_score = -INF;
        let max_depth = self.limits.max_depth.clamp(1, (MAX_PLY - 4) as i32);
        let p = self.p;

        for iter_depth in 1..=max_depth {
            // Helper threads search one ply deeper on alternate threads (Lazy SMP diversity).
            // Helpers skip some iterations (never the last one) to diversify depths.
            if self.skips_iteration(iter_depth, max_depth) {
                continue;
            }
            let depth = self.iteration_depth(iter_depth, max_depth);
            self.root_depth = depth;
            self.seldepth = 0;
            self.best_changes = 0;
            self.committed_best = result.best.filter(|_| result.depth > 0).unwrap_or(Mv::NONE);
            for rm in root_moves.iter_mut() {
                rm.prev_score = rm.score;
            }
            // D42: positions with a large average score get a wider first window.
            let sq = if p.asp_sq_div > 0 && self.asp_avg != SCORE_NONE { self.asp_avg * self.asp_avg / p.asp_sq_div } else { 0 };
            let mut delta = p.asp_delta + self.asp_offset + sq;
            let (mut alpha, mut beta) = if depth >= p.asp_min_depth && result.depth > 0 && result.score.abs() < TB_WIN_IN_MAX {
                ((result.score - delta).max(-INF), (result.score + delta).min(INF))
            } else {
                (-INF, INF)
            };
            let mut score;
            let mut fail_highs = 0;
            loop {
                for rm in root_moves.iter_mut() {
                    rm.score = -INF;
                }
                score = self.search_root(&mut root_moves, aspiration_depth(depth, fail_highs, p.asp_fh_red), alpha, beta);
                root_moves.sort_by_key(|rm| std::cmp::Reverse(rm.score));
                if self.stopped {
                    break;
                }
                if score <= alpha {
                    beta = (alpha + beta) / 2;
                    alpha = (score - delta).max(-INF);
                    fail_highs = 0;
                } else if score >= beta {
                    beta = (score + delta).min(INF);
                    fail_highs += 1;
                } else {
                    break;
                }
                delta += (delta * p.asp_widen_pct / 100).max(1);
                if delta > p.asp_full_delta {
                    alpha = -INF;
                    beta = INF;
                }
            }
            // Only completed, non-aborted iterations are committed.
            if self.stopped {
                break;
            }
            let best_rm = &root_moves[0];
            result = ThreadResult {
                depth,
                score,
                best: Some(best_rm.mv),
                pv: if best_rm.pv.is_empty() { vec![best_rm.mv] } else { best_rm.pv.clone() },
                nodes: self.nodes,
            };
            if p.asp_sq_div > 0 && result.score.abs() < TB_WIN_IN_MAX {
                self.asp_avg = if self.asp_avg == SCORE_NONE { result.score } else { (self.asp_avg + result.score) / 2 };
            }
            let total_nodes = self.flush_nodes();
            if let Some(log) = &sh.iter_log {
                let secs = sh.signals.timing.start.elapsed().as_secs_f64();
                log.lock().unwrap_or_else(|p| p.into_inner()).push(IterRecord { tid: self.tid, depth, secs, total_nodes, thread_nodes: self.nodes });
            }
            if self.tid != 0 {
                continue;
            }
            if self.limits.print_info {
                self.print_info(&result, total_nodes);
            }
            stability = if prev_best == result.best { stability + 1 } else { 0 };
            prev_best = result.best;
            self.instability = self.instability / 2.0 + f64::from(self.best_changes);
            // E1: optimism for the next iteration from the running average of the scores
            // (Stormphrax #301: 150 * avg / (|avg| + 100)); decisive scores leave it unchanged.
            if self.p.opt_scale > 0 && result.score.abs() < TB_WIN_IN_MAX {
                self.avg_score = if self.avg_score == SCORE_NONE { result.score } else { (self.avg_score + result.score) / 2 };
                self.optimism = self.p.opt_scale * self.avg_score / (self.avg_score.abs() + self.p.opt_stretch);
            }
            if self.limits.soft_nodes > 0 && self.nodes >= self.limits.soft_nodes {
                break;
            }
            if self.should_stop_after_iteration(&root_moves, &result, stability, prev_score) {
                sh.signals.stop.store(true, Ordering::Relaxed);
                break;
            }
            prev_score = result.score;
        }
        self.flush_nodes();
        debug_assert!(self.ctx.board.h == root.h, "make/unmake must restore the root position");
        result
    }

    /// Soft-time decision after a completed iteration: the soft budget is scaled by the share
    /// of nodes spent on the best move, best-move stability, score drops and forced moves.
    pub(crate) fn should_stop_after_iteration(&self, root_moves: &[RootMove], r: &ThreadResult, stability: u32, prev_score: i32) -> bool {
        let sig = &self.sh.signals;
        if self.limits.infinite || sig.ponder.load(Ordering::Acquire) {
            return false;
        }
        let Some(soft) = self.limits.soft_time else {
            return false;
        };
        if r.score.abs() >= MATE_IN_MAX && r.depth >= (MATE - r.score.abs()) + 4 {
            return true;
        }
        let mut f = time_scale(self.p, root_moves, stability, prev_score, r.score, r.depth, self.instability);
        // T1: an obvious recapture (the best move takes back on the square the opponent just
        // captured on) needs less time (Stockfish 886ed90, Reckless #565).
        if self.p.tm_recapture_pct != 100 && self.limits.recapture_sq.is_some() && r.best.map(|m| m.to()) == self.limits.recapture_sq {
            f *= f64::from(self.p.tm_recapture_pct) / 100.0;
        }
        sig.timing.active_elapsed() >= soft.mul_f64(f)
    }

    pub(crate) fn print_info(&self, r: &ThreadResult, total_nodes: u64) {
        let ms = self.sh.signals.timing.start.elapsed().as_millis().max(1) as u64;
        // The board is back at the root between iterations.
        let pv = self.ctx.board.line_to_uci(&r.pv);
        println!(
            "info depth {} seldepth {} multipv 1 score {} nodes {} nps {} hashfull {} tbhits {} time {} pv {}",
            r.depth,
            self.seldepth.max(r.depth as usize),
            format_score(r.score),
            total_nodes,
            total_nodes * 1000 / ms,
            self.sh.tt.hashfull(),
            self.sh.tbhits.load(Ordering::Relaxed),
            ms,
            pv.join(" ")
        );
        let _ = io::stdout().flush();
    }
}

/// True when `best` is the first root move and holds at least `pct` % of all root nodes.
pub(crate) fn root_dominates(root_moves: &[RootMove], best: Mv, pct: i32) -> bool {
    let Some(first) = root_moves.first() else {
        return false;
    };
    if best.is_none() || first.mv != best || root_moves.len() < 2 {
        return false;
    }
    let total: u128 = root_moves.iter().map(|r| u128::from(r.nodes)).sum();
    total > 0 && u128::from(first.nodes) * 100 >= total * pct.max(0) as u128
}

/// Multiplier on the soft time budget (pure function, unit-tested): node share of the best
/// move, best-move stability across iterations, score drops, and best-move instability within
/// iterations (`instability`: half-decayed count of root best-move changes).
pub(crate) fn time_scale(
    p: &SearchParams,
    root_moves: &[RootMove],
    stability: u32,
    prev_score: i32,
    score: i32,
    depth: i32,
    instability: f64,
) -> f64 {
    if root_moves.len() == 1 {
        return f64::from(p.tm_single_pct) / 100.0;
    }
    let total: u64 = root_moves.iter().map(|rm| rm.nodes).sum();
    let frac = root_moves.first().map_or(0, |rm| rm.nodes) as f64 / total.max(1) as f64;
    let mut f = ((f64::from(p.tm_node_base) - f64::from(p.tm_node_scale) * frac) / 100.0).clamp(0.5, 1.6);
    let stab = (p.tm_stab_base - p.tm_stab_step * stability.min(10) as i32).max(p.tm_stab_min);
    f *= f64::from(stab) / 100.0;
    if prev_score > -INF && depth >= 5 && score.abs() < TB_WIN_IN_MAX {
        let drop = prev_score - score;
        if drop > p.tm_drop_margin {
            f *= f64::from(p.tm_drop_pct) / 100.0;
        }
        if drop > 3 * p.tm_drop_margin {
            f *= f64::from(p.tm_drop_pct) / 100.0;
        }
    }
    f *= 1.0 + instability.clamp(0.0, 8.0) * f64::from(p.tm_instab_pct) / 100.0;
    f.clamp(0.05, 3.0)
}
