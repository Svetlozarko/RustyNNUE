//! Persistent Lazy SMP worker pool, best-thread voting, `SearchController`, `go` parsing and
//! clock management (`limits_from_go`).

use crate::*;

// ==========================================
// PERSISTENT LAZY SMP WORKER POOL
// ==========================================
//
// Workers are spawned once (and again only when `Threads` changes). Each owns a persistent
// `SearchContext` behind its own (uncontended) mutex. A `go` bumps a generation counter under
// the pool mutex and wakes everyone on a condvar; idle workers sleep in `Condvar::wait`, so an
// idle engine uses no CPU. Worker 0 is the main thread: it honours ponder / infinite, stops the
// helpers, votes on the best move and prints `bestmove` unless the search was torn down
// silently. `wait_idle` returns only after the bestmove line (if any) has been written.

pub(crate) const SEARCH_THREAD_STACK: usize = 32 * 1024 * 1024;

// ==========================================
// THREAD PLACEMENT (UCI option ThreadSpread)
// ==========================================
//
// The Windows scheduler often runs two search threads of one process on the two hyperthreads of
// one physical core (measured on a Ryzen 7 5800H: two threads at 1.1-1.2x the speed of one).
// With ThreadSpread each worker gets an *ideal processor* on its own physical core first (then
// the second hyperthreads): a scheduling hint, not a pin, so the OS still moves threads when
// that processor is busy. Off by default: several engine instances running at once (SPRT
// concurrency) would all prefer the same cores.

/// Logical processors ordered one per physical core first, then the remaining hyperthreads
/// (empty where the topology is unknown or the platform has no ideal-processor hint).
pub(crate) fn spread_order() -> &'static [u32] {
    static ORDER: OnceLock<Vec<u32>> = OnceLock::new();
    ORDER.get_or_init(core_first_order)
}

/// Physical cores of this machine (logical processors when the topology is unknown). The
/// trainer defaults to one thread per physical core: its phases share L1 / L2 working sets that
/// two hyperthreads of one core evict from each other (trainbench on a Ryzen 7 5800H: 8 threads
/// +35 % HalfKA / +18 % threats over 16).
pub(crate) fn physical_cores() -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
        let cores = core_masks().len();
        if cores == 0 {
            linux_physical_cores().unwrap_or(logical)
        } else {
            cores.min(logical)
        }
    })
}

/// Physical cores from /sys on Linux: distinct (package, core id) pairs.
fn linux_physical_cores() -> Option<usize> {
    let mut seen = std::collections::HashSet::new();
    for e in fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) || name.len() == 3 {
            continue;
        }
        let t = e.path().join("topology");
        let core = fs::read_to_string(t.join("core_id")).ok()?;
        let pkg = fs::read_to_string(t.join("physical_package_id")).unwrap_or_default();
        seen.insert((pkg.trim().to_string(), core.trim().to_string()));
    }
    (!seen.is_empty()).then_some(seen.len())
}

/// Logical-processor masks of the physical cores (Windows; empty elsewhere or on failure).
#[cfg(windows)]
fn core_masks() -> Vec<usize> {
    /// SYSTEM_LOGICAL_PROCESSOR_INFORMATION (x64 layout: mask, relationship, 16-byte union).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Slpi {
        mask: usize,
        relationship: u32,
        _pad: u32,
        data: [u64; 2],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformation(buf: *mut Slpi, len: *mut u32) -> i32;
    }
    let mut len = 0u32;
    // SAFETY: a null buffer with length 0 is the documented size query; it only writes `len`.
    unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len) };
    let n = len as usize / std::mem::size_of::<Slpi>();
    if n == 0 {
        return Vec::new();
    }
    let mut buf = vec![Slpi { mask: 0, relationship: 0, _pad: 0, data: [0; 2] }; n];
    let mut len = (n * std::mem::size_of::<Slpi>()) as u32;
    // SAFETY: `buf` holds `len` bytes of properly aligned, initialised entries.
    if unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut len) } == 0 {
        return Vec::new();
    }
    buf[..(len as usize / std::mem::size_of::<Slpi>()).min(n)].iter().filter(|e| e.relationship == 0).map(|e| e.mask).collect()
}

#[cfg(not(windows))]
fn core_masks() -> Vec<usize> {
    Vec::new()
}

#[cfg(windows)]
fn core_first_order() -> Vec<u32> {
    let cores = core_masks();
    let mut order = Vec::new();
    for k in 0..usize::BITS {
        for &m in &cores {
            let mut mm = m;
            for _ in 0..k {
                mm &= mm.wrapping_sub(1);
            }
            if mm != 0 {
                order.push(mm.trailing_zeros());
            }
        }
    }
    order
}

#[cfg(not(windows))]
fn core_first_order() -> Vec<u32> {
    Vec::new()
}

/// Gives the calling thread worker `tid`'s ideal processor in `spread_order` (no-op where
/// unsupported).
pub(crate) fn set_ideal_processor(tid: usize) {
    let order = spread_order();
    if order.is_empty() {
        return;
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadIdealProcessor(thread: *mut std::ffi::c_void, ideal: u32) -> u32;
        }
        // SAFETY: GetCurrentThread returns a pseudo handle that is always valid for the calling
        // thread; SetThreadIdealProcessor only records a scheduling preference.
        unsafe { SetThreadIdealProcessor(GetCurrentThread(), order[tid % order.len()]) };
    }
    #[cfg(not(windows))]
    let _ = tid;
}

pub(crate) type OutputSink = Arc<dyn Fn(&str) + Send + Sync>;

pub(crate) fn stdout_sink() -> OutputSink {
    Arc::new(|line: &str| {
        let mut out = io::stdout().lock();
        let _ = writeln!(out, "{}", line);
        let _ = out.flush();
    })
}

/// A helper this many plies (or more) behind the deepest thread is "shallow": its vote counts a
/// quarter and it is never picked itself unless it proved a win.
pub(crate) const SMP_SHALLOW_GAP: i32 = 3;

/// Picks the result to play from all threads: proven mates win (shortest first); otherwise a
/// vote weighted by (score margin) x depth x (1 + node share) across threads that agree on a
/// move, ties broken by depth, then by nodes. Shallow helpers (see `SMP_SHALLOW_GAP`) have a
/// capped influence.
pub(crate) fn select_best_thread(results: &[ThreadResult]) -> ThreadResult {
    let valid: Vec<&ThreadResult> = results.iter().filter(|r| r.best.is_some() && r.depth > 0).collect();
    let deepest = valid.iter().map(|r| r.depth).max().unwrap_or(0);
    let shallow = |r: &ThreadResult| r.depth + SMP_SHALLOW_GAP <= deepest;
    let selectable = |r: &ThreadResult| !shallow(r) || r.score >= TB_WIN_IN_MAX;
    let Some(&first) = valid.iter().find(|r| selectable(r)) else {
        return results.first().cloned().unwrap_or_else(ThreadResult::empty);
    };
    let min_score = valid.iter().map(|r| r.score).min().unwrap_or(0);
    let total_nodes: u64 = valid.iter().map(|r| r.nodes).sum::<u64>().max(1);
    let mut votes: Vec<(Mv, i64)> = Vec::new();
    for r in &valid {
        let share = (u128::from(r.nodes) * 1024 / u128::from(total_nodes)) as i64;
        // Scores are clamped to the non-mate range for the weight; mates are handled below.
        let margin = i64::from((r.score - min_score).clamp(0, 2 * EVAL_MAX) + 14);
        let w = margin * i64::from(r.depth) * (1024 + share) / if shallow(r) { 4 } else { 1 };
        let m = r.best.unwrap_or(Mv::NONE);
        match votes.iter_mut().find(|(v, _)| *v == m) {
            Some(e) => e.1 += w,
            None => votes.push((m, w)),
        }
    }
    let vote = |r: &ThreadResult| votes.iter().find(|(m, _)| Some(*m) == r.best).map_or(0, |e| e.1);
    let mut best = first;
    for &r in valid.iter().filter(|r| selectable(r) && !std::ptr::eq(**r, first)) {
        let better = if best.score >= TB_WIN_IN_MAX {
            r.score > best.score // shorter proven win
        } else if r.score >= TB_WIN_IN_MAX {
            true
        } else if best.score <= -TB_WIN_IN_MAX {
            r.score > best.score // longer resistance when lost
        } else {
            r.score > -TB_WIN_IN_MAX
                && (vote(r) > vote(best)
                    || (vote(r) == vote(best) && (r.depth > best.depth || (r.depth == best.depth && r.nodes > best.nodes))))
        };
        if better {
            best = r;
        }
    }
    best.clone()
}

pub(crate) struct SearchJob {
    pub(crate) sh: Arc<SharedState>,
    pub(crate) root: Board,
    pub(crate) hashes: Vec<u64>,
    pub(crate) limits: SearchLimits,
    pub(crate) allowed: Vec<Mv>,
}

#[derive(Default)]
pub(crate) struct PoolState {
    pub(crate) generation: u64,
    pub(crate) job: Option<Arc<SearchJob>>,
    pub(crate) busy: usize,
    pub(crate) results: Vec<Option<ThreadResult>>,
    pub(crate) quit: bool,
    /// Total nodes of the last finished search.
    pub(crate) last_nodes: u64,
}

pub(crate) struct PoolSync {
    pub(crate) state: Mutex<PoolState>,
    pub(crate) work: Condvar,
    pub(crate) done: Condvar,
}

impl PoolSync {
    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }
}

pub(crate) struct WorkerPool {
    pub(crate) sync: Arc<PoolSync>,
    /// One context per worker, each on its own 128-byte block (no false sharing between the
    /// inline board of one thread and the table pointers of the next).
    pub(crate) ctxs: Arc<Vec<CachePadded<Mutex<SearchContext>>>>,
    pub(crate) handles: Vec<std::thread::JoinHandle<()>>,
}

impl WorkerPool {
    /// `spread`: every worker sets its ideal processor (see `set_ideal_processor`).
    pub(crate) fn new(threads: usize, spread: bool, out: OutputSink) -> Self {
        let threads = threads.max(1);
        let sync = Arc::new(PoolSync { state: Mutex::new(PoolState::default()), work: Condvar::new(), done: Condvar::new() });
        let ctxs: Arc<Vec<CachePadded<Mutex<SearchContext>>>> = Arc::new((0..threads).map(|_| CachePadded(Mutex::new(SearchContext::new()))).collect());
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let (w_sync, w_ctxs, w_out) = (Arc::clone(&sync), Arc::clone(&ctxs), Arc::clone(&out));
            let spawned = std::thread::Builder::new()
                .name(format!("search-{}", tid))
                .stack_size(SEARCH_THREAD_STACK)
                .spawn(move || {
                    if spread {
                        set_ideal_processor(tid);
                    }
                    worker_loop(tid, &w_sync, &w_ctxs, &w_out)
                });
            match spawned {
                Ok(h) => handles.push(h),
                Err(e) => {
                    out(&format!("info string could not start search thread {}: {}", tid, e));
                    break;
                }
            }
        }
        // If fewer threads started than requested, the pool runs with the ones it has
        // (worker ids are dense from 0, so the extra contexts are simply unused).
        assert!(!handles.is_empty(), "the operating system refused to start any search thread");
        Self { sync, ctxs, handles }
    }

    pub(crate) fn threads(&self) -> usize {
        self.handles.len()
    }

    pub(crate) fn is_busy(&self) -> bool {
        self.sync.lock().busy > 0
    }

    pub(crate) fn start(&self, job: SearchJob) {
        let mut st = self.sync.lock();
        while st.busy > 0 {
            st = self.sync.done.wait(st).unwrap_or_else(|p| p.into_inner());
        }
        st.generation += 1;
        st.job = Some(Arc::new(job));
        st.busy = self.threads();
        st.results = vec![None; self.threads()];
        drop(st);
        self.sync.work.notify_all();
    }

    pub(crate) fn wait_idle(&self) {
        let mut st = self.sync.lock();
        while st.busy > 0 {
            st = self.sync.done.wait(st).unwrap_or_else(|p| p.into_inner());
        }
        st.job = None; // drop the job (and its SharedState) once nobody uses it
    }

    pub(crate) fn clear_contexts(&self) {
        self.wait_idle();
        for c in self.ctxs.iter() {
            c.lock().unwrap_or_else(|p| p.into_inner()).clear();
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.wait_idle();
        self.sync.lock().quit = true;
        self.sync.work.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

pub(crate) fn worker_loop(tid: usize, sync: &PoolSync, ctxs: &[CachePadded<Mutex<SearchContext>>], out: &OutputSink) {
    let mut seen = 0u64;
    loop {
        let job = {
            let mut st = sync.lock();
            while !st.quit && st.generation == seen {
                st = sync.work.wait(st).unwrap_or_else(|p| p.into_inner());
            }
            if st.quit {
                return;
            }
            seen = st.generation;
            match &st.job {
                Some(j) => Arc::clone(j),
                None => continue,
            }
        };
        let r = {
            let mut ctx = ctxs[tid].lock().unwrap_or_else(|p| p.into_inner());
            Searcher::new(&job.sh, &mut ctx, &job.limits, tid).iterate(&job.root, &job.hashes, &job.allowed)
        };
        let sig = &job.sh.signals;
        if tid != 0 {
            let mut st = sync.lock();
            st.results[tid] = Some(r);
            st.busy -= 1;
            drop(st);
            sync.done.notify_all();
            continue;
        }
        // Main thread: UCI forbids `bestmove` while pondering or in `go infinite` until
        // `stop` / `ponderhit`; wait on the signal condvar (no busy spin), then stop helpers.
        sig.wait_released(job.limits.infinite);
        sig.stop.store(true, Ordering::Release);
        let results: Vec<ThreadResult> = {
            let mut st = sync.lock();
            st.results[0] = Some(r);
            while st.busy > 1 {
                st = sync.done.wait(st).unwrap_or_else(|p| p.into_inner());
            }
            st.results.iter().flatten().cloned().collect()
        };
        if !sig.silent.load(Ordering::Acquire) {
            let best = select_best_thread(&results);
            // When the vote picks a helper's move, report that thread's line so the GUI's
            // last `info` agrees with `bestmove`.
            if job.limits.print_info && best.best.is_some() && results.first().is_some_and(|m| m.best != best.best) {
                let pv = job.root.line_to_uci(&best.pv);
                out(&format!(
                    "info depth {} score {} nodes {} pv {}",
                    best.depth,
                    format_score(best.score),
                    job.sh.nodes.load(Ordering::Relaxed),
                    pv.join(" ")
                ));
            }
            let line = match best.best {
                Some(b) => {
                    let mut child = job.root;
                    child.make_move(b);
                    match ponder_move(&job.sh, &job.root, &best) {
                        Some(pm) => format!("bestmove {} ponder {}", job.root.move_to_uci(b), child.move_to_uci(pm)),
                        None => format!("bestmove {}", job.root.move_to_uci(b)),
                    }
                }
                None => "bestmove 0000".to_string(),
            };
            out(&line);
        }
        let mut st = sync.lock();
        st.last_nodes = job.sh.nodes.load(Ordering::Relaxed);
        st.busy -= 1;
        drop(st);
        sync.done.notify_all();
    }
}

/// Root move list for a search: all legal moves, filtered by Syzygy DTZ when available (see
/// `tb_filter_root` for `deadline`).
pub(crate) fn root_moves_for(sh: &SharedState, root: &Board, out: Option<&OutputSink>, deadline: Option<Instant>) -> Vec<Mv> {
    let mut allowed: Vec<Mv> = root.gen_legal().as_slice().to_vec();
    if allowed.is_empty() {
        return allowed;
    }
    if let Some(sz) = &sh.syzygy {
        if let Some(rank) = tb_filter_root(sz, root, &mut allowed, deadline) {
            sh.tbhits.fetch_add(1, Ordering::Relaxed);
            if let Some(out) = out {
                let what = match rank {
                    2 => "win",
                    0 => "draw",
                    _ => "loss",
                };
                out(&format!("info string Syzygy root: {} ({} move(s) kept)", what, allowed.len()));
            }
        }
    }
    allowed
}

/// Deadline of the root tablebase ranking (`tb_filter_root`): a quarter of the hard time limit
/// after the search clock started. None without a hard limit (infinite, depth or node searches)
/// and while pondering (the clock is the opponent's).
pub(crate) fn root_tb_deadline(sh: &SharedState, limits: &SearchLimits) -> Option<Instant> {
    if limits.infinite || sh.signals.ponder.load(Ordering::Relaxed) {
        return None;
    }
    limits.hard_time.and_then(|h| sh.signals.timing.start.checked_add(h / 4))
}

/// Single-threaded synchronous search on the caller's thread (bench, tests, tools).
pub(crate) fn search_sync(sh: &SharedState, ctx: &mut SearchContext, root: &Board, hashes: &[u64], limits: &SearchLimits) -> ThreadResult {
    let allowed = root_moves_for(sh, root, None, None);
    if allowed.is_empty() {
        return ThreadResult::empty();
    }
    sh.tt.new_search();
    Searcher::new(sh, ctx, limits, 0).iterate(root, hashes, &allowed)
}

/// Ponder move from the PV, or from the TT entry of the position after the best move.
pub(crate) fn ponder_move(sh: &SharedState, root: &Board, r: &ThreadResult) -> Option<Mv> {
    if let Some(&m) = r.pv.get(1) {
        return Some(m);
    }
    let mut child = *root;
    child.make_move(r.best?);
    let hit = sh.tt.probe(child.h.key ^ tt_fifty_salt(&sh.tune.p, child.halfmoves), 0)?;
    child.gen_legal().as_slice().iter().copied().find(|m| m.0 == hit.mv)
}

// ==========================================
// UCI SEARCH CONTROLLER (go / ponder / ponderhit / stop teardown)
// ==========================================

pub(crate) struct SearchController {
    pub(crate) pool: WorkerPool,
    pub(crate) signals: Arc<SearchSignals>,
    pub(crate) out: OutputSink,
    pub(crate) spread: bool,
    /// S1: correction tables shared by the threads of every search (`corr_shared`).
    pub(crate) corr: Arc<SharedCorr>,
    /// A `go` in a position with no legal moves whose `bestmove 0000` is still due.
    pub(crate) held: Option<HeldNullMove>,
}

/// What releases a held `bestmove 0000`: `stop` always does, `ponderhit` only outside
/// `go infinite`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeldNullMove {
    UntilStop,
    UntilPonderhit,
}

impl SearchController {
    pub(crate) fn new(threads: usize, out: OutputSink) -> Self {
        let signals = Arc::new(SearchSignals::new(false));
        signals.stop.store(true, Ordering::Relaxed);
        Self { pool: WorkerPool::new(threads, false, Arc::clone(&out)), signals, out, spread: false, corr: Arc::new(SharedCorr::new()), held: None }
    }

    pub(crate) fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// Rebuilds the pool only when the thread count actually changes.
    pub(crate) fn set_threads(&mut self, threads: usize) {
        if threads.max(1) != self.pool.threads() {
            self.stop_and_wait(true);
            self.pool = WorkerPool::new(threads, self.spread, Arc::clone(&self.out));
        }
    }

    /// ThreadSpread: rebuilds the pool so every worker (re)sets its ideal processor.
    pub(crate) fn set_spread(&mut self, spread: bool) {
        if spread != self.spread {
            self.stop_and_wait(true);
            self.spread = spread;
            let threads = self.pool.threads();
            self.pool = WorkerPool::new(threads, spread, Arc::clone(&self.out));
        }
    }

    /// Starts a search on the pool; returns immediately. `sh.signals` must be fresh.
    pub(crate) fn go(&mut self, mut sh: SharedState, root: Board, hashes: Vec<u64>, limits: SearchLimits) {
        self.stop_and_wait(true);
        sh.shared_corr = Some(Arc::clone(&self.corr));
        let allowed = root_moves_for(&sh, &root, Some(&self.out), root_tb_deadline(&sh, &limits));
        if allowed.is_empty() {
            // Nothing to search, but UCI still forbids `bestmove` in `go infinite` before `stop`
            // and while pondering before `ponderhit` / `stop` (see `worker_loop`).
            if limits.infinite {
                self.held = Some(HeldNullMove::UntilStop);
            } else if sh.signals.ponder.load(Ordering::Acquire) {
                self.held = Some(HeldNullMove::UntilPonderhit);
            } else {
                (self.out)("bestmove 0000");
            }
            return;
        }
        sh.tt.new_search();
        self.signals = Arc::clone(&sh.signals);
        self.pool.start(SearchJob { sh: Arc::new(sh), root, hashes, limits, allowed });
    }

    /// Stops any running search and waits until it has fully finished. `silent` suppresses its
    /// `bestmove` output (a new `go`/`position`/`ucinewgame`/`quit` tears the search down).
    pub(crate) fn stop_and_wait(&mut self, silent: bool) {
        if self.held.take().is_some() && !silent {
            (self.out)("bestmove 0000");
        }
        if self.pool.is_busy() {
            if silent {
                self.signals.silent.store(true, Ordering::Release);
            }
            self.signals.ponder.store(false, Ordering::Release);
            self.signals.stop.store(true, Ordering::Release);
            self.signals.notify();
        }
        self.pool.wait_idle();
    }

    pub(crate) fn ponderhit(&mut self) {
        if self.held == Some(HeldNullMove::UntilPonderhit) {
            self.held = None;
            (self.out)("bestmove 0000");
        }
        self.signals.timing.record_ponderhit();
        self.signals.ponder.store(false, Ordering::Release);
        self.signals.notify();
    }

    pub(crate) fn clear_contexts(&mut self) {
        self.stop_and_wait(true);
        self.pool.clear_contexts();
        self.corr.clear();
    }

    /// Nodes searched by the last finished search (all threads).
    pub(crate) fn last_nodes(&self) -> u64 {
        self.pool.wait_idle();
        self.pool.sync.lock().last_nodes
    }
}

#[derive(Default)]
pub(crate) struct GoParams {
    pub(crate) wtime: Option<u64>,
    pub(crate) btime: Option<u64>,
    pub(crate) winc: u64,
    pub(crate) binc: u64,
    pub(crate) movestogo: Option<u64>,
    pub(crate) movetime: Option<u64>,
    pub(crate) depth: Option<i32>,
    pub(crate) nodes: Option<u64>,
    pub(crate) infinite: bool,
    pub(crate) ponder: bool,
}

pub(crate) fn parse_go(tokens: &[&str]) -> GoParams {
    let mut g = GoParams::default();
    let num = |i: usize| tokens.get(i + 1).and_then(|s| s.parse::<i64>().ok());
    let mut i = 1;
    while i < tokens.len() {
        let v = num(i);
        let nn = |x: Option<i64>| x.map(|v| v.max(0) as u64);
        match tokens[i] {
            "wtime" => g.wtime = nn(v),
            "btime" => g.btime = nn(v),
            "winc" => g.winc = nn(v).unwrap_or(0),
            "binc" => g.binc = nn(v).unwrap_or(0),
            "movestogo" => g.movestogo = nn(v),
            "movetime" => g.movetime = nn(v),
            "depth" => g.depth = v.map(|d| d.clamp(1, (MAX_PLY - 4) as i64) as i32),
            "nodes" => g.nodes = nn(v),
            "infinite" => {
                g.infinite = true;
                i += 1;
                continue;
            }
            "ponder" => {
                g.ponder = true;
                i += 1;
                continue;
            }
            _ => {
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    g
}

/// Soft / hard budgets from the clock. With `go ponder` the same budgets apply from the moment
/// of `ponderhit` (pondering time is free, see `SearchTiming::active_elapsed`).
pub(crate) fn limits_from_go(g: &GoParams, stm: usize, overhead_ms: u64, p: &SearchParams) -> SearchLimits {
    let mut lim = SearchLimits::depth(g.depth.unwrap_or((MAX_PLY - 4) as i32));
    lim.infinite = g.infinite;
    lim.max_nodes = g.nodes.unwrap_or(0);
    if g.infinite {
        return lim;
    }
    if let Some(mt) = g.movetime {
        // UCI: "search exactly x mseconds". Time left over is lost, so there is no soft limit
        // (no stop after an iteration, no mid-iteration stop on a dominant move): the search
        // runs to the hard limit, the move time minus the overhead. With the soft limit set to
        // the move time, `go movetime 3000` used 65 % of it on average.
        lim.hard_time = Some(Duration::from_millis(mt.saturating_sub(overhead_ms).max(1)));
        return lim;
    }
    let (time, inc) = if stm == WHITE { (g.wtime, g.winc) } else { (g.btime, g.binc) };
    if let Some(time) = time {
        let pct = |x: u64, q: i32| x * q.max(0) as u64 / 100;
        // The overhead never eats more than a quarter of a tiny clock.
        let overhead = overhead_ms.min(time / 4);
        let mtg = g.movestogo.unwrap_or(p.tm_mtg as u64).clamp(1, 80);
        // Moves-to-go controls (CCRL 40/15) pay the GUI round trip on every move until the
        // control, so the overhead is reserved once per remaining move plus two (Stockfish's
        // timeLeft), never more than half the clock. Increment controls keep one reservation.
        let mtg_control = g.movestogo.is_some();
        let reserve = if mtg_control { overhead_ms.saturating_mul(mtg + 2).min(time / 2) } else { overhead };
        let avail = time.saturating_sub(reserve).max(1);
        // Increment counts fully only when the clock can still absorb it.
        let inc = inc.min(avail / 2);
        let (mut soft, mut hard) = if mtg == 1 {
            // Last move before the time control: use most of it, but keep a margin.
            (avail * 70 / 100, avail * 85 / 100)
        } else {
            // Moves-to-go controls: more than an even share early. The time scale (`time_scale`) uses
            // about 70 % of the soft budget on average, and what it saves would otherwise pile up for
            // the last moves before the control.
            let even = if mtg_control { pct(avail / mtg, p.tm_mtg_pct) } else { avail / mtg };
            let soft = (even + pct(inc, p.tm_inc_pct)).min(pct(avail, p.tm_soft_max_pct));
            let mut hard = pct(soft, p.tm_hard_mult_pct).min(pct(avail, p.tm_hard_max_pct));
            if mtg_control {
                // One long think must not starve the moves left before the control: each of
                // them keeps at least half an even share of the clock. The cap is >= 50 % of
                // avail, above the default soft limit (40 %); hard >= soft is restored below.
                hard = hard.min(avail - (mtg - 1) * avail / (2 * mtg));
            }
            (soft, hard)
        };
        // Emergency clock (< 200 ms): never spend more than a third of what is left.
        if time < 200 {
            hard = hard.min(avail / 3);
            soft = soft.min(hard);
        }
        lim.soft_time = Some(Duration::from_millis(soft.max(1)));
        lim.hard_time = Some(Duration::from_millis(hard.max(soft).max(1)));
    }
    lim
}
