//! Lockless transposition table with mate / TB ply adjustment, in one of two 64-byte cluster
//! layouts: the 6.3 layout (4 entries of 16 bytes, full 64-bit key check) or the compact 6.4
//! layout (6 entries of 10 bytes, 16-bit key check), selected by the `tt_compact` toggle.
//! Large tables are 2 MB aligned and use transparent huge pages on Linux.

use crate::*;

// ==========================================
// LOCKLESS 64-BYTE-CLUSTER TRANSPOSITION TABLE (resizable via UCI `Hash`)
// ==========================================
//
// Entry data word (both layouts): [0,16) move | [16,32) score i16 | [32,48) static eval i16 |
// [48,56) depth | [56,58) bound | [58,63) generation (5 bits, 32 searches) | 63 sticky TT-PV.
//
// Wide layout: 4 x (key ^ data, data) per cluster; an entry is valid iff key_xor ^ data == key,
// so a torn write (key of one store, data of another) is never accepted.
// Compact layout: 6 data words + 6 sixteen-bit check words per cluster (60 of 64 bytes, 1.5x
// the entries per MB). check = (key & 0xFFFF) ^ fold16(data): a torn write is rejected unless
// its fold collides (1 in 65 536), and a different position in the same cluster passes only
// with the same 16 key bits. Every field is an atomic, so racing threads never cause UB; the
// search re-validates TT moves with `is_pseudo_legal` regardless.

/// Generation field width: 5 bits.
pub(crate) const GEN_MASK: u64 = 0x1F;
const GEN_SHIFT: u32 = 58;
const PV_SHIFT: u32 = 63;

/// PV information passed to `store`: `node` (this node is a PV node) drives the replacement
/// priority; `sticky` (was ever searched as PV, Stockfish's ttPv) is the bit written to the
/// entry for search heuristics to read back.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct PvFlags {
    pub(crate) node: bool,
    pub(crate) sticky: bool,
}

impl PvFlags {
    pub(crate) const NONE: PvFlags = PvFlags { node: false, sticky: false };

    pub(crate) fn sticky(sticky: bool) -> Self {
        Self { node: false, sticky }
    }
}

#[inline(always)]
fn entry_gen(data: u64) -> u8 {
    ((data >> GEN_SHIFT) & GEN_MASK) as u8
}

/// D26 (`tt_fifty`): the salt XORed into a position's TT key, from its fifty-move bucket
/// (halfmoves - 8) / 8 capped at 15; 0 under 16 half-moves and when the switch is off, so most
/// positions keep their plain key. Only TT accesses use it, never repetition detection.
#[inline(always)]
pub(crate) fn tt_fifty_salt(p: &SearchParams, halfmoves: u16) -> u64 {
    if p.tt_fifty == 0 {
        return 0;
    }
    u64::from((halfmoves.saturating_sub(8) / 8).min(15)).wrapping_mul(0xD6E8_FEB8_6659_FD93)
}

/// Replacement value of a stored entry (lowest is replaced first): depth, plus 2 for entries
/// marked TT-PV, minus `age_w` (8 by default, `tt_age_w`) per search generation of age (wrapping
/// 5-bit counter).
#[inline(always)]
pub(crate) fn replace_quality(data: u64, gen: u8, age_w: i32) -> i32 {
    let age = i32::from(gen.wrapping_sub(entry_gen(data)) & GEN_MASK as u8);
    ((data >> 48) & 0xFF) as i32 + 2 * (data >> PV_SHIFT) as i32 - age_w * age
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Bound {
    None = 0,
    Upper = 1,
    Lower = 2,
    Exact = 3,
}

impl Bound {
    #[inline(always)]
    pub(crate) fn from_bits(v: u64) -> Self {
        match v & 3 {
            1 => Bound::Upper,
            2 => Bound::Lower,
            3 => Bound::Exact,
            _ => Bound::None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TTHit {
    pub(crate) mv: u16,
    pub(crate) score: i32,
    pub(crate) eval: i32,
    pub(crate) depth: i32,
    pub(crate) bound: Bound,
    /// Sticky TT-PV flag: the position was searched as (or inherited) a PV node.
    pub(crate) pv: bool,
}

#[derive(Default)]
pub(crate) struct TTEntry {
    pub(crate) key_xor: AtomicU64,
    pub(crate) data: AtomicU64,
}

/// 6.3 layout: four 16-byte entries.
#[repr(C, align(64))]
#[derive(Default)]
pub(crate) struct TTCluster {
    pub(crate) entries: [TTEntry; TT_CLUSTER_SIZE],
}

/// Compact layout: six data words and six 16-bit check words.
pub(crate) const TT_COMPACT_SIZE: usize = 6;

#[repr(C, align(64))]
#[derive(Default)]
pub(crate) struct CompactCluster {
    pub(crate) data: [AtomicU64; TT_COMPACT_SIZE],
    pub(crate) check: [std::sync::atomic::AtomicU16; TT_COMPACT_SIZE],
}

const _: () = assert!(std::mem::size_of::<TTCluster>() == 64 && std::mem::size_of::<CompactCluster>() == 64);

#[inline(always)]
pub(crate) fn fold16(data: u64) -> u16 {
    (data ^ (data >> 16) ^ (data >> 32) ^ (data >> 48)) as u16
}

/// Slot access shared by both cluster layouts.
pub(crate) trait ClusterLayout {
    const N: usize;
    fn data(&self, i: usize) -> u64;
    /// Slot `i` holds `key`, given its data word `data`.
    fn matches(&self, i: usize, key: u64, data: u64) -> bool;
    fn write(&self, i: usize, key: u64, data: u64);
    fn clear(&self);
}

impl ClusterLayout for TTCluster {
    const N: usize = TT_CLUSTER_SIZE;
    #[inline(always)]
    fn data(&self, i: usize) -> u64 {
        self.entries[i].data.load(Ordering::Relaxed)
    }
    #[inline(always)]
    fn matches(&self, i: usize, key: u64, data: u64) -> bool {
        self.entries[i].key_xor.load(Ordering::Relaxed) ^ data == key
    }
    #[inline(always)]
    fn write(&self, i: usize, key: u64, data: u64) {
        self.entries[i].data.store(data, Ordering::Relaxed);
        self.entries[i].key_xor.store(key ^ data, Ordering::Relaxed);
    }
    fn clear(&self) {
        for e in &self.entries {
            e.data.store(0, Ordering::Relaxed);
            e.key_xor.store(0, Ordering::Relaxed);
        }
    }
}

impl ClusterLayout for CompactCluster {
    const N: usize = TT_COMPACT_SIZE;
    #[inline(always)]
    fn data(&self, i: usize) -> u64 {
        self.data[i].load(Ordering::Relaxed)
    }
    #[inline(always)]
    fn matches(&self, i: usize, key: u64, data: u64) -> bool {
        self.check[i].load(Ordering::Relaxed) ^ fold16(data) == key as u16
    }
    #[inline(always)]
    fn write(&self, i: usize, key: u64, data: u64) {
        self.data[i].store(data, Ordering::Relaxed);
        self.check[i].store(key as u16 ^ fold16(data), Ordering::Relaxed);
    }
    fn clear(&self) {
        for i in 0..TT_COMPACT_SIZE {
            self.data[i].store(0, Ordering::Relaxed);
            self.check[i].store(0, Ordering::Relaxed);
        }
    }
}

/// How a `ZeroedArray`'s memory was obtained.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PageKind {
    /// The global allocator (2 MB aligned from 32 MB; Linux transparent huge pages advised).
    Normal,
    /// Windows large pages (`VirtualAlloc(MEM_LARGE_PAGES)`, needs "Lock pages in memory").
    Large,
}

/// Types that may live in a `ZeroedArray`.
///
/// # Safety
/// All-zero bytes are a valid value of the type, and the type has no drop glue.
pub(crate) unsafe trait Zeroed: Send + Sync {}
// SAFETY: made only of atomics (no drop glue), for which all-zero bytes are valid.
unsafe impl Zeroed for TTCluster {}
// SAFETY: as above.
unsafe impl Zeroed for CompactCluster {}
// SAFETY: plain integers.
unsafe impl Zeroed for i8 {}
// SAFETY: plain integers.
unsafe impl Zeroed for i16 {}
// SAFETY: plain integers.
unsafe impl Zeroed for i32 {}

/// Arrays of at least this many bytes are 2 MB aligned and ask for large / huge pages.
const HUGE_FROM: usize = 32 << 20;

/// A zero-initialised, owned array, aligned to at least 64 bytes (one cache line, one AVX-512
/// register): the transposition table's clusters and the weights of the inference network.
/// Arrays of 32 MB and more first try Windows large pages (when the account holds the "Lock pages
/// in memory" privilege), else the global allocator, 2 MB aligned (on Linux marked for transparent
/// huge pages). On Windows normal pages are lazily committed zero pages, so multi-GB tables
/// allocate instantly.
pub(crate) struct ZeroedArray<T> {
    ptr: std::ptr::NonNull<T>,
    len: usize,
    layout: std::alloc::Layout,
    kind: PageKind,
}

// SAFETY: the array exclusively owns its allocation, like a Box<[T]>.
unsafe impl<T: Send + Sync> Send for ZeroedArray<T> {}
// SAFETY: as above.
unsafe impl<T: Send + Sync> Sync for ZeroedArray<T> {}

impl<T: Zeroed> ZeroedArray<T> {
    /// `n` zeroed elements, or None when the size overflows or the allocator refuses it.
    pub(crate) fn try_zeroed(n: usize) -> Option<Self> {
        let bytes = n.max(1).checked_mul(std::mem::size_of::<T>())?;
        let align = if bytes >= HUGE_FROM { 2 << 20 } else { std::mem::align_of::<T>().max(64) };
        let layout = std::alloc::Layout::from_size_align(bytes, align).ok()?;
        if bytes >= HUGE_FROM {
            if let Some(p) = large_pages::alloc(bytes) {
                // Large pages are page aligned (>= 2 MB, so >= align_of::<T>()) and zeroed.
                return Some(Self { ptr: p.cast(), len: n, layout, kind: PageKind::Large });
            }
        }
        // SAFETY: the layout is non-zero sized (at least one T, and T is not zero sized) and the
        // alignment is a power of two at least align_of::<T>().
        let raw = unsafe { alloc_zeroed_huge(layout) };
        let ptr = std::ptr::NonNull::new(raw as *mut T)?;
        Some(Self { ptr, len: n, layout, kind: PageKind::Normal })
    }

    /// `n` zeroed elements; out of memory ends the process.
    pub(crate) fn zeroed(n: usize) -> Self {
        Self::try_zeroed(n).unwrap_or_else(|| std::alloc::handle_alloc_error(std::alloc::Layout::new::<T>()))
    }
}

impl<T: Zeroed + Copy> ZeroedArray<T> {
    pub(crate) fn from_slice(s: &[T]) -> Self {
        let mut a = Self::zeroed(s.len());
        a.copy_from_slice(s);
        a
    }
}

/// Zeroed memory from the global allocator; from `HUGE_FROM` bytes the pages are marked for
/// transparent huge pages first.
///
/// # Safety
/// `layout` has a non-zero size.
unsafe fn alloc_zeroed_huge(layout: std::alloc::Layout) -> *mut u8 {
    if cfg!(target_os = "linux") && layout.size() >= HUGE_FROM {
        // `alloc_zeroed` would touch every page of an over-aligned block before the advice, and a
        // page that was touched as a small one stays small for a long time.
        // SAFETY: non-zero size (contract); the block is written over its whole length.
        unsafe {
            let raw = std::alloc::alloc(layout);
            if !raw.is_null() {
                advise_huge_pages(raw, layout.size());
                std::ptr::write_bytes(raw, 0, layout.size());
            }
            return raw;
        }
    }
    // SAFETY: non-zero size (contract).
    unsafe { std::alloc::alloc_zeroed(layout) }
}

impl<T> ZeroedArray<T> {
    pub(crate) fn page_kind(&self) -> PageKind {
        self.kind
    }
}

impl<T> std::ops::Deref for ZeroedArray<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `ptr` points to `len` contiguous T values, initialised to all-zero bytes (a valid
        // T, see `Zeroed`) or written since; the allocation lives as long as `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> std::ops::DerefMut for ZeroedArray<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`; `&mut self` makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Drop for ZeroedArray<T> {
    fn drop(&mut self) {
        match self.kind {
            PageKind::Large => large_pages::free(self.ptr.as_ptr() as *mut u8),
            // SAFETY: `ptr` was returned by the global allocator with exactly `self.layout`; T has
            // no drop glue (`Zeroed`), and the array is never used after drop.
            PageKind::Normal => unsafe { std::alloc::dealloc(self.ptr.as_ptr() as *mut u8, self.layout) },
        }
    }
}

/// Windows large pages through kernel32 / advapi32 (no crates). The "Lock pages in memory"
/// privilege (SeLockMemoryPrivilege) must be granted to the account (Local Security Policy),
/// then it is enabled for the process once with AdjustTokenPrivileges; without it every request
/// falls back to normal pages.
#[cfg(windows)]
mod large_pages {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    type Handle = *mut c_void;
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Luid {
        low: u32,
        high: i32,
    }
    #[repr(C)]
    struct TokenPrivileges {
        count: u32,
        luid: Luid,
        attributes: u32,
    }
    const TOKEN_ADJUST_PRIVILEGES: u32 = 0x20;
    const TOKEN_QUERY: u32 = 0x8;
    const SE_PRIVILEGE_ENABLED: u32 = 0x2;
    const ERROR_NOT_ALL_ASSIGNED: u32 = 1300;
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_LARGE_PAGES: u32 = 0x2000_0000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_READWRITE: u32 = 0x04;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn CloseHandle(h: Handle) -> i32;
        fn GetLastError() -> u32;
        fn GetLargePageMinimum() -> usize;
        fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
        fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
    }
    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(process: Handle, access: u32, token: *mut Handle) -> i32;
        fn LookupPrivilegeValueW(system: *const u16, name: *const u16, luid: *mut Luid) -> i32;
        fn AdjustTokenPrivileges(token: Handle, disable_all: i32, new: *const TokenPrivileges, len: u32, prev: *mut TokenPrivileges, ret_len: *mut u32) -> i32;
    }

    /// Enables SeLockMemoryPrivilege for the process once; false when the account lacks it.
    fn privilege() -> bool {
        static OK: OnceLock<bool> = OnceLock::new();
        *OK.get_or_init(|| {
            let name: Vec<u16> = "SeLockMemoryPrivilege".encode_utf16().chain(Some(0)).collect();
            let mut token: Handle = std::ptr::null_mut();
            // SAFETY: plain Win32 calls with valid out-pointers; the token handle is closed below.
            unsafe {
                if OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &mut token) == 0 {
                    return false;
                }
                let mut luid = Luid { low: 0, high: 0 };
                let mut ok = LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut luid) != 0;
                if ok {
                    let tp = TokenPrivileges { count: 1, luid, attributes: SE_PRIVILEGE_ENABLED };
                    // AdjustTokenPrivileges succeeds without assigning a privilege the account
                    // does not hold; GetLastError tells the two apart.
                    ok = AdjustTokenPrivileges(token, 0, &tp, 0, std::ptr::null_mut(), std::ptr::null_mut()) != 0 && GetLastError() != ERROR_NOT_ALL_ASSIGNED;
                }
                CloseHandle(token);
                ok
            }
        })
    }

    /// `bytes` rounded up to the large-page size from large pages, zeroed; None on any failure.
    pub(crate) fn alloc(bytes: usize) -> Option<std::ptr::NonNull<u8>> {
        if !privilege() {
            return None;
        }
        // SAFETY: GetLargePageMinimum has no preconditions.
        let page = unsafe { GetLargePageMinimum() };
        if page == 0 {
            return None;
        }
        let size = bytes.div_ceil(page) * page;
        // SAFETY: a fresh reservation (null address); the OS returns zeroed, page-aligned memory
        // or null.
        let p = unsafe { VirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE) };
        std::ptr::NonNull::new(p as *mut u8)
    }

    pub(crate) fn free(p: *mut u8) {
        // SAFETY: `p` came from VirtualAlloc in `alloc` and is released exactly once.
        unsafe { VirtualFree(p as *mut c_void, 0, MEM_RELEASE) };
    }
}

/// Large pages are a Windows-only path here (Linux uses transparent huge pages).
#[cfg(not(windows))]
mod large_pages {
    pub(crate) fn alloc(_bytes: usize) -> Option<std::ptr::NonNull<u8>> {
        None
    }
    pub(crate) fn free(_p: *mut u8) {
        unreachable!("no large-page allocation exists on this platform")
    }
}

#[cfg(target_os = "linux")]
fn advise_huge_pages(ptr: *mut u8, bytes: usize) {
    const MADV_HUGEPAGE: i32 = 14;
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    if (ptr as usize).is_multiple_of(2 << 20) {
        // SAFETY: [ptr, ptr + bytes) is a live allocation we own; madvise only changes the
        // paging policy (a failure, e.g. THP disabled, is harmless and ignored).
        let _ = unsafe { madvise(ptr as *mut std::ffi::c_void, bytes, MADV_HUGEPAGE) };
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_huge_pages(_ptr: *mut u8, _bytes: usize) {}

pub(crate) enum Clusters {
    Wide(ZeroedArray<TTCluster>),
    Compact(ZeroedArray<CompactCluster>),
}

pub(crate) struct TranspositionTable {
    pub(crate) clusters: Clusters,
    pub(crate) generation: AtomicU8,
    /// D36: replacement penalty per generation of age (`tt_age_w`), set by every search.
    pub(crate) age_w: AtomicI32,
}

#[inline(always)]
pub(crate) fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= TB_WIN_IN_MAX {
        score + ply as i32
    } else if score <= -TB_WIN_IN_MAX {
        score - ply as i32
    } else {
        score
    }
}

#[inline(always)]
pub(crate) fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= TB_WIN_IN_MAX {
        score - ply as i32
    } else if score <= -TB_WIN_IN_MAX {
        score + ply as i32
    } else {
        score
    }
}

#[inline(always)]
fn decode_hit(data: u64, ply: usize) -> TTHit {
    TTHit {
        mv: (data & 0xFFFF) as u16,
        score: score_from_tt(i32::from((data >> 16) as u16 as i16), ply),
        eval: i32::from((data >> 32) as u16 as i16),
        depth: ((data >> 48) & 0xFF) as i32,
        bound: Bound::from_bits(data >> 56),
        pv: data >> PV_SHIFT != 0,
    }
}

#[inline(always)]
fn probe_in<C: ClusterLayout>(c: &C, key: u64, ply: usize) -> Option<TTHit> {
    for i in 0..C::N {
        let data = c.data(i);
        if data != 0 && c.matches(i, key, data) {
            return Some(decode_hit(data, ply));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn store_in<C: ClusterLayout>(c: &C, gen: u8, age_w: i32, key: u64, depth: i32, ply: usize, score: i32, eval: i32, bound: Bound, mv: u16, pv: PvFlags) {
    let mut victim = 0usize;
    let mut worst = i32::MAX;
    let mut same_key = false;
    for i in 0..C::N {
        let data = c.data(i);
        if data == 0 {
            victim = i;
            break;
        }
        if c.matches(i, key, data) {
            victim = i;
            same_key = true;
            break;
        }
        let quality = replace_quality(data, gen, age_w);
        if quality < worst {
            worst = quality;
            victim = i;
        }
    }
    let old = c.data(victim);
    let old_depth = ((old >> 48) & 0xFF) as i32;
    let depth = depth.clamp(0, 255);
    if same_key && bound != Bound::Exact && entry_gen(old) == gen && depth + 4 + 2 * i32::from(pv.node) < old_depth {
        return; // keep the deeper entry for this position
    }
    let mv = if mv == 0 && same_key { (old & 0xFFFF) as u16 } else { mv };
    let s = score_to_tt(score, ply).clamp(-32_000, 32_000) as i16 as u16;
    let ev = eval.clamp(-32_000, 32_000) as i16 as u16;
    let data = u64::from(mv)
        | u64::from(s) << 16
        | u64::from(ev) << 32
        | (depth as u64) << 48
        | (bound as u64) << 56
        | (u64::from(gen) & GEN_MASK) << GEN_SHIFT
        | u64::from(pv.sticky) << PV_SHIFT;
    c.write(victim, key, data);
}

impl TranspositionTable {
    /// A table in the default layout (the `tt_compact` default).
    pub(crate) fn new(size_mb: usize) -> Self {
        Self::with_layout(size_mb, SearchParams::default().tt_compact != 0)
    }

    /// A table of `size_mb`; when that much memory cannot be allocated (a Hash larger than the
    /// free RAM), the size is halved until it can, instead of aborting the engine.
    pub(crate) fn with_layout(size_mb: usize, compact: bool) -> Self {
        let wanted = (size_mb.max(1) * 1024 * 1024 / 64).max(1);
        let mut n = wanted;
        loop {
            let clusters = if compact {
                ZeroedArray::try_zeroed(n).map(Clusters::Compact)
            } else {
                ZeroedArray::try_zeroed(n).map(Clusters::Wide)
            };
            if let Some(clusters) = clusters {
                if n < wanted {
                    println!("info string Hash {} MB could not be allocated; using {} MB", size_mb, (n * 64) >> 20);
                }
                return Self { clusters, generation: AtomicU8::new(0), age_w: AtomicI32::new(SearchParams::default().tt_age_w) };
            }
            if n == 1 {
                std::alloc::handle_alloc_error(std::alloc::Layout::new::<TTCluster>())
            }
            n /= 2;
        }
    }

    pub(crate) fn len(&self) -> usize {
        match &self.clusters {
            Clusters::Wide(c) => c.len(),
            Clusters::Compact(c) => c.len(),
        }
    }

    /// Entries the table can hold.
    pub(crate) fn capacity(&self) -> usize {
        match &self.clusters {
            Clusters::Wide(c) => c.len() * TT_CLUSTER_SIZE,
            Clusters::Compact(c) => c.len() * TT_COMPACT_SIZE,
        }
    }

    pub(crate) fn is_compact(&self) -> bool {
        matches!(self.clusters, Clusters::Compact(_))
    }

    pub(crate) fn page_kind(&self) -> PageKind {
        match &self.clusters {
            Clusters::Wide(c) => c.page_kind(),
            Clusters::Compact(c) => c.page_kind(),
        }
    }

    /// One-line description of the memory behind the table (the `info string` at startup and
    /// after every resize).
    pub(crate) fn page_description(&self) -> &'static str {
        match self.page_kind() {
            PageKind::Large => "Windows large pages",
            PageKind::Normal if cfg!(windows) && self.size_mb() >= 32 => "normal pages (large pages need the Lock pages in memory privilege)",
            PageKind::Normal if cfg!(target_os = "linux") && self.size_mb() >= 32 => "normal pages, transparent huge pages advised",
            PageKind::Normal => "normal pages",
        }
    }

    pub(crate) fn size_mb(&self) -> usize {
        self.len() * 64 / (1024 * 1024)
    }

    pub(crate) fn clear(&self) {
        match &self.clusters {
            Clusters::Wide(c) => c.par_iter().for_each(ClusterLayout::clear),
            Clusters::Compact(c) => c.par_iter().for_each(ClusterLayout::clear),
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    /// Single-threaded clear (rescore workers reset small private tables).
    pub(crate) fn clear_sequential(&self) {
        match &self.clusters {
            Clusters::Wide(c) => c.iter().for_each(ClusterLayout::clear),
            Clusters::Compact(c) => c.iter().for_each(ClusterLayout::clear),
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    pub(crate) fn new_search(&self) {
        let g = self.generation.load(Ordering::Relaxed).wrapping_add(1) & GEN_MASK as u8;
        self.generation.store(g, Ordering::Relaxed);
    }

    /// Cluster index of `key`: multiply-high maps the key onto any table size.
    #[inline(always)]
    pub(crate) fn index(&self, key: u64) -> usize {
        ((u128::from(key) * self.len() as u128) >> 64) as usize
    }

    #[inline(always)]
    pub(crate) fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let i = self.index(key);
            let p = match &self.clusters {
                Clusters::Wide(c) => &c[i] as *const TTCluster as *const i8,
                Clusters::Compact(c) => &c[i] as *const CompactCluster as *const i8,
            };
            // SAFETY: prefetch is a hint and never faults; the pointer is in bounds.
            unsafe { std::arch::x86_64::_mm_prefetch(p, std::arch::x86_64::_MM_HINT_T0) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    #[inline(always)]
    pub(crate) fn probe(&self, key: u64, ply: usize) -> Option<TTHit> {
        let i = self.index(key);
        match &self.clusters {
            Clusters::Wide(c) => probe_in(&c[i], key, ply),
            Clusters::Compact(c) => probe_in(&c[i], key, ply),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn store(&self, key: u64, depth: i32, ply: usize, score: i32, eval: i32, bound: Bound, mv: u16, pv: PvFlags) {
        let gen = self.generation.load(Ordering::Relaxed);
        let age_w = self.age_w.load(Ordering::Relaxed);
        let i = self.index(key);
        match &self.clusters {
            Clusters::Wide(c) => store_in(&c[i], gen, age_w, key, depth, ply, score, eval, bound, mv, pv),
            Clusters::Compact(c) => store_in(&c[i], gen, age_w, key, depth, ply, score, eval, bound, mv, pv),
        }
    }

    /// D36: sets the replacement penalty per generation of age (`tt_age_w`).
    pub(crate) fn set_age_weight(&self, w: i32) {
        if self.age_w.load(Ordering::Relaxed) != w {
            self.age_w.store(w, Ordering::Relaxed);
        }
    }

    /// Raw data words of cluster `i` (tests and diagnostics).
    pub(crate) fn cluster_data(&self, i: usize) -> Vec<u64> {
        match &self.clusters {
            Clusters::Wide(c) => (0..TT_CLUSTER_SIZE).map(|k| c[i].data(k)).collect(),
            Clusters::Compact(c) => (0..TT_COMPACT_SIZE).map(|k| c[i].data(k)).collect(),
        }
    }

    /// Per-mille of the first 1000 entries written in the current search generation (the UCI
    /// `hashfull` convention).
    pub(crate) fn hashfull(&self) -> usize {
        self.usage_permille(1000, true)
    }

    /// Per-mille of the first `entries` entries (in cluster order) that are occupied
    /// (`current_only`: written in the current generation).
    pub(crate) fn usage_permille(&self, entries: usize, current_only: bool) -> usize {
        let gen = self.generation.load(Ordering::Relaxed);
        let entries = entries.clamp(1, self.capacity());
        let (mut used, mut slots) = (0, 0);
        'clusters: for i in 0..self.len() {
            for d in self.cluster_data(i) {
                if slots == entries {
                    break 'clusters;
                }
                slots += 1;
                if d != 0 && (!current_only || entry_gen(d) == gen) {
                    used += 1;
                }
            }
        }
        used * 1000 / slots.max(1)
    }
}
