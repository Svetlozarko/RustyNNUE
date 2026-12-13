//! Syzygy tablebases: WDL probing in search and DTZ root filtering.

use crate::*;

// ==========================================
// SYZYGY TABLEBASES (WDL in search, DTZ at the root)
// ==========================================

#[derive(Clone)]
pub(crate) struct Syzygy {
    pub(crate) tb: Arc<Tablebase<Chess>>,
    pub(crate) max_pieces: usize,
}

impl Syzygy {
    /// Accepts one or more directories separated by ';' (or ':' on non-Windows); a relative one
    /// missing from the working directory is also looked up next to the executable.
    pub(crate) fn load(path_list: &str) -> Option<Self> {
        Self::load_reader(path_list, std::env::var("RUSTY_TB_READ").as_deref() != Ok("pread"))
    }

    /// As `load`; `mapped` reads the files through memory maps where the platform has them (64-bit
    /// Linux and Windows), else with the crate's reader (one system call a read).
    pub(crate) fn load_reader(path_list: &str, mapped: bool) -> Option<Self> {
        let mut tb = new_tablebase(mapped);
        let seps: &[char] = if cfg!(windows) { &[';'] } else { &[';', ':'] };
        for dir in path_list.split(seps).map(str::trim).filter(|d| !d.is_empty()) {
            let dir = resolve_data_path(dir);
            if Path::new(&dir).is_dir() {
                let _ = tb.add_directory(&dir);
            }
        }
        let max_pieces = tb.max_pieces();
        (max_pieces > 0).then(|| Self {
            tb: Arc::new(tb),
            max_pieces,
        })
    }

    #[inline(always)]
    pub(crate) fn can_probe(&self, b: &Board) -> bool {
        b.piece_count() <= self.max_pieces && b.castling == 0
    }

    /// WDL for the side to move, exact right after a zeroing move.
    pub(crate) fn wdl(&self, b: &Board) -> Option<Wdl> {
        if !self.can_probe(b) {
            return None;
        }
        self.tb.probe_wdl_after_zeroing(&b.to_chess()?).ok()
    }

    /// DTZ (plies to the next zeroing move, signed for the side to move) and whether the
    /// table stores it rounded (then the true distance may be one ply larger).
    /// Uses only the documented API: `MaybeRounded::{Precise, Rounded}` and `From<Dtz> for i32`.
    pub(crate) fn dtz(&self, b: &Board) -> Option<(i32, bool)> {
        if !self.can_probe(b) {
            return None;
        }
        match self.tb.probe_dtz(&b.to_chess()?).ok()? {
            MaybeRounded::Precise(d) => Some((i32::from(d), false)),
            MaybeRounded::Rounded(d) => Some((i32::from(d), true)),
        }
    }
}

/// The table reader. On 64-bit Linux and Windows the table files are read through read-only memory
/// maps by default (cards F12, F13): the crate's default reader makes one system call per read
/// (`pread`, `ReadFile`) and a probe makes several, which took about 16 % of datagen's time with the
/// 3-5 man tables on Linux (fast-12-dgprof); with the maps datagen ran 20 % faster on the same games
/// (fast-12b-tbmap) and endgame searches 2.75 x faster with 16 engines at once (fast-12d-ship).
/// `RUSTY_TB_READ=pread` keeps the system calls, and a file the system will not map falls back to
/// them; other builds always use them. Like every engine's maps, they assume that the table files
/// are not changed while the engine runs (on Windows a mapped file cannot be deleted meanwhile).
fn new_tablebase(mapped: bool) -> Tablebase<Chess> {
    #[cfg(all(any(target_os = "linux", windows), target_pointer_width = "64"))]
    {
        if mapped {
            return Tablebase::with_filesystem(Arc::new(mapped::MappedTables));
        }
    }
    let _ = mapped;
    Tablebase::new()
}

/// Read-only memory maps of the table files, behind the crate's filesystem traits.
#[cfg(all(any(target_os = "linux", windows), target_pointer_width = "64"))]
mod mapped {
    use shakmaty_syzygy::filesystem::{Filesystem, OsFilesystem, RandomAccessFile, ReadHint};
    use std::path::{Path, PathBuf};
    use std::{fs, io};

    /// The system calls: `map` maps a whole open file of `len` bytes read-only (`None` if the
    /// system will not), `unmap` releases a view made by `map`.
    #[cfg(target_os = "linux")]
    mod sys {
        use std::ffi::c_void;
        use std::fs;
        use std::os::unix::io::AsRawFd;

        extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
            fn munmap(addr: *mut c_void, len: usize) -> i32;
        }
        const PROT_READ: i32 = 1;
        const MAP_SHARED: i32 = 1;

        pub(super) fn map(file: &fs::File, len: usize) -> Option<*const u8> {
            // SAFETY: a new read-only shared mapping of the whole open file; it stays valid after
            // the descriptor is closed.
            let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0) };
            (p as isize != -1).then_some(p as *const u8)
        }

        /// # Safety
        /// `ptr` and `len` come from one `map` call, and the view is released only once.
        pub(super) unsafe fn unmap(ptr: *const u8, len: usize) {
            munmap(ptr as *mut c_void, len);
        }
    }

    #[cfg(windows)]
    mod sys {
        use std::ffi::c_void;
        use std::fs;
        use std::os::windows::io::AsRawHandle;

        type Handle = *mut c_void;
        #[link(name = "kernel32")]
        extern "system" {
            fn CreateFileMappingW(file: Handle, attributes: *mut c_void, protect: u32, size_high: u32, size_low: u32, name: *const u16) -> Handle;
            fn MapViewOfFile(mapping: Handle, access: u32, offset_high: u32, offset_low: u32, bytes: usize) -> *mut c_void;
            fn UnmapViewOfFile(base: *const c_void) -> i32;
            fn CloseHandle(handle: Handle) -> i32;
        }
        const PAGE_READONLY: u32 = 0x02;
        const FILE_MAP_READ: u32 = 0x04;

        pub(super) fn map(file: &fs::File, _len: usize) -> Option<*const u8> {
            // SAFETY: a read-only mapping object of the whole open file and one view of all of it;
            // the view keeps the object (and the file) alive after both handles are closed.
            unsafe {
                let mapping = CreateFileMappingW(file.as_raw_handle() as Handle, std::ptr::null_mut(), PAGE_READONLY, 0, 0, std::ptr::null());
                if mapping.is_null() {
                    return None;
                }
                let p = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
                CloseHandle(mapping);
                (!p.is_null()).then_some(p as *const u8)
            }
        }

        /// # Safety
        /// `ptr` comes from one `map` call, and the view is released only once.
        pub(super) unsafe fn unmap(ptr: *const u8, _len: usize) {
            UnmapViewOfFile(ptr as *const c_void);
        }
    }

    pub(crate) struct MappedTables;

    /// One table file, mapped whole (an empty file maps nothing).
    struct MappedFile {
        ptr: *const u8,
        len: usize,
    }

    // SAFETY: the mapping is read-only and owned by this value; reads from several threads are
    // plain loads.
    unsafe impl Send for MappedFile {}
    // SAFETY: as above.
    unsafe impl Sync for MappedFile {}

    impl Drop for MappedFile {
        fn drop(&mut self) {
            if self.len > 0 {
                // SAFETY: [ptr, ptr + len) is the view made in `open`, released only here.
                unsafe { sys::unmap(self.ptr, self.len) };
            }
        }
    }

    impl MappedFile {
        #[inline]
        fn bytes(&self) -> &[u8] {
            if self.len == 0 {
                return &[];
            }
            // SAFETY: the mapping holds `len` readable bytes and lives as long as `self`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    fn eof() -> io::Error {
        io::ErrorKind::UnexpectedEof.into()
    }

    impl Filesystem for MappedTables {
        fn regular_file_size(&self, path: &Path) -> io::Result<u64> {
            let meta = path.metadata()?;
            if !meta.is_file() {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a regular file"));
            }
            Ok(meta.len())
        }

        fn read_dir(&self, path: &Path) -> io::Result<Vec<PathBuf>> {
            fs::read_dir(path)?.map(|e| e.map(|e| e.path())).collect()
        }

        fn open(&self, path: &Path) -> io::Result<Box<dyn RandomAccessFile>> {
            let file = fs::File::open(path)?;
            let len = usize::try_from(file.metadata()?.len()).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "table file too large"))?;
            if len == 0 {
                return Ok(Box::new(MappedFile { ptr: std::ptr::null(), len: 0 }));
            }
            match sys::map(&file, len) {
                Some(ptr) => Ok(Box::new(MappedFile { ptr, len })),
                // A file the system will not map is read with the crate's reader (system calls).
                None => OsFilesystem::new().open(path),
            }
        }
    }

    impl RandomAccessFile for MappedFile {
        fn read_at(&self, buf: &mut [u8], offset: u64, _hint: ReadHint) -> io::Result<usize> {
            let b = self.bytes();
            let start = usize::try_from(offset).unwrap_or(usize::MAX).min(b.len());
            let n = buf.len().min(b.len() - start);
            buf[..n].copy_from_slice(&b[start..start + n]);
            Ok(n)
        }

        fn read_u8_at(&self, offset: u64, _hint: ReadHint) -> io::Result<u8> {
            let i = usize::try_from(offset).map_err(|_| eof())?;
            self.bytes().get(i).copied().ok_or_else(eof)
        }

        fn read_u16_le_at(&self, offset: u64, _hint: ReadHint) -> io::Result<u16> {
            let i = usize::try_from(offset).map_err(|_| eof())?;
            let s = self.bytes().get(i..i.checked_add(2).ok_or_else(eof)?).ok_or_else(eof)?;
            Ok(u16::from_le_bytes([s[0], s[1]]))
        }
    }
}

impl Syzygy {
    /// Game-theoretic result for the side to move under the 50-move rule, from the position's
    /// actual half-move clock: 1 win, 0 draw, -1 loss. With a zero clock the WDL table is exact
    /// (cursed wins / blessed losses are draws). With a running clock the DTZ table decides
    /// whether the win (or the loss) still lands before the 100th half-move; a rounded DTZ gets
    /// one ply of slack against claiming a win. `None` when the position is outside the tables
    /// or the clock is running and no DTZ table is available.
    pub(crate) fn result_50(&self, b: &Board) -> Option<i32> {
        if !self.can_probe(b) {
            return None;
        }
        if b.halfmoves == 0 {
            return Some(match self.wdl(b)? {
                Wdl::Win => 1,
                Wdl::Loss => -1,
                _ => 0,
            });
        }
        let (d, rounded) = self.dtz(b)?;
        let hm = i32::from(b.halfmoves);
        Some(if d > 0 && hm + d <= if rounded { 99 } else { 100 } {
            1
        } else if d < 0 && hm - d <= 100 {
            -1
        } else {
            0
        })
    }
}

#[inline(always)]
pub(crate) fn wdl_rank_for_mover(child: Wdl) -> i32 {
    match child {
        Wdl::Loss => 2,
        Wdl::BlessedLoss => 1,
        Wdl::Draw => 0,
        Wdl::CursedWin => -1,
        Wdl::Win => -2,
    }
}

/// Root move filter. With DTZ tables it ranks every move by the opponent's DTZ after it and
/// keeps only the moves that (a) win within the 50-move rule with the smallest distance to the
/// next zeroing move, or (b) hold the draw, so won endgames are converted and never shuffled.
/// Without DTZ it falls back to WDL (win stays win, draw never becomes a loss).
/// Returns the root rank (2 win, 0 draw, -2 loss) when a filter was applied.
///
/// The ranking runs before the search, which cannot stop it. The first probes of a table not yet
/// in the OS file cache can take a large part of a short clock (about 170 ms was seen with 150 ms
/// left at 8+0.08), so past `deadline` the DTZ ranking gives way to the WDL filter, and past it
/// in the WDL loop too, no filter is applied (the search still probes WDL itself).
pub(crate) fn tb_filter_root(sz: &Syzygy, root: &Board, moves: &mut Vec<Mv>, deadline: Option<Instant>) -> Option<i32> {
    if !sz.can_probe(root) {
        return None;
    }
    let late = || deadline.is_some_and(|d| Instant::now() >= d);
    // ---- DTZ path ----
    let mut ranked: Vec<(Mv, i32, i32)> = Vec::with_capacity(moves.len()); // (move, rank, key)
    let mut dtz_ok = true;
    for &m in moves.iter() {
        if late() {
            dtz_ok = false;
            break;
        }
        let mut child = *root;
        child.make_move(m);
        if !child.has_legal_move() {
            if child.in_check() {
                *moves = vec![m]; // immediate mate
                return Some(2);
            }
            ranked.push((m, 0, 0));
            continue;
        }
        match sz.dtz(&child) {
            Some((d, rounded)) => {
                // A zeroing move resets the clock; otherwise the child's clock keeps running.
                let child_hm = i32::from(child.halfmoves);
                // With rounded values the real distance can be one ply longer, so the win is
                // only trusted with one ply of slack (Stockfish uses the same margin).
                let limit = if rounded { 99 } else { 100 };
                // Child DTZ is from the opponent's view: negative means the opponent loses.
                let (rank, key) = if d < 0 {
                    if child_hm + d.abs() <= limit { (2, -d.abs()) } else { (0, 0) } // cursed win: draw
                } else if d > 0 {
                    if child_hm + d <= 100 { (-2, d) } else { (0, 0) } // blessed loss: draw
                } else {
                    (0, 0)
                };
                ranked.push((m, rank, key));
            }
            None => {
                dtz_ok = false;
                break;
            }
        }
    }
    if dtz_ok && !ranked.is_empty() {
        let best_rank = ranked.iter().map(|r| r.1).max()?;
        if best_rank == 2 {
            let best_key = ranked.iter().filter(|r| r.1 == 2).map(|r| r.2).max()?;
            *moves = ranked.iter().filter(|r| r.1 == 2 && r.2 == best_key).map(|r| r.0).collect();
        } else if best_rank == 0 {
            *moves = ranked.iter().filter(|r| r.1 == 0).map(|r| r.0).collect();
        }
        return Some(best_rank);
    }
    // ---- WDL fallback ----
    let mut wdl_ranked = Vec::with_capacity(moves.len());
    for &m in moves.iter() {
        if late() {
            return None;
        }
        let mut child = *root;
        child.make_move(m);
        wdl_ranked.push((m, wdl_rank_for_mover(sz.wdl(&child)?)));
    }
    let best = wdl_ranked.iter().map(|r| r.1).max()?;
    if best >= 0 {
        *moves = wdl_ranked.into_iter().filter(|r| r.1 == best).map(|r| r.0).collect();
    }
    Some(if best == 2 { 2 } else if best >= -1 { 0 } else { -2 })
}
