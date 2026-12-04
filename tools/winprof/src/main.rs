//! winprof: a minimal user-mode sampling profiler for Windows that needs no administrator
//! rights (xperf / WPR / AMD uProf's kernel drivers do). Optional tool, not part of the engine.
//!
//!     winprof <report.txt> <program.exe> [arguments...]
//!
//! Starts the program, suspends each of its busy threads roughly every millisecond, reads the
//! instruction pointer and resumes it. After the program exits, samples inside the main module
//! are symbolized with dbghelp (the program's PDB next to it) and three tables are written:
//! the innermost inlined function, the innermost `rusty::` frame (library leaves such as slice
//! iterators or SIMD intrinsics attributed to their caller), and the outer, non-inlined
//! function. Build the profiled engine with line tables so inline frames are visible:
//!
//!     set CARGO_PROFILE_RELEASE_DEBUG=line-tables-only
//!     set RUSTFLAGS=-C target-cpu=native
//!     cargo build --release --target-dir target/prof
//!     tools\winprof\target\release\winprof.exe prof.txt target\prof\release\rusty.exe speedtest nodes=400000 runs=1 net=brain.bin
#![allow(clippy::upper_case_acronyms)]

#[cfg(not(windows))]
fn main() {
    eprintln!("winprof is Windows-only; on Linux use `perf record -g` / `perf report`.");
}

#[cfg(windows)]
fn main() {
    win::run();
}

#[cfg(windows)]
mod win {
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::time::Duration;

    type Handle = *mut c_void;
    const TH32CS_SNAPTHREAD: u32 = 0x4;
    const TH32CS_SNAPMODULE: u32 = 0x8;
    /// THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION.
    const THREAD_ACCESS: u32 = 0x0002 | 0x0008 | 0x0040;
    /// CONTEXT_AMD64 | CONTEXT_CONTROL (RIP, RSP, segment registers, flags).
    const CONTEXT_CONTROL: u32 = 0x0010_0001;
    /// x64 CONTEXT: 1232 bytes, 16-byte aligned; ContextFlags at 0x30, Rip at 0xF8.
    const CONTEXT_SIZE: usize = 1232;
    const CONTEXT_FLAGS_OFFSET: usize = 0x30;
    const CONTEXT_RIP_OFFSET: usize = 0xF8;
    const SYMOPT_UNDNAME: u32 = 0x2;
    const SYMOPT_DEFERRED_LOADS: u32 = 0x4;
    const SYMOPT_LOAD_LINES: u32 = 0x10;

    #[repr(C)]
    struct ThreadEntry32 {
        size: u32,
        usage: u32,
        thread_id: u32,
        owner_pid: u32,
        base_pri: i32,
        delta_pri: i32,
        flags: u32,
    }
    #[repr(C)]
    struct ModuleEntry32W {
        size: u32,
        module_id: u32,
        pid: u32,
        glbl_usage: u32,
        proc_usage: u32,
        base: *mut u8,
        base_size: u32,
        module: Handle,
        name: [u16; 256],
        path: [u16; 260],
    }
    #[repr(C, align(16))]
    struct Context([u8; CONTEXT_SIZE]);
    /// SYMBOL_INFOW with room for a 511-character name.
    #[repr(C)]
    struct SymbolInfoW {
        size_of_struct: u32,
        type_index: u32,
        reserved: [u64; 2],
        index: u32,
        size: u32,
        mod_base: u64,
        flags: u32,
        value: u64,
        address: u64,
        register: u32,
        scope: u32,
        tag: u32,
        name_len: u32,
        max_name_len: u32,
        name: [u16; 512],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> Handle;
        fn Thread32First(h: Handle, e: *mut ThreadEntry32) -> i32;
        fn Thread32Next(h: Handle, e: *mut ThreadEntry32) -> i32;
        fn Module32FirstW(h: Handle, e: *mut ModuleEntry32W) -> i32;
        fn OpenThread(access: u32, inherit: i32, tid: u32) -> Handle;
        fn SuspendThread(h: Handle) -> u32;
        fn ResumeThread(h: Handle) -> u32;
        fn GetThreadContext(h: Handle, c: *mut Context) -> i32;
        fn CloseHandle(h: Handle) -> i32;
    }
    #[link(name = "winmm")]
    extern "system" {
        fn timeBeginPeriod(ms: u32) -> u32;
    }
    #[link(name = "dbghelp")]
    extern "system" {
        fn SymSetOptions(o: u32) -> u32;
        fn SymInitializeW(p: Handle, path: *const u16, invade: i32) -> i32;
        fn SymLoadModuleExW(p: Handle, f: Handle, img: *const u16, m: *const u16, base: u64, size: u32, d: *mut c_void, flags: u32) -> u64;
        fn SymFromAddrW(p: Handle, a: u64, disp: *mut u64, s: *mut SymbolInfoW) -> i32;
        fn SymAddrIncludeInlineTrace(p: Handle, a: u64) -> u32;
        fn SymQueryInlineTrace(p: Handle, start: u64, sctx: u32, ret: u64, cur: u64, ctx: *mut u32, idx: *mut u32) -> i32;
        fn SymFromInlineContextW(p: Handle, a: u64, ctx: u32, disp: *mut u64, s: *mut SymbolInfoW) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    fn new_symbol() -> Box<SymbolInfoW> {
        Box::new(SymbolInfoW {
            size_of_struct: 88, // sizeof(SYMBOL_INFOW) without the trailing name characters
            type_index: 0,
            reserved: [0; 2],
            index: 0,
            size: 0,
            mod_base: 0,
            flags: 0,
            value: 0,
            address: 0,
            register: 0,
            scope: 0,
            tag: 0,
            name_len: 0,
            max_name_len: 511,
            name: [0; 512],
        })
    }

    fn name_of(s: &SymbolInfoW) -> String {
        String::from_utf16_lossy(&s.name[..(s.name_len as usize).min(511)]).trim_end_matches(char::from(0)).to_string()
    }

    /// Base address and size of the process's main module.
    fn main_module(pid: u32) -> Option<(u64, u32)> {
        for _ in 0..200 {
            // SAFETY: a toolhelp snapshot of `pid`; the entry is a properly sized out-parameter
            // and the snapshot handle is closed before the next attempt.
            let found = unsafe {
                let snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, pid);
                let mut me: ModuleEntry32W = std::mem::zeroed();
                me.size = std::mem::size_of::<ModuleEntry32W>() as u32;
                let ok = Module32FirstW(snap, &mut me) != 0;
                CloseHandle(snap);
                ok.then_some((me.base as u64, me.base_size))
            };
            if let Some(m) = found.filter(|m| m.0 != 0) {
                return Some(m);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        None
    }

    /// Opens every thread of `pid` not yet known (and not retired as idle).
    fn add_threads(pid: u32, threads: &mut HashMap<u32, Handle>, idle: &HashSet<u32>) {
        // SAFETY: a system-wide thread snapshot walked with a properly sized entry; handles of
        // opened threads are owned by `threads` and closed by the caller.
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            let mut te: ThreadEntry32 = std::mem::zeroed();
            te.size = std::mem::size_of::<ThreadEntry32>() as u32;
            let mut ok = Thread32First(snap, &mut te);
            while ok != 0 {
                if te.owner_pid == pid && !threads.contains_key(&te.thread_id) && !idle.contains(&te.thread_id) {
                    let h = OpenThread(THREAD_ACCESS, 0, te.thread_id);
                    if !h.is_null() {
                        threads.insert(te.thread_id, h);
                    }
                }
                ok = Thread32Next(snap, &mut te);
            }
            CloseHandle(snap);
        }
    }

    /// The thread's instruction pointer, read while it is briefly suspended.
    fn sample(h: Handle) -> Option<u64> {
        let mut c = Box::new(Context([0; CONTEXT_SIZE]));
        c.0[CONTEXT_FLAGS_OFFSET..CONTEXT_FLAGS_OFFSET + 4].copy_from_slice(&CONTEXT_CONTROL.to_le_bytes());
        // SAFETY: `h` is an open thread handle with suspend / context rights; the CONTEXT buffer
        // is 16-byte aligned and large enough; the thread is always resumed.
        unsafe {
            if SuspendThread(h) == u32::MAX {
                return None;
            }
            let ok = GetThreadContext(h, &mut *c);
            ResumeThread(h);
            if ok == 0 {
                return None;
            }
        }
        Some(u64::from_le_bytes(c.0[CONTEXT_RIP_OFFSET..CONTEXT_RIP_OFFSET + 8].try_into().expect("8 bytes")))
    }

    pub(super) fn run() {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if args.len() < 2 {
            eprintln!("usage: winprof <report.txt> <program.exe> [arguments...]");
            std::process::exit(2);
        }
        let exe = std::fs::canonicalize(&args[1]).expect("program not found");
        // SAFETY: raises the system timer resolution to 1 ms for this process; no memory access.
        unsafe { timeBeginPeriod(1) };
        let mut child = std::process::Command::new(&exe).args(&args[2..]).stdout(std::process::Stdio::null()).spawn().expect("cannot start the program");
        let pid = child.id();
        let (base, size) = main_module(pid).expect("main module not found");
        let mut counts: HashMap<u64, u64> = HashMap::new();
        let (mut inside, mut outside) = (0u64, 0u64);
        let mut threads: HashMap<u32, Handle> = HashMap::new();
        let mut busy: HashMap<u32, u64> = HashMap::new();
        let mut idle: HashSet<u32> = HashSet::new();
        let mut tick = 0u64;
        while child.try_wait().expect("wait").is_none() {
            if tick.is_multiple_of(50) {
                add_threads(pid, &mut threads, &idle);
            }
            tick += 1;
            // Threads without a sample inside the module for a while are idle (pool threads
            // waiting on a condition variable): stop sampling them.
            if tick.is_multiple_of(400) {
                let ids: Vec<u32> = threads.keys().copied().collect();
                for id in ids {
                    if busy.get(&id).copied().unwrap_or(0) == 0 {
                        if let Some(h) = threads.remove(&id) {
                            // SAFETY: `h` was opened by `add_threads` and is closed once.
                            unsafe { CloseHandle(h) };
                        }
                        idle.insert(id);
                    }
                }
                busy.clear();
            }
            for (&id, &h) in &threads {
                let Some(rip) = sample(h) else { continue };
                if rip >= base && rip < base + u64::from(size) {
                    *counts.entry(rip).or_default() += 1;
                    *busy.entry(id).or_default() += 1;
                    inside += 1;
                } else {
                    outside += 1;
                }
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        for (_, h) in threads.drain() {
            // SAFETY: every remaining handle was opened by `add_threads` and is closed once.
            unsafe { CloseHandle(h) };
        }
        report(&args[0], &exe, base, size, &counts, inside, outside);
    }

    fn report(out: &str, exe: &std::path::Path, base: u64, size: u32, counts: &HashMap<u64, u64>, inside: u64, outside: u64) {
        // dbghelp accepts any unique value as a process handle when symbols are loaded
        // explicitly (the program has exited).
        let ph = 0x5A3D as Handle;
        let dir = wide(exe.parent().and_then(|p| p.to_str()).unwrap_or("."));
        let img = wide(exe.to_str().unwrap_or_default());
        // SAFETY: initialises dbghelp for the pseudo handle and loads the module's symbols from
        // its PDB at the address range it occupied; all strings are NUL-terminated UTF-16.
        unsafe {
            SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES);
            SymInitializeW(ph, dir.as_ptr(), 0);
            SymLoadModuleExW(ph, std::ptr::null_mut(), img.as_ptr(), std::ptr::null(), base, size, std::ptr::null_mut(), 0);
        }
        let (mut inner, mut own, mut outer): (HashMap<String, u64>, HashMap<String, u64>, HashMap<String, u64>) = Default::default();
        for (&rip, &n) in counts {
            let mut s = new_symbol();
            let mut disp = 0u64;
            // SAFETY: `s` is a SYMBOL_INFOW with `max_name_len` characters of name storage.
            let outer_name = if unsafe { SymFromAddrW(ph, rip, &mut disp, &mut *s) } != 0 { name_of(&s) } else { format!("?{:x}", rip - base) };
            *outer.entry(outer_name.clone()).or_default() += n;
            let mut frames = Vec::new();
            // SAFETY: inline-trace queries on a loaded module; out-parameters are locals and every
            // symbol buffer is a properly initialised SYMBOL_INFOW.
            unsafe {
                let depth = SymAddrIncludeInlineTrace(ph, rip);
                let (mut ctx, mut idx) = (0u32, 0u32);
                if depth > 0 && SymQueryInlineTrace(ph, rip, 0, rip, rip, &mut ctx, &mut idx) != 0 {
                    for k in 0..depth {
                        let mut s2 = new_symbol();
                        let mut d2 = 0u64;
                        if SymFromInlineContextW(ph, rip, ctx + k, &mut d2, &mut *s2) != 0 {
                            frames.push(name_of(&s2));
                        }
                    }
                }
            }
            *inner.entry(frames.first().cloned().unwrap_or_else(|| outer_name.clone())).or_default() += n;
            *own.entry(frames.iter().find(|f| f.starts_with("rusty::")).cloned().unwrap_or(outer_name)).or_default() += n;
        }
        let table = |title: &str, m: HashMap<String, u64>, rows: usize| {
            let mut v: Vec<_> = m.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let mut t = format!("\n== {}\n", title);
            for (name, n) in v.into_iter().take(rows) {
                t += &format!("{:6.2}%  {:7}  {}\n", n as f64 * 100.0 / inside.max(1) as f64, n, name);
            }
            t
        };
        let mut txt = format!("samples in the main module {} (outside: {})\n", inside, outside);
        txt += &table("innermost (inlined) function", inner, 60);
        txt += &table("innermost rusty:: frame (library leaves attributed to their caller)", own, 60);
        txt += &table("outer (non-inlined) function", outer, 40);
        std::fs::write(out, txt).expect("cannot write the report");
        println!("wrote {} ({} samples)", out, inside);
    }
}
