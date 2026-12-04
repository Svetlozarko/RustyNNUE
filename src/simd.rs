//! Instruction-set detection and the AVX-512 / AVX-VNNI versions of the inference kernels. The
//! scalar references and the AVX2 versions are in `nnue.rs`; every kernel here computes exactly
//! the same integers (tested on every CPU that has the instructions) and is picked at run time,
//! so one build uses AVX-512 where the CPU has it and AVX2 elsewhere.
//!
//! The register tiles are unrolled by macros instead of loops over register arrays: a profile-
//! guided build recorded on a CPU without AVX-512 marks these functions as cold, and the compiler
//! then leaves small loops in place and the registers in memory.

use crate::*;

/// Detection has run.
const SIMD_KNOWN: u8 = 1;
pub(crate) const SIMD_AVX2: u8 = 2;
/// AVX-512 F, BW, VL and DQ (Intel Skylake-X, Ice Lake and later servers, AMD Zen 4 and later).
pub(crate) const SIMD_AVX512: u8 = 4;
/// AVX-512 VNNI on top of `SIMD_AVX512`.
pub(crate) const SIMD_VNNI512: u8 = 8;
/// AVX-VNNI, the 256-bit VEX form (Intel Alder Lake and later, AMD Zen 5).
pub(crate) const SIMD_AVXVNNI: u8 = 16;

static SIMD: AtomicU8 = AtomicU8::new(0);

/// The instruction sets the inference kernels may use on this CPU (`SIMD_*` bits).
#[inline(always)]
pub(crate) fn simd_flags() -> u8 {
    let f = SIMD.load(Ordering::Relaxed);
    if f != 0 {
        f
    } else {
        detect_simd()
    }
}

/// CPUID once per process. The environment variable `RUSTY_SIMD` caps the choice for comparisons
/// on one machine: `avx2` (no VNNI, no AVX-512), `avx512` (no VNNI) or `scalar` (no SIMD kernels:
/// the speed of a CPU without AVX2, in a build not compiled for AVX2).
#[cold]
#[inline(never)]
fn detect_simd() -> u8 {
    let cap = std::env::var("RUSTY_SIMD").unwrap_or_default();
    let f = cpu_simd(&cap) | SIMD_KNOWN;
    SIMD.store(f, Ordering::Relaxed);
    f
}

#[cfg(target_arch = "x86_64")]
fn cpu_simd(cap: &str) -> u8 {
    let mut f = 0;
    if cap != "scalar" && std::is_x86_feature_detected!("avx2") {
        f |= SIMD_AVX2;
        let avx512 = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512dq");
        if cap != "avx2" && avx512 {
            f |= SIMD_AVX512;
            if cap != "avx512" && std::is_x86_feature_detected!("avx512vnni") {
                f |= SIMD_VNNI512;
            }
        }
        if cap != "avx2" && cap != "avx512" && std::is_x86_feature_detected!("avxvnni") {
            f |= SIMD_AVXVNNI;
        }
    }
    f
}

#[cfg(not(target_arch = "x86_64"))]
fn cpu_simd(_cap: &str) -> u8 {
    0
}

/// True when the AVX2 kernels may be used on this CPU (a compile-time `true` in builds whose
/// target has AVX2, so the dispatch folds away there).
#[inline(always)]
pub(crate) fn has_avx2() -> bool {
    cfg!(all(target_arch = "x86_64", target_feature = "avx2")) || simd_flags() & SIMD_AVX2 != 0
}

/// True when the AVX-512 kernels may be used on this CPU.
#[inline(always)]
pub(crate) fn has_avx512() -> bool {
    simd_flags() & SIMD_AVX512 != 0
}

/// A warning for the start banner when `RUSTY_SIMD=scalar` is set in a build compiled for AVX2:
/// the AVX2 kernels are then fixed at compile time and the variable changes nothing.
pub(crate) fn simd_cap_note() -> Option<&'static str> {
    scalar_cap_ignored(&std::env::var("RUSTY_SIMD").unwrap_or_default())
        .then_some("info string RUSTY_SIMD=scalar has no effect: this build is compiled for AVX2 (use the x86-64 build)")
}

pub(crate) fn scalar_cap_ignored(cap: &str) -> bool {
    cap == "scalar" && cfg!(all(target_arch = "x86_64", target_feature = "avx2"))
}

/// The kernel set of this build and CPU, for banners and logs.
pub(crate) fn simd_description() -> &'static str {
    let f = simd_flags();
    let vector = if f & SIMD_VNNI512 != 0 {
        2
    } else if f & SIMD_AVX512 != 0 {
        1
    } else {
        0
    };
    match (cfg!(all(target_arch = "x86_64", target_feature = "avx2")), vector) {
        (true, 2) => "AVX-512 VNNI",
        (true, 1) => "AVX-512",
        (true, _) if f & SIMD_AVXVNNI != 0 => "AVX2 VNNI",
        (true, _) => "AVX2",
        (false, 2) => "AVX-512 VNNI (runtime-detected; trainer kernels portable)",
        (false, 1) => "AVX-512 (runtime-detected; trainer kernels portable)",
        (false, _) if f & SIMD_AVX2 != 0 => "AVX2 (runtime-detected; trainer kernels portable)",
        (false, _) => "portable scalar",
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use x86::*;

#[cfg(target_arch = "x86_64")]
mod x86 {
    use crate::*;
    use std::arch::x86_64::*;

    /// Registers (32 i16 lanes each) of one tile of the accumulator updates: the widest tile that
    /// divides the accumulator and leaves registers for the widened i8 rows.
    const TILE_REGS: usize = if HIDDEN_SIZE.is_multiple_of(768) {
        24
    } else if HIDDEN_SIZE.is_multiple_of(512) {
        16
    } else {
        8
    };
    const TILE: usize = 32 * TILE_REGS;
    const _: () = assert!(HIDDEN_SIZE.is_multiple_of(TILE) && PAIR_SIZE.is_multiple_of(64) && L1_IN.is_multiple_of(64));
    const _: () = assert!(MAX_BUCKETS == 16, "one PSQT row must be exactly one __m512i");
    const _: () = assert!(QH == 127, "packing with signed saturation is the upper clamp");

    /// Runs the block once per register `K` of a tile (constant indices, no loop).
    macro_rules! regs {
        (|$k:ident| $body:expr) => {
            regs!(@ $k, $body, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23)
        };
        (@ $k:ident, $body:expr, $($i:literal)*) => {
            $({
                const $k: usize = $i;
                if $k < TILE_REGS {
                    $body
                }
            })*
        };
    }

    /// # Safety
    /// The CPU supports AVX-512 F, BW, VL and DQ, plus the `ft_update_scalar` pointer contract.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub(crate) unsafe fn ft_update_avx512(w: &[i16], dst: *mut i16, src: *const i16, adds: &[usize], subs: &[usize]) {
        debug_assert!(adds.iter().chain(subs).all(|&f| (f + 1) * HIDDEN_SIZE <= w.len()));
        let wp = w.as_ptr();
        // SAFETY: tile `t` covers lanes [t, t + TILE) <= HIDDEN_SIZE of dst / src (caller contract)
        // and of row f, which lies inside `w` for f < INPUT_SIZE. Each tile is fully loaded before
        // it is stored, so dst == src is fine.
        unsafe {
            let mut t = 0;
            while t < HIDDEN_SIZE {
                let mut r = [_mm512_setzero_si512(); 24];
                regs!(|K| r[K] = _mm512_loadu_epi16(src.add(t + 32 * K)));
                for &f in adds {
                    let row = wp.add(f * HIDDEN_SIZE + t);
                    regs!(|K| r[K] = _mm512_add_epi16(r[K], _mm512_loadu_epi16(row.add(32 * K))));
                }
                for &f in subs {
                    let row = wp.add(f * HIDDEN_SIZE + t);
                    regs!(|K| r[K] = _mm512_sub_epi16(r[K], _mm512_loadu_epi16(row.add(32 * K))));
                }
                regs!(|K| _mm512_storeu_epi16(dst.add(t + 32 * K), r[K]));
                t += TILE;
            }
        }
    }

    /// # Safety
    /// The CPU supports AVX-512 F, BW, VL and DQ; `dst` / `src` point to HIDDEN_SIZE i16s (they
    /// may alias); `lanes` is a multiple of 64 and at most HIDDEN_SIZE; every row index f satisfies
    /// (f + 1) * lanes <= w.len().
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub(crate) unsafe fn x_update_avx512(w: &[i8], dst: *mut i16, src: *const i16, adds: &[u32], subs: &[u32], lanes: usize) {
        debug_assert!(lanes <= HIDDEN_SIZE && adds.iter().chain(subs).all(|&f| (f as usize + 1) * lanes <= w.len()));
        if !lanes.is_multiple_of(TILE) {
            // SAFETY: AVX2 is part of AVX-512; same contract.
            unsafe { x_update_avx2(w, dst, src, adds, subs, lanes) };
            return;
        }
        let wp = w.as_ptr();
        // SAFETY: tile `t` covers lanes [t, t + TILE) of dst / src and the same bytes of row f, all
        // in bounds by the contract; every tile is loaded before it is stored (aliasing is fine).
        unsafe {
            let mut t = 0;
            while t < lanes {
                let mut r = [_mm512_setzero_si512(); 24];
                regs!(|K| r[K] = _mm512_loadu_epi16(src.add(t + 32 * K)));
                for &f in adds {
                    let row = wp.add(f as usize * lanes + t);
                    regs!(|K| r[K] = _mm512_add_epi16(r[K], _mm512_cvtepi8_epi16(_mm256_loadu_epi8(row.add(32 * K)))));
                }
                for &f in subs {
                    let row = wp.add(f as usize * lanes + t);
                    regs!(|K| r[K] = _mm512_sub_epi16(r[K], _mm512_cvtepi8_epi16(_mm256_loadu_epi8(row.add(32 * K)))));
                }
                regs!(|K| _mm512_storeu_epi16(dst.add(t + 32 * K), r[K]));
                t += TILE;
            }
        }
    }

    /// # Safety
    /// The CPU supports AVX-512 F, BW, VL and DQ; every feature index f satisfies
    /// (f + 1) * MAX_BUCKETS <= w.len().
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub(crate) unsafe fn psqt_update_avx512(w: &[i32], dst: &mut [i32; MAX_BUCKETS], src: &[i32; MAX_BUCKETS], adds: &[usize], subs: &[usize]) {
        debug_assert!(adds.iter().chain(subs).all(|&f| (f + 1) * MAX_BUCKETS <= w.len()));
        let wp = w.as_ptr();
        // SAFETY: src / dst are 16 x i32 = 64 bytes; row f (64 bytes) is in bounds (caller contract).
        unsafe {
            let mut v = _mm512_loadu_epi32(src.as_ptr());
            for &f in adds {
                v = _mm512_add_epi32(v, _mm512_loadu_epi32(wp.add(f * MAX_BUCKETS)));
            }
            for &f in subs {
                v = _mm512_sub_epi32(v, _mm512_loadu_epi32(wp.add(f * MAX_BUCKETS)));
            }
            _mm512_storeu_epi32(dst.as_mut_ptr(), v);
        }
    }

    /// The pairwise activation of `a` (plus `x`, saturating, when `SUM`), 64 outputs per step.
    /// The second factor needs no clamp at zero: a negative product packs to 0, like the clamped
    /// product would.
    ///
    /// # Safety
    /// The CPU supports AVX-512 F, BW, VL and DQ; `a` (and `x` when `SUM`) point to HIDDEN_SIZE
    /// i16s, `out` to PAIR_SIZE bytes.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    unsafe fn pairwise_body_avx512<const SUM: bool>(a: *const i16, x: *const i16, out: *mut u8) {
        // SAFETY: loads of 32 lanes at i, i + 32, PAIR_SIZE + i and PAIR_SIZE + i + 32 for
        // i < PAIR_SIZE in steps of 64 (PAIR_SIZE % 64 == 0), all below HIDDEN_SIZE; the store
        // covers out[i .. i + 64].
        unsafe {
            let zero = _mm512_setzero_si512();
            let qa = _mm512_set1_epi16(QA as i16);
            let order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
            macro_rules! lanes {
                ($at:expr) => {{
                    let v = _mm512_loadu_epi16(a.add($at));
                    if SUM {
                        _mm512_adds_epi16(v, _mm512_loadu_epi16(x.add($at)))
                    } else {
                        v
                    }
                }};
            }
            let mut i = 0;
            while i < PAIR_SIZE {
                let x0 = _mm512_min_epi16(_mm512_max_epi16(lanes!(i), zero), qa);
                let x1 = _mm512_min_epi16(_mm512_max_epi16(lanes!(i + 32), zero), qa);
                let y0 = _mm512_min_epi16(lanes!(PAIR_SIZE + i), qa);
                let y1 = _mm512_min_epi16(lanes!(PAIR_SIZE + i + 32), qa);
                // (x << 7) * y >> 16 == x * y >> 9 for x, y in [0, 255]; x << 7 <= 32_640 fits i16.
                let p0 = _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(x0), y0);
                let p1 = _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(x1), y1);
                _mm512_storeu_epi8(out.add(i) as *mut i8, _mm512_permutexvar_epi64(order, _mm512_packus_epi16(p0, p1)));
                i += 64;
            }
        }
    }

    /// # Safety
    /// The CPU supports AVX-512 F, BW, VL and DQ and out.len() >= PAIR_SIZE.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub(crate) unsafe fn pairwise_avx512(acc: &AccVec, out: &mut [u8]) {
        debug_assert!(out.len() >= PAIR_SIZE);
        // SAFETY: the buffers hold HIDDEN_SIZE lanes and PAIR_SIZE bytes; `x` is not read.
        unsafe { pairwise_body_avx512::<false>(acc.0.as_ptr(), acc.0.as_ptr(), out.as_mut_ptr()) }
    }

    /// # Safety
    /// The CPU supports AVX-512 F, BW, VL and DQ and out.len() >= PAIR_SIZE.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub(crate) unsafe fn pairwise_sum_avx512(acc: &AccVec, xa: &AccVec, out: &mut [u8]) {
        debug_assert!(out.len() >= PAIR_SIZE);
        // SAFETY: the buffers hold HIDDEN_SIZE lanes and PAIR_SIZE bytes.
        unsafe { pairwise_body_avx512::<true>(acc.0.as_ptr(), xa.0.as_ptr(), out.as_mut_ptr()) }
    }

    /// # Safety
    /// The CPU supports AVX-512 F, BW, VL and DQ, out.len() >= PAIR_SIZE, `lanes` <= PAIR_SIZE is a
    /// multiple of 64.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub(crate) unsafe fn pairwise_part_avx512(acc: &AccVec, xa: &AccVec, lanes: usize, out: &mut [u8]) {
        debug_assert!(out.len() >= PAIR_SIZE && lanes <= PAIR_SIZE && lanes.is_multiple_of(64));
        let (a, x) = (acc.0.as_ptr(), xa.0.as_ptr());
        // SAFETY: as in `pairwise_body_avx512` for `acc`; `xa` is read at i .. i + 64 for i < lanes only.
        unsafe {
            let zero = _mm512_setzero_si512();
            let qa = _mm512_set1_epi16(QA as i16);
            let order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
            let mut i = 0;
            while i < PAIR_SIZE {
                let (mut x0, mut x1) = (_mm512_loadu_epi16(a.add(i)), _mm512_loadu_epi16(a.add(i + 32)));
                if i < lanes {
                    x0 = _mm512_adds_epi16(x0, _mm512_loadu_epi16(x.add(i)));
                    x1 = _mm512_adds_epi16(x1, _mm512_loadu_epi16(x.add(i + 32)));
                }
                x0 = _mm512_min_epi16(_mm512_max_epi16(x0, zero), qa);
                x1 = _mm512_min_epi16(_mm512_max_epi16(x1, zero), qa);
                let y0 = _mm512_min_epi16(_mm512_loadu_epi16(a.add(PAIR_SIZE + i)), qa);
                let y1 = _mm512_min_epi16(_mm512_loadu_epi16(a.add(PAIR_SIZE + i + 32)), qa);
                let p0 = _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(x0), y0);
                let p1 = _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(x1), y1);
                _mm512_storeu_epi8(out.as_mut_ptr().add(i) as *mut i8, _mm512_permutexvar_epi64(order, _mm512_packus_epi16(p0, p1)));
                i += 64;
            }
        }
    }

    /// Branchless: each 64-byte chunk (16 groups) compresses the indices of its non-zero groups to
    /// the front, stores all 16 lanes and advances by the number of live groups.
    ///
    /// # Safety
    /// The CPU supports AVX-512 F, BW, VL and DQ.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub(crate) unsafe fn nnz_groups_avx512(x: &[u8; L1_IN], out: &mut [u16; L1_GROUPS]) -> usize {
        let mut n = 0;
        // SAFETY: 64-byte loads at c < L1_IN. Before chunk c at most c / 4 indices were written, so
        // the 16-lane store at out[n .. n + 16] ends at or below c / 4 + 16 <= L1_GROUPS; lanes
        // beyond the live groups are overwritten later or ignored.
        unsafe {
            let step = _mm512_set1_epi32(16);
            let mut ids = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            let mut c = 0;
            while c < L1_IN {
                let v = _mm512_loadu_epi8(x.as_ptr().add(c) as *const i8);
                let live = _mm512_test_epi32_mask(v, v);
                let packed = _mm512_cvtepi32_epi16(_mm512_maskz_compress_epi32(live, ids));
                _mm256_storeu_si256(out.as_mut_ptr().add(n) as *mut __m256i, packed);
                n += live.count_ones() as usize;
                ids = _mm512_add_epi32(ids, step);
                c += 64;
            }
        }
        n
    }

    /// Body of the two AVX-512 `layer32` kernels: four groups per step on independent accumulator
    /// pairs, because the VNNI instruction takes four to five cycles.
    macro_rules! layer32_512 {
        ($x:ident, $groups:ident, $w:ident, $bias:ident, $out:ident, $dp:ident) => {{
            debug_assert!($w.len() == $x.len() * 32 && $bias.len() == 32);
            debug_assert!($groups.iter().all(|&g| (g as usize) < $x.len() / 4));
            let (xp, wp, bp) = ($x.as_ptr() as *const i32, $w.as_ptr(), $bias.as_ptr());
            let z = _mm512_setzero_si512();
            let (mut a0, mut a1) = (_mm512_loadu_epi32(bp), _mm512_loadu_epi32(bp.add(16)));
            let (mut b0, mut b1, mut c0, mut c1, mut d0, mut d1) = (z, z, z, z, z, z);
            macro_rules! group {
                ($g:expr, $lo:ident, $hi:ident) => {{
                    let g = usize::from($g);
                    let xv = _mm512_set1_epi32(std::ptr::read_unaligned(xp.add(g)));
                    let row = wp.add(128 * g);
                    $lo = $dp!($lo, xv, _mm512_loadu_epi8(row));
                    $hi = $dp!($hi, xv, _mm512_loadu_epi8(row.add(64)));
                }};
            }
            let (gp, n) = ($groups.as_ptr(), $groups.len());
            let mut i = 0;
            while i + 4 <= n {
                group!(*gp.add(i), a0, a1);
                group!(*gp.add(i + 1), b0, b1);
                group!(*gp.add(i + 2), c0, c1);
                group!(*gp.add(i + 3), d0, d1);
                i += 4;
            }
            while i < n {
                group!(*gp.add(i), a0, a1);
                i += 1;
            }
            let lo = _mm512_add_epi32(_mm512_add_epi32(a0, b0), _mm512_add_epi32(c0, d0));
            let hi = _mm512_add_epi32(_mm512_add_epi32(a1, b1), _mm512_add_epi32(c1, d1));
            let zero = _mm_setzero_si128();
            let lo = _mm_max_epi8(_mm512_cvtsepi32_epi8(_mm512_srai_epi32::<{ DENSE_SHIFT as u32 }>(lo)), zero);
            let hi = _mm_max_epi8(_mm512_cvtsepi32_epi8(_mm512_srai_epi32::<{ DENSE_SHIFT as u32 }>(hi)), zero);
            _mm_storeu_si128($out.as_mut_ptr() as *mut __m128i, lo);
            _mm_storeu_si128($out.as_mut_ptr().add(16) as *mut __m128i, hi);
        }};
    }

    /// # Safety
    /// The CPU supports AVX-512 F, BW, VL and DQ; w.len() == x.len() * 32, bias.len() == 32, every
    /// group < x.len() / 4.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    pub(crate) unsafe fn layer32_avx512(x: &[u8], groups: &[u16], w: &[i8], bias: &[i32], out: &mut [u8; 32]) {
        // SAFETY: group g reads x[4g .. 4g + 4] and w[128g .. 128g + 128], bias and out hold 32
        // entries (contract). maddubs cannot saturate: x <= 127, |w| <= 127.
        unsafe {
            let ones = _mm512_set1_epi16(1);
            macro_rules! dp {
                ($acc:expr, $x:expr, $w:expr) => {
                    _mm512_add_epi32($acc, _mm512_madd_epi16(_mm512_maddubs_epi16($x, $w), ones))
                };
            }
            layer32_512!(x, groups, w, bias, out, dp);
        }
    }

    /// # Safety
    /// As `layer32_avx512`, and the CPU supports AVX-512 VNNI.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
    pub(crate) unsafe fn layer32_vnni512(x: &[u8], groups: &[u16], w: &[i8], bias: &[i32], out: &mut [u8; 32]) {
        // SAFETY: as in `layer32_avx512`.
        unsafe {
            macro_rules! dp {
                ($acc:expr, $x:expr, $w:expr) => {
                    _mm512_dpbusd_epi32($acc, $x, $w)
                };
            }
            layer32_512!(x, groups, w, bias, out, dp);
        }
    }

    /// 32 i32 sums in four registers -> clamp(sum >> 6, 0, 127) as 32 bytes.
    ///
    /// # Safety
    /// The CPU supports AVX2 and `out` points to 32 bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn store_clipped_avx2(s0: __m256i, s1: __m256i, s2: __m256i, s3: __m256i, out: *mut u8) {
        let a = _mm256_packs_epi32(_mm256_srai_epi32::<DENSE_SHIFT>(s0), _mm256_srai_epi32::<DENSE_SHIFT>(s1));
        let b = _mm256_packs_epi32(_mm256_srai_epi32::<DENSE_SHIFT>(s2), _mm256_srai_epi32::<DENSE_SHIFT>(s3));
        // Signed saturation to [-128, 127] is the upper clamp (QH == 127).
        let p = _mm256_max_epi8(_mm256_packs_epi16(a, b), _mm256_setzero_si256());
        let p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        // SAFETY: `out` is valid for 32 bytes (contract).
        unsafe { _mm256_storeu_si256(out as *mut __m256i, p) };
    }

    /// The 256-bit VNNI kernel: three groups per step on independent accumulators (the instruction
    /// takes five cycles; twelve accumulators and three broadcasts fit the sixteen registers).
    ///
    /// # Safety
    /// The CPU supports AVX2 and AVX-VNNI; w.len() == x.len() * 32, bias.len() == 32, every group
    /// < x.len() / 4.
    #[target_feature(enable = "avx2,avxvnni")]
    pub(crate) unsafe fn layer32_avxvnni(x: &[u8], groups: &[u16], w: &[i8], bias: &[i32], out: &mut [u8; 32]) {
        debug_assert!(w.len() == x.len() * 32 && bias.len() == 32);
        debug_assert!(groups.iter().all(|&g| (g as usize) < x.len() / 4));
        // SAFETY: group g reads x[4g .. 4g + 4] and w[128g .. 128g + 128], bias and out hold 32
        // entries (contract).
        unsafe {
            let (xp, wp, bp) = (x.as_ptr() as *const i32, w.as_ptr(), bias.as_ptr());
            let z = _mm256_setzero_si256();
            macro_rules! load {
                ($p:expr) => {
                    _mm256_loadu_si256($p as *const __m256i)
                };
            }
            let (mut a0, mut a1, mut a2, mut a3) = (load!(bp), load!(bp.add(8)), load!(bp.add(16)), load!(bp.add(24)));
            let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
            let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
            macro_rules! group {
                ($g:expr, $s0:ident, $s1:ident, $s2:ident, $s3:ident) => {{
                    let g = usize::from($g);
                    let xv = _mm256_set1_epi32(std::ptr::read_unaligned(xp.add(g)));
                    let row = wp.add(128 * g);
                    $s0 = _mm256_dpbusd_avx_epi32($s0, xv, load!(row));
                    $s1 = _mm256_dpbusd_avx_epi32($s1, xv, load!(row.add(32)));
                    $s2 = _mm256_dpbusd_avx_epi32($s2, xv, load!(row.add(64)));
                    $s3 = _mm256_dpbusd_avx_epi32($s3, xv, load!(row.add(96)));
                }};
            }
            let (gp, n) = (groups.as_ptr(), groups.len());
            let mut i = 0;
            while i + 3 <= n {
                group!(*gp.add(i), a0, a1, a2, a3);
                group!(*gp.add(i + 1), b0, b1, b2, b3);
                group!(*gp.add(i + 2), c0, c1, c2, c3);
                i += 3;
            }
            while i < n {
                group!(*gp.add(i), a0, a1, a2, a3);
                i += 1;
            }
            macro_rules! sum {
                ($a:expr, $b:expr, $c:expr) => {
                    _mm256_add_epi32(_mm256_add_epi32($a, $b), $c)
                };
            }
            store_clipped_avx2(sum!(a0, b0, c0), sum!(a1, b1, c1), sum!(a2, b2, c2), sum!(a3, b3, c3), out.as_mut_ptr());
        }
    }
}
