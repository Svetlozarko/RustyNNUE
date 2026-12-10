//! Core constants, small utilities, bitboard primitives, const-generated attack / ray /
//! between tables, Zobrist keys, moves (`Mv`) and move buffers.

use crate::*;

// ==========================================
// CORE CONSTANTS
// ==========================================

pub(crate) const ENGINE_NAME: &str = "RustyNNUE 7.0.1";

pub(crate) const MAX_PLY: usize = 128;
pub(crate) const STACK_SIZE: usize = MAX_PLY + 8;
pub(crate) const MAX_MOVES: usize = 256;

pub(crate) const INF: i32 = 32_001;
pub(crate) const MATE: i32 = 32_000;
pub(crate) const MATE_IN_MAX: i32 = MATE - 2 * MAX_PLY as i32;
pub(crate) const TB_WIN: i32 = MATE_IN_MAX - 1;
pub(crate) const TB_WIN_IN_MAX: i32 = TB_WIN - 2 * MAX_PLY as i32;
pub(crate) const EVAL_MAX: i32 = TB_WIN_IN_MAX - 1;
pub(crate) const SCORE_NONE: i32 = INF + 1;

// ---- NNUE geometry ----
pub(crate) const KING_BUCKETS: usize = 32;
pub(crate) const INPUT_SIZE: usize = KING_BUCKETS * 768; // 24,576 HalfKAv2_hm features
pub(crate) const FACTOR_SIZE: usize = 768; // virtual (bucket-shared) features, training only
pub(crate) const TRAIN_INPUT: usize = INPUT_SIZE + FACTOR_SIZE;
/// Feature-transformer width per perspective: 1024 by default, 512 / 768 / 1536 with
/// `--features net512` / `net768` / `net1536`. The width is part of the net header, so builds
/// of different widths reject each other's networks cleanly.
#[cfg(not(any(feature = "net512", feature = "net768", feature = "net1536")))]
pub(crate) const HIDDEN_SIZE: usize = 1024;
#[cfg(feature = "net512")]
pub(crate) const HIDDEN_SIZE: usize = 512;
#[cfg(feature = "net768")]
pub(crate) const HIDDEN_SIZE: usize = 768;
#[cfg(feature = "net1536")]
pub(crate) const HIDDEN_SIZE: usize = 1536;
#[cfg(any(all(feature = "net512", feature = "net768"), all(feature = "net512", feature = "net1536"), all(feature = "net768", feature = "net1536")))]
compile_error!("select at most one of the features net512, net768 and net1536");
pub(crate) const PAIR_SIZE: usize = HIDDEN_SIZE / 2;
pub(crate) const L1_IN: usize = 2 * PAIR_SIZE; // 1024 pairwise products (both perspectives)
pub(crate) const L2_SIZE: usize = 32;
pub(crate) const L3_SIZE: usize = 32;
pub(crate) const MAX_ACTIVE: usize = 32; // a legal position has at most 32 pieces
pub(crate) const FINNY_STATES: usize = KING_BUCKETS * 2;

const _: () = assert!(HIDDEN_SIZE.is_multiple_of(64), "pairwise AVX2 kernel works on 32-byte groups per half");
const _: () = assert!(L1_IN.is_multiple_of(32) && L2_SIZE.is_multiple_of(32), "i8 dot kernels need multiples of 32");

// ---- Quantisation ----
pub(crate) const QA: i32 = 255; // feature transformer: 1.0 == 255
pub(crate) const QW: i32 = 64; // dense weights: 1.0 == 64 (i8)
pub(crate) const QH: i32 = 127; // dense activations: 1.0 == 127 (u8)
pub(crate) const Q_OUT: i64 = (QH * QW) as i64; // 8128: dense layer outputs / PSQT
pub(crate) const PAIR_SHIFT: i32 = 9; // (255 * 255) >> 9 == 127
pub(crate) const DENSE_SHIFT: i32 = 6; // 8128 >> 6 == 127
pub(crate) const EVAL_SCALE: f32 = 400.0;
/// Default clip of every FT weight row (real and factor row alike) and of the FT bias; `train
/// ft_clip=` overrides it within [FT_CLIP_MIN, FT_CLIP_MAX] (B3).
pub(crate) const FT_CLIP: f32 = 1.98;
pub(crate) const FT_CLIP_MIN: f32 = 0.1;
/// The quantised FT limit in float units (992 / 255 = 3.8902): a single row clipped above it
/// could never be represented.
pub(crate) const FT_CLIP_MAX: f32 = FT_QUANT_LIMIT as f32 / QA as f32;
pub(crate) const DENSE_CLIP: f32 = 127.0 / QW as f32;
/// Quantised FT weights are bounded so 33 summed rows (32 pieces + bias) never overflow i16.
// Every FT weight and the bias are clamped to this, so bias + 32 active rows (33 terms) can never
// leave i16 — independent of HIDDEN_SIZE, since each lane accumulates separately.
pub(crate) const FT_QUANT_LIMIT: i32 = 32_767 / (MAX_ACTIVE as i32 + 1);
const _: () = assert!((MAX_ACTIVE as i32 + 1) * FT_QUANT_LIMIT <= i16::MAX as i32);
// maddubs pairs: u8 inputs <= QH (127) times i8 weights in [-127, 127]: 2 * 127 * 127 = 32_258.
const _: () = assert!(2 * QH * 127 < i16::MAX as i32);
// Score classes stay disjoint after any TT ply adjustment (|adjust| <= MAX_PLY).
const _: () = assert!(MATE - MAX_PLY as i32 > TB_WIN && TB_WIN - MAX_PLY as i32 > EVAL_MAX && EVAL_MAX > 0);

pub(crate) const CORR_HIST_SIZE: usize = 16_384;
pub(crate) const MAX_HISTORY: i32 = 16_384;
pub(crate) const TT_CLUSTER_SIZE: usize = 4;
// 256 MB: what CCRL uses at 40/15 (and asks engines to default to).
pub(crate) const DEFAULT_HASH_MB: usize = 256;
/// The default `EvalFile` (looked up in the working directory, then next to the executable; a
/// release build with the `embed` feature falls back to the network inside the executable).
pub(crate) const DEFAULT_EVAL_FILE: &str = "brain.bin";
pub(crate) const DEFAULT_MOVE_OVERHEAD_MS: u64 = 40;
pub(crate) const DATAGEN_TT_MB: usize = 16;

// ==========================================
// SMALL UTILITIES
// ==========================================

/// Aligns (and pads) a value to its own 128-byte block: two adjacent 64-byte lines, so neither
/// false sharing nor the adjacent-line prefetcher couples it to a neighbour written by another
/// thread.
#[repr(C, align(128))]
pub(crate) struct CachePadded<T>(pub(crate) T);

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> std::ops::DerefMut for CachePadded<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

pub(crate) fn heap_array<T: Clone, const N: usize>(val: T) -> Box<[T; N]> {
    vec![val; N]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("length is N by construction"))
}

#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
pub(crate) fn xorshift(seed: &mut u64) -> u64 {
    *seed ^= *seed >> 12;
    *seed ^= *seed << 25;
    *seed ^= *seed >> 27;
    seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline(always)]
pub(crate) fn rand_f32_sym(seed: &mut u64) -> f32 {
    ((xorshift(seed) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

pub(crate) fn format_score(score: i32) -> String {
    if score.abs() >= MATE_IN_MAX {
        let moves = (MATE - score.abs() + 1) / 2;
        if score > 0 {
            format!("mate {}", moves)
        } else {
            format!("mate -{}", moves)
        }
    } else {
        format!("cp {}", score)
    }
}

/// A shakmaty position: standard castling first, else Chess960 castling (Shredder / X-FEN).
pub(crate) fn parse_chess(fen: &str) -> Option<Chess> {
    let f = fen.parse::<Fen>().ok()?;
    f.clone().into_position::<Chess>(CastlingMode::Standard).ok().or_else(|| f.into_position::<Chess>(CastlingMode::Chess960).ok())
}

/// A FEN that `parse_chess` rejects only for castling rights or an en passant square that don't
/// fit the board (hand-made FENs, some EPD files), rewritten without them: the position the GUI
/// means, read the way Stockfish reads it (#13). Castling rights are dropped only when dropping
/// the en passant square isn't enough, and only the rights that don't fit. `chess960` tries
/// Chess960 castling first. None if the FEN is invalid for any other reason.
pub(crate) fn repair_fen(fen: &str, chess960: bool) -> Option<String> {
    use shakmaty::{EnPassantMode, PositionError};
    let f = fen.parse::<Fen>().ok()?;
    let modes = if chess960 { [CastlingMode::Chess960, CastlingMode::Standard] } else { [CastlingMode::Standard, CastlingMode::Chess960] };
    let read = |mode, castling: bool| {
        let pos = f.clone().into_position::<Chess>(mode);
        let pos = if castling { pos.or_else(PositionError::ignore_invalid_castling_rights) } else { pos };
        pos.or_else(PositionError::ignore_invalid_ep_square).ok()
    };
    let pos = modes.iter().find_map(|&m| read(m, false)).or_else(|| modes.iter().find_map(|&m| read(m, true)))?;
    Some(Fen::from_position(pos, EnPassantMode::Legal).to_string())
}

/// Algebraic name of a square (a1 .. h8).
pub(crate) fn sq_name(s: usize) -> String {
    format!("{}{}", (b'a' + (s % 8) as u8) as char, s / 8 + 1)
}

// ==========================================
// BITBOARD PRIMITIVES & CONST-GENERATED ATTACK TABLES
// ==========================================

pub(crate) const WHITE: usize = 0;
pub(crate) const BLACK: usize = 1;
pub(crate) const PAWN: usize = 0;
pub(crate) const KNIGHT: usize = 1;
pub(crate) const BISHOP: usize = 2;
pub(crate) const ROOK: usize = 3;
pub(crate) const QUEEN: usize = 4;
pub(crate) const KING: usize = 5;
pub(crate) const NO_PIECE: u8 = 12;
pub(crate) const NO_SQ: u8 = 64;
pub(crate) const CASTLE_WK: u8 = 1;
pub(crate) const CASTLE_WQ: u8 = 2;
pub(crate) const CASTLE_BK: u8 = 4;
pub(crate) const CASTLE_BQ: u8 = 8;

pub(crate) const FILE_A: u64 = 0x0101_0101_0101_0101;
pub(crate) const FILE_H: u64 = FILE_A << 7;
pub(crate) const RANK_1: u64 = 0xFF;
pub(crate) const RANK_8: u64 = 0xFF << 56;
pub(crate) const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;

#[inline(always)]
pub(crate) const fn bit(sq: usize) -> u64 {
    1u64 << sq
}
#[inline(always)]
pub(crate) fn lsb(b: u64) -> usize {
    b.trailing_zeros() as usize
}
#[inline(always)]
pub(crate) fn msb(b: u64) -> usize {
    63 - b.leading_zeros() as usize
}
#[inline(always)]
pub(crate) fn pop_lsb(b: &mut u64) -> usize {
    let s = lsb(*b);
    *b &= *b - 1;
    s
}

/// Directions 0..4 increase the square index (N, E, NE, NW); 4..8 decrease (S, W, SW, SE).
pub(crate) const DIRS: [(i32, i32); 8] = [(0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (-1, -1), (1, -1)];

pub(crate) const fn gen_rays() -> [[u64; 64]; 8] {
    let mut t = [[0u64; 64]; 8];
    let mut d = 0;
    while d < 8 {
        let mut sq = 0;
        while sq < 64 {
            let (mut f, mut r) = ((sq % 8) as i32, (sq / 8) as i32);
            let mut m = 0u64;
            loop {
                f += DIRS[d].0;
                r += DIRS[d].1;
                if f < 0 || f > 7 || r < 0 || r > 7 {
                    break;
                }
                m |= 1u64 << (r * 8 + f);
            }
            t[d][sq] = m;
            sq += 1;
        }
        d += 1;
    }
    t
}

pub(crate) const fn gen_leaper(offsets: &[(i32, i32)]) -> [u64; 64] {
    let mut t = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let (f, r) = ((sq % 8) as i32, (sq / 8) as i32);
        let mut i = 0;
        while i < offsets.len() {
            let (nf, nr) = (f + offsets[i].0, r + offsets[i].1);
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                t[sq] |= 1u64 << (nr * 8 + nf);
            }
            i += 1;
        }
        sq += 1;
    }
    t
}

pub(crate) const fn gen_between_line() -> ([[u64; 64]; 64], [[u64; 64]; 64]) {
    let rays = gen_rays();
    let mut between = [[0u64; 64]; 64];
    let mut line = [[0u64; 64]; 64];
    let mut a = 0;
    while a < 64 {
        let mut d = 0;
        while d < 8 {
            let opp = (d + 4) % 8;
            let mut r = rays[d][a];
            while r != 0 {
                let b = r.trailing_zeros() as usize;
                r &= r - 1;
                between[a][b] = rays[d][a] & rays[opp][b];
                line[a][b] = rays[d][a] | rays[opp][a] | (1u64 << a);
            }
            d += 1;
        }
        a += 1;
    }
    (between, line)
}

pub(crate) static RAYS: [[u64; 64]; 8] = gen_rays();
pub(crate) static KNIGHT_ATT: [u64; 64] = gen_leaper(&[(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]);
pub(crate) static KING_ATT: [u64; 64] = gen_leaper(&[(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]);
pub(crate) static PAWN_ATT: [[u64; 64]; 2] = [gen_leaper(&[(-1, 1), (1, 1)]), gen_leaper(&[(-1, -1), (1, -1)])];
pub(crate) static BETWEEN_LINE: ([[u64; 64]; 64], [[u64; 64]; 64]) = gen_between_line();

#[inline(always)]
pub(crate) fn between(a: usize, b: usize) -> u64 {
    BETWEEN_LINE.0[a][b]
}
#[inline(always)]
pub(crate) fn line(a: usize, b: usize) -> u64 {
    BETWEEN_LINE.1[a][b]
}

/// Ray attack in direction `d` up to and including the first blocker (reference generator).
#[inline(always)]
pub(crate) fn slide(sq: usize, occ: u64, d: usize) -> u64 {
    let r = RAYS[d][sq];
    let b = r & occ;
    if b == 0 {
        return r;
    }
    let s = if d < 4 { lsb(b) } else { msb(b) };
    r ^ RAYS[d][s]
}

/// Ray-loop reference sliders: used to build the magic / PEXT tables and by parity tests.
pub(crate) fn rook_attacks_slow(sq: usize, occ: u64) -> u64 {
    slide(sq, occ, 0) | slide(sq, occ, 1) | slide(sq, occ, 4) | slide(sq, occ, 5)
}
pub(crate) fn bishop_attacks_slow(sq: usize, occ: u64) -> u64 {
    slide(sq, occ, 2) | slide(sq, occ, 3) | slide(sq, occ, 6) | slide(sq, occ, 7)
}

// ---------------------------------------------------------------------------------------
// Sliding attacks: fancy magic bitboards (portable default) or BMI2 PEXT (when compiled with
// `bmi2`, e.g. `-C target-cpu=native` on Intel / Zen 3+; opt out with `--features no_pext` on
// Zen 1/2 where PEXT is microcoded). Both index the same per-square table slices of size
// 2^popcount(mask); the table is filled with the active indexing, so lookups are one load.
// Magics were found offline with a fixed-seed search and are verified when the table is built.
// ---------------------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2", not(feature = "no_pext")))]
pub(crate) const SLIDER_INDEXING: &str = "PEXT";
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2", not(feature = "no_pext"))))]
pub(crate) const SLIDER_INDEXING: &str = "magic";

pub(crate) const ROOK_MAGICS: [u64; 64] = [
    0x4180008020D4C000, 0x0840002000100040, 0x1200088200402010, 0x42000410C03A0060,
    0x32000820A6005014, 0x0A00082600041011, 0x4100008402004100, 0x0200040104244082,
    0x0101800040008028, 0x2003004000810022, 0x0002001020420480, 0x2221000900201001,
    0x0200808008000400, 0x1041000208040100, 0x040400C802010410, 0x2240800080004100,
    0x0040808000400030, 0x8000818040002000, 0x0101050020004014, 0x0080808010000800,
    0x0900828008004400, 0x0000808002000400, 0x0024040008825001, 0x980002000844890C,
    0x1880004840002000, 0x0020100040002041, 0x4050002020080402, 0x0000080180100180,
    0x0009001100040800, 0x0000040080020080, 0x8400185400100A01, 0x1882004200010084,
    0x0040804000800025, 0x0000400080802004, 0x1020002181801000, 0x680D112042000A02,
    0x1029000801000410, 0x0102800400800201, 0x0C04106104000228, 0x2010104A82000423,
    0x4000924000218001, 0x2030004020004014, 0x0104120080420020, 0x0148080010008080,
    0x0410080005010010, 0x1222003004060008, 0x8000020118140030, 0x10040C1481420021,
    0x0002004081002200, 0x2801060848208200, 0xC100200082100880, 0x10D0008008041180,
    0x0100800800040080, 0x2002020080040080, 0x2AA0110802308400, 0x0808841110804200,
    0x0524224010800B01, 0x410A210280400019, 0x0005000840200011, 0x0010050010000821,
    0x0501001002040801, 0x0011002AA8040013, 0x0006000855008C06, 0x0001000082083041,
];
pub(crate) const BISHOP_MAGICS: [u64; 64] = [
    0x0002083108008100, 0x4020020A60470000, 0x0108282100201009, 0x4011040088002130,
    0x010110400000AC00, 0x0002081249000080, 0x4201081804240000, 0x4002004104012041,
    0x0000403208011301, 0x000C182228020124, 0x4000041404144040, 0x0120510400820010,
    0x0004040420001140, 0x8000408220200121, 0x220140B208024000, 0x0411060084040308,
    0x1408002088D00080, 0x0020C418024C0040, 0x000C220807222200, 0x441480180208408C,
    0x0002002412020300, 0x08E1000080600200, 0x8008804108480202, 0x1232000184844100,
    0x0090080010208110, 0x8012820020240414, 0x0002020041080200, 0xA040040006020908,
    0x018040402C010044, 0x0010090010240100, 0x2004828009082800, 0x0302008400444804,
    0x148804C000850808, 0x8004100400032400, 0x08020A0500220800, 0x00340401081C0100,
    0x0140508020020200, 0xA010100041002400, 0x8605460201119800, 0xA209004210008A00,
    0x008A090440412202, 0x20209801102508A4, 0x4400084410000200, 0x000A40C20081580C,
    0x000EE0A008822900, 0x0B40808080800500, 0x0220015400900114, 0x0942280102238904,
    0x4001040144408000, 0x00C0240218840000, 0x0981B82094100018, 0x4020C0120A020450,
    0x8004020445040821, 0x00006024104C9000, 0x5805500208211100, 0x0030810204820002,
    0xE019008080A01000, 0x0000428228090400, 0x9800090034020800, 0x0032920000840400,
    0x1008101421024412, 0x1409682024913A08, 0x0000200210524080, 0x04681000A0810208,
];

#[derive(Clone, Copy, Default)]
pub(crate) struct SliderEntry {
    pub(crate) mask: u64,
    pub(crate) magic: u64,
    pub(crate) offset: u32,
    pub(crate) shift: u32,
}

pub(crate) struct SliderTables {
    pub(crate) rook: [SliderEntry; 64],
    pub(crate) bishop: [SliderEntry; 64],
    pub(crate) attacks: Vec<u64>,
}

pub(crate) static SLIDERS: LazyLock<SliderTables> = LazyLock::new(SliderTables::build);

/// Relevant-occupancy mask: every ray square except the last one (edge squares never block
/// anything beyond themselves).
fn relevant_mask(sq: usize, dirs: [usize; 4]) -> u64 {
    let mut m = 0;
    for d in dirs {
        let r = RAYS[d][sq];
        if r != 0 {
            let last = if d < 4 { msb(r) } else { lsb(r) };
            m |= r & !bit(last);
        }
    }
    m
}

/// # Safety
/// The CPU supports BMI2 (guaranteed: this cfg only exists when BMI2 is enabled at compile time).
#[cfg(all(target_arch = "x86_64", target_feature = "bmi2", not(feature = "no_pext")))]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn pext(a: u64, mask: u64) -> u64 {
    std::arch::x86_64::_pext_u64(a, mask)
}

/// Magic index within the square's slice (also used to verify the magics in PEXT builds, so
/// the portable fallback is checked on every machine).
#[inline(always)]
pub(crate) fn magic_index(e: &SliderEntry, occ: u64) -> usize {
    ((occ & e.mask).wrapping_mul(e.magic) >> e.shift) as usize
}

#[inline(always)]
pub(crate) fn slider_index(e: &SliderEntry, occ: u64) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2", not(feature = "no_pext")))]
    {
        // SAFETY: BMI2 is enabled at compile time for this cfg.
        e.offset as usize + unsafe { pext(occ, e.mask) } as usize
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2", not(feature = "no_pext"))))]
    {
        e.offset as usize + magic_index(e, occ)
    }
}

impl SliderTables {
    fn build() -> Self {
        let mut t = SliderTables { rook: [SliderEntry::default(); 64], bishop: [SliderEntry::default(); 64], attacks: Vec::with_capacity(107_648) };
        for (is_rook, dirs, magics) in [(true, [0, 1, 4, 5], &ROOK_MAGICS), (false, [2, 3, 6, 7], &BISHOP_MAGICS)] {
            for (sq, &magic) in magics.iter().enumerate() {
                let mask = relevant_mask(sq, dirs);
                let bits = mask.count_ones();
                let e = SliderEntry { mask, magic, offset: t.attacks.len() as u32, shift: 64 - bits };
                t.attacks.resize(t.attacks.len() + (1usize << bits), u64::MAX);
                let mut magic_check = vec![u64::MAX; 1usize << bits];
                // Carry-rippler over every subset of the mask.
                let mut sub = 0u64;
                loop {
                    let att = if is_rook { rook_attacks_slow(sq, sub) } else { bishop_attacks_slow(sq, sub) };
                    let i = slider_index(&e, sub);
                    debug_assert!(t.attacks[i] == u64::MAX || t.attacks[i] == att);
                    t.attacks[i] = att;
                    let m = magic_index(&e, sub);
                    assert!(magic_check[m] == u64::MAX || magic_check[m] == att, "bad slider magic for square {}", sq);
                    magic_check[m] = att;
                    sub = sub.wrapping_sub(mask) & mask;
                    if sub == 0 {
                        break;
                    }
                }
                if is_rook {
                    t.rook[sq] = e;
                } else {
                    t.bishop[sq] = e;
                }
            }
        }
        t
    }
}

#[inline(always)]
pub(crate) fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let t = &*SLIDERS;
    // SAFETY: slider_index(e, occ) < e.offset + 2^popcount(mask), which is inside the slice
    // reserved for this square in `build` (PEXT yields < 2^bits; the magic shift is 64 - bits).
    unsafe { *t.attacks.get_unchecked(slider_index(&t.rook[sq], occ)) }
}
#[inline(always)]
pub(crate) fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let t = &*SLIDERS;
    // SAFETY: as in `rook_attacks`.
    unsafe { *t.attacks.get_unchecked(slider_index(&t.bishop[sq], occ)) }
}
#[inline(always)]
pub(crate) fn piece_attacks(role: usize, color: usize, sq: usize, occ: u64) -> u64 {
    match role {
        PAWN => PAWN_ATT[color][sq],
        KNIGHT => KNIGHT_ATT[sq],
        BISHOP => bishop_attacks(sq, occ),
        ROOK => rook_attacks(sq, occ),
        QUEEN => bishop_attacks(sq, occ) | rook_attacks(sq, occ),
        _ => KING_ATT[sq],
    }
}

// ==========================================
// ZOBRIST KEYS (compile-time)
// ==========================================

pub(crate) struct Zobrist {
    pub(crate) piece: [[u64; 64]; 12],
    pub(crate) side: u64,
    pub(crate) castle: [u64; 16],
    pub(crate) ep: [u64; 8],
}

pub(crate) const fn gen_zobrist() -> Zobrist {
    let mut s: u64 = 0x1234_5678_ABCD_EF01;
    let mut z = Zobrist {
        piece: [[0; 64]; 12],
        side: 0,
        castle: [0; 16],
        ep: [0; 8],
    };
    let mut i = 0;
    while i < 12 * 64 + 1 + 16 + 8 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        if i < 768 {
            z.piece[i / 64][i % 64] = v;
        } else if i == 768 {
            z.side = v;
        } else if i < 785 {
            z.castle[i - 769] = v;
        } else {
            z.ep[i - 785] = v;
        }
        i += 1;
    }
    z
}

pub(crate) static ZOB: Zobrist = gen_zobrist();

/// Position keys: full key plus the sub-keys that index the correction histories.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Hashes {
    pub(crate) key: u64,
    pub(crate) pawn: u64,
    pub(crate) non_pawn: [u64; 2],
    pub(crate) minor: u64,
    pub(crate) major: u64,
}

// ==========================================
// MOVES
// ==========================================

pub(crate) const F_QUIET: u16 = 0;
pub(crate) const F_DOUBLE: u16 = 1;
pub(crate) const F_OO: u16 = 2;
pub(crate) const F_OOO: u16 = 3;
pub(crate) const F_CAPTURE: u16 = 4;
pub(crate) const F_EP: u16 = 5;
pub(crate) const F_PROMO: u16 = 8; // + (role - 1): N=8 B=9 R=10 Q=11; +4 for capture-promotions

/// 16-bit move: from (6) | to (6) | flags (4). `Mv(0)` is "no move" (from == to never occurs).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Hash)]
pub(crate) struct Mv(pub(crate) u16);

impl Mv {
    pub(crate) const NONE: Mv = Mv(0);
    #[inline(always)]
    pub(crate) const fn new(from: usize, to: usize, flag: u16) -> Mv {
        Mv(from as u16 | (to as u16) << 6 | flag << 12)
    }
    #[inline(always)]
    pub(crate) fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline(always)]
    pub(crate) fn to(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }
    #[inline(always)]
    pub(crate) fn flag(self) -> u16 {
        self.0 >> 12
    }
    #[inline(always)]
    pub(crate) fn is_none(self) -> bool {
        self.0 == 0
    }
    #[inline(always)]
    pub(crate) fn is_capture(self) -> bool {
        let f = self.flag();
        f == F_CAPTURE || f == F_EP || f >= 12
    }
    #[inline(always)]
    pub(crate) fn is_ep(self) -> bool {
        self.flag() == F_EP
    }
    #[inline(always)]
    pub(crate) fn is_castle(self) -> bool {
        matches!(self.flag(), F_OO | F_OOO)
    }
    #[inline(always)]
    pub(crate) fn promo(self) -> Option<usize> {
        let f = self.flag();
        (f & 8 != 0).then(|| 1 + (f & 3) as usize)
    }
    /// Captures and queen promotions are searched as "noisy"; under-promotions are quiet.
    #[inline(always)]
    pub(crate) fn is_noisy(self) -> bool {
        self.is_capture() || self.promo() == Some(QUEEN)
    }
    pub(crate) fn to_uci(self) -> String {
        if self.is_none() {
            return "0000".to_string();
        }
        let sq = sq_name;
        let promo = match self.promo() {
            Some(KNIGHT) => "n",
            Some(BISHOP) => "b",
            Some(ROOK) => "r",
            Some(QUEEN) => "q",
            _ => "",
        };
        format!("{}{}{}", sq(self.from()), sq(self.to()), promo)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct MoveBuf {
    pub(crate) mv: [Mv; MAX_MOVES],
    pub(crate) len: usize,
}

impl MoveBuf {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        Self {
            mv: [Mv::NONE; MAX_MOVES],
            len: 0,
        }
    }
    #[inline(always)]
    pub(crate) fn push(&mut self, m: Mv) {
        debug_assert!(self.len < MAX_MOVES);
        // SAFETY: no chess position has more than 218 pseudo-legal moves (< MAX_MOVES = 256),
        // and every generator starts from an empty or partially filled buffer of one position.
        unsafe { *self.mv.get_unchecked_mut(self.len) = m };
        self.len += 1;
    }
    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[Mv] {
        &self.mv[..self.len]
    }
}
