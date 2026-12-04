//! Classical (Texel-tunable) evaluation, mop-up, endgame drawishness scaling and
//! the evaluator-specific finalizers (`finalize_classical`, `finalize_nnue`), plus the
//! `Evaluator` front end.

use crate::*;

// ==========================================
// CLASSICAL EVALUATION (linear, Texel-tunable) — Gen-0 teacher / fallback
// ==========================================
//
// eval_white = sum_i P[i] * c_i / 24, where every term emits its parameter index and a
// phase-weighted coefficient c_i in [-24, 24] (mg terms weight `phase`, eg terms `24 - phase`).
// The same emitter drives runtime evaluation and the Texel tuner, so tuned values are exact.

pub(crate) const P_MAT_MG: usize = 0;
pub(crate) const P_MAT_EG: usize = 6;
pub(crate) const P_PST_MG: usize = 12;
pub(crate) const P_PST_EG: usize = P_PST_MG + 384;
pub(crate) const P_BISHOP_PAIR: usize = P_PST_EG + 384; // mg, eg
pub(crate) const P_PASSED_MG: usize = P_BISHOP_PAIR + 2; // by relative rank 0..8
pub(crate) const P_PASSED_EG: usize = P_PASSED_MG + 8;
pub(crate) const P_DOUBLED: usize = P_PASSED_EG + 8; // mg, eg
pub(crate) const P_ISOLATED: usize = P_DOUBLED + 2; // mg, eg
pub(crate) const P_ROOK_OPEN: usize = P_ISOLATED + 2; // mg, eg
pub(crate) const P_ROOK_SEMI: usize = P_ROOK_OPEN + 2; // mg, eg
pub(crate) const N_CLASSICAL_PARAMS: usize = P_ROOK_SEMI + 2;
pub(crate) const PHASE_MAX: i32 = 24;
pub(crate) const CLASSICAL_PARAMS_FILE: &str = "classical.params";

// Piece-square tables, a1..h1 first (white's point of view).
#[rustfmt::skip]
pub(crate) const PST_PAWN_MG: [i32; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5,  5, 10, 25, 25, 10,  5,  5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
     0,  0,  0,  0,  0,  0,  0,  0,
];
#[rustfmt::skip]
pub(crate) const PST_PAWN_EG: [i32; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,
     5,  5,  5,  5,  5,  5,  5,  5,
    10, 10, 10, 10, 10, 10, 10, 10,
    20, 20, 20, 20, 20, 20, 20, 20,
    35, 35, 35, 35, 35, 35, 35, 35,
    60, 60, 60, 60, 60, 60, 60, 60,
     0,  0,  0,  0,  0,  0,  0,  0,
];
#[rustfmt::skip]
pub(crate) const PST_KNIGHT: [i32; 64] = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
];
#[rustfmt::skip]
pub(crate) const PST_BISHOP: [i32; 64] = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
];
#[rustfmt::skip]
pub(crate) const PST_ROOK: [i32; 64] = [
      0,  0,  0,  5,  5,  0,  0,  0,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      5, 10, 10, 10, 10, 10, 10,  5,
      0,  0,  0,  0,  0,  0,  0,  0,
];
#[rustfmt::skip]
pub(crate) const PST_QUEEN: [i32; 64] = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -10,  5,  5,  5,  5,  5,  0,-10,
      0,  0,  5,  5,  5,  5,  0, -5,
     -5,  0,  5,  5,  5,  5,  0, -5,
    -10,  0,  5,  5,  5,  5,  0,-10,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
];
#[rustfmt::skip]
pub(crate) const PST_KING_MG: [i32; 64] = [
     20, 30, 10,  0,  0, 10, 30, 20,
     20, 20,  0,  0,  0,  0, 20, 20,
    -10,-20,-20,-20,-20,-20,-20,-10,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
];
#[rustfmt::skip]
pub(crate) const PST_KING_EG: [i32; 64] = [
    -50,-30,-30,-30,-30,-30,-30,-50,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -50,-40,-30,-20,-20,-30,-40,-50,
];

pub(crate) struct ClassicalParams {
    pub(crate) p: Vec<i32>,
}

impl ClassicalParams {
    pub(crate) fn defaults() -> Self {
        let mut p = vec![0i32; N_CLASSICAL_PARAMS];
        let mat_mg = [82, 337, 365, 477, 1025, 0];
        let mat_eg = [94, 281, 297, 512, 936, 0];
        p[P_MAT_MG..P_MAT_MG + 6].copy_from_slice(&mat_mg);
        p[P_MAT_EG..P_MAT_EG + 6].copy_from_slice(&mat_eg);
        let mg_tables: [&[i32; 64]; 6] = [
            &PST_PAWN_MG,
            &PST_KNIGHT,
            &PST_BISHOP,
            &PST_ROOK,
            &PST_QUEEN,
            &PST_KING_MG,
        ];
        let eg_tables: [&[i32; 64]; 6] = [
            &PST_PAWN_EG,
            &PST_KNIGHT,
            &PST_BISHOP,
            &PST_ROOK,
            &PST_QUEEN,
            &PST_KING_EG,
        ];
        for r in 0..6 {
            p[P_PST_MG + r * 64..P_PST_MG + r * 64 + 64].copy_from_slice(mg_tables[r]);
            p[P_PST_EG + r * 64..P_PST_EG + r * 64 + 64].copy_from_slice(eg_tables[r]);
        }
        p[P_BISHOP_PAIR] = 30;
        p[P_BISHOP_PAIR + 1] = 50;
        let passed_mg = [0, 5, 10, 15, 30, 50, 80, 0];
        let passed_eg = [0, 10, 20, 35, 60, 100, 150, 0];
        p[P_PASSED_MG..P_PASSED_MG + 8].copy_from_slice(&passed_mg);
        p[P_PASSED_EG..P_PASSED_EG + 8].copy_from_slice(&passed_eg);
        p[P_DOUBLED] = -10;
        p[P_DOUBLED + 1] = -20;
        p[P_ISOLATED] = -10;
        p[P_ISOLATED + 1] = -15;
        p[P_ROOK_OPEN] = 25;
        p[P_ROOK_OPEN + 1] = 10;
        p[P_ROOK_SEMI] = 12;
        p[P_ROOK_SEMI + 1] = 6;
        Self { p }
    }

    /// Loads tuned parameters ("index value" per line) on top of the defaults.
    pub(crate) fn load_or_default(path: &str) -> (Self, bool) {
        let mut params = Self::defaults();
        let Ok(text) = fs::read_to_string(path) else {
            return (params, false);
        };
        let mut loaded = 0usize;
        for line in text.lines() {
            let mut it = line.split_whitespace();
            if let (Some(i), Some(v)) = (it.next(), it.next()) {
                if let (Ok(i), Ok(v)) = (i.parse::<usize>(), v.parse::<i32>()) {
                    if i < N_CLASSICAL_PARAMS {
                        params.p[i] = v;
                        loaded += 1;
                    }
                }
            }
        }
        (params, loaded > 0)
    }

    pub(crate) fn save(&self, path: &str) -> io::Result<()> {
        let tmp = format!("{}.tmp", path);
        {
            let mut f = BufWriter::new(File::create(&tmp)?);
            for (i, v) in self.p.iter().enumerate() {
                writeln!(f, "{} {}", i, v)?;
            }
            f.flush()?;
        }
        fs::rename(tmp, path)
    }
}

pub(crate) const FILE_MASKS: [u64; 8] = {
    let mut m = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        m[f] = 0x0101_0101_0101_0101u64 << f;
        f += 1;
    }
    m
};

#[inline(always)]
pub(crate) fn adjacent_files(f: usize) -> u64 {
    let mut m = 0;
    if f > 0 {
        m |= FILE_MASKS[f - 1];
    }
    if f < 7 {
        m |= FILE_MASKS[f + 1];
    }
    m
}

/// Squares strictly in front of `sq` (from `color`'s point of view) on files f-1..=f+1.
#[inline(always)]
pub(crate) fn passed_span(color: usize, sq: usize) -> u64 {
    let f = sq & 7;
    let r = sq >> 3;
    let files = FILE_MASKS[f] | adjacent_files(f);
    let ahead = match color {
        WHITE => {
            if r >= 7 {
                0
            } else {
                !0u64 << ((r + 1) * 8)
            }
        }
        _ => {
            if r == 0 {
                0
            } else {
                !0u64 >> ((8 - r) * 8)
            }
        }
    };
    files & ahead
}


pub(crate) fn game_phase(b: &Board) -> i32 {
    let phase = b.role_bb(KNIGHT).count_ones()
        + b.role_bb(BISHOP).count_ones()
        + 2 * b.role_bb(ROOK).count_ones()
        + 4 * b.role_bb(QUEEN).count_ones();
    (phase as i32).min(PHASE_MAX)
}

/// Emits (param index, phase-weighted signed coefficient) for every evaluation term.
pub(crate) fn classical_terms<F: FnMut(usize, i32)>(b: &Board, mut emit: F) {
    let phase = game_phase(b);
    let (wmg, weg) = (phase, PHASE_MAX - phase);
    let all_pawns = b.role_bb(PAWN);
    for color in [WHITE, BLACK] {
        let s = if color == WHITE { 1 } else { -1 };
        let own_pawns = b.bb(color, PAWN);
        let enemy_pawns = b.bb(1 - color, PAWN);
        for r in 0..6 {
            let mut bb = b.bb(color, r);
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let rel = if color == WHITE { sq } else { sq ^ 56 };
                emit(P_MAT_MG + r, s * wmg);
                emit(P_MAT_EG + r, s * weg);
                emit(P_PST_MG + r * 64 + rel, s * wmg);
                emit(P_PST_EG + r * 64 + rel, s * weg);
                if r == PAWN {
                    if own_pawns & adjacent_files(sq & 7) == 0 {
                        emit(P_ISOLATED, s * wmg);
                        emit(P_ISOLATED + 1, s * weg);
                    }
                    if passed_span(color, sq) & enemy_pawns == 0 {
                        emit(P_PASSED_MG + (rel >> 3), s * wmg);
                        emit(P_PASSED_EG + (rel >> 3), s * weg);
                    }
                } else if r == ROOK {
                    let file = FILE_MASKS[sq & 7];
                    if all_pawns & file == 0 {
                        emit(P_ROOK_OPEN, s * wmg);
                        emit(P_ROOK_OPEN + 1, s * weg);
                    } else if own_pawns & file == 0 {
                        emit(P_ROOK_SEMI, s * wmg);
                        emit(P_ROOK_SEMI + 1, s * weg);
                    }
                }
            }
        }
        for f in FILE_MASKS {
            let n = (own_pawns & f).count_ones() as i32;
            if n > 1 {
                emit(P_DOUBLED, s * wmg * (n - 1));
                emit(P_DOUBLED + 1, s * weg * (n - 1));
            }
        }
        if b.bb(color, BISHOP).count_ones() >= 2 {
            emit(P_BISHOP_PAIR, s * wmg);
            emit(P_BISHOP_PAIR + 1, s * weg);
        }
    }
}

pub(crate) fn classical_eval_white(b: &Board, params: &ClassicalParams) -> i32 {
    let mut sum = 0i64;
    classical_terms(b, |i, c| sum += i64::from(params.p[i]) * i64::from(c));
    (sum / i64::from(PHASE_MAX)) as i32
}

#[inline(always)]
pub(crate) fn center_distance(sq: usize) -> i32 {
    let (f, r) = ((sq & 7) as i32, (sq >> 3) as i32);
    (3 - f).max(f - 4) + (3 - r).max(r - 4)
}

#[inline(always)]
pub(crate) fn manhattan(a: usize, b: usize) -> i32 {
    ((a & 7) as i32 - (b & 7) as i32).abs() + ((a >> 3) as i32 - (b >> 3) as i32).abs()
}

/// Pawnless mop-up, computed for both colours and returned from White's point of view so the
/// side-to-move evaluation stays exactly sign-symmetric.
pub(crate) fn endgame_mopup_white(b: &Board) -> i32 {
    if b.role_bb(PAWN) != 0 {
        return 0;
    }
    let material = |c: usize| -> i32 {
        b.bb(c, KNIGHT).count_ones() as i32 * 320
            + b.bb(c, BISHOP).count_ones() as i32 * 330
            + b.bb(c, ROOK).count_ones() as i32 * 500
            + b.bb(c, QUEEN).count_ones() as i32 * 900
    };
    let (wm, bm) = (material(WHITE), material(BLACK));
    let (winner, sign) = if wm >= bm + 400 && bm <= 330 {
        (WHITE, 1)
    } else if bm >= wm + 400 && wm <= 330 {
        (BLACK, -1)
    } else {
        return 0;
    };
    let (wk, lk) = (b.king_sq(winner), b.king_sq(1 - winner));
    sign * (center_distance(lk) * 12 + (14 - manhattan(wk, lk)) * 6)
}

pub(crate) enum Evaluator {
    Nnue(Arc<QuantizedNet>),
    Classical(Arc<ClassicalParams>),
}

impl Clone for Evaluator {
    fn clone(&self) -> Self {
        match self {
            Evaluator::Nnue(n) => Evaluator::Nnue(Arc::clone(n)),
            Evaluator::Classical(p) => Evaluator::Classical(Arc::clone(p)),
        }
    }
}

impl Evaluator {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Evaluator::Nnue(_) => "NNUE",
            Evaluator::Classical(_) => "Classical",
        }
    }
}

#[inline(always)]
pub(crate) fn relative_rank(color: usize, sq: usize) -> usize {
    if color == WHITE {
        sq >> 3
    } else {
        7 - (sq >> 3)
    }
}

#[inline(always)]
pub(crate) fn chebyshev(a: usize, b: usize) -> i32 {
    let df = ((a & 7) as i32 - (b & 7) as i32).abs();
    let dr = ((a >> 3) as i32 - (b >> 3) as i32).abs();
    df.max(dr)
}

/// Endgame drawishness scale in 1/128 units for the side the evaluation favours.
///
/// Expressed purely in terms of "strong" / "weak" side and relative ranks, so it is exactly
/// colour-symmetric: mirroring the position and swapping colours gives the same scale. Cheap
/// bit counts exit early for the vast majority of (non-endgame) positions.
pub(crate) fn drawish_scale(b: &Board, white_eval: i32) -> i32 {
    const FULL: i32 = 128;
    let strong = if white_eval >= 0 { WHITE } else { BLACK };
    let weak = 1 - strong;
    let cnt = |c: usize, r: usize| b.bb(c, r).count_ones() as i32;
    if b.role_bb(QUEEN) != 0 && cnt(strong, QUEEN) > cnt(weak, QUEEN) {
        return FULL; // a queen up is never scaled
    }
    let npm = |c: usize| cnt(c, KNIGHT) * 320 + cnt(c, BISHOP) * 330 + cnt(c, ROOK) * 500 + cnt(c, QUEEN) * 900;
    let (sn, wn) = (npm(strong), npm(weak));
    let (sp, wp) = (cnt(strong, PAWN), cnt(weak, PAWN));

    // 1. Strong side without pawns: a lone minor cannot mate, two knights cannot force it, and
    //    a pawnless edge of less than a rook (KR v KB/KN, KRB v KR, KBN v KB ...) is a draw.
    if sp == 0 {
        if sn <= 330 {
            return 0;
        }
        if wn == 0 && wp == 0 && cnt(strong, KNIGHT) == 2 && sn == 640 {
            return 2;
        }
        // Pawnless edges below a rook are drawish; the scale then rises linearly to full over
        // the next 200 cp of advantage so it never jumps across a material boundary.
        if sn <= 1330 && wn > 0 {
            let base = 16 + 8 * wp.min(2);
            let diff = sn - wn;
            if diff <= 350 {
                return base;
            }
            if diff < 550 {
                return base + (FULL - base) * (diff - 350) / 200;
            }
        }
    }

    let only = |c: usize, roles: &[usize]| {
        (KNIGHT..=QUEEN).all(|r| roles.contains(&r) || cnt(c, r) == 0)
    };

    // Q + few pawns v Q: perpetual-check territory. One pawn, or two on one wing, is scaled
    // down; pawns on both wings keep more of the advantage.
    if cnt(strong, QUEEN) == 1 && cnt(weak, QUEEN) == 1 && only(strong, &[QUEEN]) && only(weak, &[QUEEN]) && wp == 0 && (1..=2).contains(&sp) {
        let pawns = b.bb(strong, PAWN);
        const QUEENSIDE: u64 = FILE_A | (FILE_A << 1) | (FILE_A << 2) | (FILE_A << 3);
        let one_wing = pawns & QUEENSIDE == 0 || pawns & !QUEENSIDE == 0;
        return if sp == 1 { 72 } else if one_wing { 96 } else { 112 };
    }

    // R + P v R, Philidor-style: the defending king blocks the pawn's file (or an adjacent
    // one) near its own back rank, ahead of the pawn, with an active rook.
    if cnt(strong, ROOK) == 1 && cnt(weak, ROOK) == 1 && only(strong, &[ROOK]) && only(weak, &[ROOK]) && sp == 1 && wp == 0 {
        let psq = lsb(b.bb(strong, PAWN));
        let wk = b.king_sq(weak);
        let file_gap = ((wk & 7) as i32 - (psq & 7) as i32).abs();
        let rook_sq = lsb(b.bb(weak, ROOK));
        let rook_active = rook_attacks(rook_sq, b.occ[2]).count_ones() >= 7;
        if file_gap <= 1 && relative_rank(strong, wk) >= 6 && relative_rank(strong, wk) > relative_rank(strong, psq) && rook_active {
            // Further-advanced pawns are harder to hold; scale 24 (rank 2-4) up to 48 (rank 6).
            let r = relative_rank(strong, psq) as i32;
            return 24 + 6 * (r - 3).clamp(0, 4);
        }
    }

    // 2. Opposite-coloured bishops.
    let (sb, wb) = (b.bb(strong, BISHOP), b.bb(weak, BISHOP));
    if sb.count_ones() == 1 && wb.count_ones() == 1 && ((sb & LIGHT_SQUARES) == 0) != ((wb & LIGHT_SQUARES) == 0) {
        let others = |c: usize| cnt(c, KNIGHT) + cnt(c, QUEEN);
        let extra_pawns = (sp - wp).max(0);
        if others(strong) + others(weak) == 0 && cnt(strong, ROOK) + cnt(weak, ROOK) == 0 {
            // Pure OCB: one or even two extra pawns are usually not enough.
            return (36 + 18 * (extra_pawns - 1).max(0)).min(100);
        }
        if others(strong) + others(weak) == 0 && cnt(strong, ROOK) == cnt(weak, ROOK) {
            return (88 + 10 * (extra_pawns - 1).max(0)).min(FULL);
        }
    }

    // 3. Single pawn, no pieces at all (K+P v K): the defending king in front of the pawn, or
    //    a rook pawn with the defender in the queening corner, draws.
    if sp == 1 && wp == 0 && sn == 0 && wn == 0 {
        let psq = lsb(b.bb(strong, PAWN));
        let (wk, sk) = (b.king_sq(weak), b.king_sq(strong));
        let file = psq & 7;
        let queen_sq = if strong == WHITE { 56 + file } else { file };
        if (file == 0 || file == 7) && chebyshev(wk, queen_sq) <= 1 {
            return 0;
        }
        let in_front = (wk & 7) == file && relative_rank(strong, wk) > relative_rank(strong, psq);
        if in_front && chebyshev(sk, psq) >= chebyshev(wk, psq) {
            return 12;
        }
    }

    // 4. Rook pawn(s) + wrong-coloured bishop with the defender in the corner.
    if wn == 0 && wp == 0 && cnt(strong, BISHOP) == 1 && sn == 330 && sp > 0 {
        let pawns = b.bb(strong, PAWN);
        for (file_mask, file) in [(FILE_A, 0usize), (FILE_H, 7)] {
            if pawns & !file_mask == 0 {
                let queen_sq = if strong == WHITE { 56 + file } else { file };
                let bishop_light = sb & LIGHT_SQUARES != 0;
                let corner_light = bit(queen_sq) & LIGHT_SQUARES != 0;
                if bishop_light != corner_light && chebyshev(b.king_sq(weak), queen_sq) <= 1 {
                    return 0;
                }
            }
        }
    }
    FULL
}

/// Linear damping toward 0 as the 50-move counter grows: factor (200 - hm) / 200, hm <= 100.
/// Odd in `e` (integer division truncates toward 0), so it preserves colour symmetry.
#[inline(always)]
pub(crate) fn damp_fifty(b: &Board, e: i32) -> i32 {
    let hm = i32::from(b.halfmoves.min(100));
    (e * (200 - hm) / 200).clamp(-EVAL_MAX, EVAL_MAX)
}

/// Classical post-processing: symmetric mop-up, endgame drawishness scaling, 50-move damping.
/// Computed from White's point of view and converted back, so the result is exactly
/// sign-symmetric under colour mirroring.
#[inline(always)]
pub(crate) fn finalize_classical(b: &Board, stm_eval: i32) -> i32 {
    let w = if b.stm == WHITE { stm_eval } else { -stm_eval };
    let w = w + endgame_mopup_white(b);
    let w = w * drawish_scale(b, w) / 128;
    let w = damp_fifty(b, w);
    if b.stm == WHITE {
        w
    } else {
        -w
    }
}

/// Non-pawn material of both sides in centipawns (N, B 300, R 500, Q 900): 6200 at the start.
#[inline(always)]
pub(crate) fn non_pawn_material(b: &Board) -> i32 {
    let cnt = |r: usize| b.role_bb(r).count_ones() as i32;
    300 * (cnt(KNIGHT) + cnt(BISHOP)) + 500 * cnt(ROOK) + 900 * cnt(QUEEN)
}

/// N1: material scaling of the NNUE output, `e * (1024 + npm * npm_w / 64 + pawns * pawn_w) /
/// 1024`, with npm the non-pawn material of both sides in centipawns (N, B 300, R 500, Q 900)
/// and pawns the pawn count: heavier positions get larger evaluations, as Stockfish scales its
/// network output by material. Both weights 0 (the default) return `e` unchanged; the result is
/// odd in `e` and colour-symmetric.
#[inline(always)]
pub(crate) fn nnue_material_scale(b: &Board, e: i32, npm_w: i32, pawn_w: i32) -> i32 {
    if npm_w == 0 && pawn_w == 0 {
        return e;
    }
    let npm = non_pawn_material(b);
    let scale = 1024 + npm * npm_w / 64 + b.role_bb(PAWN).count_ones() as i32 * pawn_w;
    (i64::from(e) * i64::from(scale) / 1024).clamp(-i64::from(EVAL_MAX), i64::from(EVAL_MAX)) as i32
}

/// NNUE post-processing: 50-move damping only. The network learns mop-up and drawishness
/// from its training targets, and `PosRec::to_sample` undoes the damping baked into recorded
/// search scores, so the damper is applied exactly once.
#[inline(always)]
pub(crate) fn finalize_nnue(b: &Board, stm_eval: i32) -> i32 {
    damp_fifty(b, stm_eval)
}

#[inline(always)]
pub(crate) fn nnue_eval(net: &QuantizedNet, acc: &Accumulator, b: &Board) -> i32 {
    net.evaluate(acc, b.stm, output_bucket_for(b, net.arch.scheme))
}

/// `nnue_eval` with the extra accumulators taken from `xs` (see `SearchContext::x_at`).
#[inline(always)]
pub(crate) fn nnue_eval_x(net: &QuantizedNet, acc: &Accumulator, xs: [&AccVec; 2], b: &Board) -> i32 {
    net.evaluate_x(acc, xs, b.stm, output_bucket_for(b, net.arch.scheme))
}

pub(crate) fn evaluate_static(b: &Board, eval: &Evaluator) -> i32 {
    match eval {
        Evaluator::Nnue(net) => {
            let mut acc = Accumulator::EMPTY;
            net.refresh_from_board(&mut acc, b);
            finalize_nnue(b, nnue_eval(net, &acc, b))
        }
        Evaluator::Classical(p) => {
            let w = classical_eval_white(b, p);
            finalize_classical(b, if b.stm == WHITE { w } else { -w })
        }
    }
}
