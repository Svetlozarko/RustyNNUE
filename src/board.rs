//! `Board` with zero-copy make / unmake (`UndoInfo`), null moves, pseudo-legal and legal move
//! generation, legality tests, FEN parsing / formatting, perft and static exchange evaluation.

use crate::*;

// ==========================================
// BOARD (Copy) + MAKE / UNMAKE
// ==========================================

#[derive(Clone, Copy)]
pub(crate) struct Board {
    pub(crate) pieces: [u64; 12],
    pub(crate) occ: [u64; 3], // white, black, all
    pub(crate) mailbox: [u8; 64],
    pub(crate) stm: usize,
    pub(crate) castling: u8,
    pub(crate) ep: u8, // only set when a pawn of the side to move can capture (pseudo-legal)
    pub(crate) halfmoves: u16,
    pub(crate) fullmoves: u16,
    pub(crate) h: Hashes,
    /// Rook square of each castling right (index `castle_index`: white king side, white queen
    /// side, black king side, black queen side; NO_SQ without the right). Fixed for a game:
    /// rights only disappear, so make / unmake never change it.
    pub(crate) castle_rooks: [u8; 4],
    /// Every castling right uses the standard squares (e-file king, a / h rook): castling
    /// generation and rights updates take the standard fast paths.
    pub(crate) std_castle: bool,
    /// UCI_Chess960 notation: castling moves as king-takes-rook, Shredder-FEN castling field.
    pub(crate) chess960: bool,
}

/// Index of a castling right in `Board::castle_rooks` and bit `1 << index` of `castling`.
#[inline(always)]
pub(crate) fn castle_index(color: usize, queen_side: bool) -> usize {
    color * 2 + usize::from(queen_side)
}

#[derive(Clone, Copy)]
pub(crate) struct UndoInfo {
    pub(crate) captured: u8,
    pub(crate) castling: u8,
    pub(crate) ep: u8,
    pub(crate) halfmoves: u16,
    pub(crate) h: Hashes,
}

/// Squares attacked by the opponent of the side the threats are computed for, cumulative by
/// attacker value: `by_minor` includes pawn attacks, `by_rook` includes minor attacks, `all`
/// adds queens and the king. Computed with the full occupancy (no x-rays).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Threats {
    pub(crate) by_pawn: u64,
    pub(crate) by_minor: u64,
    pub(crate) by_rook: u64,
    pub(crate) all: u64,
}

/// All squares attacked by the pawns of `color`.
#[inline(always)]
pub(crate) fn pawn_attacks_bb(pawns: u64, color: usize) -> u64 {
    if color == WHITE {
        ((pawns << 7) & !FILE_H) | ((pawns << 9) & !FILE_A)
    } else {
        ((pawns >> 9) & !FILE_H) | ((pawns >> 7) & !FILE_A)
    }
}

pub(crate) const fn gen_castle_mask() -> [u8; 64] {
    let mut m = [0xFFu8; 64];
    m[4] = !(CASTLE_WK | CASTLE_WQ);
    m[7] = !CASTLE_WK;
    m[0] = !CASTLE_WQ;
    m[60] = !(CASTLE_BK | CASTLE_BQ);
    m[63] = !CASTLE_BK;
    m[56] = !CASTLE_BQ;
    m
}
pub(crate) static CASTLE_MASK: [u8; 64] = gen_castle_mask();

impl Board {
    pub(crate) fn empty() -> Self {
        Self {
            pieces: [0; 12],
            occ: [0; 3],
            mailbox: [NO_PIECE; 64],
            stm: WHITE,
            castling: 0,
            ep: NO_SQ,
            halfmoves: 0,
            fullmoves: 1,
            h: Hashes::default(),
            castle_rooks: [NO_SQ; 4],
            std_castle: true,
            chess960: false,
        }
    }

    /// (rook from, rook to) of castling move flag `flag` (F_OO / F_OOO) for `us`. The king goes
    /// to the g / c file and the rook to the f / d file of the back rank, in Chess960 as well.
    #[inline(always)]
    pub(crate) fn castle_squares(&self, us: usize, flag: u16) -> (usize, usize) {
        let base = if us == WHITE { 0 } else { 56 };
        let qs = flag == F_OOO;
        (self.castle_rooks[castle_index(us, qs)] as usize, base + if qs { 3 } else { 5 })
    }

    /// Rights kept after a move of piece `p` from `from` to `to` (general castling squares).
    #[inline]
    fn castle_keep(&self, p: usize, from: usize, to: usize) -> u8 {
        let mut keep = 0xF;
        if p % 6 == KING {
            keep &= !(3 << (2 * (p / 6)));
        }
        for (i, &r) in self.castle_rooks.iter().enumerate() {
            if usize::from(r) == from || usize::from(r) == to {
                keep &= !(1 << i);
            }
        }
        keep
    }

    pub(crate) fn startpos() -> Self {
        Self::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").expect("startpos")
    }

    #[inline(always)]
    pub(crate) fn toggle(&mut self, p: usize, sq: usize) {
        let b = bit(sq);
        let color = p / 6;
        let role = p % 6;
        self.pieces[p] ^= b;
        self.occ[color] ^= b;
        self.occ[2] ^= b;
        let z = ZOB.piece[p][sq];
        self.h.key ^= z;
        if role == PAWN {
            self.h.pawn ^= z;
        } else {
            self.h.non_pawn[color] ^= z;
            if role == KNIGHT || role == BISHOP {
                self.h.minor ^= z;
            } else if role == ROOK || role == QUEEN {
                self.h.major ^= z;
            }
        }
    }
    #[inline(always)]
    pub(crate) fn put(&mut self, p: usize, sq: usize) {
        self.toggle(p, sq);
        self.mailbox[sq] = p as u8;
    }
    #[inline(always)]
    pub(crate) fn remove(&mut self, p: usize, sq: usize) {
        self.toggle(p, sq);
        self.mailbox[sq] = NO_PIECE;
    }

    #[inline(always)]
    pub(crate) fn bb(&self, color: usize, role: usize) -> u64 {
        self.pieces[color * 6 + role]
    }
    #[inline(always)]
    pub(crate) fn role_bb(&self, role: usize) -> u64 {
        self.pieces[role] | self.pieces[6 + role]
    }
    #[inline(always)]
    pub(crate) fn king_sq(&self, color: usize) -> usize {
        lsb(self.pieces[color * 6 + KING])
    }
    #[inline(always)]
    pub(crate) fn piece_count(&self) -> usize {
        self.occ[2].count_ones() as usize
    }

    #[inline(always)]
    pub(crate) fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        (PAWN_ATT[BLACK][sq] & self.pieces[PAWN])
            | (PAWN_ATT[WHITE][sq] & self.pieces[6 + PAWN])
            | (KNIGHT_ATT[sq] & self.role_bb(KNIGHT))
            | (KING_ATT[sq] & self.role_bb(KING))
            | (bishop_attacks(sq, occ) & (self.role_bb(BISHOP) | self.role_bb(QUEEN)))
            | (rook_attacks(sq, occ) & (self.role_bb(ROOK) | self.role_bb(QUEEN)))
    }

    #[inline(always)]
    pub(crate) fn attacked_by(&self, sq: usize, by: usize) -> bool {
        let o = self.occ[2];
        (PAWN_ATT[1 - by][sq] & self.bb(by, PAWN)) != 0
            || (KNIGHT_ATT[sq] & self.bb(by, KNIGHT)) != 0
            || (KING_ATT[sq] & self.bb(by, KING)) != 0
            || (bishop_attacks(sq, o) & (self.bb(by, BISHOP) | self.bb(by, QUEEN))) != 0
            || (rook_attacks(sq, o) & (self.bb(by, ROOK) | self.bb(by, QUEEN))) != 0
    }

    #[inline(always)]
    pub(crate) fn checkers(&self) -> u64 {
        self.attackers_to(self.king_sq(self.stm), self.occ[2]) & self.occ[1 - self.stm]
    }

    #[inline(always)]
    pub(crate) fn in_check(&self) -> bool {
        self.attacked_by(self.king_sq(self.stm), 1 - self.stm)
    }

    /// Squares the opponent of `us` attacks (see `Threats`).
    pub(crate) fn threats(&self, us: usize) -> Threats {
        let them = 1 - us;
        let occ = self.occ[2];
        let by_pawn = pawn_attacks_bb(self.bb(them, PAWN), them);
        let mut by_minor = by_pawn;
        let mut b = self.bb(them, KNIGHT);
        while b != 0 {
            by_minor |= KNIGHT_ATT[pop_lsb(&mut b)];
        }
        let mut b = self.bb(them, BISHOP);
        while b != 0 {
            by_minor |= bishop_attacks(pop_lsb(&mut b), occ);
        }
        let mut by_rook = by_minor;
        let mut b = self.bb(them, ROOK);
        while b != 0 {
            by_rook |= rook_attacks(pop_lsb(&mut b), occ);
        }
        let mut all = by_rook;
        let mut b = self.bb(them, QUEEN);
        while b != 0 {
            let s = pop_lsb(&mut b);
            all |= rook_attacks(s, occ) | bishop_attacks(s, occ);
        }
        let mut b = self.bb(them, KING);
        while b != 0 {
            all |= KING_ATT[pop_lsb(&mut b)];
        }
        Threats { by_pawn, by_minor, by_rook, all }
    }

    /// Whether the pseudo-legal move `m` gives check (played on a copy of the board).
    pub(crate) fn gives_check(&self, m: Mv) -> bool {
        let mut c = *self;
        c.make_move(m);
        c.in_check()
    }

    /// Squares from which a piece of the side to move, by role, would directly attack the
    /// opponent's king (the king entry is empty).
    pub(crate) fn check_squares(&self) -> [u64; 6] {
        let k = self.king_sq(1 - self.stm);
        let occ = self.occ[2];
        let (diag, orth) = (bishop_attacks(k, occ), rook_attacks(k, occ));
        [PAWN_ATT[1 - self.stm][k], KNIGHT_ATT[k], diag, orth, diag | orth, 0]
    }

    /// D27 offense squares by role for the side to move (Reckless's offense squares): squares
    /// from which a piece of that role would attack a more valuable enemy piece and where no enemy
    /// piece of lower or equal value attacks it (`t`, the opponent's attack map). Pawns target
    /// minors and majors, knights bishops, rooks and queens, bishops rooks and queens, rooks
    /// queens; queens hit bishops along files and ranks and rooks along diagonals, where the target
    /// cannot strike back. Lines are traced with the current occupancy.
    pub(crate) fn offense_squares(&self, t: &Threats) -> [u64; 6] {
        let them = 1 - self.stm;
        let occ = self.occ[2];
        let (n, b, r, q) = (self.bb(them, KNIGHT), self.bb(them, BISHOP), self.bb(them, ROOK), self.bb(them, QUEEN));
        let pawn = pawn_attacks_bb(n | b | r | q, them) & !t.by_pawn;
        let spread = |mut s: u64, f: &dyn Fn(usize) -> u64| {
            let mut out = 0;
            while s != 0 {
                out |= f(pop_lsb(&mut s));
            }
            out
        };
        let knight = spread(b | r | q, &|sq| KNIGHT_ATT[sq]);
        let bishop = spread(r | q, &|sq| bishop_attacks(sq, occ));
        let rook = spread(q, &|sq| rook_attacks(sq, occ));
        let queen = spread(b, &|sq| rook_attacks(sq, occ)) | spread(r, &|sq| bishop_attacks(sq, occ));
        [pawn, knight & !t.by_pawn, bishop & !t.by_pawn, rook & !t.by_minor, queen & !t.by_rook, 0]
    }

    /// Whether `m` gives check directly (the moved piece, or the promoted one, attacks the enemy
    /// king from its destination), given this position's `check_squares`. Discovered checks and
    /// the rook of a castling move are not counted.
    #[inline(always)]
    pub(crate) fn is_direct_check(&self, m: Mv, check_sq: &[u64; 6]) -> bool {
        let role = m.promo().unwrap_or(self.mailbox[m.from()] as usize % 6);
        check_sq[role] & bit(m.to()) != 0
    }

    /// Pieces of the side to move pinned against their own king.
    pub(crate) fn pinned(&self) -> u64 {
        let us = self.stm;
        let them = 1 - us;
        let k = self.king_sq(us);
        let snipers = (rook_attacks(k, 0) & (self.bb(them, ROOK) | self.bb(them, QUEEN)))
            | (bishop_attacks(k, 0) & (self.bb(them, BISHOP) | self.bb(them, QUEEN)));
        let mut pinned = 0;
        let mut s = snipers;
        while s != 0 {
            let sq = pop_lsb(&mut s);
            let b = between(k, sq) & self.occ[2];
            if b.count_ones() == 1 && b & self.occ[us] != 0 {
                pinned |= b;
            }
        }
        pinned
    }

    #[inline(always)]
    pub(crate) fn set_ep_if_capturable(&mut self, ep_sq: usize) {
        // ep is recorded only if a pawn of the (new) side to move could legally capture onto it:
        // a pinned capturer must not expose its king, and the captured pawn leaves the board, so
        // it cannot attack the king after the capture. A hashed ep right with no legal move behind
        // it would split the keys of otherwise identical positions and hide repetitions (#21).
        let stm = self.stm;
        let mut att = PAWN_ATT[1 - stm][ep_sq] & self.bb(stm, PAWN);
        if att == 0 {
            return;
        }
        let k = self.king_sq(stm);
        let enemies = self.occ[1 - stm] ^ bit(ep_sq ^ 8);
        while att != 0 {
            let from = pop_lsb(&mut att);
            let occ = self.occ[2] ^ bit(from) ^ bit(ep_sq) ^ bit(ep_sq ^ 8);
            if self.attackers_to(k, occ) & enemies == 0 {
                self.ep = ep_sq as u8;
                self.h.key ^= ZOB.ep[ep_sq & 7];
                return;
            }
        }
    }

    pub(crate) fn make_move(&mut self, m: Mv) -> UndoInfo {
        let mut undo = UndoInfo {
            captured: NO_PIECE,
            castling: self.castling,
            ep: self.ep,
            halfmoves: self.halfmoves,
            h: self.h,
        };
        let us = self.stm;
        let them = 1 - us;
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        let p = self.mailbox[from] as usize;
        if self.ep != NO_SQ {
            self.h.key ^= ZOB.ep[self.ep as usize & 7];
            self.ep = NO_SQ;
        }
        self.halfmoves += 1;
        if flag == F_EP {
            let cap = them * 6 + PAWN;
            self.remove(cap, to ^ 8);
            undo.captured = cap as u8;
        } else if m.is_capture() {
            let cap = self.mailbox[to] as usize;
            self.remove(cap, to);
            undo.captured = cap as u8;
        }
        if m.is_castle() {
            // Both pieces leave before either lands: in Chess960 the king may land on the
            // rook's square or the rook on the king's.
            let (rf, rt) = self.castle_squares(us, flag);
            let rook = us * 6 + ROOK;
            self.remove(p, from);
            self.remove(rook, rf);
            self.put(p, to);
            self.put(rook, rt);
        } else {
            self.remove(p, from);
            match m.promo() {
                Some(r) => self.put(us * 6 + r, to),
                None => self.put(p, to),
            }
        }
        if p % 6 == PAWN || undo.captured != NO_PIECE {
            self.halfmoves = 0;
        }
        if self.castling != 0 {
            let keep = if self.std_castle { CASTLE_MASK[from] & CASTLE_MASK[to] } else { self.castle_keep(p, from, to) };
            let new_castle = self.castling & keep;
            if new_castle != self.castling {
                self.h.key ^= ZOB.castle[self.castling as usize] ^ ZOB.castle[new_castle as usize];
                self.castling = new_castle;
            }
        }
        self.h.key ^= ZOB.side;
        self.stm = them;
        if us == BLACK {
            self.fullmoves += 1;
        }
        if flag == F_DOUBLE {
            self.set_ep_if_capturable((from + to) / 2);
        }
        undo
    }

    pub(crate) fn unmake_move(&mut self, m: Mv, undo: &UndoInfo) {
        let them = self.stm;
        let us = 1 - them;
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        if m.is_castle() {
            let (rf, rt) = self.castle_squares(us, flag);
            let (king, rook) = (us * 6 + KING, us * 6 + ROOK);
            self.remove(king, to);
            self.remove(rook, rt);
            self.put(king, from);
            self.put(rook, rf);
        } else {
            let moved = self.mailbox[to] as usize;
            self.remove(moved, to);
            if m.promo().is_some() {
                self.put(us * 6 + PAWN, from);
            } else {
                self.put(moved, from);
            }
            if undo.captured != NO_PIECE {
                let sq = if flag == F_EP { to ^ 8 } else { to };
                self.put(undo.captured as usize, sq);
            }
        }
        self.stm = us;
        if us == BLACK {
            self.fullmoves -= 1;
        }
        self.castling = undo.castling;
        self.ep = undo.ep;
        self.halfmoves = undo.halfmoves;
        self.h = undo.h;
    }

    /// Null move; returns the state needed by `unmake_null`.
    pub(crate) fn make_null(&mut self) -> UndoInfo {
        let undo = UndoInfo { captured: NO_PIECE, castling: self.castling, ep: self.ep, halfmoves: self.halfmoves, h: self.h };
        if self.ep != NO_SQ {
            self.h.key ^= ZOB.ep[self.ep as usize & 7];
            self.ep = NO_SQ;
        }
        self.h.key ^= ZOB.side;
        self.stm = 1 - self.stm;
        self.halfmoves += 1;
        undo
    }

    pub(crate) fn unmake_null(&mut self, undo: &UndoInfo) {
        self.stm = 1 - self.stm;
        self.ep = undo.ep;
        self.halfmoves = undo.halfmoves;
        self.h = undo.h;
    }

    // ---------- move generation (pseudo-legal) ----------

    /// Captures (incl. en passant and capture-promotions) plus quiet queen promotions.
    pub(crate) fn gen_noisy(&self, out: &mut MoveBuf) {
        let us = self.stm;
        let them = 1 - us;
        let occ = self.occ[2];
        let enemies = self.occ[them];
        let pawns = self.bb(us, PAWN);
        let (promo_rank, push): (u64, i32) = if us == WHITE { (RANK_8, 8) } else { (RANK_1, -8) };

        let single = (if us == WHITE { pawns << 8 } else { pawns >> 8 }) & !occ;
        let mut qp = single & promo_rank;
        while qp != 0 {
            let to = pop_lsb(&mut qp);
            out.push(Mv::new((to as i32 - push) as usize, to, F_PROMO + 3));
        }
        let (cap_l, cap_r, dl, dr) = if us == WHITE {
            ((pawns & !FILE_A) << 7, (pawns & !FILE_H) << 9, 7, 9)
        } else {
            ((pawns & !FILE_H) >> 7, (pawns & !FILE_A) >> 9, -7, -9)
        };
        for (caps, d) in [(cap_l & enemies, dl), (cap_r & enemies, dr)] {
            let mut c = caps;
            while c != 0 {
                let to = pop_lsb(&mut c);
                let from = (to as i32 - d) as usize;
                if bit(to) & promo_rank != 0 {
                    for k in (0..4).rev() {
                        out.push(Mv::new(from, to, F_PROMO + 4 + k));
                    }
                } else {
                    out.push(Mv::new(from, to, F_CAPTURE));
                }
            }
        }
        if self.ep != NO_SQ {
            let ep = self.ep as usize;
            let mut att = PAWN_ATT[them][ep] & pawns;
            while att != 0 {
                out.push(Mv::new(pop_lsb(&mut att), ep, F_EP));
            }
        }
        for role in KNIGHT..=KING {
            let mut bb = self.bb(us, role);
            while bb != 0 {
                let from = pop_lsb(&mut bb);
                let mut att = piece_attacks(role, us, from, occ) & enemies;
                while att != 0 {
                    out.push(Mv::new(from, pop_lsb(&mut att), F_CAPTURE));
                }
            }
        }
    }

    /// Quiet moves: pushes, quiet under-promotions, piece moves and castling.
    pub(crate) fn gen_quiet(&self, out: &mut MoveBuf) {
        let us = self.stm;
        let occ = self.occ[2];
        let empty = !occ;
        let pawns = self.bb(us, PAWN);
        let (promo_rank, dbl_rank, push): (u64, u64, i32) =
            if us == WHITE { (RANK_8, 0xFF << 16, 8) } else { (RANK_1, 0xFF << 40, -8) };
        let single = (if us == WHITE { pawns << 8 } else { pawns >> 8 }) & empty;
        let mut s = single & !promo_rank;
        while s != 0 {
            let to = pop_lsb(&mut s);
            out.push(Mv::new((to as i32 - push) as usize, to, F_QUIET));
        }
        let mut under = single & promo_rank;
        while under != 0 {
            let to = pop_lsb(&mut under);
            let from = (to as i32 - push) as usize;
            for k in (0..3).rev() {
                out.push(Mv::new(from, to, F_PROMO + k));
            }
        }
        let dbl = single & dbl_rank;
        let mut d = (if us == WHITE { dbl << 8 } else { dbl >> 8 }) & empty;
        while d != 0 {
            let to = pop_lsb(&mut d);
            out.push(Mv::new((to as i32 - 2 * push) as usize, to, F_DOUBLE));
        }
        for role in KNIGHT..=KING {
            let mut bb = self.bb(us, role);
            while bb != 0 {
                let from = pop_lsb(&mut bb);
                let mut att = piece_attacks(role, us, from, occ) & empty;
                while att != 0 {
                    out.push(Mv::new(from, pop_lsb(&mut att), F_QUIET));
                }
            }
        }
        self.gen_castles(out);
    }

    pub(crate) fn gen_castles(&self, out: &mut MoveBuf) {
        if !self.std_castle {
            self.gen_castles_960(out);
            return;
        }
        let us = self.stm;
        let them = 1 - us;
        let (k, kr) = if us == WHITE { (CASTLE_WK, CASTLE_WQ) } else { (CASTLE_BK, CASTLE_BQ) };
        let base = if us == WHITE { 0 } else { 56 };
        let occ = self.occ[2];
        if self.castling & (k | kr) == 0 || self.attacked_by(base + 4, them) {
            return;
        }
        if self.castling & k != 0
            && occ & (bit(base + 5) | bit(base + 6)) == 0
            && !self.attacked_by(base + 5, them)
            && !self.attacked_by(base + 6, them)
        {
            out.push(Mv::new(base + 4, base + 6, F_OO));
        }
        if self.castling & kr != 0
            && occ & (bit(base + 1) | bit(base + 2) | bit(base + 3)) == 0
            && !self.attacked_by(base + 3, them)
            && !self.attacked_by(base + 2, them)
        {
            out.push(Mv::new(base + 4, base + 2, F_OOO));
        }
    }

    /// Castling with general king and rook squares (Chess960 rules): every square the king and
    /// the rook pass or land on is empty apart from the two pieces, no square from the king's
    /// destination back to (not including) its square is attacked, the king is not in check, and
    /// the castling rook does not shield the king along the back rank. Moves are encoded with the
    /// king's destination (g / c file) as `to`, which may equal `from`.
    fn gen_castles_960(&self, out: &mut MoveBuf) {
        let us = self.stm;
        let them = 1 - us;
        if self.castling & (3 << (2 * us)) == 0 {
            return;
        }
        let k = self.king_sq(us);
        if self.attacked_by(k, them) {
            return;
        }
        let base = if us == WHITE { 0 } else { 56 };
        let occ = self.occ[2];
        let sliders = self.bb(them, ROOK) | self.bb(them, QUEEN);
        for (flag, qs) in [(F_OO, false), (F_OOO, true)] {
            if self.castling & (1 << castle_index(us, qs)) == 0 {
                continue;
            }
            let (rf, rt) = self.castle_squares(us, flag);
            let kd = base + if qs { 2 } else { 6 };
            let span = between(k, kd) | bit(kd) | between(rf, rt) | bit(rt);
            if span & occ & !bit(k) & !bit(rf) != 0 {
                continue;
            }
            let mut path = (between(k, kd) | bit(kd)) & !bit(k);
            let mut safe = true;
            while path != 0 {
                if self.attacked_by(pop_lsb(&mut path), them) {
                    safe = false;
                    break;
                }
            }
            if safe && rook_attacks(k, occ ^ bit(rf)) & sliders == 0 {
                out.push(Mv::new(k, kd, flag));
            }
        }
    }

    /// Legality of a pseudo-legal move, given precomputed checkers and pins.
    #[inline(always)]
    pub(crate) fn is_legal(&self, m: Mv, checkers: u64, pinned: u64) -> bool {
        let us = self.stm;
        let (from, to) = (m.from(), m.to());
        let k = self.king_sq(us);
        if m.is_castle() {
            return true; // castling squares were verified during generation
        }
        if from == k {
            return self.attackers_to(to, self.occ[2] ^ bit(from)) & self.occ[1 - us] == 0;
        }
        if m.is_ep() {
            let mut b = *self;
            b.make_move(m);
            return !b.attacked_by(k, 1 - us);
        }
        if checkers != 0 {
            if checkers & (checkers - 1) != 0 {
                return false;
            }
            let c = lsb(checkers);
            if (between(k, c) | bit(c)) & bit(to) == 0 {
                return false;
            }
        }
        pinned & bit(from) == 0 || line(k, from) & bit(to) != 0
    }

    /// Validates a move from the TT / killer tables against the current position.
    pub(crate) fn is_pseudo_legal(&self, m: Mv) -> bool {
        if m.is_none() {
            return false;
        }
        let us = self.stm;
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        if flag == 6 || flag == 7 || (from == to && !m.is_castle()) {
            return false;
        }
        let p = self.mailbox[from];
        if p == NO_PIECE || p as usize / 6 != us {
            return false;
        }
        let role = p as usize % 6;
        let target = self.mailbox[to];
        if m.is_castle() {
            if role != KING {
                return false;
            }
            let mut buf = MoveBuf::new();
            self.gen_castles(&mut buf);
            return buf.as_slice().contains(&m);
        }
        if target != NO_PIECE && (target as usize / 6 == us || target as usize % 6 == KING) {
            return false;
        }
        let capture = m.is_capture();
        if flag == F_EP {
            return role == PAWN && to == self.ep as usize && PAWN_ATT[us][from] & bit(to) != 0;
        }
        if capture != (target != NO_PIECE) {
            return false;
        }
        let last_rank = if us == WHITE { RANK_8 } else { RANK_1 };
        if role == PAWN {
            if (bit(to) & last_rank != 0) != m.promo().is_some() {
                return false;
            }
            let fwd: i32 = if us == WHITE { 8 } else { -8 };
            if capture {
                return PAWN_ATT[us][from] & bit(to) != 0;
            }
            if to as i32 == from as i32 + fwd {
                return flag != F_DOUBLE;
            }
            let start = if us == WHITE { 0xFF00u64 } else { 0xFF << 48 };
            return flag == F_DOUBLE
                && to as i32 == from as i32 + 2 * fwd
                && bit(from) & start != 0
                && self.mailbox[(from as i32 + fwd) as usize] == NO_PIECE;
        }
        if m.promo().is_some() || flag == F_DOUBLE {
            return false;
        }
        piece_attacks(role, us, from, self.occ[2]) & bit(to) != 0
    }

    pub(crate) fn gen_legal(&self) -> MoveBuf {
        let mut pseudo = MoveBuf::new();
        self.gen_noisy(&mut pseudo);
        self.gen_quiet(&mut pseudo);
        let (c, p) = (self.checkers(), self.pinned());
        let mut out = MoveBuf::new();
        for &m in pseudo.as_slice() {
            if self.is_legal(m, c, p) {
                out.push(m);
            }
        }
        out
    }

    pub(crate) fn has_legal_move(&self) -> bool {
        self.gen_legal().len > 0
    }

    pub(crate) fn insufficient_material(&self) -> bool {
        if self.role_bb(PAWN) | self.role_bb(ROOK) | self.role_bb(QUEEN) != 0 {
            return false;
        }
        let minors = self.role_bb(KNIGHT) | self.role_bb(BISHOP);
        if minors.count_ones() <= 1 {
            return true;
        }
        let bishops = self.role_bb(BISHOP);
        self.role_bb(KNIGHT) == 0 && (bishops & LIGHT_SQUARES == 0 || bishops & !LIGHT_SQUARES == 0)
    }

    /// The legal move `s` names in this position's notation (see `move_to_uci`). A castling move
    /// in the other notation (`e1h1` in standard chess, `e1g1` in Chess960) and upper-case
    /// promotion letters are accepted too when nothing else matches, since some GUIs send them.
    pub(crate) fn parse_uci(&self, s: &str) -> Option<Mv> {
        let moves = self.gen_legal();
        let moves = moves.as_slice();
        moves.iter().copied().find(|&m| self.move_to_uci(m) == s).or_else(|| {
            let s = s.to_ascii_lowercase();
            moves.iter().copied().find(|&m| {
                if m.is_castle() {
                    let (rf, _) = self.castle_squares(self.stm, m.flag());
                    s == m.to_uci() || s == format!("{}{}", sq_name(m.from()), sq_name(rf))
                } else {
                    s == m.to_uci()
                }
            })
        })
    }

    /// UCI notation of `m` in this position: castling as king-takes-rook (`e1h1`) when
    /// `chess960` is set, king destination (`e1g1`) otherwise.
    pub(crate) fn move_to_uci(&self, m: Mv) -> String {
        if self.chess960 && m.is_castle() {
            let (rf, _) = self.castle_squares(self.stm, m.flag());
            return format!("{}{}", sq_name(m.from()), sq_name(rf));
        }
        m.to_uci()
    }

    /// UCI notation of a line played from this position (stops at the first illegal move).
    pub(crate) fn line_to_uci(&self, line: &[Mv]) -> Vec<String> {
        let mut b = *self;
        let mut out = Vec::with_capacity(line.len());
        for &m in line {
            if !b.is_pseudo_legal(m) {
                break;
            }
            out.push(b.move_to_uci(m));
            b.make_move(m);
        }
        out
    }

    pub(crate) fn perft(&mut self, depth: u32) -> u64 {
        let moves = self.gen_legal();
        if depth <= 1 {
            return if depth == 0 { 1 } else { moves.len as u64 };
        }
        let mut n = 0;
        for &m in moves.as_slice() {
            let undo = self.make_move(m);
            n += self.perft(depth - 1);
            self.unmake_move(m, &undo);
        }
        n
    }

    // ---------- FEN ----------

    pub(crate) fn from_fen(fen: &str) -> Option<Board> {
        let mut parts = fen.split_whitespace();
        let placement = parts.next()?;
        let mut b = Board::empty();
        let (mut file, mut rank) = (0i32, 7i32);
        for c in placement.chars() {
            match c {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => file += c as i32 - '0' as i32,
                _ => {
                    let role = match c.to_ascii_lowercase() {
                        'p' => PAWN,
                        'n' => KNIGHT,
                        'b' => BISHOP,
                        'r' => ROOK,
                        'q' => QUEEN,
                        'k' => KING,
                        _ => return None,
                    };
                    let color = if c.is_ascii_uppercase() { WHITE } else { BLACK };
                    if !(0..8).contains(&file) || !(0..8).contains(&rank) {
                        return None;
                    }
                    b.put(color * 6 + role, (rank * 8 + file) as usize);
                    file += 1;
                }
            }
        }
        if b.bb(WHITE, KING).count_ones() != 1 || b.bb(BLACK, KING).count_ones() != 1 {
            return None;
        }
        b.stm = match parts.next().unwrap_or("w") {
            "w" => WHITE,
            "b" => BLACK,
            _ => return None,
        };
        // Castling: KQkq (X-FEN: the outermost rook on that side of the king) or Shredder /
        // X-FEN file letters (A-H white, a-h black). A right needs the king on its back rank
        // and a rook of its colour on the named square.
        let castle = parts.next().unwrap_or("-");
        let mut c = 0u8;
        for ch in castle.chars() {
            if !matches!(ch.to_ascii_uppercase(), 'K' | 'Q' | 'A'..='H') {
                continue;
            }
            let color = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
            let base = if color == WHITE { 0 } else { 56 };
            let back = 0xFFu64 << base;
            let k = b.king_sq(color);
            if bit(k) & back == 0 {
                continue;
            }
            let rooks = b.bb(color, ROOK) & back;
            let kf = k & 7;
            let below = back & (bit(k) - 1);
            let above = back & !(below | bit(k));
            let rook = match ch.to_ascii_uppercase() {
                'K' => (rooks & above != 0).then(|| msb(rooks & above)),
                'Q' => (rooks & below != 0).then(|| lsb(rooks & below)),
                f @ 'A'..='H' => {
                    let sq = base + (f as u8 - b'A') as usize;
                    (rooks & bit(sq) != 0 && sq & 7 != kf).then_some(sq)
                }
                _ => None,
            };
            if let Some(r) = rook {
                let i = castle_index(color, r & 7 < kf);
                c |= 1 << i;
                b.castle_rooks[i] = r as u8;
            }
        }
        b.castling = c;
        // Standard squares: e-file kings, rooks on the a / h files (the 6.4 fast paths).
        const STD_ROOK: [u8; 4] = [7, 0, 63, 56];
        b.std_castle = (0..4).all(|i| c & (1 << i) == 0 || (b.castle_rooks[i] == STD_ROOK[i] && b.king_sq(i / 2) == if i < 2 { 4 } else { 60 }));
        b.h.key ^= ZOB.castle[c as usize];
        if let Some(ep) = parts.next() {
            let eb = ep.as_bytes();
            if eb.len() == 2 && (b'a'..=b'h').contains(&eb[0]) && (eb[1] == b'3' || eb[1] == b'6') {
                b.set_ep_if_capturable(((eb[1] - b'1') * 8 + (eb[0] - b'a')) as usize);
            }
        }
        b.halfmoves = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        b.fullmoves = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
        if b.stm == BLACK {
            b.h.key ^= ZOB.side;
        }
        // The side not to move must not be in check.
        if b.attacked_by(b.king_sq(1 - b.stm), b.stm) {
            return None;
        }
        Some(b)
    }

    pub(crate) fn to_fen(self) -> String {
        let mut s = String::with_capacity(90);
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let p = self.mailbox[rank * 8 + file];
                if p == NO_PIECE {
                    empty += 1;
                    continue;
                }
                if empty > 0 {
                    s.push((b'0' + empty) as char);
                    empty = 0;
                }
                let c = b"PNBRQKpnbrqk"[p as usize] as char;
                s.push(c);
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push_str(if self.stm == WHITE { " w " } else { " b " });
        if self.castling == 0 {
            s.push('-');
        }
        // KQkq for standard squares outside Chess960 mode, otherwise Shredder file letters.
        let shredder = self.chess960 || !self.std_castle;
        for (i, ch) in ['K', 'Q', 'k', 'q'].into_iter().enumerate() {
            if self.castling & (1 << i) != 0 {
                if shredder {
                    let f = (b'a' + (self.castle_rooks[i] & 7)) as char;
                    s.push(if i < 2 { f.to_ascii_uppercase() } else { f });
                } else {
                    s.push(ch);
                }
            }
        }
        if self.ep == NO_SQ {
            s.push_str(" -");
        } else {
            let e = self.ep as usize;
            s.push(' ');
            s.push((b'a' + (e % 8) as u8) as char);
            s.push((b'1' + (e / 8) as u8) as char);
        }
        s.push_str(&format!(" {} {}", self.halfmoves, self.fullmoves));
        s
    }

    pub(crate) fn to_chess(self) -> Option<Chess> {
        parse_chess(&self.to_fen())
    }
}

/// Validates a FEN with shakmaty, then builds the internal board from it.
pub(crate) fn board_from_fen_checked(fen: &str) -> Option<Board> {
    parse_chess(fen)?;
    Board::from_fen(fen)
}

// ==========================================
// STATIC EXCHANGE EVALUATION
// ==========================================

pub(crate) const SEE_VALUE: [i32; 6] = [100, 300, 300, 500, 900, 20_000];
pub(crate) const ORDER_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 0];

impl Board {
    #[inline(always)]
    pub(crate) fn captured_role(&self, m: Mv) -> Option<usize> {
        if m.is_ep() {
            Some(PAWN)
        } else if m.is_capture() {
            Some(self.mailbox[m.to()] as usize % 6)
        } else {
            None
        }
    }

    /// True if the exchange started by `m` nets at least `threshold` centipawns.
    pub(crate) fn see_ge(&self, m: Mv, threshold: i32) -> bool {
        if m.is_castle() {
            return threshold <= 0;
        }
        let (from, to) = (m.from(), m.to());
        let mut gain = self.captured_role(m).map_or(0, |r| SEE_VALUE[r]);
        if let Some(p) = m.promo() {
            gain += SEE_VALUE[p] - SEE_VALUE[PAWN];
        }
        gain -= threshold;
        if gain < 0 {
            return false;
        }
        let mover = m.promo().unwrap_or(self.mailbox[from] as usize % 6);
        gain -= SEE_VALUE[mover];
        if gain >= 0 {
            return true;
        }
        let mut occ = self.occ[2] ^ bit(from) ^ bit(to);
        if m.is_ep() {
            occ ^= bit(to ^ 8);
        }
        let bishops = self.role_bb(BISHOP) | self.role_bb(QUEEN);
        let rooks = self.role_bb(ROOK) | self.role_bb(QUEEN);
        let mut attackers = self.attackers_to(to, occ) & occ;
        let mut side = 1 - self.stm;
        loop {
            let mine = attackers & self.occ[side];
            if mine == 0 {
                break;
            }
            let mut role = PAWN;
            while role <= KING && mine & self.bb(side, role) == 0 {
                role += 1;
            }
            let sq = lsb(mine & self.bb(side, role));
            occ ^= bit(sq);
            if matches!(role, PAWN | BISHOP | QUEEN) {
                attackers |= bishop_attacks(to, occ) & bishops;
            }
            if matches!(role, ROOK | QUEEN) {
                attackers |= rook_attacks(to, occ) & rooks;
            }
            attackers &= occ;
            side = 1 - side;
            gain = -gain - 1 - SEE_VALUE[role];
            if gain >= 0 {
                if role == KING && attackers & self.occ[side] != 0 {
                    side = 1 - side;
                }
                break;
            }
        }
        side != self.stm
    }

    #[inline(always)]
    pub(crate) fn has_non_pawn_material(&self, color: usize) -> bool {
        self.occ[color] & !(self.bb(color, PAWN) | self.bb(color, KING)) != 0
    }
}

// ==========================================
// CUCKOO TABLES (upcoming-repetition detection)
// ==========================================
//
// Every reversible non-pawn move (piece, s1 <-> s2 with s1 < s2 on an empty board) keyed by
// its Zobrist delta `piece[s1] ^ piece[s2] ^ side`, stored with two-choice cuckoo hashing.
// `SearchContext::has_game_cycle` looks up the key difference between the current position
// and an earlier one to find a single move that would repeat it (Stockfish's has_game_cycle).

pub(crate) const CUCKOO_SIZE: usize = 8192;
/// Reversible non-pawn moves on an empty board, both colours (a known constant).
pub(crate) const CUCKOO_MOVES: usize = 3668;

#[inline(always)]
pub(crate) fn cuckoo_h1(key: u64) -> usize {
    (key & 0x1FFF) as usize
}
#[inline(always)]
pub(crate) fn cuckoo_h2(key: u64) -> usize {
    ((key >> 16) & 0x1FFF) as usize
}

pub(crate) struct Cuckoo {
    pub(crate) keys: Box<[u64; CUCKOO_SIZE]>,
    pub(crate) moves: Box<[Option<(u8, u8)>; CUCKOO_SIZE]>,
}

impl Cuckoo {
    // The piece and square indices also feed the attack test and the stored move.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn build() -> Self {
        let mut keys: Box<[u64; CUCKOO_SIZE]> = heap_array(0);
        let mut moves: Box<[Option<(u8, u8)>; CUCKOO_SIZE]> = heap_array(None);
        let mut count = 0;
        for p in 0..12 {
            let role = p % 6;
            if role == PAWN {
                continue;
            }
            for s1 in 0..64 {
                for s2 in s1 + 1..64 {
                    if piece_attacks(role, p / 6, s1, 0) & bit(s2) == 0 {
                        continue;
                    }
                    let mut key = ZOB.piece[p][s1] ^ ZOB.piece[p][s2] ^ ZOB.side;
                    let mut mv = Some((s1 as u8, s2 as u8));
                    let mut i = cuckoo_h1(key);
                    let mut kicks = 0;
                    loop {
                        std::mem::swap(&mut keys[i], &mut key);
                        std::mem::swap(&mut moves[i], &mut mv);
                        if mv.is_none() {
                            break;
                        }
                        kicks += 1;
                        assert!(kicks < 100_000, "cuckoo table insertion cycles");
                        i = if i == cuckoo_h1(key) { cuckoo_h2(key) } else { cuckoo_h1(key) };
                    }
                    count += 1;
                }
            }
        }
        assert_eq!(count, CUCKOO_MOVES, "reversible move count");
        Self { keys, moves }
    }

    /// The (s1, s2) square pair of the reversible move whose Zobrist delta is `key`.
    #[inline(always)]
    pub(crate) fn lookup(&self, key: u64) -> Option<(usize, usize)> {
        let i = cuckoo_h1(key);
        let j = if self.keys[i] == key {
            i
        } else {
            let j = cuckoo_h2(key);
            if self.keys[j] != key {
                return None;
            }
            j
        };
        self.moves[j].map(|(a, b)| (a as usize, b as usize))
    }
}

pub(crate) static CUCKOO: LazyLock<Cuckoo> = LazyLock::new(Cuckoo::build);
