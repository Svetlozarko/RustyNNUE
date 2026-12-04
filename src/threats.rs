//! Threat inputs and pawn-pair inputs: compact feature indexing (const-generated tables), full
//! enumeration from a board, and exact incremental move deltas for the lazy accumulator replay.
//!
//! # Orientation and classes
//! Both feature sets use the HalfKA frame of a perspective: squares are rank-flipped for Black
//! (`sq ^ 56`) and file-mirrored (`sq ^ 7`) when the perspective's king stands on files e-h.
//! A piece's class is `rel_colour * 6 + role` with `rel_colour` 0 for the perspective's own
//! pieces and 1 for the opponent's (the same split as HalfKA's `+ 384`). In that frame own
//! pawns always attack "up" and enemy pawns "down".
//!
//! # Threat features
//! One feature per (attacker class, attacker square a, target class, target square t) where the
//! attacker attacks the occupied square t (sliders stop at the first blocker, so a slider has
//! at most one target per direction). Index =
//! `THREAT_BASE[att][a][tgt] + popcount(mask & (bit(t) - 1))`, where `mask` is the attacker's
//! empty-board attack set restricted by the slot rule below. Slots are laid out in nested order
//! attacker class, attacker square, target class; inside a slot targets ascend by square.
//! Slot rules (pairs that never occur or are redundant are not indexed):
//! * kings of the attacker's own colour are never targets (a piece cannot capture its own king,
//!   and a king never attacks itself);
//! * king -> king never occurs;
//! * same role, opposite colours, role P/N/B/R/Q: attacks are symmetric (if X attacks Y then Y
//!   attacks X), so only "own attacks enemy" is indexed and "enemy attacks own" is dropped;
//! * same role, same colour, role N/B/R/Q: also symmetric, only `a < t` (oriented) is indexed;
//! * pawn targets only on oriented ranks 2-7, pawn attackers only on ranks 2-7.
//!
//! # Pawn-pair features
//! One feature per pair of pawns on the same file or on adjacent files. With A the lower pawn
//! (same file) or the pawn on the lower file (adjacent files) and B the other, index =
//! `((colA * 2 + colB) * 48 + (rank(A) - 1) * 8 + file(A)) * 16 + slot`, with slots 0..=4 for
//! same-file rank offsets 1..=5 and slots 5..=15 for adjacent-file rank offsets -5..=5
//! (ranks counted from 0 in the oriented frame).
//!
//! # Incremental updates
//! A move is a sequence of single-square changes (remove the mover, remove / replace a
//! captured piece, add the mover or promoted piece, castling rook). For a change of piece p on
//! square s, computed on the board where p is present: the pairs "p attacks X", "X attacks p"
//! and, for every slider X attacking s, "X attacks the first piece beyond s" (which exists only
//! while s is empty) change. Applying the changes in sequence on a scratch copy of the board
//! before the move makes every step exact, so the summed delta equals the difference of the
//! full feature sets (tested against brute-force recomputation, null moves included).

use crate::*;

/// Relative class of `p12` for `persp`: 0..6 own P..K, 6..12 enemy P..K.
#[inline(always)]
pub(crate) fn rel_class(p12: usize, persp: usize) -> usize {
    usize::from(p12 / 6 != persp) * 6 + p12 % 6
}

/// XOR applied to squares for `persp` with the given mirror state.
#[inline(always)]
pub(crate) fn orient_xor(persp: usize, mirror: bool) -> usize {
    (if persp == BLACK { 56 } else { 0 }) ^ (if mirror { 7 } else { 0 })
}

/// The perspective's king stands on files e-h, so its features are mirrored.
#[inline(always)]
pub(crate) fn persp_mirror(king_sq: usize) -> bool {
    king_sq & 7 >= 4
}

pub(crate) const PAWN_RANKS: u64 = 0x00FF_FFFF_FFFF_FF00;

const fn slider_empty(sq: usize, dirs: [usize; 4]) -> u64 {
    let rays = gen_rays();
    rays[dirs[0]][sq] | rays[dirs[1]][sq] | rays[dirs[2]][sq] | rays[dirs[3]][sq]
}

/// Empty-board attack sets per relative class in the oriented frame (own pawns attack up).
const fn gen_th_att() -> [[u64; 64]; 12] {
    let up = gen_leaper(&[(-1, 1), (1, 1)]);
    let down = gen_leaper(&[(-1, -1), (1, -1)]);
    let knight = gen_leaper(&[(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]);
    let king = gen_leaper(&[(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]);
    let mut t = [[0u64; 64]; 12];
    let mut sq = 0;
    while sq < 64 {
        let pawn_ok = sq >= 8 && sq < 56;
        let mut c = 0;
        while c < 2 {
            let o = c * 6;
            t[o][sq] = if !pawn_ok { 0 } else if c == 0 { up[sq] } else { down[sq] };
            t[o + 1][sq] = knight[sq];
            t[o + 2][sq] = slider_empty(sq, [2, 3, 6, 7]);
            t[o + 3][sq] = slider_empty(sq, [0, 1, 4, 5]);
            t[o + 4][sq] = slider_empty(sq, [2, 3, 6, 7]) | slider_empty(sq, [0, 1, 4, 5]);
            t[o + 5][sq] = king[sq];
            c += 1;
        }
        sq += 1;
    }
    t
}

pub(crate) static TH_ATT: [[u64; 64]; 12] = gen_th_att();

/// Threat-set reductions (architecture option `tdrop=`, header word 15 bits 8..11): each set
/// bit removes one category of threat features from the network. 0 is the full 6.4 set.
pub(crate) const TDROP_KING_TARGETS: u8 = 1;
pub(crate) const TDROP_KING_ATTACKERS: u8 = 2;
pub(crate) const TDROP_PAWN_PAWN: u8 = 4;
pub(crate) const TDROP_DEFENCES: u8 = 8;
pub(crate) const TDROP_MASK: u8 = 15;
/// Option names: `kt` threats onto kings (never active in an evaluated position, see
/// `FeatureScope`), `ka` the king as attacker, `pp` pawn attacks pawn, `def` same-colour pairs
/// (a piece defending its own piece).
pub(crate) const TDROP_NAMES: [(&str, u8); 4] = [("kt", TDROP_KING_TARGETS), ("ka", TDROP_KING_ATTACKERS), ("pp", TDROP_PAWN_PAWN), ("def", TDROP_DEFENCES)];

/// `kt,pp`-style name of a reduction mask ("full" for 0).
pub(crate) fn tdrop_name(drop: u8) -> String {
    if drop == 0 {
        return "full".to_string();
    }
    TDROP_NAMES.iter().filter(|(_, b)| drop & b != 0).map(|(n, _)| *n).collect::<Vec<_>>().join(",")
}

/// Parses `full`, `none`, `all` or a comma list of `kt`, `ka`, `pp`, `def`.
pub(crate) fn parse_tdrop(v: &str) -> Result<u8, String> {
    match v {
        "full" | "none" | "0" => return Ok(0),
        "all" => return Ok(TDROP_MASK),
        _ => {}
    }
    let mut m = 0;
    for part in v.split(',').filter(|p| !p.is_empty()) {
        let (_, b) = TDROP_NAMES.iter().find(|(n, _)| *n == part).ok_or_else(|| format!("unknown tdrop category '{}' (use kt, ka, pp, def, full or all)", part))?;
        m |= b;
    }
    Ok(m)
}

/// Slot rule for (attacker class, target class) under reduction mask `drop`: 0 excluded, 1 every
/// target, 2 pawn targets (ranks 2-7), 3 symmetric same-colour pair (targets above the attacker
/// only).
const fn th_kind(att: usize, tgt: usize, drop: u8) -> u8 {
    let (ac, ar, tc, tr) = (att / 6, att % 6, tgt / 6, tgt % 6);
    if tr == KING && tc == ac {
        return 0;
    }
    if ar == KING && tr == KING {
        return 0;
    }
    if ar == tr && ar <= QUEEN && ac == 1 && tc == 0 {
        return 0;
    }
    if (drop & TDROP_KING_TARGETS != 0 && tr == KING)
        || (drop & TDROP_KING_ATTACKERS != 0 && ar == KING)
        || (drop & TDROP_PAWN_PAWN != 0 && ar == PAWN && tr == PAWN)
        || (drop & TDROP_DEFENCES != 0 && ac == tc)
    {
        return 0;
    }
    if ar == tr && ar >= KNIGHT && ar <= QUEEN && ac == tc {
        return 3;
    }
    if tr == PAWN {
        return 2;
    }
    1
}

const fn gen_th_kind(drop: u8) -> [[u8; 12]; 12] {
    let mut k = [[0u8; 12]; 12];
    let mut a = 0;
    while a < 12 {
        let mut t = 0;
        while t < 12 {
            k[a][t] = th_kind(a, t, drop);
            t += 1;
        }
        a += 1;
    }
    k
}

#[inline(always)]
pub(crate) const fn th_mask(kind: u8, att_set: u64, a: usize) -> u64 {
    match kind {
        1 => att_set,
        2 => att_set & PAWN_RANKS,
        3 => att_set & if a == 63 { 0 } else { !0u64 << (a + 1) },
        _ => 0,
    }
}

const fn gen_th_base(drop: u8) -> ([[[u32; 12]; 64]; 12], usize) {
    let att_sets = gen_th_att();
    let mut base = [[[u32::MAX; 12]; 64]; 12];
    let mut n = 0usize;
    let mut att = 0;
    while att < 12 {
        let mut a = 0;
        while a < 64 {
            let mut tgt = 0;
            while tgt < 12 {
                let kind = th_kind(att, tgt, drop);
                let m = th_mask(kind, att_sets[att][a], a);
                if kind != 0 && m != 0 {
                    base[att][a][tgt] = n as u32;
                    n += m.count_ones() as usize;
                }
                tgt += 1;
            }
            a += 1;
        }
        att += 1;
    }
    (base, n)
}

/// Number of threat features of the full set (computed at compile time from the slot rules).
pub(crate) const THREAT_FEATURES: usize = gen_th_base(0).1;
// Full-set networks (6.4 files) keep their exact indexing.
const _: () = assert!(THREAT_FEATURES == 71_898, "the full threat set is the 6.4 layout");
/// Training-only factor rows of the threat block: one per (attacker class, target class).
pub(crate) const THREAT_FACTORS: usize = 144;
/// Version of the threat indexing written into the network header (low byte of word 15).
pub(crate) const THREAT_LAYOUT: u32 = 1;

/// The compact threat index of one reduction mask: slot bases, slot rules, feature count and the
/// factor row of every feature. Built once per mask on first use (`threat_table`); the indexing
/// rule is the one documented at the top of this module, restricted to the kept slots.
pub(crate) struct ThreatTable {
    pub(crate) drop: u8,
    pub(crate) kind: [[u8; 12]; 12],
    pub(crate) base: Box<[[[u32; 12]; 64]; 12]>,
    pub(crate) features: usize,
    pub(crate) factor_of: Vec<u8>,
}

impl ThreatTable {
    fn build(drop: u8) -> Self {
        let (base, features) = gen_th_base(drop);
        let kind = gen_th_kind(drop);
        let mut factor_of = vec![0u8; features];
        for att in 0..12 {
            for a in 0..64 {
                for tgt in 0..12 {
                    let b = base[att][a][tgt];
                    if b == u32::MAX {
                        continue;
                    }
                    let n = th_mask(kind[att][tgt], TH_ATT[att][a], a).count_ones() as usize;
                    for f in &mut factor_of[b as usize..b as usize + n] {
                        *f = (att * 12 + tgt) as u8;
                    }
                }
            }
        }
        Self { drop, kind, base: Box::new(base), features, factor_of }
    }
}

static THREAT_TABLES: [OnceLock<ThreatTable>; TDROP_MASK as usize + 1] = [const { OnceLock::new() }; TDROP_MASK as usize + 1];

/// The threat index of reduction mask `drop` (bits above TDROP_MASK are ignored).
pub(crate) fn threat_table(drop: u8) -> &'static ThreatTable {
    let d = drop & TDROP_MASK;
    THREAT_TABLES[usize::from(d)].get_or_init(|| ThreatTable::build(d))
}

/// Whether reduction mask `drop` keeps the relation "piece `p1` attacks piece `p2`" (the
/// perspective-independent part of the slot rules; perspective-dependent symmetric exclusions
/// are applied by the index).
#[inline(always)]
pub(crate) fn tdrop_keeps(drop: u8, p1: u8, p2: u8) -> bool {
    let (r1, r2) = (p1 % 6, p2 % 6);
    !((drop & TDROP_KING_TARGETS != 0 && r2 == KING as u8)
        || (drop & TDROP_KING_ATTACKERS != 0 && r1 == KING as u8)
        || (drop & TDROP_PAWN_PAWN != 0 && r1 == PAWN as u8 && r2 == PAWN as u8)
        || (drop & TDROP_DEFENCES != 0 && p1 / 6 == p2 / 6))
}

pub(crate) const PAWN_FEATURES: usize = 4 * 48 * 16;
pub(crate) const PAWN_FACTORS: usize = 4 * 16;

/// Upper bounds on active features per perspective (accumulator overflow proofs and buffers):
/// at most 32 pieces with at most 8 occupied targets each; at most C(16, 2) pawn pairs.
pub(crate) const MAX_THREATS: usize = 256;
pub(crate) const MAX_PAWN_PAIRS: usize = 120;
pub(crate) const MAX_X_FEATURES: usize = MAX_THREATS + MAX_PAWN_PAIRS;

/// Threat feature index from oriented squares and relative classes in table `tt`.
#[inline(always)]
pub(crate) fn threat_feature(tt: &ThreatTable, att: usize, a: usize, tgt: usize, t: usize) -> Option<usize> {
    let base = tt.base[att][a][tgt];
    if base == u32::MAX {
        return None;
    }
    let mask = th_mask(tt.kind[att][tgt], TH_ATT[att][a], a);
    let bt = bit(t);
    (mask & bt != 0).then(|| base as usize + (mask & (bt - 1)).count_ones() as usize)
}

/// Pawn-pair feature from oriented squares and relative colours (0 own, 1 enemy). Pairs on
/// files more than one apart have no feature.
#[inline(always)]
pub(crate) fn pawn_feature(ca: usize, a: usize, cb: usize, b: usize) -> Option<usize> {
    let (fa, ra, fb, rb) = (a & 7, a >> 3, b & 7, b >> 3);
    // A is the lower pawn on a shared file, else the pawn on the lower file.
    let (c1, f1, r1, c2, r2, same) = if fa == fb {
        if ra < rb { (ca, fa, ra, cb, rb, true) } else { (cb, fb, rb, ca, ra, true) }
    } else if fa + 1 == fb {
        (ca, fa, ra, cb, rb, false)
    } else if fb + 1 == fa {
        (cb, fb, rb, ca, ra, false)
    } else {
        return None;
    };
    let dr = r2 as i32 - r1 as i32;
    let slot = if same { dr - 1 } else { dr + 10 };
    if !(1..=6).contains(&r1) || !(0..16).contains(&slot) {
        return None; // pawns never stand on the first or last rank
    }
    Some(((c1 * 2 + c2) * 48 + (r1 - 1) * 8 + f1) * 16 + slot as usize)
}

#[inline(always)]
pub(crate) fn pawn_factor(f: usize) -> usize {
    (f / (48 * 16)) * 16 + f % 16
}

// ---------------------------------------------------------------------------------------
// Pair lists (perspective independent) and per-perspective feature mapping
// ---------------------------------------------------------------------------------------

/// A changed relation: sign, kind (threat / pawn pair), the two pieces and their squares.
/// Packed as sign(1) | kind(1) | p1(4) | s1(6) | p2(4) | s2(6).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Pair(pub(crate) u32);

impl Pair {
    #[inline(always)]
    pub(crate) fn new(add: bool, pawn: bool, p1: u8, s1: usize, p2: u8, s2: usize) -> Self {
        Pair(u32::from(add) << 21 | u32::from(pawn) << 20 | u32::from(p1) << 16 | (s1 as u32) << 10 | u32::from(p2) << 6 | s2 as u32)
    }
    #[inline(always)]
    pub(crate) fn add(self) -> bool {
        self.0 >> 21 & 1 != 0
    }
    #[inline(always)]
    pub(crate) fn pawn(self) -> bool {
        self.0 >> 20 & 1 != 0
    }
    #[inline(always)]
    pub(crate) fn parts(self) -> (usize, usize, usize, usize) {
        ((self.0 >> 16 & 15) as usize, (self.0 >> 10 & 63) as usize, (self.0 >> 6 & 15) as usize, (self.0 & 63) as usize)
    }
}

pub(crate) const MAX_DELTA_PAIRS: usize = 512;

/// The changed relations of one move.
pub(crate) struct PairDelta {
    pub(crate) pairs: [Pair; MAX_DELTA_PAIRS],
    pub(crate) n: usize,
}

impl PairDelta {
    pub(crate) fn new() -> Self {
        Self { pairs: [Pair(0); MAX_DELTA_PAIRS], n: 0 }
    }
    #[inline(always)]
    fn push(&mut self, p: Pair) {
        debug_assert!(self.n < MAX_DELTA_PAIRS);
        if self.n < MAX_DELTA_PAIRS {
            self.pairs[self.n] = p;
            self.n += 1;
        }
    }
}

/// Which extra feature blocks a network has (threats with their reduction mask, pawn pairs),
/// and where pawn features start.
#[derive(Clone, Copy)]
pub(crate) struct ExtraLayout {
    pub(crate) threats: bool,
    pub(crate) pawns: bool,
    /// The threat index (reduction mask `tt.drop`).
    pub(crate) tt: &'static ThreatTable,
}

impl PartialEq for ExtraLayout {
    fn eq(&self, o: &Self) -> bool {
        (self.threats, self.pawns, self.tt.drop) == (o.threats, o.pawns, o.tt.drop)
    }
}

impl std::fmt::Debug for ExtraLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ExtraLayout {{ threats: {}, pawns: {}, tdrop: {} }}", self.threats, self.pawns, tdrop_name(self.tt.drop))
    }
}

impl ExtraLayout {
    pub(crate) fn new(threats: bool, pawns: bool, drop: u8) -> Self {
        Self { threats, pawns, tt: threat_table(drop) }
    }
    /// Threat features of this layout (0 without the threat block).
    #[inline(always)]
    pub(crate) fn threat_features(self) -> usize {
        if self.threats { self.tt.features } else { 0 }
    }
    #[inline(always)]
    pub(crate) fn pawn_base(self) -> usize {
        self.threat_features()
    }
    pub(crate) fn features(self) -> usize {
        self.pawn_base() + if self.pawns { PAWN_FEATURES } else { 0 }
    }
    pub(crate) fn factors(self) -> usize {
        (if self.threats { THREAT_FACTORS } else { 0 }) + if self.pawns { PAWN_FACTORS } else { 0 }
    }
    pub(crate) fn any(self) -> bool {
        self.threats || self.pawns
    }
    /// Training factor row of extra feature `f` (in the combined extra index space).
    #[inline(always)]
    pub(crate) fn factor_row(self, f: usize) -> usize {
        let n = self.features();
        if self.threats && f < self.tt.features {
            n + usize::from(self.tt.factor_of[f])
        } else {
            n + if self.threats { THREAT_FACTORS } else { 0 } + pawn_factor(f - self.pawn_base())
        }
    }

    /// Combined extra-feature index of a pair for `persp` (None when the pair is not indexed).
    #[inline(always)]
    pub(crate) fn index(self, pair: Pair, persp: usize, xor: usize) -> Option<usize> {
        let (p1, s1, p2, s2) = pair.parts();
        if pair.pawn() {
            pawn_feature(usize::from(p1 / 6 != persp), s1 ^ xor, usize::from(p2 / 6 != persp), s2 ^ xor).map(|f| f + self.pawn_base())
        } else {
            threat_feature(self.tt, rel_class(p1, persp), s1 ^ xor, rel_class(p2, persp), s2 ^ xor)
        }
    }
}

/// Which threat features a feature list holds.
///
/// `Full` is every feature of the network (the trainer, `refresh_from_board` for the `eval`
/// command). `Search` leaves out threats onto kings: no evaluated position has one active (the
/// search never evaluates a position in check, and the king of the side that just moved is never
/// attacked in a legal position), so the incremental search accumulators skip them without
/// changing a single evaluation. Both scopes agree on every position that is not in check.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FeatureScope {
    Full,
    Search,
}

/// Every active extra feature of `b` for `persp` in `scope`; returns the count
/// (<= MAX_X_FEATURES).
pub(crate) fn extra_features(b: &Board, persp: usize, layout: ExtraLayout, scope: FeatureScope, out: &mut [u32; MAX_X_FEATURES]) -> usize {
    let xor = orient_xor(persp, persp_mirror(b.king_sq(persp)));
    let mut n = 0;
    let occ = b.occ[2];
    if layout.threats {
        let target_mask = if scope == FeatureScope::Search { occ & !b.role_bb(KING) } else { occ };
        let mut pieces = occ;
        while pieces != 0 {
            let a = pop_lsb(&mut pieces);
            let pa = b.mailbox[a] as usize;
            let att = rel_class(pa, persp);
            let mut targets = piece_attacks(pa % 6, pa / 6, a, occ) & target_mask;
            while targets != 0 {
                let t = pop_lsb(&mut targets);
                if let Some(f) = threat_feature(layout.tt, att, a ^ xor, rel_class(b.mailbox[t] as usize, persp), t ^ xor) {
                    out[n] = f as u32;
                    n += 1;
                }
            }
        }
    }
    if layout.pawns {
        let pawns = b.role_bb(PAWN);
        let mut ps = pawns;
        while ps != 0 {
            let a = pop_lsb(&mut ps);
            // Each pair once: partners on the same file above, or on the file to the right.
            let f = a & 7;
            let mut partners = pawns & ((FILE_MASKS[f] & if a >= 56 { 0 } else { !0u64 << (a + 1) }) | if f < 7 { FILE_MASKS[f + 1] } else { 0 });
            while partners != 0 {
                let b2 = pop_lsb(&mut partners);
                let (ca, cb) = (usize::from(b.mailbox[a] as usize / 6 != persp), usize::from(b.mailbox[b2] as usize / 6 != persp));
                if let Some(f) = pawn_feature(ca, a ^ xor, cb, b2 ^ xor) {
                    out[n] = (f + layout.pawn_base()) as u32;
                    n += 1;
                }
            }
        }
    }
    n
}

// ---------------------------------------------------------------------------------------
// Move deltas
// ---------------------------------------------------------------------------------------

/// Pushes the threat pair "p1 on s1 attacks p2 on s2" unless reduction mask `drop` removes it.
#[inline(always)]
fn push_threat(out: &mut PairDelta, drop: u8, add: bool, p1: u8, s1: usize, p2: u8, s2: usize) {
    if drop == 0 || tdrop_keeps(drop, p1, p2) {
        out.push(Pair::new(add, false, p1, s1, p2, s2));
    }
}

/// Threat pairs gained (`add`) or lost when piece `p` appears on / disappears from `sq`;
/// `b` must hold `p` on `sq`. Pairs onto a king are not generated (`FeatureScope::Search`), nor
/// pairs that reduction mask `drop` removes.
#[inline]
fn threat_step(b: &Board, p: u8, sq: usize, add: bool, drop: u8, out: &mut PairDelta) {
    let occ = b.occ[2];
    let kings = b.role_bb(KING);
    let (role, color) = (p as usize % 6, p as usize / 6);
    let mut targets = piece_attacks(role, color, sq, occ) & occ & !kings;
    while targets != 0 {
        let t = pop_lsb(&mut targets);
        push_threat(out, drop, add, p, sq, b.mailbox[t], t);
    }
    let attackers = b.attackers_to(sq, occ) & occ & !bit(sq);
    let diag = bishop_attacks(sq, occ);
    let orth = rook_attacks(sq, occ);
    let sliders = attackers & ((diag & (b.role_bb(BISHOP) | b.role_bb(QUEEN))) | (orth & (b.role_bb(ROOK) | b.role_bb(QUEEN))));
    if role != KING {
        let mut a_set = attackers;
        while a_set != 0 {
            let a = pop_lsb(&mut a_set);
            push_threat(out, drop, add, b.mailbox[a], a, p, sq);
        }
    }
    // A slider through `sq` now sees (or no longer sees) the first piece beyond it.
    let mut s = sliders;
    while s != 0 {
        let a = pop_lsb(&mut s);
        let ray = if diag & bit(a) != 0 { diag } else { orth };
        let beyond = ray & line(a, sq) & !between(a, sq) & !bit(a) & occ;
        if beyond != 0 {
            let t = lsb(beyond);
            if kings & bit(t) == 0 {
                push_threat(out, drop, !add, b.mailbox[a], a, b.mailbox[t], t);
            }
        }
    }
}

/// Piece `old` on `sq` is replaced by `new` (a capture): occupancy is unchanged, so only the
/// pairs of the two pieces themselves change. Pairs onto a king are not generated, nor pairs
/// that reduction mask `drop` removes.
#[inline]
fn threat_replace(b: &Board, old: u8, new: u8, sq: usize, drop: u8, out: &mut PairDelta) {
    let occ = b.occ[2];
    let kings = b.role_bb(KING);
    for (p, add) in [(old, false), (new, true)] {
        let mut targets = piece_attacks(p as usize % 6, p as usize / 6, sq, occ) & occ & !kings;
        while targets != 0 {
            let t = pop_lsb(&mut targets);
            push_threat(out, drop, add, p, sq, b.mailbox[t], t);
        }
    }
    let mut attackers = b.attackers_to(sq, occ) & occ & !bit(sq);
    // The captured piece is never a king; the capturing piece may be.
    let new_is_king = new as usize % 6 == KING;
    while attackers != 0 {
        let a = pop_lsb(&mut attackers);
        push_threat(out, drop, false, b.mailbox[a], a, old, sq);
        if !new_is_king {
            push_threat(out, drop, true, b.mailbox[a], a, new, sq);
        }
    }
}

/// Pawn pairs gained / lost when pawn `p` appears on / disappears from `sq` (`b` holds it).
#[inline]
fn pawn_step(b: &Board, p: u8, sq: usize, add: bool, out: &mut PairDelta) {
    let f = sq & 7;
    let mut partners = b.role_bb(PAWN) & !bit(sq) & (FILE_MASKS[f] | adjacent_files(f));
    while partners != 0 {
        let o = pop_lsb(&mut partners);
        out.push(Pair::new(add, true, p, sq, b.mailbox[o], o));
    }
}

/// The four lines through every square (file, rank, diagonal, anti-diagonal; the square itself left out).
static LINES: [[u64; 4]; 64] = gen_lines();

const fn gen_lines() -> [[u64; 4]; 64] {
    let mut t = [[0u64; 4]; 64];
    let mut a = 0;
    while a < 64 {
        let (fa, ra) = ((a & 7) as i32, (a >> 3) as i32);
        let mut b = 0;
        while b < 64 {
            let (fb, rb) = ((b & 7) as i32, (b >> 3) as i32);
            if a != b {
                let m = 1u64 << b;
                if fa == fb {
                    t[a][0] |= m;
                } else if ra == rb {
                    t[a][1] |= m;
                } else if fb - fa == rb - ra {
                    t[a][2] |= m;
                } else if fb - fa == ra - rb {
                    t[a][3] |= m;
                }
            }
            b += 1;
        }
        a += 1;
    }
    t
}

/// Role and colour of a piece (0..12).
#[inline(always)]
fn split(p: u8) -> (usize, usize) {
    let c = usize::from(p >= 6);
    (p as usize - 6 * c, c)
}

/// What `threat_step_at` and the capture case need from the board: piece sets with an occupancy of their own (the
/// board itself is the position before the move).
struct StepView<'a> {
    b: &'a Board,
    occ: u64,
    kings: u64,
    pawns: u64,
    knights: u64,
    diag_movers: u64,
    orth_movers: u64,
    drop: u8,
}

impl<'a> StepView<'a> {
    #[inline(always)]
    fn new(b: &'a Board, occ: u64, drop: u8) -> Self {
        let queens = b.role_bb(QUEEN);
        Self { b, occ, kings: b.role_bb(KING), pawns: b.role_bb(PAWN), knights: b.role_bb(KNIGHT), diag_movers: b.role_bb(BISHOP) | queens, orth_movers: b.role_bb(ROOK) | queens, drop }
    }

    /// Squares a piece may threaten under the reduction mask (never a king: `FeatureScope::Search`).
    #[inline(always)]
    fn targets_of(&self, role: usize, color: usize) -> u64 {
        let mut m = self.occ & !self.kings;
        if self.drop & TDROP_KING_ATTACKERS != 0 && role == KING {
            m = 0;
        }
        if self.drop & TDROP_PAWN_PAWN != 0 && role == PAWN {
            m &= !self.pawns;
        }
        if self.drop & TDROP_DEFENCES != 0 {
            m &= self.b.occ[1 - color];
        }
        m
    }

    /// Pieces that may threaten a piece under the reduction mask.
    #[inline(always)]
    fn attackers_of(&self, role: usize, color: usize) -> u64 {
        let mut m = self.occ;
        if self.drop & TDROP_KING_ATTACKERS != 0 {
            m &= !self.kings;
        }
        if self.drop & TDROP_PAWN_PAWN != 0 && role == PAWN {
            m &= !self.pawns;
        }
        if self.drop & TDROP_DEFENCES != 0 {
            m &= self.b.occ[1 - color];
        }
        m
    }

    /// Every piece that attacks `sq`, given the slider attacks from it.
    #[inline(always)]
    fn attackers(&self, sq: usize, diag: u64, orth: u64) -> u64 {
        let pawns = (PAWN_ATT[BLACK][sq] & self.b.pieces[PAWN]) | (PAWN_ATT[WHITE][sq] & self.b.pieces[6 + PAWN]);
        pawns | (KNIGHT_ATT[sq] & self.knights) | (KING_ATT[sq] & self.kings) | (diag & self.diag_movers) | (orth & self.orth_movers)
    }
}

/// Attacks of a piece from `sq`, given the slider attacks from it (a table instead of a jump).
#[inline(always)]
fn attacks_with(role: usize, color: usize, sq: usize, diag: u64, orth: u64) -> u64 {
    [PAWN_ATT[color][sq], KNIGHT_ATT[sq], diag, orth, diag | orth, KING_ATT[sq]][role]
}

/// `threat_step` for piece `p` on `sq` of a position that differs from `v.b` only by the occupancy `v.occ` (which contains `sq`)
/// and, when `add`, by `p` itself standing on `sq`: the same pairs.
#[inline(always)]
fn threat_step_at(v: &StepView<'_>, p: u8, sq: usize, add: bool, out: &mut PairDelta) {
    let (role, color) = split(p);
    let occ = v.occ & !bit(sq);
    let (diag, orth) = (bishop_attacks(sq, v.occ), rook_attacks(sq, v.occ));
    let mut targets = attacks_with(role, color, sq, diag, orth) & occ & v.targets_of(role, color);
    while targets != 0 {
        let t = pop_lsb(&mut targets);
        out.push(Pair::new(add, false, p, sq, v.b.mailbox[t], t));
    }
    let attackers = v.attackers(sq, diag, orth) & occ;
    if role != KING {
        let mut a_set = attackers & v.attackers_of(role, color);
        while a_set != 0 {
            let a = pop_lsb(&mut a_set);
            out.push(Pair::new(add, false, v.b.mailbox[a], a, p, sq));
        }
    }
    // A slider through `sq` now sees (or no longer sees) the first piece beyond it: on each line through `sq` the
    // nearest pieces on both sides are the candidates.
    if attackers & (v.diag_movers | v.orth_movers) & ((diag & v.diag_movers) | (orth & v.orth_movers)) != 0 {
        for (l, &line) in LINES[sq].iter().enumerate() {
            let (ray, movers) = if l < 2 { (orth, v.orth_movers) } else { (diag, v.diag_movers) };
            let near = ray & line & occ;
            if near & movers != 0 && near.count_ones() == 2 {
                let (lo, hi) = (lsb(near), msb(near));
                for (a, t) in [(lo, hi), (hi, lo)] {
                    if movers & bit(a) != 0 && v.kings & bit(t) == 0 && (v.drop & TDROP_DEFENCES == 0 || (v.b.occ[WHITE] >> a ^ v.b.occ[WHITE] >> t) & 1 != 0) {
                        out.push(Pair::new(!add, false, v.b.mailbox[a], a, v.b.mailbox[t], t));
                    }
                }
            }
        }
    }
}

/// `move_pair_delta` for a net with threats and without pawn pairs and an ordinary move (no castling, no en passant).
fn threat_delta_fast(b: &Board, m: Mv, drop: u8, out: &mut PairDelta) {
    let (from, to) = (m.from(), m.to());
    let p = b.mailbox[from];
    let moved = m.promo().map_or(p, |r| (b.stm * 6 + r) as u8);
    let mut v = StepView::new(b, b.occ[2], drop);
    // 1. The mover leaves `from`.
    threat_step_at(&v, p, from, false, out);
    if !m.is_capture() {
        // 2. It appears on `to`.
        v.occ = (b.occ[2] ^ bit(from)) | bit(to);
        threat_step_at(&v, moved, to, true, out);
        return;
    }
    // 2. It replaces the captured piece: the occupancy of `to` is unchanged, so only the pairs of the two pieces
    // themselves change.
    v.occ = b.occ[2] ^ bit(from);
    let old = b.mailbox[to];
    let occ = v.occ & !bit(to);
    let (diag, orth) = (bishop_attacks(to, v.occ), rook_attacks(to, v.occ));
    let attackers = v.attackers(to, diag, orth) & occ;
    for (q, add) in [(old, false), (moved, true)] {
        let (role, color) = split(q);
        let mut targets = attacks_with(role, color, to, diag, orth) & occ & v.targets_of(role, color);
        while targets != 0 {
            let t = pop_lsb(&mut targets);
            out.push(Pair::new(add, false, q, to, b.mailbox[t], t));
        }
        if role != KING {
            let mut a_set = attackers & v.attackers_of(role, color);
            while a_set != 0 {
                let a = pop_lsb(&mut a_set);
                out.push(Pair::new(add, false, b.mailbox[a], a, q, to));
            }
        }
    }
}

/// Changed threat / pawn-pair relations of move `m` played on `before` (`Mv::NONE`: a null
/// move changes nothing), in `FeatureScope::Search` (no threats onto kings). `scratch` is
/// overwritten.
pub(crate) fn move_pair_delta(before: &Board, m: Mv, layout: ExtraLayout, scratch: &mut Board, out: &mut PairDelta) {
    out.n = 0;
    if m.is_none() || !layout.any() {
        return;
    }
    // Pawn pairs alone only change when a pawn moves, is captured or promotes.
    if !layout.threats && before.mailbox[m.from()] as usize % 6 != PAWN && before.captured_role(m) != Some(PAWN) {
        return;
    }
    let drop = layout.tt.drop;
    if layout.threats && !layout.pawns && !m.is_castle() && !m.is_ep() {
        threat_delta_fast(before, m, drop, out);
        return;
    }
    *scratch = *before;
    let b = scratch;
    let us = before.stm;
    let (from, to) = (m.from(), m.to());
    let p = before.mailbox[from];
    let moved = m.promo().map_or(p, |r| (us * 6 + r) as u8);
    // 1. The mover leaves `from`.
    if layout.threats {
        threat_step(b, p, from, false, drop, out);
    }
    if layout.pawns && p as usize % 6 == PAWN {
        pawn_step(b, p, from, false, out);
    }
    b.remove(p as usize, from);
    if m.is_castle() {
        let rook = (us * 6 + ROOK) as u8;
        let (rf, rt) = before.castle_squares(us, m.flag());
        if layout.threats {
            threat_step(b, rook, rf, false, drop, out);
        }
        b.remove(rook as usize, rf);
        b.put(p as usize, to);
        if layout.threats {
            threat_step(b, p, to, true, drop, out);
        }
        b.put(rook as usize, rt);
        if layout.threats {
            threat_step(b, rook, rt, true, drop, out);
        }
        return;
    }
    if m.is_ep() {
        let cap_sq = to ^ 8;
        let cap = before.mailbox[cap_sq];
        if layout.threats {
            threat_step(b, cap, cap_sq, false, drop, out);
        }
        if layout.pawns {
            pawn_step(b, cap, cap_sq, false, out);
        }
        b.remove(cap as usize, cap_sq);
        b.put(moved as usize, to);
        if layout.threats {
            threat_step(b, moved, to, true, drop, out);
        }
        if layout.pawns {
            pawn_step(b, moved, to, true, out);
        }
        return;
    }
    if m.is_capture() {
        let cap = before.mailbox[to];
        if layout.pawns && cap as usize % 6 == PAWN {
            pawn_step(b, cap, to, false, out);
        }
        b.remove(cap as usize, to);
        b.put(moved as usize, to);
        if layout.threats {
            threat_replace(b, cap, moved, to, drop, out);
        }
    } else {
        b.put(moved as usize, to);
        if layout.threats {
            threat_step(b, moved, to, true, drop, out);
        }
    }
    if layout.pawns && moved as usize % 6 == PAWN {
        pawn_step(b, moved, to, true, out);
    }
}

/// `rel_class` of every piece for both perspectives (16 entries: a 4-bit piece needs no bounds check).
static REL_CLASS: [[u8; 16]; 2] = {
    let mut t = [[0u8; 16]; 2];
    let mut p = 0;
    while p < 12 {
        t[WHITE][p] = p as u8;
        t[BLACK][p] = ((p + 6) % 12) as u8;
        p += 1;
    }
    t
};

/// Allowed targets per slot rule (`th_kind`) and attacker square (see `th_mask`).
static KIND_MASK: [[u64; 64]; 4] = {
    let mut t = [[0u64; 64]; 4];
    let mut k = 0;
    while k < 4 {
        let mut a = 0;
        while a < 64 {
            t[k][a] = th_mask(k as u8, !0, a);
            a += 1;
        }
        k += 1;
    }
    t
};

/// Maps a pair delta to extra-feature adds / subs for `persp` (whose king stands on
/// `king_sq` after the move), cancelling pairs that were both added and removed. Returns
/// (n_adds, n_subs).
pub(crate) fn delta_features(d: &PairDelta, persp: usize, king_sq: usize, layout: ExtraLayout, adds: &mut [u32], subs: &mut [u32]) -> (usize, usize) {
    let xor = orient_xor(persp, persp_mirror(king_sq));
    let (mut na, mut ns) = (0, 0);
    if layout.threats && !layout.pawns {
        // Threats only: every pair is mapped without a branch and written to both lists, which advance only for a
        // valid pair of their sign. A feature that is both added and removed (a slider line that opens and closes
        // again) stays in both lists: the sums cancel.
        let tt = layout.tt;
        let rel = &REL_CLASS[persp];
        assert!(adds.len() >= MAX_DELTA_PAIRS && subs.len() >= MAX_DELTA_PAIRS);
        for &pair in &d.pairs[..d.n] {
            let (p1, s1, p2, s2) = pair.parts();
            let (att, tgt, a, t) = (rel[p1] as usize, rel[p2] as usize, (s1 ^ xor) & 63, (s2 ^ xor) & 63);
            let m = TH_ATT[att][a] & KIND_MASK[tt.kind[att][tgt] as usize & 3][a];
            let f = tt.base[att][a][tgt].wrapping_add((m & ((1u64 << t) - 1)).count_ones());
            let valid = (m >> t & 1) as usize;
            let add = (pair.0 >> 21 & 1) as usize;
            // SAFETY: na, ns <= the pairs handled so far < MAX_DELTA_PAIRS <= the lengths (asserted).
            unsafe {
                *adds.get_unchecked_mut(na) = f;
                *subs.get_unchecked_mut(ns) = f;
            }
            na += valid & add;
            ns += valid & (add ^ 1);
        }
        return (na, ns);
    }
    for &pair in &d.pairs[..d.n] {
        let Some(f) = layout.index(pair, persp, xor) else { continue };
        let f = f as u32;
        if pair.add() {
            if let Some(i) = subs[..ns].iter().position(|&s| s == f) {
                ns -= 1;
                subs[i] = subs[ns];
            } else {
                adds[na] = f;
                na += 1;
            }
        } else if let Some(i) = adds[..na].iter().position(|&a| a == f) {
            na -= 1;
            adds[i] = adds[na];
        } else {
            subs[ns] = f;
            ns += 1;
        }
    }
    (na, ns)
}
