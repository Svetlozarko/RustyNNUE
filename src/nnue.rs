//! NNUE: the network architecture definition (`NetArch`, the single source of truth for shapes,
//! feature blocks, activations, output stacks and quantisation used by the engine, the trainer
//! and the raw interchange format), the float `NeuralNet` (v5 file format, v4 still readable),
//! `QuantizedNet` with compile-time / runtime-dispatched AVX2 kernels (AVX-512 and VNNI: `simd.rs`)
//! and bit-exact scalar references, accumulators and the 64-state mirror-safe Finny table.

use crate::*;

// ==========================================
// HALFKAv2_hm FEATURES (32 mirrored king buckets)
// ==========================================

/// bucket * 768 + (enemy ? 384 : 0) + role * 64 + oriented square. The board is flipped for
/// black and mirrored horizontally whenever the perspective king is on files e-h; the bucket is
/// (king rank) * 4 + (mirrored king file), giving 32 buckets.
#[inline(always)]
pub(crate) fn feature_index(persp: usize, king_sq: usize, p12: usize, sq: usize) -> usize {
    let (k, mut s) = if persp == WHITE { (king_sq, sq) } else { (king_sq ^ 56, sq ^ 56) };
    let mut kf = k & 7;
    if kf >= 4 {
        s ^= 7;
        kf = 7 - kf;
    }
    let bucket = (k >> 3) * 4 + kf;
    bucket * 768 + usize::from(p12 / 6 != persp) * 384 + (p12 % 6) * 64 + s
}

#[inline(always)]
pub(crate) fn factor_index(feature: usize) -> usize {
    INPUT_SIZE + feature % 768
}

#[inline(always)]
pub(crate) fn king_finny_state(king_sq: usize, persp: usize) -> usize {
    let k = if persp == WHITE { king_sq } else { king_sq ^ 56 };
    let kf = k & 7;
    ((k >> 3) * 4 + kf.min(7 - kf)) * 2 + usize::from(kf >= 4)
}

// ==========================================
// OUTPUT STACKS (bucket schemes)
// ==========================================

/// Non-pawn phase weights by role (P, N, B, R, Q, K); the opening position has phase 24.
pub(crate) const BUCKET_PHASE: [u32; 6] = [0, 1, 1, 2, 4, 0];
/// Pawn-count split per phase band: a band's "crowded" half starts at this many pawns.
pub(crate) const BUCKET_PAWN_SPLIT: [u32; 4] = [4, 6, 9, 12];
/// Blocked pawn pairs (a pawn with an enemy pawn directly in front) from which a position
/// counts as "closed" for `BucketScheme::PieceCountStructure`.
pub(crate) const CLOSED_BLOCKED_PAIRS: u32 = 3;
/// Largest number of output stacks of any scheme (also the PSQT row width at inference).
pub(crate) const MAX_BUCKETS: usize = 16;

/// Everything the bucket schemes look at, computed from a board.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct BucketInputs {
    pub(crate) pieces: u32,
    pub(crate) phase: u32,
    pub(crate) pawns: u32,
    pub(crate) queens: u32,
    pub(crate) blocked: u32,
}

/// Board statistics the output-bucket schemes read (piece count, phase, pawns, queens,
/// blocked pawn pairs).
pub(crate) fn bucket_inputs(b: &Board) -> BucketInputs {
    let mut phase = 0;
    for (role, &w) in BUCKET_PHASE.iter().enumerate().take(QUEEN + 1).skip(KNIGHT) {
        phase += w * b.role_bb(role).count_ones();
    }
    BucketInputs {
        pieces: b.occ[2].count_ones(),
        phase,
        pawns: b.role_bb(PAWN).count_ones(),
        queens: b.role_bb(QUEEN).count_ones(),
        blocked: ((b.bb(WHITE, PAWN) << 8) & b.bb(BLACK, PAWN)).count_ones(),
    }
}

/// Output-bucket mapping a network was trained with. Stored in the high 16 bits of header
/// word 6 (the low 16 bits hold the bucket count), so every untagged v4 file reads as tag 0.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum BucketScheme {
    /// (pieces - 2) * 8 / 30 — 6.0 and every untagged v4 file.
    #[default]
    PieceCount = 0,
    /// Non-pawn phase band x pawn-count half (the 6.1 experiment).
    PhasePawns = 1,
    /// Piece count (8) x queens on the board (2): 16 stacks.
    PieceCountQueen = 2,
    /// Piece count (8) x pawn structure open / closed (2): 16 stacks.
    PieceCountStructure = 3,
}

impl BucketScheme {
    pub(crate) const ALL: [BucketScheme; 4] = [Self::PieceCount, Self::PhasePawns, Self::PieceCountQueen, Self::PieceCountStructure];

    pub(crate) fn from_tag(tag: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|s| *s as u32 == tag)
    }

    pub(crate) fn from_short(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|x| x.short() == s)
    }

    pub(crate) fn count(self) -> usize {
        match self {
            Self::PieceCount | Self::PhasePawns => 8,
            Self::PieceCountQueen | Self::PieceCountStructure => 16,
        }
    }

    /// The single source of truth for both inference and training.
    #[inline(always)]
    pub(crate) fn bucket(self, i: &BucketInputs) -> usize {
        let pc = ((i.pieces.saturating_sub(2) as usize * 8) / 30).min(7);
        match self {
            Self::PieceCount => pc,
            Self::PhasePawns => phase_pawn_bucket(i.phase, i.pawns),
            Self::PieceCountQueen => pc + 8 * usize::from(i.queens > 0),
            Self::PieceCountStructure => pc + 8 * usize::from(i.blocked >= CLOSED_BLOCKED_PAIRS),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::PieceCount => "piece-count",
            Self::PhasePawns => "phase x pawns",
            Self::PieceCountQueen => "piece-count x queens",
            Self::PieceCountStructure => "piece-count x pawn structure",
        }
    }

    pub(crate) fn short(self) -> &'static str {
        match self {
            Self::PieceCount => "pc",
            Self::PhasePawns => "pp",
            Self::PieceCountQueen => "pcq",
            Self::PieceCountStructure => "pcs",
        }
    }
}

/// Phase x pawns mapping: non-pawn material phase (4 bands) x pawn count (2 halves) = 8
/// buckets, so queenless endgames, pawn-heavy middlegames and open positions get separate heads.
#[inline(always)]
pub(crate) fn phase_pawn_bucket(phase: u32, pawns: u32) -> usize {
    let band = match phase.min(24) {
        0..=5 => 0,
        6..=11 => 1,
        12..=17 => 2,
        _ => 3,
    };
    (band * 2 + usize::from(pawns >= BUCKET_PAWN_SPLIT[band])).min(7)
}

#[inline(always)]
pub(crate) fn output_bucket_for(b: &Board, scheme: BucketScheme) -> usize {
    scheme.bucket(&bucket_inputs(b))
}

// ==========================================
// ARCHITECTURE (single source of truth)
// ==========================================

/// Activation of the L1 outputs (inputs of L2). CReLU: c = clamp(y >> 6, 0, 127). SCReLU:
/// s = (c * c) >> 7. Dual: [c, s] concatenated, so L2 has twice the inputs.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Activation {
    #[default]
    CReLU = 0,
    SCReLU = 1,
    Dual = 2,
}

impl Activation {
    pub(crate) fn from_tag(t: u32) -> Option<Self> {
        [Self::CReLU, Self::SCReLU, Self::Dual].into_iter().find(|a| *a as u32 == t)
    }
    pub(crate) fn from_name(s: &str) -> Option<Self> {
        match s {
            "crelu" => Some(Self::CReLU),
            "screlu" => Some(Self::SCReLU),
            "dual" => Some(Self::Dual),
            _ => None,
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::CReLU => "crelu",
            Self::SCReLU => "screlu",
            Self::Dual => "dual",
        }
    }
    /// Inputs of L2.
    pub(crate) fn l2_in(self) -> usize {
        if self == Self::Dual {
            2 * L2_SIZE
        } else {
            L2_SIZE
        }
    }
}

/// Integer squared clipped ReLU on the u8 activation grid.
#[inline(always)]
pub(crate) fn sqr_act(c: u8) -> u8 {
    ((u32::from(c) * u32::from(c)) >> 7) as u8
}

/// A network architecture: feature blocks, L1 activation and output stacks. Shapes that are
/// fixed at compile time (HalfKA input size, FT width, layer sizes) are part of the file
/// header as well, so a wrong build is rejected with a clear message.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct NetArch {
    pub(crate) threats: bool,
    pub(crate) pawns: bool,
    pub(crate) act: Activation,
    pub(crate) scheme: BucketScheme,
    /// Threat-set reduction mask (`TDROP_*`, 0 = the full set); only with `threats`.
    pub(crate) tdrop: u8,
    /// The extra rows feed only the first `HIDDEN_SIZE >> xw` accumulator lanes (0 = all, 1 = half,
    /// 2 = a quarter): the first factors of the pairwise products; only with extra blocks.
    pub(crate) xw: u8,
}

/// Magic of every network file (v4 and v5).
pub(crate) const NET_MAGIC: &[u8; 8] = b"RNNUENET";
/// v5: HalfKAv2_hm + optional threat / pawn-pair blocks, selectable L1 activation, up to 16
/// output stacks. v4 files (HalfKAv2_hm, CReLU, 8 stacks) are still read.
pub(crate) const NET_VERSION: u32 = 5;
/// u32 words of the v5 header (`NetArch::header`) and of the older v4 header.
pub(crate) const NET_HEADER_WORDS: usize = 16;
pub(crate) const NET_V4_WORDS: usize = 7;
/// Header word that carries the bucket count (low 16 bits) and the scheme tag (high 16).
pub(crate) const NET_BUCKET_WORD: usize = 6;
/// Header word 15 carries, in bits 16..31, the net's output scale K x 4 (the `wdl_scale` of
/// the training run, 0 = none; `NeuralNet::eval_k4`). It is not part of `NetArch`: the
/// architecture check sees the word with these bits cleared. 6.8 and older binaries reject a
/// net with K set (as unknown threat-layout bits).
pub(crate) const NET_K_WORD: usize = 15;
pub(crate) const NET_K_SHIFT: u32 = 16;

/// `wdl_scale` K as stored in a net (K x 4, rounded; 0 = none).
pub(crate) fn eval_k4_of(k: f32) -> u16 {
    if k > 0.0 {
        (k * 4.0).round().clamp(1.0, f32::from(u16::MAX)) as u16
    } else {
        0
    }
}

/// The engine's cp for a net output of `cp` cp (400 = logit 1): unchanged without a stored K,
/// else cp * K / 400, so a net trained with `wdl_scale=K` (targets scaled by 400 / K) reports
/// its evals in the teacher's cp scale again, which is the scale of the search margins, the
/// time management and the datagen / match adjudication thresholds.
#[inline(always)]
pub(crate) fn apply_eval_k(cp: i64, eval_k4: u16) -> i64 {
    if eval_k4 == 0 {
        cp
    } else {
        cp * i64::from(eval_k4) / (4 * EVAL_SCALE as i64)
    }
}
/// i8 limits of the extra-feature weights. Threats and pawn pairs share one i16 accumulator,
/// so with both blocks present the limits shrink until the worst case (MAX_THREATS rows at the
/// threat limit plus MAX_PAWN_PAIRS rows at the pawn limit) still fits i16.
pub(crate) const THREAT_LIMIT_SHARED: i32 = 96;
/// The pawn-pair limit when the threat block shares the accumulator (see above).
pub(crate) const PAWN_LIMIT_SHARED: i32 = 64;
const _: () = assert!(MAX_THREATS as i32 * THREAT_LIMIT_SHARED + MAX_PAWN_PAIRS as i32 * PAWN_LIMIT_SHARED <= i16::MAX as i32);
const _: () = assert!(MAX_THREATS as i32 * 127 <= i16::MAX as i32 && MAX_PAWN_PAIRS as i32 * 127 <= i16::MAX as i32);

impl NetArch {
    pub(crate) fn layout(&self) -> ExtraLayout {
        ExtraLayout::new(self.threats, self.pawns, self.tdrop)
    }
    pub(crate) fn has_extra(&self) -> bool {
        self.threats || self.pawns
    }
    /// Accumulator lanes the extra rows feed (see `xw`).
    #[inline(always)]
    pub(crate) fn x_lanes(&self) -> usize {
        HIDDEN_SIZE >> self.xw
    }
    pub(crate) fn buckets(&self) -> usize {
        self.scheme.count()
    }
    pub(crate) fn l2_in(&self) -> usize {
        self.act.l2_in()
    }
    /// Extra-feature rows at inference (threats, then pawn pairs).
    pub(crate) fn extra_rows(&self) -> usize {
        self.layout().features()
    }
    /// Extra-feature rows in training (+ factor rows).
    pub(crate) fn extra_train_rows(&self) -> usize {
        self.layout().features() + self.layout().factors()
    }
    /// i8 limit of a threat weight.
    pub(crate) fn threat_limit(&self) -> i32 {
        if self.pawns { THREAT_LIMIT_SHARED } else { 127 }
    }
    /// i8 limit of a pawn-pair weight.
    pub(crate) fn pawn_limit(&self) -> i32 {
        if self.threats { PAWN_LIMIT_SHARED } else { 127 }
    }
    /// i8 limit of extra row `f`.
    #[inline(always)]
    pub(crate) fn extra_limit(&self, f: usize) -> i32 {
        if self.threats && f < self.layout().threat_features() { self.threat_limit() } else { self.pawn_limit() }
    }

    pub(crate) fn header(&self) -> [u32; NET_HEADER_WORDS] {
        let l = self.layout();
        [
            NET_VERSION,
            TRAIN_INPUT as u32,
            INPUT_SIZE as u32,
            HIDDEN_SIZE as u32,
            L2_SIZE as u32,
            L3_SIZE as u32,
            self.buckets() as u32 | (self.scheme as u32) << 16,
            u32::from(self.threats) | u32::from(self.pawns) << 1 | (self.act as u32) << 8,
            l.threat_features() as u32,
            if self.pawns { PAWN_FEATURES as u32 } else { 0 },
            l.factors() as u32,
            self.l2_in() as u32,
            QA as u32,
            QW as u32,
            PAIR_SHIFT as u32 | (DENSE_SHIFT as u32) << 8 | (self.threat_limit() as u32) << 16 | (self.pawn_limit() as u32) << 24,
            THREAT_LAYOUT | u32::from(self.tdrop) << 8 | u32::from(self.xw) << 12,
        ]
    }

    /// The architecture described by a v5 header, if this build can run it exactly.
    pub(crate) fn from_header(h: &[u32]) -> Result<Self, String> {
        if h.len() < NET_HEADER_WORDS {
            return Err("truncated header".to_string());
        }
        let scheme = BucketScheme::from_tag(h[NET_BUCKET_WORD] >> 16).ok_or_else(|| format!("unknown output-bucket scheme tag {} (known: 0 pc, 1 pp, 2 pcq, 3 pcs)", h[NET_BUCKET_WORD] >> 16))?;
        let act = Activation::from_tag(h[7] >> 8 & 0xFF).ok_or_else(|| format!("unknown L1 activation tag {}", h[7] >> 8 & 0xFF))?;
        let (bits, xw) = (h[15] >> 8, h[15] >> 12 & 3);
        let tdrop = bits & u32::from(TDROP_MASK);
        if bits > 0x3F || xw > 2 || (xw != 0 && h[7] & 3 == 0) || (tdrop != 0 && h[7] & 1 == 0) {
            return Err(format!("header word 15 (threat layout) has unknown threat-set reduction bits {:#x} (this build knows kt=1 ka=2 pp=4 def=8, threats only)", bits));
        }
        let arch = NetArch { threats: h[7] & 1 != 0, pawns: h[7] & 2 != 0, act, scheme, tdrop: tdrop as u8, xw: xw as u8 };
        let want = arch.header();
        const NAMES: [&str; NET_HEADER_WORDS] = [
            "version", "train inputs", "HalfKA inputs", "FT width (HIDDEN_SIZE)", "L2", "L3", "buckets", "flags", "threat features",
            "pawn features", "extra factor rows", "L2 inputs", "QA", "QW", "shifts / limits", "threat layout",
        ];
        for i in 0..NET_HEADER_WORDS {
            if h[i] != want[i] {
                let hint = if i == 3 { " — build with the matching --features net512 / net768 / net1536, or retrain" } else { "" };
                return Err(format!("header word {} ({}) is {} but this build expects {}{}", i, NAMES[i], h[i], want[i], hint));
            }
        }
        Ok(arch)
    }

    pub(crate) fn describe(&self) -> String {
        format!(
            "HalfKAv2_hm {}{}{}{} -> 2x{} pairwise -> {} ({}) -> {} -> 1 + PSQT, {} stacks ({})",
            INPUT_SIZE,
            if self.threats { format!(" + threats {} ({})", self.layout().threat_features(), tdrop_name(self.tdrop)) } else { String::new() },
            if self.pawns { format!(" + pawn pairs {}", PAWN_FEATURES) } else { String::new() },
            if self.xw == 0 { String::new() } else { format!(" (extra rows {} wide)", self.x_lanes()) },
            HIDDEN_SIZE,
            L2_SIZE,
            self.act.name(),
            L3_SIZE,
            self.buckets(),
            self.scheme.name()
        )
    }

    /// `buckets=pc|pp|pcq|pcs threats=0|1 pawns=0|1 act=crelu|screlu|dual tdrop=full|kt,ka,pp,def`
    /// on top of `base`.
    pub(crate) fn parse_options(kv: &[(&str, &str)], base: NetArch) -> Result<NetArch, String> {
        let mut a = base;
        let flag = |v: &str, k: &str| match v {
            "0" | "off" | "false" => Ok(false),
            "1" | "on" | "true" => Ok(true),
            _ => Err(format!("{}={} must be 0 or 1", k, v)),
        };
        for &(k, v) in kv {
            match k {
                "buckets" => a.scheme = BucketScheme::from_short(v).ok_or_else(|| format!("unknown bucket scheme '{}' (use pc, pp, pcq or pcs)", v))?,
                "threats" => a.threats = flag(v, k)?,
                "pawns" => a.pawns = flag(v, k)?,
                "act" => a.act = Activation::from_name(v).ok_or_else(|| format!("unknown activation '{}' (use crelu, screlu or dual)", v))?,
                "tdrop" => a.tdrop = parse_tdrop(v)?,
                "xw" => {
                    a.xw = match v {
                        "full" | "0" => 0,
                        "half" | "1" => 1,
                        "quarter" | "2" => 2,
                        _ => return Err(format!("xw={} must be full, half or quarter", v)),
                    }
                }
                _ => {}
            }
        }
        if a.tdrop != 0 && !a.threats {
            return Err("tdrop= reduces the threat block: it needs threats=1".to_string());
        }
        if a.xw != 0 && !a.has_extra() {
            return Err("xw= narrows the extra rows: it needs threats=1 or pawns=1".to_string());
        }
        Ok(a)
    }
}

// ==========================================
// FLOAT NETWORK (training master copy, factorised) + FILE FORMAT v5
// ==========================================

#[derive(Clone)]
pub(crate) struct NeuralNet {
    pub(crate) arch: NetArch,
    /// Output scale K x 4 (`eval_k4_of(wdl_scale)` of the training run, 0 = none), stored in
    /// header word `NET_K_WORD`; the engine multiplies the net's cp by K / 400 (`apply_eval_k`).
    pub(crate) eval_k4: u16,
    pub(crate) ft_w: Vec<f32>, // TRAIN_INPUT x HIDDEN (rows >= INPUT_SIZE are virtual factor rows)
    pub(crate) ft_b: Vec<f32>, // HIDDEN
    pub(crate) psqt: Vec<f32>, // TRAIN_INPUT x B
    pub(crate) x_w: Vec<f32>,  // extra_train_rows x HIDDEN (threats, pawn pairs, then factor rows)
    pub(crate) l1_w: Vec<f32>, // B x L2 x L1_IN
    pub(crate) l1_b: Vec<f32>, // B x L2
    pub(crate) l2_w: Vec<f32>, // B x L3 x L2_IN
    pub(crate) l2_b: Vec<f32>, // B x L3
    pub(crate) l3_w: Vec<f32>, // B x L3
    pub(crate) l3_b: Vec<f32>, // B
}

/// Tensors of a float net (`NeuralNet::tensors` order: ft_w, ft_b, psqt, x_w, l1_w, l1_b,
/// l2_w, l2_b, l3_w, l3_b).
pub(crate) const NET_TENSORS: usize = 10;

impl NeuralNet {
    /// Tensor sizes in file order (see `TENSOR_NAMES`).
    pub(crate) fn sizes(arch: &NetArch) -> [usize; NET_TENSORS] {
        let b = arch.buckets();
        [
            TRAIN_INPUT * HIDDEN_SIZE,
            HIDDEN_SIZE,
            TRAIN_INPUT * b,
            arch.extra_train_rows() * HIDDEN_SIZE,
            b * L2_SIZE * L1_IN,
            b * L2_SIZE,
            b * L3_SIZE * arch.l2_in(),
            b * L3_SIZE,
            b * L3_SIZE,
            b,
        ]
    }

    pub(crate) fn tensors(&self) -> [&Vec<f32>; NET_TENSORS] {
        [&self.ft_w, &self.ft_b, &self.psqt, &self.x_w, &self.l1_w, &self.l1_b, &self.l2_w, &self.l2_b, &self.l3_w, &self.l3_b]
    }

    pub(crate) fn tensors_mut(&mut self) -> [&mut Vec<f32>; NET_TENSORS] {
        [&mut self.ft_w, &mut self.ft_b, &mut self.psqt, &mut self.x_w, &mut self.l1_w, &mut self.l1_b, &mut self.l2_w, &mut self.l2_b, &mut self.l3_w, &mut self.l3_b]
    }

    /// The element-wise mean of nets of one architecture and output scale (checkpoint averaging,
    /// as in stochastic weight averaging): `None` for an empty list or mismatched nets.
    pub(crate) fn average(nets: &[NeuralNet]) -> Option<NeuralNet> {
        let first = nets.first()?;
        let same = |n: &NeuralNet| n.arch == first.arch && n.eval_k4 == first.eval_k4 && n.tensors().iter().zip(first.tensors()).all(|(a, b)| a.len() == b.len());
        if !nets.iter().all(same) {
            return None;
        }
        let mut avg = first.clone();
        let k = nets.len() as f64;
        for (t, dst) in avg.tensors_mut().into_iter().enumerate() {
            for (i, v) in dst.iter_mut().enumerate() {
                *v = (nets.iter().map(|n| f64::from(n.tensors()[t][i])).sum::<f64>() / k) as f32;
            }
        }
        Some(avg)
    }

    /// Deterministic random initialisation of `arch`.
    pub(crate) fn new_random_arch(arch: NetArch) -> Self {
        let s = Self::sizes(&arch);
        let rnd = |n: usize, scale: f32, seed: u64| -> Vec<f32> {
            let mut v = vec![0f32; n];
            v.par_chunks_mut(1 << 16).enumerate().for_each(|(c, chunk)| {
                let mut st = splitmix64(seed ^ (c as u64) << 20) | 1;
                for x in chunk {
                    *x = rand_f32_sym(&mut st) * scale;
                }
            });
            v
        };
        let mut net = Self {
            arch,
            eval_k4: 0,
            ft_w: rnd(s[0], 0.06, 0x9E37_79B9_7F4A_7C15),
            ft_b: vec![0.1; s[1]],
            psqt: vec![0.0; s[2]],
            x_w: rnd(s[3], 0.01, 0x51ED_2701_A3C4_5B19),
            l1_w: rnd(s[4], (1.0 / L1_IN as f32).sqrt() * 2.0, 0x2545_F491_4F6C_DD1D),
            l1_b: vec![0.1; s[5]],
            l2_w: rnd(s[6], (1.0 / arch.l2_in() as f32).sqrt(), 0x1234_5678_9ABC_DEF1),
            l2_b: vec![0.1; s[7]],
            l3_w: rnd(s[8], (1.0 / L3_SIZE as f32).sqrt(), 0x0F0F_1E1E_2D2D_3C3C),
            l3_b: vec![0.0; s[9]],
        };
        // Extra rows never feed the lanes beyond `x_lanes` (the trainer leaves them at zero).
        if arch.xw != 0 {
            net.x_w.par_chunks_mut(HIDDEN_SIZE).for_each(|row| row[arch.x_lanes()..].fill(0.0));
        }
        // PSQT factor rows start at classical material values (in logit units), so the skip
        // connection gives a sound material baseline from the very first epoch.
        const MAT: [f32; 6] = [100.0, 320.0, 330.0, 500.0, 900.0, 0.0];
        let b = arch.buckets();
        for j in 0..FACTOR_SIZE {
            let enemy = j / 384 == 1;
            let v = MAT[(j / 64) % 6] / EVAL_SCALE * if enemy { -1.0 } else { 1.0 };
            for k in 0..b {
                net.psqt[(INPUT_SIZE + j) * b + k] = v;
            }
        }
        net
    }

    /// The 6.3-compatible architecture (HalfKAv2_hm only, CReLU, piece-count stacks).
    #[cfg(test)]
    pub(crate) fn new_random() -> Self {
        Self::new_random_arch(NetArch::default())
    }

    /// ", output x K / 400 (K = 117)" for a net with a stored output scale, else empty.
    pub(crate) fn eval_k_note(&self) -> String {
        if self.eval_k4 == 0 {
            String::new()
        } else {
            format!(", output x K / 400 (K = {})", f32::from(self.eval_k4) / 4.0)
        }
    }

    pub(crate) fn save(&self, path: &str) -> io::Result<()> {
        let tmp = format!("{}.tmp", path);
        {
            let mut f = BufWriter::with_capacity(1 << 20, File::create(&tmp)?);
            f.write_all(NET_MAGIC)?;
            let mut h = self.arch.header();
            h[NET_K_WORD] |= u32::from(self.eval_k4) << NET_K_SHIFT;
            for v in h {
                f.write_all(&v.to_le_bytes())?;
            }
            for t in self.tensors() {
                write_f32s(&mut f, t)?;
            }
            f.flush()?;
            f.get_ref().sync_all()?;
        }
        fs::rename(&tmp, path)
    }

    /// Raw interchange tensor sizes in file order (see `export_raw`).
    pub(crate) fn raw_sizes(arch: &NetArch, with_psqt: bool) -> Vec<usize> {
        let s = Self::sizes(arch);
        let mut v = vec![INPUT_SIZE * HIDDEN_SIZE, s[1]];
        if with_psqt {
            v.push(INPUT_SIZE * arch.buckets());
        }
        v.push(arch.extra_rows() * HIDDEN_SIZE);
        v.extend_from_slice(&s[4..]);
        v
    }

    /// Raw interchange format for external trainers (e.g. bullet): headerless little-endian f32
    /// tensors in this order — ft_w [INPUT_SIZE x H] with the factor rows folded in, ft_b [H],
    /// psqt [INPUT_SIZE x B] (optional on import), x_w [(threats + pawn pairs) x H] folded
    /// (absent for a HalfKA-only arch), l1_w [B x L2 x L1_IN], l1_b [B x L2], l2_w
    /// [B x L3 x L2_IN], l2_b [B x L3], l3_w [B x L3], l3_b [B]. Scales: FT / extra values in
    /// units of 1/QA activation, dense weights / biases as floats that `from_f32` quantises
    /// (QW, Q_OUT); the eval is (head + PSQT / 2) * 400 in cp.
    pub(crate) fn export_raw(&self, path: &str) -> io::Result<()> {
        let mut f = BufWriter::with_capacity(1 << 20, File::create(path)?);
        let b = self.arch.buckets();
        let mut ft = vec![0f32; INPUT_SIZE * HIDDEN_SIZE];
        ft.par_chunks_mut(HIDDEN_SIZE).enumerate().for_each(|(r, row)| {
            let fi = factor_index(r);
            let (a, b) = (&self.ft_w[r * HIDDEN_SIZE..(r + 1) * HIDDEN_SIZE], &self.ft_w[fi * HIDDEN_SIZE..(fi + 1) * HIDDEN_SIZE]);
            for ((d, &x), &y) in row.iter_mut().zip(a).zip(b) {
                *d = x + y;
            }
        });
        let mut ps = vec![0f32; INPUT_SIZE * b];
        for r in 0..INPUT_SIZE {
            let fi = factor_index(r);
            for k in 0..b {
                ps[r * b + k] = self.psqt[r * b + k] + self.psqt[fi * b + k];
            }
        }
        write_f32s(&mut f, &ft)?;
        write_f32s(&mut f, &self.ft_b)?;
        write_f32s(&mut f, &ps)?;
        write_f32s(&mut f, &self.folded_extra())?;
        for t in [&self.l1_w, &self.l1_b, &self.l2_w, &self.l2_b, &self.l3_w, &self.l3_b] {
            write_f32s(&mut f, t)?;
        }
        f.flush()
    }

    /// Extra-feature rows with their factor rows folded in.
    pub(crate) fn folded_extra(&self) -> Vec<f32> {
        let l = self.arch.layout();
        let mut x = vec![0f32; self.arch.extra_rows() * HIDDEN_SIZE];
        x.par_chunks_mut(HIDDEN_SIZE).enumerate().for_each(|(r, row)| {
            let fr = l.factor_row(r);
            let (a, b) = (&self.x_w[r * HIDDEN_SIZE..(r + 1) * HIDDEN_SIZE], &self.x_w[fr * HIDDEN_SIZE..(fr + 1) * HIDDEN_SIZE]);
            for ((d, &x), &y) in row.iter_mut().zip(a).zip(b) {
                *d = x + y;
            }
        });
        x
    }

    /// Imports a raw interchange file for `arch` (with or without the PSQT tensor, detected
    /// from the file size). Factor rows are zero (the import is already folded) and a missing
    /// PSQT is zero.
    pub(crate) fn import_raw(path: &str, arch: NetArch) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
        let (full, no_psqt) = (Self::raw_sizes(&arch, true), Self::raw_sizes(&arch, false));
        let with_psqt = if bytes.len() == full.iter().sum::<usize>() * 4 {
            true
        } else if bytes.len() == no_psqt.iter().sum::<usize>() * 4 {
            false
        } else {
            return Err(bad(format!(
                "{} is {} bytes; expected {} (with PSQT) or {} (without) for {}",
                path,
                bytes.len(),
                full.iter().sum::<usize>() * 4,
                no_psqt.iter().sum::<usize>() * 4,
                arch.describe()
            )));
        };
        let mut it = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c));
        let mut take = |n: usize| -> Vec<f32> { it.by_ref().take(n).collect() };
        let s = Self::sizes(&arch);
        let mut ft_w = take(INPUT_SIZE * HIDDEN_SIZE);
        ft_w.resize(s[0], 0.0);
        let ft_b = take(s[1]);
        let mut psqt = if with_psqt { take(INPUT_SIZE * arch.buckets()) } else { Vec::new() };
        psqt.resize(s[2], 0.0);
        let mut x_w = take(arch.extra_rows() * HIDDEN_SIZE);
        x_w.resize(s[3], 0.0);
        let net = Self { arch, eval_k4: 0, ft_w, ft_b, psqt, x_w, l1_w: take(s[4]), l1_b: take(s[5]), l2_w: take(s[6]), l2_b: take(s[7]), l3_w: take(s[8]), l3_b: take(s[9]) };
        if net.tensors().iter().any(|t| t.iter().any(|v| !v.is_finite())) {
            return Err(bad(format!("{} contains non-finite weights", path)));
        }
        Ok(net)
    }

    pub(crate) fn load(path: &str) -> io::Result<Self> {
        Self::from_bytes(&fs::read(path)?, path)
    }

    /// Parses the bytes of a network file (`path` only names it in error messages); also used
    /// for the network a release build embeds.
    pub(crate) fn from_bytes(bytes: &[u8], path: &str) -> io::Result<Self> {
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
        if bytes.len() < 12 || &bytes[..8] != NET_MAGIC {
            return Err(bad(format!("{} has no RNNUENET header", path)));
        }
        let rd = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let version = rd(8);
        let (arch, header_words, eval_k4) = match version {
            NET_VERSION => {
                if bytes.len() < 8 + 4 * NET_HEADER_WORDS {
                    return Err(bad(format!("{} has a truncated v5 header", path)));
                }
                let mut h: Vec<u32> = (0..NET_HEADER_WORDS).map(|i| rd(8 + 4 * i)).collect();
                let eval_k4 = (h[NET_K_WORD] >> NET_K_SHIFT) as u16;
                h[NET_K_WORD] &= (1 << NET_K_SHIFT) - 1;
                (NetArch::from_header(&h).map_err(|e| bad(format!("{}: {}", path, e)))?, NET_HEADER_WORDS, eval_k4)
            }
            4 => {
                // v4 = HalfKAv2_hm + PSQT, CReLU, 8 stacks: exactly the v5 architecture without
                // extra blocks, so it loads for free.
                if bytes.len() < 8 + 4 * NET_V4_WORDS {
                    return Err(bad(format!("{} has a truncated v4 header", path)));
                }
                let h: Vec<u32> = (0..NET_V4_WORDS).map(|i| rd(8 + 4 * i)).collect();
                let tag = h[NET_BUCKET_WORD] >> 16;
                let scheme = BucketScheme::from_tag(tag)
                    .filter(|s| s.count() == 8)
                    .ok_or_else(|| bad(format!("{} uses unknown output-bucket scheme tag {} (known: 0 piece-count, 1 phase x pawns)", path, tag)))?;
                let want = [4, TRAIN_INPUT as u32, INPUT_SIZE as u32, HIDDEN_SIZE as u32, L2_SIZE as u32, L3_SIZE as u32, 8];
                let mut layout = h.clone();
                layout[NET_BUCKET_WORD] &= 0xFFFF;
                if layout != want {
                    return Err(bad(format!(
                        "{} has v4 layout {:?} but this build expects {:?} [version, train inputs, inputs, hidden, L2, L3, buckets]",
                        path, layout, want
                    )));
                }
                (NetArch { scheme, ..NetArch::default() }, NET_V4_WORDS, 0)
            }
            v => {
                return Err(bad(format!(
                    "{} is network version {} but {} reads versions 4 and 5 (2x{} FT): retrain with `train <epochs> <lambda> fresh` — all training data stays usable",
                    path, v, ENGINE_NAME, HIDDEN_SIZE
                )))
            }
        };
        let sizes = Self::sizes(&arch);
        let expected: usize = sizes.iter().sum::<usize>() * 4;
        let payload = &bytes[8 + 4 * header_words..];
        if payload.len() != expected {
            return Err(bad(format!("{} payload is {} bytes, expected {} for {}", path, payload.len(), expected, arch.describe())));
        }
        let mut it = payload.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c));
        let mut take = |n: usize| -> Vec<f32> { it.by_ref().take(n).collect() };
        let net = Self {
            arch,
            eval_k4,
            ft_w: take(sizes[0]),
            ft_b: take(sizes[1]),
            psqt: take(sizes[2]),
            x_w: take(sizes[3]),
            l1_w: take(sizes[4]),
            l1_b: take(sizes[5]),
            l2_w: take(sizes[6]),
            l2_b: take(sizes[7]),
            l3_w: take(sizes[8]),
            l3_b: take(sizes[9]),
        };
        if net.tensors().iter().any(|t| t.iter().any(|v| !v.is_finite())) {
            return Err(bad(format!("{} contains non-finite weights", path)));
        }
        Ok(net)
    }
}

/// Writes `v` as little-endian f32 in 256 KB blocks.
pub(crate) fn write_f32s(f: &mut impl Write, v: &[f32]) -> io::Result<()> {
    for chunk in v.chunks(1 << 16) {
        let mut buf = Vec::with_capacity(chunk.len() * 4);
        for x in chunk {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        f.write_all(&buf)?;
    }
    Ok(())
}

// ==========================================
// QUANTISED NETWORK (inference): i16 FT, i8 extra rows, i32 PSQT, i8 dense layers
// ==========================================

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct AccVec(pub(crate) [i16; HIDDEN_SIZE]);

impl AccVec {
    pub(crate) const ZERO: AccVec = AccVec([0; HIDDEN_SIZE]);
}

#[repr(C, align(64))]
pub(crate) struct Aligned<const N: usize>(pub(crate) [u8; N]);

/// PSQT entries are clamped so 33 summed rows can never overflow i32.
pub(crate) const PSQT_QUANT_LIMIT: i32 = i32::MAX / (MAX_ACTIVE as i32 + 1);

/// Round-half-away-from-zero quantisation shared by `QuantizedNet::from_f32` and the QAT
/// trainer's fake-quantised forward pass.
#[inline(always)]
pub(crate) fn quant(v: f32, scale: i32, limit: i32) -> i32 {
    (v * scale as f32).round().clamp(-limit as f32, limit as f32) as i32
}

/// Folded, quantised HalfKA row `f` (feature row + its factor row): the single definition
/// used by `QuantizedNet::from_f32` and the trainer's integer cache.
#[inline]
pub(crate) fn quant_ft_row(net: &NeuralNet, f: usize, row: &mut [i16]) {
    let a = &net.ft_w[f * HIDDEN_SIZE..(f + 1) * HIDDEN_SIZE];
    let fi = factor_index(f);
    let b = &net.ft_w[fi * HIDDEN_SIZE..(fi + 1) * HIDDEN_SIZE];
    for ((d, &x), &y) in row.iter_mut().zip(a).zip(b) {
        *d = quant(x + y, QA, FT_QUANT_LIMIT) as i16;
    }
}

/// Folded, quantised extra row `f` (threat / pawn-pair row + its factor row, i8 at the block
/// limit).
#[inline]
pub(crate) fn quant_x_row(net: &NeuralNet, f: usize, row: &mut [i8]) {
    let fr = net.arch.layout().factor_row(f);
    let lim = net.arch.extra_limit(f);
    let (a, b) = (&net.x_w[f * HIDDEN_SIZE..(f + 1) * HIDDEN_SIZE], &net.x_w[fr * HIDDEN_SIZE..(fr + 1) * HIDDEN_SIZE]);
    for ((d, &x), &y) in row.iter_mut().zip(a).zip(b) {
        *d = quant(x + y, QA, lim) as i8;
    }
}

/// Folded, quantised PSQT row `f` (one value per output stack).
#[inline]
pub(crate) fn quant_psqt_row(net: &NeuralNet, f: usize, row: &mut [i32]) {
    let b = net.arch.buckets();
    let fi = factor_index(f);
    let (a, c) = (&net.psqt[f * b..(f + 1) * b], &net.psqt[fi * b..(fi + 1) * b]);
    for ((d, &x), &y) in row.iter_mut().zip(a).zip(c) {
        *d = quant(x + y, Q_OUT as i32, PSQT_QUANT_LIMIT);
    }
}

/// The inference network: factor rows folded in and quantised (i16 FT rows at QA, i8 extra
/// rows at their block limit, i32 PSQT, i8 dense weights at QW in the sparse L1 layout). Built
/// only by `from_f32`, the same rounding the trainer's `QCache` uses.
pub(crate) struct QuantizedNet {
    pub(crate) arch: NetArch,
    /// The float net's output scale (`NeuralNet::eval_k4`), applied by `evaluate_x`.
    pub(crate) eval_k4: u16,
    pub(crate) ft_w: ZeroedArray<i16>,
    pub(crate) ft_b: AccVec,
    /// INPUT_SIZE x MAX_BUCKETS (unused stacks are zero).
    pub(crate) psqt: ZeroedArray<i32>,
    /// Extra-feature rows (threats, pawn pairs), i8, factor rows folded in.
    pub(crate) x_w: ZeroedArray<i8>,
    /// L1 weights in the group layout [bucket][input group of 4][output][4] (see `group_layout`),
    /// so each non-zero input group touches one contiguous 128-byte block.
    pub(crate) l1_w: ZeroedArray<i8>,
    pub(crate) l1_b: ZeroedArray<i32>,
    /// L2 weights, also in the group layout.
    pub(crate) l2_w: ZeroedArray<i8>,
    pub(crate) l2_b: ZeroedArray<i32>,
    pub(crate) l3_w: ZeroedArray<i8>,
    pub(crate) l3_b: Vec<i32>,
}

impl QuantizedNet {
    /// Folds the virtual factor rows into every row and quantises.
    pub(crate) fn from_f32(net: &NeuralNet) -> Self {
        let arch = net.arch;
        let b = arch.buckets();
        let mut ft_w = ZeroedArray::<i16>::zeroed(INPUT_SIZE * HIDDEN_SIZE);
        ft_w.par_chunks_mut(HIDDEN_SIZE).enumerate().for_each(|(f, row)| quant_ft_row(net, f, row));
        let mut ft_b = AccVec::ZERO;
        for (d, &s) in ft_b.0.iter_mut().zip(&net.ft_b) {
            *d = quant(s, QA, FT_QUANT_LIMIT) as i16;
        }
        let mut psqt = ZeroedArray::<i32>::zeroed(INPUT_SIZE * MAX_BUCKETS);
        psqt.par_chunks_mut(MAX_BUCKETS).enumerate().for_each(|(f, row)| quant_psqt_row(net, f, &mut row[..b]));
        let mut x_w = ZeroedArray::<i8>::zeroed(arch.extra_rows() * arch.x_lanes());
        x_w.par_chunks_mut(arch.x_lanes()).enumerate().for_each(|(f, row)| quant_x_row(net, f, row));
        let qi8 = |w: &[f32]| w.iter().map(|&v| quant(v, QW, 127) as i8).collect::<Vec<i8>>();
        let qbias = |w: &[f32]| w.iter().map(|&v| quant(v, Q_OUT as i32, i32::MAX / 4)).collect::<Vec<i32>>();
        Self {
            arch,
            eval_k4: net.eval_k4,
            ft_w,
            ft_b,
            psqt,
            x_w,
            l1_w: ZeroedArray::from_slice(&group_layout(&qi8(&net.l1_w), b, L1_IN)),
            l1_b: ZeroedArray::from_slice(&qbias(&net.l1_b)),
            l2_w: ZeroedArray::from_slice(&group_layout(&qi8(&net.l2_w), b, arch.l2_in())),
            l2_b: ZeroedArray::from_slice(&qbias(&net.l2_b)),
            l3_w: ZeroedArray::from_slice(&qi8(&net.l3_w)),
            l3_b: qbias(&net.l3_b),
        }
    }

    /// dst = src + sum(rows[adds]) - sum(rows[subs]); dst may alias src.
    ///
    /// # Safety
    /// `dst` and `src` must each point to HIDDEN_SIZE valid i16s (they may be equal), and
    /// every feature index must be < INPUT_SIZE.
    #[inline(always)]
    pub(crate) unsafe fn ft_update_raw(&self, dst: *mut i16, src: *const i16, adds: &[usize], subs: &[usize]) {
        debug_assert!(adds.iter().chain(subs).all(|&f| f < INPUT_SIZE));
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512() {
                // SAFETY: AVX-512 is available (checked); pointer contract forwarded from the caller.
                unsafe { ft_update_avx512(&self.ft_w, dst, src, adds, subs) };
                return;
            }
            if has_avx2() {
                // SAFETY: AVX2 is available (checked); pointer contract forwarded from the caller.
                unsafe { ft_update_avx2(&self.ft_w, dst, src, adds, subs) };
                return;
            }
        }
        // SAFETY: pointer contract forwarded from the caller.
        unsafe { ft_update_scalar(&self.ft_w, dst, src, adds, subs) }
    }

    #[inline(always)]
    pub(crate) fn update_copy(&self, dst: &mut AccVec, src: &AccVec, adds: &[usize], subs: &[usize]) {
        // SAFETY: both buffers hold HIDDEN_SIZE i16s and every feature index < INPUT_SIZE.
        unsafe { self.ft_update_raw(dst.0.as_mut_ptr(), src.0.as_ptr(), adds, subs) }
    }

    #[inline(always)]
    pub(crate) fn update_in_place(&self, acc: &mut AccVec, adds: &[usize], subs: &[usize]) {
        let p = acc.0.as_mut_ptr();
        // SAFETY: aliasing is supported by both kernels (each chunk is loaded before stored).
        unsafe { self.ft_update_raw(p, p as *const i16, adds, subs) }
    }

    /// Extra accumulator: dst = src + sum(x_w[adds]) - sum(x_w[subs]) with i8 rows widened
    /// to i16 (wrapping, like the FT update).
    #[inline(always)]
    pub(crate) fn x_update(&self, dst: &mut AccVec, src: &AccVec, adds: &[u32], subs: &[u32]) {
        debug_assert!(adds.iter().chain(subs).all(|&f| (f as usize) < self.arch.extra_rows()));
        let lanes = self.arch.x_lanes();
        #[cfg(target_arch = "x86_64")]
        {
            // Both kernels: dst / src hold HIDDEN_SIZE i16s; every row index is below extra_rows, so
            // its HIDDEN_SIZE bytes lie inside x_w (asserted in debug builds and guaranteed by the
            // feature functions).
            if has_avx512() {
                // SAFETY: AVX-512 available (checked); bounds as above.
                unsafe { x_update_avx512(&self.x_w, dst.0.as_mut_ptr(), src.0.as_ptr(), adds, subs, lanes) };
                return;
            }
            if has_avx2() {
                // SAFETY: AVX2 available (checked); bounds as above.
                unsafe { x_update_avx2(&self.x_w, dst.0.as_mut_ptr(), src.0.as_ptr(), adds, subs, lanes) };
                return;
            }
        }
        x_update_scalar(&self.x_w, dst, src, adds, subs, lanes);
    }

    /// dst = src + sum(psqt[adds]) - sum(psqt[subs]) over MAX_BUCKETS lanes.
    #[inline(always)]
    pub(crate) fn psqt_update(&self, dst: &mut [i32; MAX_BUCKETS], src: &[i32; MAX_BUCKETS], adds: &[usize], subs: &[usize]) {
        debug_assert!(adds.iter().chain(subs).all(|&f| f < INPUT_SIZE));
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512() {
                // SAFETY: AVX-512 available; feature indices < INPUT_SIZE (debug-checked above).
                unsafe { psqt_update_avx512(&self.psqt, dst, src, adds, subs) };
                return;
            }
            if has_avx2() {
                // SAFETY: AVX2 available; feature indices < INPUT_SIZE (debug-checked above).
                unsafe { psqt_update_avx2(&self.psqt, dst, src, adds, subs) };
                return;
            }
        }
        psqt_update_scalar(&self.psqt, dst, src, adds, subs);
    }

    /// The extra accumulator straight from the board (`scope`: see `FeatureScope`).
    pub(crate) fn x_refresh(&self, acc: &mut AccVec, b: &Board, persp: usize, scope: FeatureScope) {
        let mut feats = [0u32; MAX_X_FEATURES];
        let n = extra_features(b, persp, self.arch.layout(), scope, &mut feats);
        let zero = AccVec::ZERO;
        self.x_update(acc, &zero, &feats[..n], &[]);
    }

    /// Accumulator straight from the board (bias + every active feature), without a Finny
    /// table: used for one-off evaluations (`d` / `eval`, `evaluate_static`). Bit-identical to
    /// `FinnyTable::refresh_full` because i16 / i32 wrapping addition is order-independent.
    pub(crate) fn refresh_from_board(&self, acc: &mut Accumulator, b: &Board) {
        for persp in [WHITE, BLACK] {
            let ksq = b.king_sq(persp);
            let mut feats = [0usize; MAX_ACTIVE];
            let mut n = 0;
            let mut occ = b.occ[2];
            while occ != 0 {
                let sq = pop_lsb(&mut occ);
                feats[n] = feature_index(persp, ksq, b.mailbox[sq] as usize, sq);
                n += 1;
            }
            acc.v[persp] = self.ft_b;
            self.update_in_place(&mut acc.v[persp], &feats[..n], &[]);
            let zero = [0i32; MAX_BUCKETS];
            self.psqt_update(&mut acc.psqt[persp], &zero, &feats[..n], &[]);
            acc.valid[persp] = true;
            if self.arch.has_extra() {
                self.x_refresh(&mut acc.x[persp], b, persp, FeatureScope::Full);
                acc.x_valid[persp] = true;
            }
        }
    }

    /// Software prefetch of the feature-transformer row (2 KiB = 32 cache lines) and the PSQT
    /// row of feature `f`. Rows are touched again by the lazy replay a few hundred cycles later
    /// (after the TT probe and draw checks), which hides part of the L2/L3 latency.
    #[inline(always)]
    pub(crate) fn prefetch_feature(&self, f: usize) {
        debug_assert!(f < INPUT_SIZE);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `_mm_prefetch` (SSE, baseline on x86_64) never faults and has no memory-safety
        // preconditions; the addresses are computed with wrapping arithmetic.
        unsafe {
            use std::arch::x86_64::*;
            let row = self.ft_w.as_ptr().wrapping_add(f * HIDDEN_SIZE) as *const i8;
            for line in 0..(HIDDEN_SIZE * 2 / 64) {
                _mm_prefetch::<_MM_HINT_T0>(row.wrapping_add(line * 64));
            }
            _mm_prefetch::<_MM_HINT_T0>(self.psqt.as_ptr().wrapping_add(f * MAX_BUCKETS) as *const i8);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = f;
    }

    /// Pairwise activation: out[i] = (clamp(a[i]) * clamp(a[i + PAIR_SIZE])) >> 9, in [0, 127].
    #[inline(always)]
    pub(crate) fn pairwise(acc: &AccVec, out: &mut [u8]) {
        assert_eq!(out.len(), PAIR_SIZE);
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512() {
                // SAFETY: AVX-512 available; out.len() == PAIR_SIZE (asserted).
                unsafe { pairwise_avx512(acc, out) };
                return;
            }
            if has_avx2() {
                // SAFETY: AVX2 available; out.len() == PAIR_SIZE (asserted).
                unsafe { pairwise_avx2(acc, out) };
                return;
            }
        }
        pairwise_scalar(acc, out);
    }

    /// Pairwise activation of HalfKA + extra accumulators: the pre-activation is a + x (summed
    /// with i16 saturation, which cannot change the [0, 255] clamp), then as `pairwise`.
    #[inline(always)]
    pub(crate) fn pairwise_sum(acc: &AccVec, x: &AccVec, out: &mut [u8]) {
        assert_eq!(out.len(), PAIR_SIZE);
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512() {
                // SAFETY: AVX-512 available; out.len() == PAIR_SIZE (asserted).
                unsafe { pairwise_sum_avx512(acc, x, out) };
                return;
            }
            if has_avx2() {
                // SAFETY: AVX2 available; out.len() == PAIR_SIZE (asserted).
                unsafe { pairwise_sum_avx2(acc, x, out) };
                return;
            }
        }
        pairwise_sum_scalar(acc, x, out);
    }

    /// `pairwise_sum` when the extra accumulator is zero from lane `lanes` (<= PAIR_SIZE) on: the second factors of
    /// the products come from the HalfKA accumulator alone.
    #[inline(always)]
    pub(crate) fn pairwise_part(acc: &AccVec, x: &AccVec, lanes: usize, out: &mut [u8]) {
        assert!(out.len() == PAIR_SIZE && lanes <= PAIR_SIZE && lanes.is_multiple_of(64));
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512() {
                // SAFETY: AVX-512 available; lengths asserted.
                unsafe { pairwise_part_avx512(acc, x, lanes, out) };
                return;
            }
            if has_avx2() {
                // SAFETY: AVX2 available; lengths asserted.
                unsafe { pairwise_part_avx2(acc, x, lanes, out) };
                return;
            }
        }
        pairwise_part_scalar(acc, x, lanes, out);
    }

    /// u8 x i8 dot product (length multiple of 32) via maddubs / madd.
    #[inline(always)]
    pub(crate) fn dot_u8_i8(x: &[u8], w: &[i8]) -> i32 {
        assert!(x.len() == w.len() && x.len().is_multiple_of(32));
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: AVX2 available; equal lengths, multiple of 32 (asserted).
            return unsafe { dot_u8_i8_avx2(x, w) };
        }
        dot_u8_i8_scalar(x, w)
    }

    /// One clipped-ReLU layer of 32 outputs fed by the listed 4-byte groups of its input (the other
    /// groups are zero): out[o] = clamp((bias[o] + sum over groups g of x[4g..4g+4] . w[g][o]) >> 6).
    #[inline(always)]
    pub(crate) fn layer32(x: &[u8], groups: &[u16], w: &[i8], bias: &[i32], out: &mut [u8; 32]) {
        assert!(w.len() == x.len() * 32 && bias.len() == 32 && groups.len() <= x.len() / 4);
        debug_assert!(groups.iter().all(|&g| (g as usize) < x.len() / 4));
        #[cfg(target_arch = "x86_64")]
        {
            // All kernels: shapes asserted above, group ids < x.len() / 4 by construction.
            let simd = simd_flags();
            if simd & (SIMD_AVX512 | SIMD_VNNI512 | SIMD_AVXVNNI) != 0 {
                // SAFETY: the instruction set of the chosen kernel is available (checked bits).
                unsafe {
                    if simd & SIMD_VNNI512 != 0 {
                        layer32_vnni512(x, groups, w, bias, out);
                    } else if simd & SIMD_AVX512 != 0 {
                        layer32_avx512(x, groups, w, bias, out);
                    } else {
                        layer32_avxvnni(x, groups, w, bias, out);
                    }
                }
                return;
            }
            if has_avx2() {
                // SAFETY: AVX2 available (checked).
                unsafe { layer32_avx2(x, groups, w, bias, out) };
                return;
            }
        }
        layer32_scalar(x, groups, w, bias, out);
    }

    /// Dense head output in Q_OUT (8128) units for the perspective pair (us, them); `xs` are
    /// the extra accumulators of both perspectives (the search may keep them at an ancestor).
    pub(crate) fn forward_mlp_x(&self, acc: &Accumulator, xs: [&AccVec; 2], stm: usize, bucket: usize) -> i32 {
        let mut x = Aligned([0u8; L1_IN]);
        for (half, persp) in [(0usize, stm), (1, 1 - stm)] {
            let out = &mut x.0[half * PAIR_SIZE..(half + 1) * PAIR_SIZE];
            if self.arch.has_extra() {
                if self.arch.xw == 0 {
                    Self::pairwise_sum(&acc.v[persp], xs[persp], out);
                } else {
                    Self::pairwise_part(&acc.v[persp], xs[persp], self.arch.x_lanes(), out);
                }
            } else {
                Self::pairwise(&acc.v[persp], out);
            }
        }
        // Sparse L1: most pairwise outputs are zero, so only non-zero 4-byte input groups are
        // multiplied. Bit-identical to the dense layer (zero groups add exactly 0).
        let mut groups = [0u16; L1_GROUPS];
        let n = nnz_groups(&x.0, &mut groups);
        let mut h1 = Aligned([0u8; L2_SIZE]);
        Self::layer32(
            &x.0,
            &groups[..n],
            &self.l1_w[bucket * L1_IN * L2_SIZE..(bucket + 1) * L1_IN * L2_SIZE],
            &self.l1_b[bucket * L2_SIZE..(bucket + 1) * L2_SIZE],
            &mut h1.0,
        );
        let mut a2 = Aligned([0u8; 2 * L2_SIZE]);
        let l2_in = self.arch.l2_in();
        match self.arch.act {
            Activation::CReLU => a2.0[..L2_SIZE].copy_from_slice(&h1.0),
            Activation::SCReLU => {
                for (d, &c) in a2.0.iter_mut().zip(&h1.0) {
                    *d = sqr_act(c);
                }
            }
            Activation::Dual => {
                a2.0[..L2_SIZE].copy_from_slice(&h1.0);
                for (d, &c) in a2.0[L2_SIZE..].iter_mut().zip(&h1.0) {
                    *d = sqr_act(c);
                }
            }
        }
        let mut h2 = Aligned([0u8; L3_SIZE]);
        Self::layer32(
            &a2.0[..l2_in],
            &ALL_GROUPS[..l2_in / 4],
            &self.l2_w[bucket * L3_SIZE * l2_in..(bucket + 1) * L3_SIZE * l2_in],
            &self.l2_b[bucket * L3_SIZE..(bucket + 1) * L3_SIZE],
            &mut h2.0,
        );
        let r = bucket * L3_SIZE;
        self.l3_b[bucket] + Self::dot_u8_i8(&h2.0, &self.l3_w[r..r + L3_SIZE])
    }

    #[cfg(test)]
    pub(crate) fn forward_mlp(&self, acc: &Accumulator, stm: usize, bucket: usize) -> i32 {
        self.forward_mlp_x(acc, [&acc.x[0], &acc.x[1]], stm, bucket)
    }

    pub(crate) fn evaluate(&self, acc: &Accumulator, stm: usize, bucket: usize) -> i32 {
        self.evaluate_x(acc, [&acc.x[0], &acc.x[1]], stm, bucket)
    }

    pub(crate) fn evaluate_x(&self, acc: &Accumulator, xs: [&AccVec; 2], stm: usize, bucket: usize) -> i32 {
        let mlp = i64::from(self.forward_mlp_x(acc, xs, stm, bucket));
        let psqt = (i64::from(acc.psqt[stm][bucket]) - i64::from(acc.psqt[1 - stm][bucket])) / 2;
        let cp = ((mlp + psqt) * EVAL_SCALE as i64 / Q_OUT).clamp(-(EVAL_MAX as i64), EVAL_MAX as i64);
        apply_eval_k(cp, self.eval_k4).clamp(-(EVAL_MAX as i64), EVAL_MAX as i64) as i32
    }
}

// ---------------------------------------------------------------------------------------
// Inference kernels: one scalar reference and one AVX2 version of each (`simd.rs` has the AVX-512
// and VNNI versions and the detection). `has_avx2` is a compile-time `true` when the build's target
// has AVX2 (so that dispatch folds away and the AVX2 bodies inline) and a cached CPUID check
// otherwise, so a generic `cargo build --release` still runs AVX2 on capable CPUs. All versions
// compute exactly the same integers: the vector code uses wrapping i16 / i32 adds like the scalar
// code, `mulhi(x << 7, y) == (x * y) >> 9` for x, y in [0, 255], and maddubs never saturates
// (inputs <= 127, |w| <= 127).
// ---------------------------------------------------------------------------------------

/// # Safety
/// `dst` / `src` point to HIDDEN_SIZE i16s (may alias); feature indices < INPUT_SIZE.
pub(crate) unsafe fn ft_update_scalar(w: &[i16], dst: *mut i16, src: *const i16, adds: &[usize], subs: &[usize]) {
    let mut tmp = [0i16; HIDDEN_SIZE];
    // SAFETY: `src` is valid for HIDDEN_SIZE reads (caller contract); `tmp` is a separate
    // local, so the copies never overlap even when dst == src.
    unsafe { std::ptr::copy_nonoverlapping(src, tmp.as_mut_ptr(), HIDDEN_SIZE) };
    for &f in adds {
        for (t, &r) in tmp.iter_mut().zip(&w[f * HIDDEN_SIZE..(f + 1) * HIDDEN_SIZE]) {
            *t = t.wrapping_add(r);
        }
    }
    for &f in subs {
        for (t, &r) in tmp.iter_mut().zip(&w[f * HIDDEN_SIZE..(f + 1) * HIDDEN_SIZE]) {
            *t = t.wrapping_sub(r);
        }
    }
    // SAFETY: `dst` is valid for HIDDEN_SIZE writes (caller contract).
    unsafe { std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, HIDDEN_SIZE) };
}

/// Lanes per register tile of the AVX2 accumulator kernels: 16 ymm registers of 16 i16 lanes.
pub(crate) const ACC_TILE: usize = 256;
const _: () = assert!(HIDDEN_SIZE.is_multiple_of(ACC_TILE), "FT widths are multiples of the 256-lane register tile");
/// Lanes of one `x_update_avx2` tile: half a register file, because every i8 row needs a register for the
/// widened values as well (16 accumulator registers would be spilled and reloaded for every row).
pub(crate) const X_TILE: usize = 128;

/// Register-tiled: each 256-lane tile of the accumulator stays in 16 registers while every row
/// adds / subtracts its contiguous 512-byte slice, so row reads are sequential and each row
/// address is computed once per tile.
///
/// # Safety
/// The CPU supports AVX2, plus the `ft_update_scalar` pointer contract.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn ft_update_avx2(w: &[i16], dst: *mut i16, src: *const i16, adds: &[usize], subs: &[usize]) {
    use std::arch::x86_64::*;
    debug_assert!(adds.iter().chain(subs).all(|&f| (f + 1) * HIDDEN_SIZE <= w.len()));
    let wp = w.as_ptr();
    // SAFETY: tile `t` covers lanes [t, t + 256) < HIDDEN_SIZE of dst / src (caller contract)
    // and of row f, which lies inside `w` for f < INPUT_SIZE. Each tile is fully loaded before
    // it is stored, so dst == src is fine.
    unsafe {
        for t in (0..HIDDEN_SIZE).step_by(ACC_TILE) {
            let mut r = [_mm256_setzero_si256(); ACC_TILE / 16];
            for (k, v) in r.iter_mut().enumerate() {
                *v = _mm256_loadu_si256(src.add(t + 16 * k) as *const __m256i);
            }
            for &f in adds {
                let row = wp.add(f * HIDDEN_SIZE + t);
                for (k, v) in r.iter_mut().enumerate() {
                    *v = _mm256_add_epi16(*v, _mm256_loadu_si256(row.add(16 * k) as *const __m256i));
                }
            }
            for &f in subs {
                let row = wp.add(f * HIDDEN_SIZE + t);
                for (k, v) in r.iter_mut().enumerate() {
                    *v = _mm256_sub_epi16(*v, _mm256_loadu_si256(row.add(16 * k) as *const __m256i));
                }
            }
            for (k, v) in r.iter().enumerate() {
                _mm256_storeu_si256(dst.add(t + 16 * k) as *mut __m256i, *v);
            }
        }
    }
}

/// Scalar reference of `QuantizedNet::x_update` (wrapping i16 adds of i8 rows).
pub(crate) fn x_update_scalar(w: &[i8], dst: &mut AccVec, src: &AccVec, adds: &[u32], subs: &[u32], lanes: usize) {
    let mut tmp = src.0;
    for &f in adds {
        let f = f as usize;
        for (t, &r) in tmp.iter_mut().zip(&w[f * lanes..(f + 1) * lanes]) {
            *t = t.wrapping_add(i16::from(r));
        }
    }
    for &f in subs {
        let f = f as usize;
        for (t, &r) in tmp.iter_mut().zip(&w[f * lanes..(f + 1) * lanes]) {
            *t = t.wrapping_sub(i16::from(r));
        }
    }
    dst.0 = tmp;
}

/// Register-tiled like `ft_update_avx2`: tiles of `X_TILE` lanes, then one 64-lane tile when `lanes` is not
/// a multiple of X_TILE (a quarter of a 768-lane accumulator is 192 lanes). i8 rows are sign-extended 16
/// lanes at a time.
///
/// # Safety
/// The CPU supports AVX2; `dst` / `src` point to HIDDEN_SIZE i16s (they may alias); `lanes` is a multiple of
/// 64 and at most HIDDEN_SIZE; every row index f satisfies (f + 1) * lanes <= w.len().
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn x_update_avx2(w: &[i8], dst: *mut i16, src: *const i16, adds: &[u32], subs: &[u32], lanes: usize) {
    debug_assert!(lanes <= HIDDEN_SIZE && lanes.is_multiple_of(64) && adds.iter().chain(subs).all(|&f| (f as usize + 1) * lanes <= w.len()));
    let mut t = 0;
    // SAFETY: every tile ends at or before `lanes` (the 64-lane tiles only start below `lanes`, a multiple
    // of 64), which is the contract of `x_tile_avx2`.
    unsafe {
        while t + X_TILE <= lanes {
            x_tile_avx2::<{ X_TILE / 16 }>(w, dst, src, adds, subs, lanes, t);
            t += X_TILE;
        }
        while t < lanes {
            x_tile_avx2::<4>(w, dst, src, adds, subs, lanes, t);
            t += 64;
        }
    }
}

/// One tile of `x_update_avx2`: lanes [t, t + 16 * N) of dst = src + the add rows - the sub rows.
///
/// # Safety
/// The contract of `x_update_avx2`, and t + 16 * N <= lanes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn x_tile_avx2<const N: usize>(w: &[i8], dst: *mut i16, src: *const i16, adds: &[u32], subs: &[u32], lanes: usize, t: usize) {
    use std::arch::x86_64::*;
    let wp = w.as_ptr();
    // SAFETY: lanes [t, t + 16 * N) of dst / src and bytes [t, t + 16 * N) of row f are in bounds by the
    // contract; the tile is loaded before it is stored (aliasing is fine).
    unsafe {
        let mut r = [_mm256_setzero_si256(); N];
        for (k, v) in r.iter_mut().enumerate() {
            *v = _mm256_loadu_si256(src.add(t + 16 * k) as *const __m256i);
        }
        for &f in adds {
            let row = wp.add(f as usize * lanes + t);
            for (k, v) in r.iter_mut().enumerate() {
                *v = _mm256_add_epi16(*v, _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * k) as *const __m128i)));
            }
        }
        for &f in subs {
            let row = wp.add(f as usize * lanes + t);
            for (k, v) in r.iter_mut().enumerate() {
                *v = _mm256_sub_epi16(*v, _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * k) as *const __m128i)));
            }
        }
        for (k, v) in r.iter().enumerate() {
            _mm256_storeu_si256(dst.add(t + 16 * k) as *mut __m256i, *v);
        }
    }
}

/// Scalar reference of `QuantizedNet::psqt_update`.
pub(crate) fn psqt_update_scalar(w: &[i32], dst: &mut [i32; MAX_BUCKETS], src: &[i32; MAX_BUCKETS], adds: &[usize], subs: &[usize]) {
    *dst = *src;
    for &f in adds {
        for (d, &x) in dst.iter_mut().zip(&w[f * MAX_BUCKETS..(f + 1) * MAX_BUCKETS]) {
            *d = d.wrapping_add(x);
        }
    }
    for &f in subs {
        for (d, &x) in dst.iter_mut().zip(&w[f * MAX_BUCKETS..(f + 1) * MAX_BUCKETS]) {
            *d = d.wrapping_sub(x);
        }
    }
}

/// # Safety
/// The CPU supports AVX2; every feature index f satisfies (f + 1) * MAX_BUCKETS <= w.len().
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn psqt_update_avx2(w: &[i32], dst: &mut [i32; MAX_BUCKETS], src: &[i32; MAX_BUCKETS], adds: &[usize], subs: &[usize]) {
    use std::arch::x86_64::*;
    const _: () = assert!(MAX_BUCKETS == 16, "one PSQT row must be exactly two __m256i");
    debug_assert!(adds.iter().chain(subs).all(|&f| (f + 1) * MAX_BUCKETS <= w.len()));
    let wp = w.as_ptr();
    // SAFETY: src / dst are 16 x i32 = 64 bytes; row f (64 bytes) is in bounds (caller contract).
    unsafe {
        let mut lo = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
        let mut hi = _mm256_loadu_si256(src.as_ptr().add(8) as *const __m256i);
        for &f in adds {
            lo = _mm256_add_epi32(lo, _mm256_loadu_si256(wp.add(f * MAX_BUCKETS) as *const __m256i));
            hi = _mm256_add_epi32(hi, _mm256_loadu_si256(wp.add(f * MAX_BUCKETS + 8) as *const __m256i));
        }
        for &f in subs {
            lo = _mm256_sub_epi32(lo, _mm256_loadu_si256(wp.add(f * MAX_BUCKETS) as *const __m256i));
            hi = _mm256_sub_epi32(hi, _mm256_loadu_si256(wp.add(f * MAX_BUCKETS + 8) as *const __m256i));
        }
        _mm256_storeu_si256(dst.as_mut_ptr() as *mut __m256i, lo);
        _mm256_storeu_si256(dst.as_mut_ptr().add(8) as *mut __m256i, hi);
    }
}

/// Scalar reference of `QuantizedNet::pairwise`: clamp to [0, 255], products >> 9.
pub(crate) fn pairwise_scalar(acc: &AccVec, out: &mut [u8]) {
    for (i, o) in out.iter_mut().enumerate().take(PAIR_SIZE) {
        let x = i32::from(acc.0[i]).clamp(0, QA);
        let y = i32::from(acc.0[i + PAIR_SIZE]).clamp(0, QA);
        *o = ((x * y) >> PAIR_SHIFT) as u8;
    }
}

/// Scalar reference of `QuantizedNet::pairwise_sum` (FT plus extra accumulator).
pub(crate) fn pairwise_sum_scalar(acc: &AccVec, xa: &AccVec, out: &mut [u8]) {
    for (i, o) in out.iter_mut().enumerate().take(PAIR_SIZE) {
        let x = (i32::from(acc.0[i]) + i32::from(xa.0[i])).clamp(0, QA);
        let y = (i32::from(acc.0[i + PAIR_SIZE]) + i32::from(xa.0[i + PAIR_SIZE])).clamp(0, QA);
        *o = ((x * y) >> PAIR_SHIFT) as u8;
    }
}

/// # Safety
/// The CPU supports AVX2 and out.len() >= PAIR_SIZE.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pairwise_avx2(acc: &AccVec, out: &mut [u8]) {
    use std::arch::x86_64::*;
    debug_assert!(out.len() >= PAIR_SIZE);
    let a = acc.0.as_ptr();
    // SAFETY: reads a[i .. i + 32] and a[PAIR_SIZE + i .. PAIR_SIZE + i + 32] for
    // i < PAIR_SIZE step 32 (PAIR_SIZE % 32 == 0), all < HIDDEN_SIZE; writes out[i .. i + 32].
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        // Capped at QA only: a negative second factor gives a negative product, which packs to 0.
        let cap = |off: usize| _mm256_min_epi16(_mm256_loadu_si256(a.add(off) as *const __m256i), qa);
        for i in (0..PAIR_SIZE).step_by(32) {
            let (x0, x1) = (_mm256_max_epi16(cap(i), zero), _mm256_max_epi16(cap(i + 16), zero));
            let (y0, y1) = (cap(PAIR_SIZE + i), cap(PAIR_SIZE + i + 16));
            // (x << 7) * y >> 16 == x * y >> 9 for x, y in [0, 255]; x << 7 <= 32_640 fits i16.
            let p0 = _mm256_mulhi_epi16(_mm256_slli_epi16(x0, 7), y0);
            let p1 = _mm256_mulhi_epi16(_mm256_slli_epi16(x1, 7), y1);
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0b11_01_10_00);
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, packed);
        }
    }
}

/// # Safety
/// The CPU supports AVX2 and out.len() >= PAIR_SIZE.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pairwise_sum_avx2(acc: &AccVec, xa: &AccVec, out: &mut [u8]) {
    use std::arch::x86_64::*;
    debug_assert!(out.len() >= PAIR_SIZE);
    let (a, x) = (acc.0.as_ptr(), xa.0.as_ptr());
    // SAFETY: as in `pairwise_avx2`, for both accumulators. Saturating adds equal the true sum
    // whenever it lies in i16, and saturate to +-32767 otherwise, which the [0, 255] clamp maps
    // to the same value as the true sum.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let cap = |off: usize| {
            let s = _mm256_adds_epi16(_mm256_loadu_si256(a.add(off) as *const __m256i), _mm256_loadu_si256(x.add(off) as *const __m256i));
            _mm256_min_epi16(s, qa)
        };
        for i in (0..PAIR_SIZE).step_by(32) {
            let (x0, x1) = (_mm256_max_epi16(cap(i), zero), _mm256_max_epi16(cap(i + 16), zero));
            let (y0, y1) = (cap(PAIR_SIZE + i), cap(PAIR_SIZE + i + 16));
            let p0 = _mm256_mulhi_epi16(_mm256_slli_epi16(x0, 7), y0);
            let p1 = _mm256_mulhi_epi16(_mm256_slli_epi16(x1, 7), y1);
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0b11_01_10_00);
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, packed);
        }
    }
}

/// Scalar reference of `QuantizedNet::pairwise_part`.
pub(crate) fn pairwise_part_scalar(acc: &AccVec, xa: &AccVec, lanes: usize, out: &mut [u8]) {
    for (i, o) in out.iter_mut().enumerate().take(PAIR_SIZE) {
        let extra = if i < lanes { i32::from(xa.0[i]) } else { 0 };
        let x = (i32::from(acc.0[i]) + extra).clamp(0, QA);
        let y = i32::from(acc.0[i + PAIR_SIZE]).clamp(0, QA);
        *o = ((x * y) >> PAIR_SHIFT) as u8;
    }
}

/// # Safety
/// The CPU supports AVX2, out.len() >= PAIR_SIZE, `lanes` <= PAIR_SIZE is a multiple of 32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn pairwise_part_avx2(acc: &AccVec, xa: &AccVec, lanes: usize, out: &mut [u8]) {
    use std::arch::x86_64::*;
    debug_assert!(out.len() >= PAIR_SIZE && lanes <= PAIR_SIZE && lanes.is_multiple_of(32));
    let (a, x) = (acc.0.as_ptr(), xa.0.as_ptr());
    // SAFETY: as in `pairwise_avx2` for `acc`; `xa` is read at i .. i + 32 for i < lanes only.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let ld = |p: *const i16| _mm256_loadu_si256(p as *const __m256i);
        for i in (0..PAIR_SIZE).step_by(32) {
            let (mut x0, mut x1) = (ld(a.add(i)), ld(a.add(i + 16)));
            if i < lanes {
                x0 = _mm256_adds_epi16(x0, ld(x.add(i)));
                x1 = _mm256_adds_epi16(x1, ld(x.add(i + 16)));
            }
            x0 = _mm256_min_epi16(_mm256_max_epi16(x0, zero), qa);
            x1 = _mm256_min_epi16(_mm256_max_epi16(x1, zero), qa);
            let (y0, y1) = (_mm256_min_epi16(ld(a.add(PAIR_SIZE + i)), qa), _mm256_min_epi16(ld(a.add(PAIR_SIZE + i + 16)), qa));
            let p0 = _mm256_mulhi_epi16(_mm256_slli_epi16(x0, 7), y0);
            let p1 = _mm256_mulhi_epi16(_mm256_slli_epi16(x1, 7), y1);
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0b11_01_10_00);
            _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, packed);
        }
    }
}

/// Scalar reference of `QuantizedNet::dot_u8_i8`.
pub(crate) fn dot_u8_i8_scalar(x: &[u8], w: &[i8]) -> i32 {
    x.iter().zip(w).map(|(&a, &b)| i32::from(a) * i32::from(b)).sum()
}

/// # Safety
/// The CPU supports AVX2; x.len() == w.len() and the length is a multiple of 32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn dot_u8_i8_avx2(x: &[u8], w: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    debug_assert!(x.len() == w.len() && x.len().is_multiple_of(32));
    // SAFETY: 32-byte loads at c < len in steps of 32 (caller contract).
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_si256();
        for c in (0..x.len()).step_by(32) {
            let v = _mm256_loadu_si256(x.as_ptr().add(c) as *const __m256i);
            let ww = _mm256_loadu_si256(w.as_ptr().add(c) as *const __m256i);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(v, ww), ones));
        }
        hsum_epi32(acc)
    }
}

/// Dense reference of `QuantizedNet::layer32` (weights [output][input], every input).
#[cfg(test)]
pub(crate) fn forward_hidden_scalar(x: &[u8], w: &[i8], bias: &[i32], out: &mut [u8]) {
    let n_in = x.len();
    for (r, (o, &b)) in out.iter_mut().zip(bias).enumerate() {
        let v = b + dot_u8_i8_scalar(x, &w[r * n_in..(r + 1) * n_in]);
        *o = (v >> DENSE_SHIFT).clamp(0, QH) as u8;
    }
}

// ----- Layers of 32 outputs in the group layout (sparse L1, dense L2) --------------------

/// Number of 4-byte input groups of L1.
pub(crate) const L1_GROUPS: usize = L1_IN / 4;
const _: () = assert!(L2_SIZE == 32 && L3_SIZE == 32, "the layer32 kernels keep 32 outputs in registers");
const _: () = assert!(L1_GROUPS <= u16::MAX as usize);

/// The groups of a layer that is not sparse (L2: up to 2 * L2_SIZE inputs).
pub(crate) const ALL_GROUPS: [u16; 2 * L2_SIZE / 4] = {
    let mut g = [0u16; 2 * L2_SIZE / 4];
    let mut i = 0;
    while i < g.len() {
        g[i] = i as u16;
        i += 1;
    }
    g
};

/// Dense weights [bucket][output][input] -> group layout [bucket][group of 4 inputs][output][4]
/// of a layer with 32 outputs.
pub(crate) fn group_layout(dense: &[i8], buckets: usize, n_in: usize) -> Vec<i8> {
    assert!(n_in.is_multiple_of(4) && dense.len() == buckets * 32 * n_in);
    let groups = n_in / 4;
    let mut out = vec![0i8; dense.len()];
    for b in 0..buckets {
        for o in 0..32 {
            for i in 0..n_in {
                out[((b * groups + i / 4) * 32 + o) * 4 + i % 4] = dense[(b * 32 + o) * n_in + i];
            }
        }
    }
    out
}

/// Indices of the non-zero 4-byte groups of `x`, ascending; returns their count.
#[inline(always)]
pub(crate) fn nnz_groups(x: &[u8; L1_IN], out: &mut [u16; L1_GROUPS]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            // SAFETY: AVX-512 available; reads x in 64-byte steps (L1_IN % 64 == 0) and writes at most
            // L1_GROUPS indices.
            return unsafe { nnz_groups_avx512(x, out) };
        }
        if has_avx2() {
            // SAFETY: AVX2 available; reads x in 32-byte steps (L1_IN % 32 == 0) and writes at most
            // L1_GROUPS indices.
            return unsafe { nnz_groups_avx2(x, out) };
        }
    }
    nnz_groups_scalar(x, out)
}

/// Scalar reference of `nnz_groups`: indices of the non-zero 4-byte groups of the L1 input.
pub(crate) fn nnz_groups_scalar(x: &[u8; L1_IN], out: &mut [u16; L1_GROUPS]) -> usize {
    let mut n = 0;
    for (g, c) in x.as_chunks::<4>().0.iter().enumerate() {
        if *c != [0, 0, 0, 0] {
            out[n] = g as u16;
            n += 1;
        }
    }
    n
}

/// For every 8-bit mask, the positions of its set bits in ascending order (unused lanes 0).
pub(crate) const fn gen_nnz_lut() -> [[u16; 8]; 256] {
    let mut t = [[0u16; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut k, mut b) = (0, 0);
        while b < 8 {
            if m & (1 << b) != 0 {
                t[m][k] = b as u16;
                k += 1;
            }
            b += 1;
        }
        m += 1;
    }
    t
}

/// Byte mask -> positions of its set bits (the branchless nnz extraction).
pub(crate) static NNZ_LUT: [[u16; 8]; 256] = gen_nnz_lut();

/// Branchless: each 32-byte chunk (8 groups) stores the eight lookup-table indices of its
/// non-zero mask unconditionally and advances by the mask's popcount, so the result is the
/// same ascending list as `nnz_groups_scalar` without a data-dependent loop per chunk.
///
/// # Safety
/// The CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn nnz_groups_avx2(x: &[u8; L1_IN], out: &mut [u16; L1_GROUPS]) -> usize {
    use std::arch::x86_64::*;
    let mut n = 0;
    // SAFETY: 32-byte loads at c < L1_IN. Before chunk c at most c / 4 indices were written, so
    // the unconditional 8-lane store at out[n .. n + 8] ends at or below c / 4 + 8 <= L1_GROUPS
    // (c <= L1_IN - 32); lanes beyond the popcount are overwritten later or ignored.
    unsafe {
        let zero = _mm256_setzero_si256();
        let step = _mm_set1_epi16(8);
        let mut base = _mm_setzero_si128();
        for c in (0..L1_IN).step_by(32) {
            let v = _mm256_loadu_si256(x.as_ptr().add(c) as *const __m256i);
            let zero_groups = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero))) as u32;
            let live = !zero_groups & 0xFF;
            let idx = _mm_loadu_si128(NNZ_LUT.get_unchecked(live as usize).as_ptr() as *const __m128i);
            _mm_storeu_si128(out.as_mut_ptr().add(n) as *mut __m128i, _mm_add_epi16(base, idx));
            n += live.count_ones() as usize;
            base = _mm_add_epi16(base, step);
        }
    }
    n
}

/// Scalar reference of `QuantizedNet::layer32`.
pub(crate) fn layer32_scalar(x: &[u8], groups: &[u16], w: &[i8], bias: &[i32], out: &mut [u8; 32]) {
    let mut acc = [0i32; 32];
    acc.copy_from_slice(bias);
    for &g in groups {
        let g = g as usize;
        let xs = &x[4 * g..4 * g + 4];
        let block = &w[g * 128..(g + 1) * 128];
        for (a, ws) in acc.iter_mut().zip(block.as_chunks::<4>().0) {
            *a += xs.iter().zip(ws).map(|(&xi, &wi)| i32::from(xi) * i32::from(wi)).sum::<i32>();
        }
    }
    for (o, a) in out.iter_mut().zip(acc) {
        *o = (a >> DENSE_SHIFT).clamp(0, QH) as u8;
    }
}

/// # Safety
/// The CPU supports AVX2; w.len() == x.len() * 32, bias.len() == 32, every group < x.len() / 4.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn layer32_avx2(x: &[u8], groups: &[u16], w: &[i8], bias: &[i32], out: &mut [u8; 32]) {
    use std::arch::x86_64::*;
    debug_assert!(w.len() == x.len() * 32 && bias.len() == 32);
    // SAFETY: group g reads x[4g .. 4g + 4] (g < x.len() / 4) and w[128g .. 128g + 128]; bias and
    // out hold 32 entries = 4 x 8 lanes. maddubs cannot saturate: x <= 127, |w| <= 127.
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc = [
            _mm256_loadu_si256(bias.as_ptr() as *const __m256i),
            _mm256_loadu_si256(bias.as_ptr().add(8) as *const __m256i),
            _mm256_loadu_si256(bias.as_ptr().add(16) as *const __m256i),
            _mm256_loadu_si256(bias.as_ptr().add(24) as *const __m256i),
        ];
        let xp = x.as_ptr() as *const i32;
        for &g in groups {
            let g = g as usize;
            let xv = _mm256_set1_epi32(std::ptr::read_unaligned(xp.add(g)));
            let wp = w.as_ptr().add(g * 128);
            for (k, a) in acc.iter_mut().enumerate() {
                let wv = _mm256_loadu_si256(wp.add(32 * k) as *const __m256i);
                *a = _mm256_add_epi32(*a, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, wv), ones));
            }
        }
        store_clipped_avx2(acc[0], acc[1], acc[2], acc[3], out.as_mut_ptr());
    }
}

/// # Safety
/// The CPU supports AVX2 (register-only intrinsics otherwise).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn hsum_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
    _mm_cvtsi128_si32(s)
}

// ==========================================
// ACCUMULATORS + 64-STATE MIRROR-SAFE FINNY TABLE
// ==========================================

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct Accumulator {
    pub(crate) v: [AccVec; 2],
    /// Threat + pawn-pair accumulator (only used by nets with extra blocks).
    pub(crate) x: [AccVec; 2],
    pub(crate) psqt: [[i32; MAX_BUCKETS]; 2],
    pub(crate) valid: [bool; 2], // per perspective, so a king move only invalidates its own side
    pub(crate) x_valid: [bool; 2],
}

impl Accumulator {
    pub(crate) const EMPTY: Accumulator = Accumulator {
        v: [AccVec::ZERO; 2],
        x: [AccVec::ZERO; 2],
        psqt: [[0; MAX_BUCKETS]; 2],
        valid: [false; 2],
        x_valid: [false; 2],
    };
}

#[derive(Clone, Copy)]
pub(crate) struct FinnyEntry {
    pub(crate) acc: AccVec,
    pub(crate) psqt: [i32; MAX_BUCKETS],
    pub(crate) bbs: [u64; 12],
    pub(crate) valid: bool,
}

/// Finny (accumulator refresh) cache: per perspective and king state, the last accumulator
/// and board seen, so a king move refreshes by the piece difference instead of from scratch.
pub(crate) struct FinnyTable {
    pub(crate) entries: Box<[[FinnyEntry; FINNY_STATES]; 2]>,
}

impl FinnyTable {
    pub(crate) fn new() -> Self {
        let e = FinnyEntry {
            acc: AccVec::ZERO,
            psqt: [0; MAX_BUCKETS],
            bbs: [0; 12],
            valid: false,
        };
        Self {
            entries: heap_array([e; FINNY_STATES]),
        }
    }

    pub(crate) fn clear(&mut self) {
        for side in self.entries.iter_mut() {
            for e in side.iter_mut() {
                e.valid = false;
            }
        }
    }

    /// Brings `acc.v[persp]` / `acc.psqt[persp]` (the HalfKA part) up to date for `b` through
    /// the cached entry of the perspective's king state.
    pub(crate) fn refresh_side(&mut self, net: &QuantizedNet, acc: &mut Accumulator, b: &Board, persp: usize) {
        self.refresh_pieces(net, acc, &b.pieces, b.king_sq(persp), persp);
    }

    /// `refresh_side` for a position given by its piece bitboards and the king square of `persp`.
    pub(crate) fn refresh_pieces(&mut self, net: &QuantizedNet, acc: &mut Accumulator, pieces: &[u64; 12], ksq: usize, persp: usize) {
        let entry = &mut self.entries[persp][king_finny_state(ksq, persp)];
        if !entry.valid {
            entry.acc = net.ft_b;
            entry.psqt = [0; MAX_BUCKETS];
            entry.bbs = [0; 12];
            entry.valid = true;
        }
        let mut adds = [0usize; MAX_ACTIVE];
        let mut subs = [0usize; MAX_ACTIVE];
        let (mut na, mut ns) = (0, 0);
        for (p, &new) in pieces.iter().enumerate() {
            let old = entry.bbs[p];
            let mut removed = old & !new;
            while removed != 0 {
                subs[ns] = feature_index(persp, ksq, p, pop_lsb(&mut removed));
                ns += 1;
                if ns == MAX_ACTIVE {
                    let ps = entry.psqt;
                    net.update_in_place(&mut entry.acc, &[], &subs);
                    net.psqt_update(&mut entry.psqt, &ps, &[], &subs);
                    ns = 0;
                }
            }
            let mut added = new & !old;
            while added != 0 {
                adds[na] = feature_index(persp, ksq, p, pop_lsb(&mut added));
                na += 1;
                if na == MAX_ACTIVE {
                    let ps = entry.psqt;
                    net.update_in_place(&mut entry.acc, &adds, &[]);
                    net.psqt_update(&mut entry.psqt, &ps, &adds, &[]);
                    na = 0;
                }
            }
        }
        if na + ns > 0 {
            let ps = entry.psqt;
            net.update_in_place(&mut entry.acc, &adds[..na], &subs[..ns]);
            net.psqt_update(&mut entry.psqt, &ps, &adds[..na], &subs[..ns]);
        }
        entry.bbs = *pieces;
        acc.v[persp] = entry.acc;
        acc.psqt[persp] = entry.psqt;
        acc.valid[persp] = true;
    }

    /// Full refresh of both perspectives, extra blocks included (search scope: the root of a
    /// search, whose incremental updates skip threats onto kings).
    pub(crate) fn refresh_full(&mut self, net: &QuantizedNet, acc: &mut Accumulator, b: &Board) {
        for persp in [WHITE, BLACK] {
            self.refresh_side(net, acc, b, persp);
            if net.arch.has_extra() {
                net.x_refresh(&mut acc.x[persp], b, persp, FeatureScope::Search);
                acc.x_valid[persp] = true;
            }
        }
    }
}

/// (adds, n_adds, subs, n_subs) as (piece12, square) pairs.
pub(crate) type MoveDeltas = ([(usize, usize); 2], usize, [(usize, usize); 2], usize);

/// (piece12, square) deltas of a move: at most 2 additions and 2 removals.
pub(crate) fn move_deltas(before: &Board, m: Mv) -> MoveDeltas {
    let us = before.stm;
    let (from, to) = (m.from(), m.to());
    let p = before.mailbox[from] as usize;
    let mut adds = [(0, 0); 2];
    let mut subs = [(0, 0); 2];
    let (mut na, mut ns) = (0, 0);
    subs[ns] = (p, from);
    ns += 1;
    if m.is_ep() {
        subs[ns] = ((1 - us) * 6 + PAWN, to ^ 8);
        ns += 1;
    } else if m.is_capture() {
        subs[ns] = (before.mailbox[to] as usize, to);
        ns += 1;
    }
    adds[na] = (m.promo().map_or(p, |r| us * 6 + r), to);
    na += 1;
    if m.is_castle() {
        let (rf, rt) = before.castle_squares(us, m.flag());
        subs[ns] = (us * 6 + ROOK, rf);
        ns += 1;
        adds[na] = (us * 6 + ROOK, rt);
        na += 1;
    }
    (adds, na, subs, ns)
}

/// Eager two-board update (reference implementation for tests; the search uses the lazy
/// per-ply `Dirty` replay in `SearchContext::ensure_accumulator`).
#[cfg(test)]
pub(crate) fn update_accumulator(
    net: &QuantizedNet,
    finny: &mut FinnyTable,
    child: &mut Accumulator,
    parent: &Accumulator,
    before: &Board,
    m: Mv,
    after: &Board,
) {
    let us = before.stm;
    let (adds, na, subs, ns) = move_deltas(before, m);
    let king_move = before.mailbox[m.from()] as usize % 6 == KING;
    let layout = net.arch.layout();
    let mut pd = PairDelta::new();
    let mut scratch = *before;
    move_pair_delta(before, m, layout, &mut scratch, &mut pd);
    for persp in [WHITE, BLACK] {
        let ksq = after.king_sq(persp);
        if layout.any() {
            if persp_mirror(before.king_sq(persp)) != persp_mirror(ksq) {
                net.x_refresh(&mut child.x[persp], after, persp, FeatureScope::Search);
            } else {
                let (mut xa, mut xs) = ([0u32; MAX_DELTA_PAIRS], [0u32; MAX_DELTA_PAIRS]);
                let (n_a, n_s) = delta_features(&pd, persp, ksq, layout, &mut xa, &mut xs);
                net.x_update(&mut child.x[persp], &parent.x[persp], &xa[..n_a], &xs[..n_s]);
            }
            child.x_valid[persp] = true;
        }
        if persp == us && king_move && king_finny_state(before.king_sq(persp), persp) != king_finny_state(ksq, persp) {
            finny.refresh_side(net, child, after, persp);
            continue;
        }
        let mut fa = [0usize; 2];
        let mut fs = [0usize; 2];
        for i in 0..na {
            fa[i] = feature_index(persp, ksq, adds[i].0, adds[i].1);
        }
        for i in 0..ns {
            fs[i] = feature_index(persp, ksq, subs[i].0, subs[i].1);
        }
        net.update_copy(&mut child.v[persp], &parent.v[persp], &fa[..na], &fs[..ns]);
        net.psqt_update(&mut child.psqt[persp], &parent.psqt[persp], &fa[..na], &fs[..ns]);
        child.valid[persp] = true;
    }
}
