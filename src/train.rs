//! QAT trainer (the reference implementation of every architecture): `TrainSample`
//! construction under an `Objective` (lambda blend, B2 `wdl_scale` score scaling, C5
//! `loss_pow`), the integer-exact fake-quantised forward pass with straight-through gradients
//! for every feature block and activation, sparse sharded Adam with factor rows, the
//! resumable cross-file data pipeline, LR schedules (cosine / step / C5 warmup-stable-decay)
//! and the lambda schedule, checkpoints with optimizer state, validation statistics with the
//! C7 per-bucket / per-phase breakdown, `trainbench`, and the Texel tuner.
//!
//! Determinism: phase-1 work is cut into `train_slots` chunks and every parallel sum is
//! combined in a fixed order, so a fixed seed trains bit-identical nets at any thread count
//! within a block of 16 threads, and portable and native builds agree bit for bit. Training
//! runs on its own pool of one thread per physical core (`train_threads`).

use crate::*;

// ==========================================
// CONSTANTS
// ==========================================

/// Positions per optimizer step (default `batch=`).
pub(crate) const TRAIN_BATCH: usize = 16_384;
/// Held-out validation positions (default `val=`), split off by position hash.
pub(crate) const VALIDATION_SAMPLES: u64 = 200_000;
/// Adam moment decays and epsilon (shared by the AVX2 and scalar steps).
pub(crate) const ADAM_BETA1: f32 = 0.9;
pub(crate) const ADAM_BETA2: f32 = 0.999;
pub(crate) const ADAM_EPS: f32 = 1e-8;
/// Final learning rate of the cosine / WSD schedules (default `lr_min=`).
pub(crate) const LR_MIN: f32 = 1e-5;
/// Weight clips of the dense-layer biases and the PSQT rows (float units).
pub(crate) const BIAS_CLIP: f32 = 4.0;
pub(crate) const PSQT_CLIP: f32 = 8.0;
/// L1 dot products of integer activations (<= 127) and weights (|w| <= 127) are exact in f32
/// when they stay below 2^24; wider transformers (2x1536) sum 1024-element f32 blocks in f64.
pub(crate) const L1_EXACT_F32: bool = (L1_IN as i64) * 127 * 127 < (1 << 24);
const _: () = assert!(1024 * 127 * 127 < (1 << 24) && 2 * L2_SIZE * 127 * 127 + 4 * (Q_OUT as usize) < (1 << 24));
/// Shards of the sparse gradient pass (one task per contiguous row range). HalfKA rows: 64
/// shards; extra rows: 16 large shards, so one sample's ~70 threat features meet in few shards
/// and each of its 4 KB gradient rows is streamed fewer times (trainbench, 8 threads: 256
/// shards 68 k, 64 shards 72 k, 16 shards 77 k positions/s with threats; FT 32 / 64 / 256 / 512
/// shards 158 / 204 / 175 / 150 k). Shard boundaries never change the arithmetic.
pub(crate) const FT_SHARDS: usize = 64;
pub(crate) const X_SHARDS: usize = 16;
/// Phase-1 work slots: the batch is cut into this many contiguous chunks per block of 16
/// threads (see `train_slots`).
pub(crate) const SLOT_BLOCK: usize = 16;

/// Phase-1 work slots for `threads` threads: 16 for 1..=16 threads, 32 for 17..=32, ... Head
/// gradients are summed per slot and then across slots in slot order, so every thread count
/// with the same slot count trains bit-identical nets (16 slots is the 6.7 partition of a
/// 16-thread machine, so 6.7 results are reproduced there).
pub(crate) fn train_slots(threads: usize) -> usize {
    threads.max(1).div_ceil(SLOT_BLOCK) * SLOT_BLOCK
}

/// Threads of the training pool: `requested`, or one per physical core when 0 (see
/// `physical_cores`).
pub(crate) fn train_threads(requested: usize) -> usize {
    if requested > 0 {
        requested
    } else {
        physical_cores()
    }
}

/// Runs `f` on a dedicated rayon pool of `threads` threads (the caller's pool when it already
/// has that many).
pub(crate) fn with_train_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> io::Result<R> {
    if threads == rayon::current_num_threads() {
        return Ok(f());
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).stack_size(8 * 1024 * 1024).build().map_err(io::Error::other)?;
    Ok(pool.install(f))
}

// ==========================================
// TRAINING SAMPLES
// ==========================================

#[derive(Clone, Copy)]
pub(crate) struct TrainSample {
    pub(crate) us: [u16; MAX_ACTIVE],
    pub(crate) them: [u16; MAX_ACTIVE],
    pub(crate) count: u8,
    pub(crate) bucket: u8,
    /// Extra (threat / pawn-pair) feature counts and indices, side to move first.
    pub(crate) xn: [u16; 2],
    pub(crate) xs: [[u32; MAX_X_FEATURES]; 2],
    pub(crate) target: f32,
    /// Search score (cp, side to move) and game result (0 / 0.5 / 1, side to move); NaN for
    /// legacy records that only carry a blended target. Used for validation statistics.
    pub(crate) score_cp: f32,
    pub(crate) result: f32,
    pub(crate) valid: bool,
}

impl TrainSample {
    pub(crate) const EMPTY: TrainSample = TrainSample {
        us: [0; MAX_ACTIVE],
        them: [0; MAX_ACTIVE],
        count: 0,
        bucket: 0,
        xn: [0; 2],
        xs: [[0; MAX_X_FEATURES]; 2],
        target: 0.0,
        score_cp: f32::NAN,
        result: f32::NAN,
        valid: false,
    };
}

/// What the net is trained toward: the target blend and the loss.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Objective {
    /// Weight of the search score in the target; the rest is the game result.
    pub(crate) lambda: f32,
    /// B2: search scores are scaled by `EVAL_SCALE / wdl_scale` before the sigmoid, so the
    /// score part of the target is sigmoid(score / wdl_scale) (fit it with `datacalib`); 0 keeps
    /// the raw centipawn scale (6.7).
    pub(crate) wdl_scale: f32,
    /// C5: loss |sigmoid(z) - target|^loss_pow; 2 is the 6.7 mean squared error.
    pub(crate) loss_pow: f32,
}

impl Objective {
    /// The 6.7 objective: unscaled scores, squared error.
    #[cfg(test)]
    pub(crate) fn plain(lambda: f32) -> Self {
        Self { lambda, wdl_scale: 0.0, loss_pow: 2.0 }
    }

    /// The objective that decides which epoch's net is the best: the final one (`lambda_end`).
    /// With a lambda schedule the loss at the scheduled lambda changes its target every epoch
    /// (later epochs weigh the noisier game results more, so it rises even while the net
    /// improves) and would keep an early, undecayed net as the best; one fixed objective makes
    /// the epochs comparable. Equal to the scheduled objective when lambda is constant.
    pub(crate) fn best_selection(cfg: &TrainConfig) -> Self {
        Self { lambda: cfg.lambda_end, wdl_scale: cfg.wdl_scale, loss_pow: cfg.loss_pow }
    }
}

/// C5: (loss, d loss / d pred) of a prediction for `loss_pow` p: |pred - target|^p and
/// p |d|^(p-1) sign(d). p = 2 takes the 6.7 expressions exactly (d^2, 2 d).
#[inline(always)]
pub(crate) fn loss_and_grad(pred: f32, target: f32, p: f32) -> (f32, f32) {
    let d = pred - target;
    if p == 2.0 {
        (d * d, 2.0 * d)
    } else {
        let a = d.abs();
        (a.powf(p), p * a.powf(p - 1.0) * d.signum())
    }
}

/// C5: `loss_pow=<f32>` in (1, 4] (2 = mean squared error).
pub(crate) fn parse_loss_pow(v: &str) -> Result<f32, String> {
    match v.parse::<f32>() {
        Ok(x) if x.is_finite() && x > 1.0 && x <= 4.0 => Ok(x),
        Ok(_) => Err(format!("loss_pow={} must be in (1, 4] (2 = mean squared error)", v)),
        Err(_) => Err(format!("bad value '{}' for loss_pow", v)),
    }
}

/// B2: a search score (cp, side to move) on the scale the net learns: unchanged when
/// `wdl_scale` is 0, else multiplied by EVAL_SCALE / wdl_scale (the net's cp then follow the
/// data's own win-probability curve sigmoid(score / wdl_scale)).
#[inline(always)]
pub(crate) fn scaled_score(score_cp: f32, wdl_scale: f32) -> f32 {
    if wdl_scale > 0.0 {
        score_cp * (EVAL_SCALE / wdl_scale)
    } else {
        score_cp
    }
}

/// B2: `wdl_scale=<f32>`: 0 (off) or a calibration constant in [10, 10000].
pub(crate) fn parse_wdl_scale(v: &str) -> Result<f32, String> {
    let x = v.parse::<f32>().map_err(|_| format!("bad value '{}' for wdl_scale", v))?;
    if x == 0.0 || (x.is_finite() && (10.0..=10_000.0).contains(&x)) {
        Ok(x)
    } else {
        Err(format!("wdl_scale={} must be 0 (off) or in [10, 10000] (fit it with datacalib)", v))
    }
}

impl PosRec {
    /// Fills `s` with the features of this record for `arch`; false for malformed records.
    #[cfg(test)]
    pub(crate) fn fill_sample(&self, lambda: f32, arch: &NetArch, s: &mut TrainSample) -> bool {
        self.fill_sample_obj(&Objective::plain(lambda), arch, s)
    }

    /// Fills `s` with the features of this record for `arch` and its target under `obj`; false
    /// for malformed records.
    pub(crate) fn fill_sample_obj(&self, obj: &Objective, arch: &NetArch, s: &mut TrainSample) -> bool {
        let lambda = obj.lambda;
        s.valid = false;
        let Some(b) = self.raw_board() else { return false };
        let stm = self.stm as usize;
        let ksq = [b.king_sq(WHITE), b.king_sq(BLACK)];
        let mut occ = b.occ[2];
        let mut n = 0;
        while occ != 0 {
            let sq = pop_lsb(&mut occ);
            let p = b.mailbox[sq] as usize;
            s.us[n] = feature_index(stm, ksq[stm], p, sq) as u16;
            s.them[n] = feature_index(1 - stm, ksq[1 - stm], p, sq) as u16;
            n += 1;
        }
        s.count = n as u8;
        s.bucket = output_bucket_for(&b, arch.scheme) as u8;
        s.xn = [0; 2];
        if arch.has_extra() {
            let layout = arch.layout();
            for (k, persp) in [(0usize, stm), (1, 1 - stm)] {
                s.xn[k] = extra_features(&b, persp, layout, FeatureScope::Full, &mut s.xs[k]) as u16;
            }
        }
        if self.target.is_finite() {
            s.target = self.target;
            s.score_cp = f32::NAN;
            s.result = f32::NAN;
        } else {
            s.score_cp = scaled_score(self.undamped_score() as f32, obj.wdl_scale);
            s.result = f32::from(self.result) * 0.5;
            s.target = lambda * sigmoid(s.score_cp / EVAL_SCALE) + (1.0 - lambda) * s.result;
        }
        s.valid = true;
        true
    }

    #[cfg(test)]
    pub(crate) fn to_sample(self, lambda: f32, arch: &NetArch) -> Option<Box<TrainSample>> {
        let mut s = Box::new(TrainSample::EMPTY);
        self.fill_sample(lambda, arch, &mut s).then_some(s)
    }
}

// ==========================================
// INTEGER CACHE OF THE QUANTISED NET (rebuilt after every optimizer step)
// ==========================================
//
// The forward pass reads the folded, quantised feature rows (exactly `QuantizedNet`'s
// rounding via the shared `quant_*_row` helpers), so the FT accumulators are the engine's
// integer sums; the dense head runs on integer-valued f32. Gradients pass straight through
// the rounding (STE) into the float master weights.

/// Integer-valued f32 copies of the quantised dense head.
pub(crate) struct QHead {
    pub(crate) l1_w: Vec<f32>,
    pub(crate) l1_b: Vec<f32>,
    pub(crate) l2_w: Vec<f32>,
    pub(crate) l2_b: Vec<f32>,
    pub(crate) l3_w: Vec<f32>,
    pub(crate) l3_b: Vec<f32>,
}

impl QHead {
    pub(crate) fn new(net: &NeuralNet) -> Self {
        let w = |v: &[f32]| v.iter().map(|&x| quant(x, QW, 127) as f32).collect();
        let b = |v: &[f32]| v.iter().map(|&x| quant(x, Q_OUT as i32, i32::MAX / 4) as f32).collect();
        Self { l1_w: w(&net.l1_w), l1_b: b(&net.l1_b), l2_w: w(&net.l2_w), l2_b: b(&net.l2_b), l3_w: w(&net.l3_w), l3_b: b(&net.l3_b) }
    }
}

/// The trainer's integer image of the net, rebuilt after every optimizer step: folded and
/// quantised FT / PSQT / extra rows exactly as `QuantizedNet::from_f32` builds them, plus the
/// quantised dense head as integer-valued f32 (`QHead`). The QAT forward pass reads only this.
pub(crate) struct QCache {
    pub(crate) arch: NetArch,
    pub(crate) ft: Vec<i16>,
    pub(crate) ft_b: Vec<i32>,
    pub(crate) psqt: Vec<i32>,
    pub(crate) x: Vec<i8>,
    pub(crate) head: QHead,
}

impl QCache {
    pub(crate) fn new(net: &NeuralNet) -> Self {
        let arch = net.arch;
        let mut c = Self {
            arch,
            ft: vec![0; INPUT_SIZE * HIDDEN_SIZE],
            ft_b: vec![0; HIDDEN_SIZE],
            psqt: vec![0; INPUT_SIZE * arch.buckets()],
            x: vec![0; arch.extra_rows() * HIDDEN_SIZE],
            head: QHead::new(net),
        };
        c.refresh(net);
        c
    }

    pub(crate) fn refresh(&mut self, net: &NeuralNet) {
        let b = self.arch.buckets();
        self.ft.par_chunks_mut(HIDDEN_SIZE).enumerate().for_each(|(f, row)| quant_ft_row(net, f, row));
        self.psqt.par_chunks_mut(b).enumerate().for_each(|(f, row)| quant_psqt_row(net, f, row));
        self.x.par_chunks_mut(HIDDEN_SIZE).enumerate().for_each(|(f, row)| quant_x_row(net, f, row));
        for (d, &s) in self.ft_b.iter_mut().zip(&net.ft_b) {
            *d = quant(s, QA, FT_QUANT_LIMIT);
        }
        self.head = QHead::new(net);
    }

    /// `refresh` with the trainer's extra threat factor level folded into the threat rows.
    pub(crate) fn refresh_with(&mut self, net: &NeuralNet, fac: Option<&Factors>) {
        let Some(fac) = fac else {
            return self.refresh(net);
        };
        let b = self.arch.buckets();
        self.ft.par_chunks_mut(HIDDEN_SIZE).enumerate().for_each(|(f, row)| quant_ft_row(net, f, row));
        self.psqt.par_chunks_mut(b).enumerate().for_each(|(f, row)| quant_psqt_row(net, f, row));
        let arch = self.arch;
        let layout = arch.layout();
        self.x.par_chunks_mut(HIDDEN_SIZE).enumerate().for_each(|(f, row)| {
            let mut sum = [0f32; HIDDEN_SIZE];
            fac.sum_row(&net.x_w, f, layout.factor_row(f), &fac.x, &mut sum);
            let lim = arch.extra_limit(f);
            row.iter_mut().zip(&sum).for_each(|(d, &v)| *d = quant(v, QA, lim) as i8);
        });
        for (d, &s) in self.ft_b.iter_mut().zip(&net.ft_b) {
            *d = quant(s, QA, FT_QUANT_LIMIT);
        }
        self.head = QHead::new(net);
    }
}

// ---- f32 / integer kernels (AVX2 with scalar fallbacks). All lengths are multiples of 8. ----
//
// The dense-head values are integer-valued floats below 2^24, so any summation order is exact
// and the vector kernels give bit-identical results to the scalar fallbacks.

/// Horizontal sum of 8 lanes (only compiled when AVX2 is enabled at compile time, so it is safe).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
pub(crate) fn hsum_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: register-only intrinsics; AVX2 enabled for this cfg.
    unsafe {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0b01));
        _mm_cvtss_f32(s)
    }
}

/// Prefetches `bytes` bytes from `p` into L1 (a hint: it never faults, whatever the address).
#[inline(always)]
pub(crate) fn prefetch_bytes<T>(p: *const T, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let p = p.cast::<i8>();
        let mut o = 0;
        while o < bytes {
            // SAFETY: a prefetch is only a hint and cannot fault; `wrapping_add` never
            // dereferences.
            unsafe { _mm_prefetch(p.wrapping_add(o), _MM_HINT_T0) };
            o += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (p, bytes);
}

/// dst += src
#[inline(always)]
pub(crate) fn add_row_f32(dst: &mut [f32], src: &[f32]) {
    debug_assert!(dst.len() == src.len() && dst.len().is_multiple_of(8));
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: equal-length slices, multiple of 8 floats.
    unsafe {
        use std::arch::x86_64::*;
        let (d, s) = (dst.as_mut_ptr(), src.as_ptr());
        for o in (0..dst.len()).step_by(8) {
            _mm256_storeu_ps(d.add(o), _mm256_add_ps(_mm256_loadu_ps(d.add(o)), _mm256_loadu_ps(s.add(o))));
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for (d, s) in dst.iter_mut().zip(src) {
        *d += *s;
    }
}

/// acc += row (i16 widened to i32): one quantised HalfKA row.
#[inline(always)]
pub(crate) fn acc_i16(acc: &mut [i32; HIDDEN_SIZE], row: &[i16]) {
    debug_assert_eq!(row.len(), HIDDEN_SIZE);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: both hold HIDDEN_SIZE (a multiple of 8) elements; 8 lanes per step.
    unsafe {
        use std::arch::x86_64::*;
        let (a, r) = (acc.as_mut_ptr(), row.as_ptr());
        for o in (0..HIDDEN_SIZE).step_by(8) {
            let w = _mm256_cvtepi16_epi32(_mm_loadu_si128(r.add(o) as *const __m128i));
            _mm256_storeu_si256(a.add(o) as *mut __m256i, _mm256_add_epi32(_mm256_loadu_si256(a.add(o) as *const __m256i), w));
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for (a, &r) in acc.iter_mut().zip(row) {
        *a += i32::from(r);
    }
}

/// acc += row (i8 widened to i32): one quantised extra-feature row.
#[inline(always)]
pub(crate) fn acc_i8(acc: &mut [i32; HIDDEN_SIZE], row: &[i8]) {
    debug_assert_eq!(row.len(), HIDDEN_SIZE);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `row` holds HIDDEN_SIZE bytes; each step reads 8 bytes and 8 i32 lanes.
    unsafe {
        use std::arch::x86_64::*;
        let (a, r) = (acc.as_mut_ptr(), row.as_ptr());
        for o in (0..HIDDEN_SIZE).step_by(8) {
            let w = _mm256_cvtepi8_epi32(_mm_loadl_epi64(r.add(o) as *const __m128i));
            _mm256_storeu_si256(a.add(o) as *mut __m256i, _mm256_add_epi32(_mm256_loadu_si256(a.add(o) as *const __m256i), w));
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for (a, &r) in acc.iter_mut().zip(row) {
        *a += i32::from(r);
    }
}

/// dst += a * x
#[inline(always)]
pub(crate) fn axpy(dst: &mut [f32], a: f32, x: &[f32]) {
    debug_assert!(dst.len() == x.len() && dst.len().is_multiple_of(8));
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: equal-length slices, multiple of 8 floats.
    unsafe {
        use std::arch::x86_64::*;
        let va = _mm256_set1_ps(a);
        let (d, s) = (dst.as_mut_ptr(), x.as_ptr());
        for o in (0..dst.len()).step_by(8) {
            let prod = _mm256_mul_ps(va, _mm256_loadu_ps(s.add(o)));
            _mm256_storeu_ps(d.add(o), _mm256_add_ps(_mm256_loadu_ps(d.add(o)), prod));
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for (d, &v) in dst.iter_mut().zip(x) {
        *d += a * v;
    }
}

#[inline(always)]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert!(a.len() == b.len() && a.len().is_multiple_of(8));
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: equal-length slices, multiple of 8 floats; two independent accumulators hide
    // the add latency when the length is a multiple of 16, the tail handles the last 8.
    unsafe {
        use std::arch::x86_64::*;
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut o = 0;
        while o + 16 <= a.len() {
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(pa.add(o)), _mm256_loadu_ps(pb.add(o))));
            s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(pa.add(o + 8)), _mm256_loadu_ps(pb.add(o + 8))));
            o += 16;
        }
        if o < a.len() {
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(pa.add(o)), _mm256_loadu_ps(pb.add(o))));
        }
        hsum_ps(_mm256_add_ps(s0, s1))
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let mut s = 0.0;
        for i in 0..a.len() {
            // SAFETY: i < a.len() == b.len().
            s += unsafe { *a.get_unchecked(i) * *b.get_unchecked(i) };
        }
        s
    }
}

/// The exact L1 dot product of integer-valued inputs (see `L1_EXACT_F32`).
#[inline(always)]
pub(crate) fn dot_l1(x: &[f32], w: &[f32]) -> f64 {
    if L1_EXACT_F32 {
        f64::from(dot_f32(x, w))
    } else {
        x.chunks(1024).zip(w.chunks(1024)).map(|(a, b)| f64::from(dot_f32(a, b))).sum()
    }
}

/// x[i] = floor(c[i] * c[i + PAIR_SIZE] / 512): exact image of the integer `(a * b) >> 9`.
#[inline(always)]
pub(crate) fn pairwise_f32(c: &[f32; HIDDEN_SIZE], x: &mut [f32]) {
    assert_eq!(x.len(), PAIR_SIZE);
    let inv = 1.0 / (1 << PAIR_SHIFT) as f32;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: reads c[0 .. HIDDEN_SIZE] and writes x[0 .. PAIR_SIZE] (length asserted above) in
    // 8-float steps; PAIR_SIZE is a multiple of 8.
    unsafe {
        use std::arch::x86_64::*;
        let vinv = _mm256_set1_ps(inv);
        for o in (0..PAIR_SIZE).step_by(8) {
            let p = _mm256_mul_ps(_mm256_loadu_ps(c.as_ptr().add(o)), _mm256_loadu_ps(c.as_ptr().add(o + PAIR_SIZE)));
            _mm256_storeu_ps(x.as_mut_ptr().add(o), _mm256_floor_ps(_mm256_mul_ps(p, vinv)));
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for i in 0..PAIR_SIZE {
        x[i] = (c[i] * c[i + PAIR_SIZE] * inv).floor();
    }
}

/// Clipped ReLU on the integer grid: h = clamp(floor(y / 64), 0, 127).
#[inline(always)]
pub(crate) fn crelu_shift_f32(y: &[f32], h: &mut [f32]) {
    debug_assert!(y.len() == h.len() && y.len().is_multiple_of(8));
    let inv = 1.0 / (1 << DENSE_SHIFT) as f32;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: equal-length slices, multiple of 8 floats.
    unsafe {
        use std::arch::x86_64::*;
        let (vinv, zero, top) = (_mm256_set1_ps(inv), _mm256_setzero_ps(), _mm256_set1_ps(QH as f32));
        for o in (0..y.len()).step_by(8) {
            let v = _mm256_floor_ps(_mm256_mul_ps(_mm256_loadu_ps(y.as_ptr().add(o)), vinv));
            _mm256_storeu_ps(h.as_mut_ptr().add(o), _mm256_min_ps(_mm256_max_ps(v, zero), top));
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for i in 0..y.len() {
        h[i] = (y[i] * inv).floor().clamp(0.0, QH as f32);
    }
}

/// STE gradient through the pairwise product and the [0, 255] FT clip for one perspective:
/// d[a] = gx * c[b] / 255 if 0 < acc[a] < 255, d[b] = gx * c[a] / 255 if 0 < acc[b] < 255.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // pairs lane i with lane i + PAIR_SIZE of three arrays
pub(crate) fn pairwise_backward(acc: &[i32; HIDDEN_SIZE], c: &[f32; HIDDEN_SIZE], gx: &[f32], d: &mut [f32]) {
    assert!(gx.len() == PAIR_SIZE && d.len() == HIDDEN_SIZE);
    let inv_qa = 1.0 / QA as f32;
    for i in 0..PAIR_SIZE {
        let g = gx[i] * inv_qa;
        let (a, b) = (i, i + PAIR_SIZE);
        d[a] = if acc[a] > 0 && acc[a] < QA { g * c[b] } else { 0.0 };
        d[b] = if acc[b] > 0 && acc[b] < QA { g * c[a] } else { 0.0 };
    }
}

// ==========================================
// FORWARD / BACKWARD
// ==========================================

/// Activations of one QAT forward pass (per worker, reused for every sample).
pub(crate) struct Forward {
    /// FT pre-activations (integers on the QA grid), side to move / other side.
    pub(crate) au: [i32; HIDDEN_SIZE],
    pub(crate) at: [i32; HIDDEN_SIZE],
    pub(crate) cu: [f32; HIDDEN_SIZE], // clamp(au, 0, 255)
    pub(crate) ct: [f32; HIDDEN_SIZE],
    pub(crate) x: [f32; L1_IN],        // pairwise, integer 0..127
    pub(crate) y1: [f64; L2_SIZE],     // integer, Q_OUT units
    pub(crate) c1: [f32; L2_SIZE],     // crelu, integer 0..127
    pub(crate) a2: [f32; 2 * L2_SIZE], // L2 input (crelu / screlu / both)
    pub(crate) y2: [f32; L3_SIZE],
    pub(crate) h2: [f32; L3_SIZE],
    pub(crate) z: f32, // logit (cp / 400)
    /// The integer the engine divides by Q_OUT: L3 output + (PSQT us - PSQT them) / 2.
    pub(crate) out_int: i64,
}

impl Forward {
    pub(crate) fn new() -> Box<Self> {
        Box::new(Self {
            au: [0; HIDDEN_SIZE],
            at: [0; HIDDEN_SIZE],
            cu: [0.0; HIDDEN_SIZE],
            ct: [0.0; HIDDEN_SIZE],
            x: [0.0; L1_IN],
            y1: [0.0; L2_SIZE],
            c1: [0.0; L2_SIZE],
            a2: [0.0; 2 * L2_SIZE],
            y2: [0.0; L3_SIZE],
            h2: [0.0; L3_SIZE],
            z: 0.0,
            out_int: 0,
        })
    }
}

/// Fake-quantised forward pass: identical integers to `QuantizedNet::evaluate` up to the final
/// cp conversion.
pub(crate) fn qat_forward(q: &QCache, s: &TrainSample, f: &mut Forward) {
    let n = s.count as usize;
    let bk = s.bucket as usize;
    let nb = q.arch.buckets();
    let (mut pu, mut pt) = (0i64, 0i64);
    for (k, feats, acc, ps) in [(0usize, &s.us, &mut f.au, &mut pu), (1, &s.them, &mut f.at, &mut pt)] {
        acc.copy_from_slice(&q.ft_b);
        // The next row is prefetched while one is summed: rows are scattered over 50 MB (HalfKA)
        // and 70 MB (threats), so each row start otherwise waits for memory.
        for (i, &feat) in feats[..n].iter().enumerate() {
            if let Some(&next) = feats[..n].get(i + 1) {
                prefetch_bytes(q.ft.as_ptr().wrapping_add(next as usize * HIDDEN_SIZE), HIDDEN_SIZE * 2);
            }
            let feat = feat as usize;
            acc_i16(acc, &q.ft[feat * HIDDEN_SIZE..(feat + 1) * HIDDEN_SIZE]);
            *ps += i64::from(q.psqt[feat * nb + bk]);
        }
        let xs = &s.xs[k][..s.xn[k] as usize];
        for (i, &xf) in xs.iter().enumerate() {
            if let Some(&next) = xs.get(i + 1) {
                prefetch_bytes(q.x.as_ptr().wrapping_add(next as usize * HIDDEN_SIZE), HIDDEN_SIZE);
            }
            let xf = xf as usize;
            acc_i8(acc, &q.x[xf * HIDDEN_SIZE..(xf + 1) * HIDDEN_SIZE]);
        }
    }
    for i in 0..HIDDEN_SIZE {
        f.cu[i] = f.au[i].clamp(0, QA) as f32;
        f.ct[i] = f.at[i].clamp(0, QA) as f32;
    }
    let (xu, xt) = f.x.split_at_mut(PAIR_SIZE);
    pairwise_f32(&f.cu, xu);
    pairwise_f32(&f.ct, xt);
    let h = &q.head;
    for j in 0..L2_SIZE {
        let r = (bk * L2_SIZE + j) * L1_IN;
        f.y1[j] = f64::from(h.l1_b[bk * L2_SIZE + j]) + dot_l1(&f.x, &h.l1_w[r..r + L1_IN]);
        f.c1[j] = (f.y1[j] / f64::from(1 << DENSE_SHIFT)).floor().clamp(0.0, f64::from(QH)) as f32;
    }
    let sq = |c: f32| (c * c / 128.0).floor();
    match q.arch.act {
        Activation::CReLU => f.a2[..L2_SIZE].copy_from_slice(&f.c1),
        Activation::SCReLU => {
            for j in 0..L2_SIZE {
                f.a2[j] = sq(f.c1[j]);
            }
        }
        Activation::Dual => {
            for j in 0..L2_SIZE {
                f.a2[j] = f.c1[j];
                f.a2[L2_SIZE + j] = sq(f.c1[j]);
            }
        }
    }
    let l2_in = q.arch.l2_in();
    for k in 0..L3_SIZE {
        let r = (bk * L3_SIZE + k) * l2_in;
        f.y2[k] = h.l2_b[bk * L3_SIZE + k] + dot_f32(&f.a2[..l2_in], &h.l2_w[r..r + l2_in]);
    }
    crelu_shift_f32(&f.y2, &mut f.h2);
    let out = h.l3_b[bk] + dot_f32(&f.h2, &h.l3_w[bk * L3_SIZE..(bk + 1) * L3_SIZE]);
    // Engine: (mlp + (psqt_us - psqt_them) / 2) with truncating integer division. `out` is an
    // integer below 2^24 in magnitude, so the cast is exact.
    f.out_int = out as i64 + (pu - pt) / 2;
    f.z = ((f64::from(out) + ((pu - pt) / 2) as f64) / Q_OUT as f64) as f32;
}

/// Dense-head and FT-bias gradients of one worker slot (summed per batch in slot order), plus
/// the slot's summed loss.
pub(crate) struct HeadGrads {
    pub(crate) l1_w: Vec<f32>,
    pub(crate) l1_b: Vec<f32>,
    pub(crate) l2_w: Vec<f32>,
    pub(crate) l2_b: Vec<f32>,
    pub(crate) l3_w: Vec<f32>,
    pub(crate) l3_b: Vec<f32>,
    pub(crate) ft_b: Vec<f32>,
    pub(crate) loss: f64,
}

impl HeadGrads {
    pub(crate) fn zero(arch: &NetArch) -> Self {
        let s = NeuralNet::sizes(arch);
        Self { l1_w: vec![0.0; s[4]], l1_b: vec![0.0; s[5]], l2_w: vec![0.0; s[6]], l2_b: vec![0.0; s[7]], l3_w: vec![0.0; s[8]], l3_b: vec![0.0; s[9]], ft_b: vec![0.0; HIDDEN_SIZE], loss: 0.0 }
    }
    pub(crate) fn tensors(&self) -> [&Vec<f32>; 7] {
        [&self.l1_w, &self.l1_b, &self.l2_w, &self.l2_b, &self.l3_w, &self.l3_b, &self.ft_b]
    }
    pub(crate) fn tensors_mut(&mut self) -> [&mut Vec<f32>; 7] {
        [&mut self.l1_w, &mut self.l1_b, &mut self.l2_w, &mut self.l2_b, &mut self.l3_w, &mut self.l3_b, &mut self.ft_b]
    }
    pub(crate) fn clear(&mut self) {
        for t in self.tensors_mut() {
            t.fill(0.0);
        }
        self.loss = 0.0;
    }
}

/// Backward pass for one sample; writes d(loss)/d(FT pre-activation) for both perspectives
/// into `dh` (side to move first) and returns dz (for the sparse PSQT gradient).
// Index arithmetic across parallel weight / activation / gradient arrays of one bucket; the
// iterator form would need four-way zips with offset slices and obscure the math.
#[allow(clippy::needless_range_loop)]
pub(crate) fn qat_backward(q: &QCache, s: &TrainSample, f: &Forward, g: &mut HeadGrads, dh: &mut [f32], loss_pow: f32) -> f32 {
    let b = s.bucket as usize;
    let h = &q.head;
    let pred = sigmoid(f.z);
    let (loss, dpred) = loss_and_grad(pred, s.target, loss_pow);
    g.loss += f64::from(loss);
    let dz = dpred * pred * (1.0 - pred);
    let (qw, qh_f, q_out) = (QW as f32, QH as f32, Q_OUT as f32);
    let l2_in = q.arch.l2_in();

    // L3
    g.l3_b[b] += dz;
    let mut dy2 = [0f32; L3_SIZE];
    for k in 0..L3_SIZE {
        g.l3_w[b * L3_SIZE + k] += dz * f.h2[k] / qh_f;
        let active = f.y2[k] > 0.0 && f.y2[k] < q_out;
        dy2[k] = if active { dz * h.l3_w[b * L3_SIZE + k] / qw } else { 0.0 };
    }
    // L2
    let mut da2 = [0f32; 2 * L2_SIZE];
    for k in 0..L3_SIZE {
        if dy2[k] == 0.0 {
            continue;
        }
        g.l2_b[b * L3_SIZE + k] += dy2[k];
        let r = (b * L3_SIZE + k) * l2_in;
        axpy(&mut g.l2_w[r..r + l2_in], dy2[k] / qh_f, &f.a2[..l2_in]);
        axpy(&mut da2[..l2_in], dy2[k] / qw, &h.l2_w[r..r + l2_in]);
    }
    // Activation: d(c^2 / 128) / dc = 2c / 128 on the 1/127 activation scale.
    let mut dc1 = [0f32; L2_SIZE];
    for j in 0..L2_SIZE {
        let sq_grad = 2.0 * f.c1[j] / 128.0;
        dc1[j] = match q.arch.act {
            Activation::CReLU => da2[j],
            Activation::SCReLU => da2[j] * sq_grad,
            Activation::Dual => da2[j] + da2[L2_SIZE + j] * sq_grad,
        };
    }
    // L1
    let mut dx = [0f32; L1_IN];
    for j in 0..L2_SIZE {
        let active = f.y1[j] > 0.0 && f.y1[j] < f64::from(q_out);
        if !active || dc1[j] == 0.0 {
            continue;
        }
        let dy1 = dc1[j];
        g.l1_b[b * L2_SIZE + j] += dy1;
        let r = (b * L2_SIZE + j) * L1_IN;
        axpy(&mut g.l1_w[r..r + L1_IN], dy1 / qh_f, &f.x);
        axpy(&mut dx, dy1 / qw, &h.l1_w[r..r + L1_IN]);
    }
    // Pairwise (x ~= c_a * c_b on the [0, 1] scale) and clipped FT outputs (STE).
    let (dh_us, dh_them) = dh.split_at_mut(HIDDEN_SIZE);
    let (dx_us, dx_them) = dx.split_at(PAIR_SIZE);
    pairwise_backward(&f.au, &f.cu, dx_us, dh_us);
    pairwise_backward(&f.at, &f.ct, dx_them, dh_them);
    add_row_f32(&mut g.ft_b, dh_us);
    add_row_f32(&mut g.ft_b, dh_them);
    dz
}

// ==========================================
// ADAM
// ==========================================

/// First and second Adam moments of one tensor.
pub(crate) struct AdamState {
    pub(crate) m: Vec<f32>,
    pub(crate) v: Vec<f32>,
}

impl AdamState {
    pub(crate) fn new(n: usize) -> Self {
        Self { m: vec![0.0; n], v: vec![0.0; n] }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn adam_update(w: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32], inv_n: f32, lr: f32, bc: (f32, f32), clip: f32, wd: f32) {
    let n = w.len();
    debug_assert!(m.len() == n && v.len() == n && g.len() == n);
    #[allow(unused_mut)]
    let mut start = 0;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: all four slices have length n; the loop stops at the last full 8-float block.
    unsafe {
        use std::arch::x86_64::*;
        let s = |x: f32| _mm256_set1_ps(x);
        let (b1, b1c, b2, b2c) = (s(ADAM_BETA1), s(1.0 - ADAM_BETA1), s(ADAM_BETA2), s(1.0 - ADAM_BETA2));
        let (vinv, vlr, ibc0, ibc1, eps) = (s(inv_n), s(lr), s(1.0 / bc.0), s(1.0 / bc.1), s(ADAM_EPS));
        let (decay, lo, hi) = (s(1.0 - lr * wd), s(-clip), s(clip));
        while start + 8 <= n {
            let o = start;
            let gi = _mm256_mul_ps(_mm256_loadu_ps(g.as_ptr().add(o)), vinv);
            let mi = _mm256_add_ps(_mm256_mul_ps(b1, _mm256_loadu_ps(m.as_ptr().add(o))), _mm256_mul_ps(b1c, gi));
            let vi = _mm256_add_ps(_mm256_mul_ps(b2, _mm256_loadu_ps(v.as_ptr().add(o))), _mm256_mul_ps(b2c, _mm256_mul_ps(gi, gi)));
            _mm256_storeu_ps(m.as_mut_ptr().add(o), mi);
            _mm256_storeu_ps(v.as_mut_ptr().add(o), vi);
            let denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vi, ibc1)), eps);
            let step = _mm256_div_ps(_mm256_mul_ps(vlr, _mm256_mul_ps(mi, ibc0)), denom);
            let wi = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(w.as_ptr().add(o)), decay), step);
            _mm256_storeu_ps(w.as_mut_ptr().add(o), _mm256_min_ps(_mm256_max_ps(wi, lo), hi));
            start += 8;
        }
    }
    adam_update_scalar(&mut w[start..], &mut m[start..], &mut v[start..], &g[start..], inv_n, lr, bc, clip, wd);
}

/// The scalar Adam step, operation for operation the AVX2 lanes of `adam_update` (bias
/// corrections as reciprocal multiplies, `(1 - b2) * (g * g)`, the decayed weight minus the
/// step, then the clamp), so portable and native builds train bit-identical nets. 6.7 divided
/// by the bias corrections here, which only the portable build used (every tensor length is a
/// multiple of 8, so native builds never reach this tail).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn adam_update_scalar(w: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32], inv_n: f32, lr: f32, bc: (f32, f32), clip: f32, wd: f32) {
    let (ibc0, ibc1, decay) = (1.0 / bc.0, 1.0 / bc.1, 1.0 - lr * wd);
    for i in 0..w.len() {
        let gi = g[i] * inv_n;
        let mi = ADAM_BETA1 * m[i] + (1.0 - ADAM_BETA1) * gi;
        let vi = ADAM_BETA2 * v[i] + (1.0 - ADAM_BETA2) * (gi * gi);
        m[i] = mi;
        v[i] = vi;
        let step = (lr * (mi * ibc0)) / ((vi * ibc1).sqrt() + ADAM_EPS);
        let wi = w[i] * decay - step;
        // max then min, as _mm256_max_ps / _mm256_min_ps (no NaN can reach here).
        w[i] = wi.max(-clip).min(clip);
    }
}

// ==========================================
// TRAINER
// ==========================================

/// Which extra factor levels a training run uses. A level is a set of rows shared by many real rows; a real row's
/// weight in training is its own plus its factor row plus its row of the level. The level exists only in the trainer
/// (it is folded into the real rows of every saved net), so it costs nothing at inference.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub(crate) struct FactorSpec {
    /// Threat levels: 1 `disp` (attacker, target, displacement).
    pub(crate) x: u8,
}

pub(crate) const XFAC_NAMES: [&str; 1] = ["disp"];

impl FactorSpec {
    pub(crate) fn any(&self) -> bool {
        self.x != 0
    }

    pub(crate) fn parse_option(&mut self, k: &str, v: &str) -> Result<(), String> {
        let mut m = 0;
        for p in v.split(',').filter(|p| !p.is_empty() && *p != "none") {
            m |= 1 << XFAC_NAMES.iter().position(|n| *n == p).ok_or_else(|| format!("unknown level '{}' for {} (use {:?})", p, k, XFAC_NAMES))?;
        }
        self.x = m;
        Ok(())
    }

    /// The options in `parse_option` syntax (stored in checkpoints).
    pub(crate) fn options(&self) -> Vec<(&'static str, String)> {
        let list = (0..XFAC_NAMES.len()).filter(|i| self.x >> i & 1 != 0).map(|i| XFAC_NAMES[i]).collect::<Vec<_>>().join(",");
        vec![("xfac", if list.is_empty() { "none".to_string() } else { list })]
    }
}

/// Rows shared by many real rows: `map[r]` is the level row of real row `r` (u32::MAX: none).
pub(crate) struct Level {
    pub(crate) map: Vec<u32>,
    pub(crate) members: Vec<Vec<u32>>,
    pub(crate) width: usize,
    pub(crate) w: Vec<f32>,
    pub(crate) adam: AdamState,
    pub(crate) g: Vec<f32>,
    pub(crate) touched: Vec<bool>,
}

impl Level {
    /// A level from one key per real row (equal keys share a row; u64::MAX has none).
    fn new(keys: &[u64], width: usize) -> Self {
        let mut ids = std::collections::HashMap::new();
        let mut members: Vec<Vec<u32>> = Vec::new();
        let map = keys
            .iter()
            .enumerate()
            .map(|(r, &k)| {
                if k == u64::MAX {
                    return u32::MAX;
                }
                let id = *ids.entry(k).or_insert_with(|| {
                    members.push(Vec::new());
                    members.len() - 1
                });
                members[id].push(r as u32);
                id as u32
            })
            .collect();
        let n = members.len();
        Self { map, width, w: vec![0.0; n * width], adam: AdamState::new(n * width), g: vec![0.0; n * width], touched: vec![false; n], members }
    }

    /// Gradient of every level row: the sum over its touched members.
    fn gather(&mut self, g: &[f32], touched: &[bool]) {
        let w = self.width;
        self.g.par_chunks_mut(w).zip(self.touched.par_iter_mut()).zip(self.members.par_iter()).for_each(|((lg, t), members)| {
            for &m in members {
                let m = m as usize;
                if touched[m] {
                    add_row_f32(lg, &g[m * w..(m + 1) * w]);
                    *t = true;
                }
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn step(&mut self, lanes: usize, inv_n: f32, lr: f32, bc: (f32, f32), clip: f32, wd: f32) {
        let w = self.width;
        self.w
            .par_chunks_mut(w)
            .zip(self.adam.m.par_chunks_mut(w))
            .zip(self.adam.v.par_chunks_mut(w))
            .zip(self.g.par_chunks_mut(w))
            .zip(self.touched.par_iter_mut())
            .for_each(|((((w, m), v), g), t)| {
                if *t {
                    adam_update(&mut w[..lanes], &mut m[..lanes], &mut v[..lanes], &g[..lanes], inv_n, lr, bc, clip, wd);
                    g.fill(0.0);
                    *t = false;
                }
            });
    }
}

/// The extra factor levels of a training run (`FactorSpec`).
pub(crate) struct Factors {
    pub(crate) x: Vec<Level>,
    /// Real threat rows may use the whole i8 range (level disp), unless `wd_xrow` keeps them at half.
    pub(crate) wide_x: bool,
}

impl Factors {
    // att, a and tgt index three tables at once (TH_ATT, tt.base, tt.kind).
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn new(arch: &NetArch, spec: FactorSpec) -> Self {
        let mut x = Vec::new();
        let layout = arch.layout();
        if arch.threats && spec.x & 1 != 0 {
            let tt = layout.tt;
            let mut keys = vec![u64::MAX; arch.extra_rows()];
            for att in 0..12 {
                for a in 0..64usize {
                    for tgt in 0..12 {
                        let base = tt.base[att][a][tgt];
                        if base == u32::MAX {
                            continue;
                        }
                        let mut m = th_mask(tt.kind[att][tgt], TH_ATT[att][a], a);
                        let mut f = base as usize;
                        while m != 0 {
                            let t = pop_lsb(&mut m);
                            let place = (t / 8 + 7 - a / 8) * 15 + t % 8 + 7 - a % 8;
                            keys[f] = ((att * 12 + tgt) * 1024 + place) as u64;
                            f += 1;
                        }
                    }
                }
            }
            x.push(Level::new(&keys, HIDDEN_SIZE));
        }
        Self { x, wide_x: spec.x & 1 != 0 }
    }

    /// out = row `r` + row `fr` of `w`, plus the row of `r` in every level.
    #[inline]
    pub(crate) fn sum_row(&self, w: &[f32], r: usize, fr: usize, levels: &[Level], out: &mut [f32; HIDDEN_SIZE]) {
        out.copy_from_slice(&w[r * HIDDEN_SIZE..(r + 1) * HIDDEN_SIZE]);
        add_row_f32(out, &w[fr * HIDDEN_SIZE..(fr + 1) * HIDDEN_SIZE]);
        for l in levels {
            if l.map[r] != u32::MAX {
                let k = l.map[r] as usize;
                add_row_f32(out, &l.w[k * HIDDEN_SIZE..(k + 1) * HIDDEN_SIZE]);
            }
        }
    }

    /// Adds the levels to the real rows of `net` (the factor rows stay apart).
    pub(crate) fn fold_into(&self, net: &mut NeuralNet) {
        for l in &self.x {
            net.x_w[..l.map.len() * l.width].par_chunks_mut(l.width).enumerate().for_each(|(r, row)| {
                if l.map[r] != u32::MAX {
                    let k = l.map[r] as usize;
                    add_row_f32(row, &l.w[k * l.width..(k + 1) * l.width]);
                }
            });
        }
    }

    fn gather(&mut self, g_x: &[f32], touched_x: &[bool]) {
        self.x.iter_mut().for_each(|l| l.gather(g_x, touched_x));
    }

    fn step(&mut self, arch: &NetArch, inv_n: f32, lr: f32, bc: (f32, f32), sp: &StepParams) {
        let lim = arch.threat_limit() as f32 / QA as f32 / 2.0;
        self.x.iter_mut().for_each(|l| l.step(arch.x_lanes(), inv_n, lr, bc, lim, sp.wd_x));
    }
}

/// Optimizer-side research options of `Trainer`.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub(crate) struct TrainExt {
    /// Extra weight decay of the king-bucket rows; the shared factor rows are not decayed by it.
    pub(crate) wd_row: f32,
    /// Extra weight decay of the real threat rows (towards the class-pair factor and any xfac level they are summed with);
    /// with it the real rows keep half the i8 range even under xfac levels.
    pub(crate) wd_xrow: f32,
}

/// Optimisation hyper-parameters of one step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StepParams {
    pub(crate) lr: f32,
    pub(crate) lambda: f32,
    pub(crate) wd_ft: f32,
    pub(crate) wd_x: f32,
    pub(crate) wd_dense: f32,
    /// Global gradient-norm clip on the batch-mean gradient (0 = off).
    pub(crate) clip: f32,
    /// Weight clip of the FT rows and bias (`ft_clip`, default FT_CLIP).
    pub(crate) ft_clip: f32,
    /// B2 score scaling of the target (`wdl_scale`, 0 = off).
    pub(crate) wdl_scale: f32,
    /// C5 loss exponent (`loss_pow`, 2 = mean squared error).
    pub(crate) loss_pow: f32,
}

impl StepParams {
    #[cfg(test)]
    pub(crate) fn simple(lr: f32, lambda: f32) -> Self {
        Self { lr, lambda, wd_ft: 1e-6, wd_x: 1e-6, wd_dense: 1e-5, clip: 0.0, ft_clip: FT_CLIP, wdl_scale: 0.0, loss_pow: 2.0 }
    }
}

/// One dense tensor's Adam step: (weights, gradient, moments, clip, weight decay).
pub(crate) type HeadSlot<'a> = (&'a mut Vec<f32>, &'a Vec<f32>, &'a mut AdamState, f32, f32);

/// The phases of `Trainer::train_batch`, timed for `trainbench` and profiling.
pub(crate) const TRAIN_PHASES: usize = 8;
pub(crate) const TRAIN_PHASE_NAMES: [&str; TRAIN_PHASES] =
    ["features", "forward+backward", "head reduce", "sparse gradients", "factor rows", "norm clip", "adam", "requantise"];

/// Per-worker scratch, persistent across batches (no per-batch allocation).
pub(crate) struct Workspace {
    pub(crate) g: HeadGrads,
    pub(crate) f: Box<Forward>,
    /// (row, sample * 2 + perspective) per FT / extra shard.
    pub(crate) lists_ft: Vec<Vec<(u32, u32)>>,
    pub(crate) lists_x: Vec<Vec<(u32, u32)>>,
}

/// The optimizer: float master weights, Adam state, the integer cache, the sparse row
/// gradients (`g_ft`, `g_x`, sharded by row) and per-slot workspaces. `train_batch` runs one
/// step in eight phases (`TRAIN_PHASE_NAMES`); results are bit-identical for every thread count
/// with the same `train_slots` and between portable and native builds.
pub(crate) struct Trainer {
    pub(crate) net: NeuralNet,
    /// Extra factor levels (`None` without `xfac=`).
    pub(crate) fac: Option<Box<Factors>>,
    pub(crate) adam: Vec<AdamState>, // one per tensor, same order as NeuralNet::tensors()
    pub(crate) adam_t: i32,
    pub(crate) q: QCache,
    pub(crate) g_ft: Vec<f32>,
    pub(crate) g_psqt: Vec<f32>,
    pub(crate) g_x: Vec<f32>,
    pub(crate) touched_ft: Vec<bool>,
    pub(crate) touched_x: Vec<bool>,
    /// Members of every extra factor row (real extra rows mapping to it).
    pub(crate) x_members: Vec<Vec<u32>>,
    pub(crate) samples: Vec<TrainSample>,
    pub(crate) dh: Vec<f32>,
    pub(crate) dz: Vec<f32>,
    /// Output bucket of every sample of the batch: a compact copy for the PSQT gradient pass,
    /// which otherwise missed the cache on one 3 KB `TrainSample` per feature occurrence.
    pub(crate) bk: Vec<u8>,
    pub(crate) workers: Vec<Workspace>,
    pub(crate) total: HeadGrads,
    pub(crate) batch: usize,
    pub(crate) rows_ft: usize,
    pub(crate) rows_x: usize,
    /// Wall seconds spent in each `TRAIN_PHASES` phase, summed over all batches.
    pub(crate) phase_secs: [f64; TRAIN_PHASES],
    pub(crate) ext: TrainExt,
}

impl Trainer {
    #[cfg(test)]
    pub(crate) fn new(net: NeuralNet, batch: usize) -> Self {
        Self::with_factors(net, batch, FactorSpec::default())
    }

    /// The net with the extra factor levels folded into its rows: what is saved and played.
    pub(crate) fn folded_net(&self) -> NeuralNet {
        let mut n = self.net.clone();
        if let Some(f) = &self.fac {
            f.fold_into(&mut n);
        }
        n
    }

    /// A trainer with extra factor levels (all zero at the start).
    pub(crate) fn with_factors(net: NeuralNet, batch: usize, spec: FactorSpec) -> Self {
        let arch = net.arch;
        let batch = batch.max(1);
        let threads = train_slots(rayon::current_num_threads());
        let sizes = NeuralNet::sizes(&arch);
        let (nx, nxf) = (arch.extra_rows(), arch.layout().factors());
        let rows_ft = INPUT_SIZE.div_ceil(FT_SHARDS);
        let rows_x = nx.div_ceil(X_SHARDS).max(1);
        let mut x_members = vec![Vec::new(); nxf];
        for f in 0..nx {
            x_members[arch.layout().factor_row(f) - nx].push(f as u32);
        }
        Self {
            adam: sizes.iter().map(|&n| AdamState::new(n)).collect(),
            adam_t: 0,
            fac: spec.any().then(|| Box::new(Factors::new(&arch, spec))),
            q: QCache::new(&net),
            g_ft: vec![0.0; TRAIN_INPUT * HIDDEN_SIZE],
            g_psqt: vec![0.0; TRAIN_INPUT * arch.buckets()],
            g_x: vec![0.0; (nx + nxf) * HIDDEN_SIZE],
            touched_ft: vec![false; TRAIN_INPUT],
            touched_x: vec![false; nx + nxf],
            x_members,
            samples: vec![TrainSample::EMPTY; batch],
            dh: vec![0.0; batch * 2 * HIDDEN_SIZE],
            dz: vec![0.0; batch],
            bk: vec![0; batch],
            workers: (0..threads)
                .map(|_| Workspace { g: HeadGrads::zero(&arch), f: Forward::new(), lists_ft: vec![Vec::new(); FT_SHARDS], lists_x: vec![Vec::new(); X_SHARDS] })
                .collect(),
            total: HeadGrads::zero(&arch),
            batch,
            rows_ft,
            rows_x,
            phase_secs: [0.0; TRAIN_PHASES],
            ext: TrainExt::default(),
            net,
        }
    }

    /// One optimizer step on `recs` (at most `self.batch`). Returns (summed loss, samples).
    pub(crate) fn train_batch(&mut self, recs: &[PosRec], sp: &StepParams) -> (f64, usize) {
        let n = recs.len().min(self.batch);
        if n == 0 {
            return (0.0, 0);
        }
        let arch = self.net.arch;
        let nb = arch.buckets();
        let obj = Objective { lambda: sp.lambda, wdl_scale: sp.wdl_scale, loss_pow: sp.loss_pow };
        let loss_pow = sp.loss_pow;
        let mut clock = Instant::now();
        let mut ph = [0f64; TRAIN_PHASES];
        let mut lap = |i: usize| {
            let now = Instant::now();
            ph[i] += (now - clock).as_secs_f64();
            clock = now;
        };
        self.samples[..n].par_iter_mut().zip(&recs[..n]).for_each(|(s, r)| {
            r.fill_sample_obj(&obj, &arch, s);
        });
        let valid = self.samples[..n].iter().filter(|s| s.valid).count();
        if valid == 0 {
            return (0.0, 0);
        }
        for (b, s) in self.bk.iter_mut().zip(&self.samples[..n]) {
            *b = s.bucket;
        }
        lap(0);

        // Phase 1: QAT forward + backward per sample, one contiguous chunk per worker.
        let chunk = n.div_ceil(self.workers.len());
        let (rows_ft, rows_x) = (self.rows_ft, self.rows_x);
        let q = &self.q;
        self.workers
            .par_iter_mut()
            .zip(self.samples[..n].par_chunks(chunk))
            .zip(self.dh[..n * 2 * HIDDEN_SIZE].par_chunks_mut(chunk * 2 * HIDDEN_SIZE))
            .zip(self.dz[..n].par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(ci, (((w, samples), dh), dz))| {
                w.g.clear();
                w.lists_ft.iter_mut().for_each(Vec::clear);
                w.lists_x.iter_mut().for_each(Vec::clear);
                for (k, s) in samples.iter().enumerate() {
                    let si = (ci * chunk + k) as u32;
                    let d = &mut dh[k * 2 * HIDDEN_SIZE..(k + 1) * 2 * HIDDEN_SIZE];
                    if !s.valid {
                        d.fill(0.0);
                        dz[k] = 0.0;
                        continue;
                    }
                    qat_forward(q, s, &mut w.f);
                    dz[k] = qat_backward(q, s, &w.f, &mut w.g, d, loss_pow);
                    for (persp, feats) in [(0u32, &s.us), (1, &s.them)] {
                        for &f in &feats[..s.count as usize] {
                            w.lists_ft[f as usize / rows_ft].push((u32::from(f), si * 2 + persp));
                        }
                        for &xf in &s.xs[persp as usize][..s.xn[persp as usize] as usize] {
                            w.lists_x[xf as usize / rows_x].push((xf, si * 2 + persp));
                        }
                    }
                }
            });
        // Workers beyond the last chunk keep stale lists from earlier, larger batches.
        let used = n.div_ceil(chunk);
        for w in &mut self.workers[used..] {
            w.g.clear();
            w.lists_ft.iter_mut().for_each(Vec::clear);
            w.lists_x.iter_mut().for_each(Vec::clear);
        }
        lap(1);

        // Reduce the head gradients in fixed worker order (deterministic for a thread count).
        {
            let Trainer { workers, total, .. } = self;
            total.loss = workers.iter().map(|w| w.g.loss).sum();
            for (ti, t) in total.tensors_mut().into_iter().enumerate() {
                t.par_chunks_mut(4096).enumerate().for_each(|(c, dst)| {
                    dst.fill(0.0);
                    for w in workers.iter() {
                        for (d, s) in dst.iter_mut().zip(&w.g.tensors()[ti][c * 4096..]) {
                            *d += *s;
                        }
                    }
                });
            }
        }

        lap(2);
        // Phase 2a: sparse gradients of the real rows, sharded by row.
        {
            let Trainer { g_ft, g_psqt, touched_ft, g_x, touched_x, workers, dh, dz, bk, .. } = self;
            let (dh, dz, bk, workers) = (&*dh, &*dz, &*bk, &*workers);
            g_ft[..INPUT_SIZE * HIDDEN_SIZE]
                .par_chunks_mut(rows_ft * HIDDEN_SIZE)
                .zip(g_psqt[..INPUT_SIZE * nb].par_chunks_mut(rows_ft * nb))
                .zip(touched_ft[..INPUT_SIZE].par_chunks_mut(rows_ft))
                .enumerate()
                .for_each(|(shard, ((g, gp), t))| {
                    let first = shard * rows_ft;
                    for w in workers {
                        for &(row, sp) in &w.lists_ft[shard] {
                            let r = row as usize - first;
                            let (si, persp) = (sp as usize / 2, sp as usize % 2);
                            let off = sp as usize * HIDDEN_SIZE;
                            add_row_f32(&mut g[r * HIDDEN_SIZE..(r + 1) * HIDDEN_SIZE], &dh[off..off + HIDDEN_SIZE]);
                            gp[r * nb + bk[si] as usize] += if persp == 0 { 0.5 } else { -0.5 } * dz[si];
                            t[r] = true;
                        }
                    }
                });
            let nx = arch.extra_rows();
            if nx > 0 {
                g_x[..nx * HIDDEN_SIZE]
                    .par_chunks_mut(rows_x * HIDDEN_SIZE)
                    .zip(touched_x[..nx].par_chunks_mut(rows_x))
                    .enumerate()
                    .for_each(|(shard, (g, t))| {
                        let first = shard * rows_x;
                        for w in workers {
                            for &(row, sp) in &w.lists_x[shard] {
                                let r = row as usize - first;
                                let off = sp as usize * HIDDEN_SIZE;
                                add_row_f32(&mut g[r * HIDDEN_SIZE..(r + 1) * HIDDEN_SIZE], &dh[off..off + HIDDEN_SIZE]);
                                t[r] = true;
                            }
                        }
                    });
            }
        }

        lap(3);
        // Phase 2b: factor rows = sum of their touched member rows (the same gradient as one
        // contribution per occurrence, with far less memory traffic).
        {
            let Trainer { g_ft, g_psqt, touched_ft, g_x, touched_x, x_members, .. } = self;
            let (real, fac) = g_ft.split_at_mut(INPUT_SIZE * HIDDEN_SIZE);
            let (preal, pfac) = g_psqt.split_at_mut(INPUT_SIZE * nb);
            let (treal, tfac) = touched_ft.split_at_mut(INPUT_SIZE);
            let (real, preal, treal) = (&*real, &*preal, &*treal);
            fac.par_chunks_mut(HIDDEN_SIZE).zip(pfac.par_chunks_mut(nb)).zip(tfac.par_iter_mut()).enumerate().for_each(|(j, ((g, gp), t))| {
                for b in 0..KING_BUCKETS {
                    let m = b * 768 + j;
                    if treal[m] {
                        add_row_f32(g, &real[m * HIDDEN_SIZE..(m + 1) * HIDDEN_SIZE]);
                        for k in 0..nb {
                            gp[k] += preal[m * nb + k];
                        }
                        *t = true;
                    }
                }
            });
            let nx = arch.extra_rows();
            if nx > 0 {
                let (real, fac) = g_x.split_at_mut(nx * HIDDEN_SIZE);
                let (treal, tfac) = touched_x.split_at_mut(nx);
                let (real, treal) = (&*real, &*treal);
                fac.par_chunks_mut(HIDDEN_SIZE).zip(tfac.par_iter_mut()).zip(x_members.par_iter()).for_each(|((g, t), members)| {
                    for &m in members {
                        let m = m as usize;
                        if treal[m] {
                            add_row_f32(g, &real[m * HIDDEN_SIZE..(m + 1) * HIDDEN_SIZE]);
                            *t = true;
                        }
                    }
                });
            }
        }

        if let Some(fac) = &mut self.fac {
            fac.gather(&self.g_x, &self.touched_x);
        }

        lap(4);
        // Optional global gradient-norm clip (on the batch-mean gradient).
        let mut inv_n = 1.0 / valid as f32;
        if sp.clip > 0.0 {
            let head: f64 = self.total.tensors().iter().map(|t| t.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>()).sum();
            // Row sums in parallel, their total in row order (thread-count independent).
            let sparse = |g: &[f32], t: &[bool], w: usize| -> f64 {
                let rows: Vec<f64> = g.par_chunks(w).zip(t.par_iter()).map(|(r, &t)| if t { r.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() } else { 0.0 }).collect();
                rows.iter().sum()
            };
            let norm2 = head + sparse(&self.g_ft, &self.touched_ft, HIDDEN_SIZE) + sparse(&self.g_psqt, &self.touched_ft, nb) + sparse(&self.g_x, &self.touched_x, HIDDEN_SIZE);
            let mean_norm = (norm2.sqrt() / valid as f64) as f32;
            if mean_norm > sp.clip {
                inv_n *= sp.clip / mean_norm;
            }
        }

        lap(5);
        // Phase 3: Adam (lazy / sparse for feature rows, dense for the head).
        self.adam_t += 1;
        let bc = (1.0 - ADAM_BETA1.powi(self.adam_t), 1.0 - ADAM_BETA2.powi(self.adam_t));
        let lr = sp.lr;
        let wd_xrow_off = self.ext.wd_xrow == 0.0;
        let wide_x = if let Some(fac) = &mut self.fac {
            fac.step(&arch, inv_n, lr, bc, sp);
            fac.wide_x && !fac.x.is_empty() && wd_xrow_off
        } else {
            false
        };
        let wd_row = sp.wd_ft + self.ext.wd_row;
        let wd_xrow = self.ext.wd_xrow;
        {
            let Trainer { net, adam, g_ft, g_psqt, g_x, touched_ft, touched_x, total, .. } = self;
            let [a_ft, a_ftb, a_psqt, a_x, a_l1w, a_l1b, a_l2w, a_l2b, a_l3w, a_l3b] = &mut adam[..] else {
                unreachable!("one Adam state per tensor")
            };
            net.ft_w
                .par_chunks_mut(HIDDEN_SIZE)
                .zip(a_ft.m.par_chunks_mut(HIDDEN_SIZE))
                .zip(a_ft.v.par_chunks_mut(HIDDEN_SIZE))
                .zip(g_ft.par_chunks_mut(HIDDEN_SIZE))
                .zip(net.psqt.par_chunks_mut(nb))
                .zip(a_psqt.m.par_chunks_mut(nb))
                .zip(a_psqt.v.par_chunks_mut(nb))
                .zip(g_psqt.par_chunks_mut(nb))
                .zip(touched_ft.par_iter_mut())
                .enumerate()
                .for_each(|(row, ((((((((w, m), v), g), pw), pm), pv), pg), t))| {
                    if *t {
                        adam_update(w, m, v, g, inv_n, lr, bc, sp.ft_clip, if row < INPUT_SIZE { wd_row } else { sp.wd_ft });
                        adam_update(pw, pm, pv, pg, inv_n, lr, bc, PSQT_CLIP, sp.wd_ft);
                        g.fill(0.0);
                        pg.fill(0.0);
                        *t = false;
                    }
                });
            let nx = arch.extra_rows();
            if nx > 0 {
                let layout = arch.layout();
                net.x_w
                    .par_chunks_mut(HIDDEN_SIZE)
                    .zip(a_x.m.par_chunks_mut(HIDDEN_SIZE))
                    .zip(a_x.v.par_chunks_mut(HIDDEN_SIZE))
                    .zip(g_x.par_chunks_mut(HIDDEN_SIZE))
                    .zip(touched_x.par_iter_mut())
                    .enumerate()
                    .for_each(|(r, ((((w, m), v), g), t))| {
                        if *t {
                            // Real and factor rows are each clipped to half the block's i8 limit,
                            // so their folded sum is always representable: quantisation never
                            // clamps and the straight-through gradient stays exact.
                            let block_row = if r < nx { r } else if layout.threats && r < nx + THREAT_FACTORS { 0 } else { nx.saturating_sub(1) };
                            let lim = arch.extra_limit(block_row) as f32 / QA as f32 / if wide_x && r < nx { 1.0 } else { 2.0 };
                            let k = arch.x_lanes();
                            // wd_xrow: real threat rows shrink towards the shared rows they are summed with (class pair, xfac level).
                            let wd = if r < layout.threat_features() { sp.wd_x + wd_xrow } else { sp.wd_x };
                            adam_update(&mut w[..k], &mut m[..k], &mut v[..k], &g[..k], inv_n, lr, bc, lim, wd);
                            g.fill(0.0);
                            *t = false;
                        }
                    });
            }
            adam_update(&mut net.ft_b, &mut a_ftb.m, &mut a_ftb.v, &total.ft_b, inv_n, lr, bc, sp.ft_clip, 0.0);
            let head: [HeadSlot<'_>; 6] = [
                (&mut net.l1_w, &total.l1_w, a_l1w, DENSE_CLIP, sp.wd_dense),
                (&mut net.l1_b, &total.l1_b, a_l1b, BIAS_CLIP, 0.0),
                (&mut net.l2_w, &total.l2_w, a_l2w, DENSE_CLIP, sp.wd_dense),
                (&mut net.l2_b, &total.l2_b, a_l2b, BIAS_CLIP, 0.0),
                (&mut net.l3_w, &total.l3_w, a_l3w, DENSE_CLIP, sp.wd_dense),
                (&mut net.l3_b, &total.l3_b, a_l3b, BIAS_CLIP, 0.0),
            ];
            for (w, g, st, clip, wd) in head {
                adam_update(w, &mut st.m, &mut st.v, g, inv_n, lr, bc, clip, wd);
            }
        }
        lap(6);
        self.q.refresh_with(&self.net, self.fac.as_deref());
        lap(7);
        for (t, d) in self.phase_secs.iter_mut().zip(ph) {
            *t += d;
        }
        (self.total.loss, valid)
    }

    /// Order-sensitive 64-bit digest of every master weight (determinism checks: equal
    /// digests mean bit-identical nets).
    pub(crate) fn net_digest(&self) -> u64 {
        net_digest(&self.folded_net())
    }
}

/// Order-sensitive 64-bit digest of every tensor of `net` (bit patterns, not values).
pub(crate) fn net_digest(net: &NeuralNet) -> u64 {
    let mut h = 0x5EED_D16E_5700_0068u64;
    for t in net.tensors() {
        for chunk in t.chunks(1024) {
            let mut x = 0u64;
            for &v in chunk {
                x = x.rotate_left(5) ^ u64::from(v.to_bits());
            }
            h = splitmix64(h ^ x);
        }
    }
    h
}

// ==========================================
// TRAINBENCH: reproducible trainer throughput without disk I/O
// ==========================================

/// `trainbench [arch options] [batch=N] [batches=N] [warmup=N] [positions=N] [data=<file>]
/// [seed=N] [threads=N] [lr=F]`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TrainBenchConfig {
    pub(crate) arch: NetArch,
    pub(crate) batch: usize,
    /// Timed optimizer steps (after `warmup` untimed ones).
    pub(crate) batches: usize,
    pub(crate) warmup: usize,
    /// In-memory records, cycled through batch by batch.
    pub(crate) positions: usize,
    /// Records come from the first `positions` valid records of this file (read before any
    /// timing); otherwise from deterministic random playouts labelled by the classical eval.
    pub(crate) data: Option<PathBuf>,
    pub(crate) seed: u64,
    /// Worker threads (0 = one per physical core, as in `train`).
    pub(crate) threads: usize,
    pub(crate) lr: f32,
    pub(crate) fac: FactorSpec,
}

impl TrainBenchConfig {
    pub(crate) fn parse(tokens: &[&str]) -> Result<Self, String> {
        let kv: Vec<(&str, &str)> = tokens.iter().filter_map(|t| t.split_once('=')).collect();
        let mut c = Self { arch: NetArch::parse_options(&kv, NetArch::default())?, batch: TRAIN_BATCH, batches: 8, warmup: 2, positions: 1 << 16, data: None, seed: 1, threads: 0, lr: 1e-3, fac: FactorSpec::default() };
        let num = |k: &str, v: &str| v.parse::<u64>().map_err(|_| format!("bad value '{}' for {}", v, k));
        for &(k, v) in &kv {
            match k {
                "buckets" | "threats" | "pawns" | "act" | "tdrop" | "xw" => {}
                "xfac" => c.fac.parse_option(k, v)?,
                "batch" => c.batch = num(k, v)?.clamp(1, 1 << 20) as usize,
                "batches" => c.batches = num(k, v)?.clamp(1, 1 << 20) as usize,
                "warmup" => c.warmup = num(k, v)?.min(1 << 20) as usize,
                "positions" => c.positions = num(k, v)?.clamp(1, 1 << 26) as usize,
                "data" => c.data = Some(PathBuf::from(v)),
                "seed" => c.seed = num(k, v)?,
                "threads" => c.threads = num(k, v)?.min(1024) as usize,
                "lr" => c.lr = v.parse::<f32>().ok().filter(|x| x.is_finite() && *x > 0.0).ok_or_else(|| format!("bad value '{}' for lr", v))?,
                _ => return Err(format!("unknown trainbench option '{}'", k)),
            }
        }
        Ok(c)
    }
}

/// What `run_trainbench` measured.
pub(crate) struct TrainBenchResult {
    pub(crate) positions_per_sec: f64,
    /// Median over the timed batches of the per-batch rate.
    pub(crate) median_per_sec: f64,
    pub(crate) phase_secs: [f64; TRAIN_PHASES],
    pub(crate) digest: u64,
    pub(crate) mean_loss: f64,
    pub(crate) threads: usize,
}

/// Deterministic training records without a data file: random legal playouts from the start
/// position (and a few seeds), every non-check position labelled by the classical evaluation
/// (side to move, clamped to +-1500) with a pseudo result from its sign.
pub(crate) fn synthetic_records(n: usize, seed: u64) -> Vec<PosRec> {
    let params = ClassicalParams::defaults();
    let mut rng = SeedRng(splitmix64(seed ^ 0x7EA1_BE4C));
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let mut b = Board::startpos();
        for _ in 0..rng.below(120) + 20 {
            let legal = b.gen_legal();
            if legal.len == 0 || b.insufficient_material() || b.halfmoves >= 100 {
                break;
            }
            b.make_move(legal.mv[rng.below(legal.len as u64) as usize]);
            if !b.in_check() {
                let w = classical_eval_white(&b, &params).clamp(-1500, 1500);
                let stm = if b.stm == WHITE { w } else { -w };
                out.push(PosRec::from_board(&b, stm, if stm > 150 { 1.0 } else if stm < -150 { 0.0 } else { 0.5 }));
                if out.len() == n {
                    break;
                }
            }
        }
    }
    out
}

/// Trainer throughput on in-memory records: `warmup` untimed steps, then `batches` timed
/// optimizer steps of a fresh random net (fixed seed), records cycled in order. Nothing is
/// read or written while timing, so the rate is reproducible up to CPU / clock noise; the
/// digest of the final net checks determinism (equal for equal configs and thread counts in the
/// same 16-thread block, see `train_slots`).
pub(crate) fn run_trainbench(cfg: &TrainBenchConfig) -> io::Result<TrainBenchResult> {
    let recs = match &cfg.data {
        Some(p) => {
            let mut r = SampleReader::open(p)?;
            let mut v = Vec::with_capacity(cfg.positions);
            let mut chunk = Vec::new();
            while v.len() < cfg.positions && r.read_chunk(1 << 20, &mut chunk)? > 0 {
                v.extend(chunk.drain(..).take(cfg.positions - v.len()));
            }
            if v.is_empty() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: no valid records", p.display())));
            }
            v
        }
        None => synthetic_records(cfg.positions, cfg.seed),
    };
    let body = || {
        let mut t = Trainer::with_factors(NeuralNet::new_random_arch(cfg.arch), cfg.batch, cfg.fac);
        let sp = StepParams { lr: cfg.lr, lambda: 0.7, wd_ft: 1e-6, wd_x: 1e-6, wd_dense: 1e-5, clip: 0.0, ft_clip: FT_CLIP, wdl_scale: 0.0, loss_pow: 2.0 };
        let mut pos = 0usize;
        let mut batch = Vec::with_capacity(cfg.batch);
        let mut next = |batch: &mut Vec<PosRec>| {
            batch.clear();
            while batch.len() < cfg.batch {
                let take = (cfg.batch - batch.len()).min(recs.len() - pos);
                batch.extend_from_slice(&recs[pos..pos + take]);
                pos = (pos + take) % recs.len();
            }
        };
        for _ in 0..cfg.warmup {
            next(&mut batch);
            t.train_batch(&batch, &sp);
        }
        t.phase_secs = [0.0; TRAIN_PHASES];
        let (mut seen, mut loss, mut rates) = (0usize, 0.0f64, Vec::with_capacity(cfg.batches));
        let t0 = Instant::now();
        for _ in 0..cfg.batches {
            next(&mut batch);
            let tb = Instant::now();
            let (l, n) = t.train_batch(&batch, &sp);
            rates.push(n as f64 / tb.elapsed().as_secs_f64().max(1e-9));
            seen += n;
            loss += l;
        }
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        rates.sort_by(f64::total_cmp);
        TrainBenchResult {
            positions_per_sec: seen as f64 / secs,
            median_per_sec: rates[rates.len() / 2],
            phase_secs: t.phase_secs,
            digest: t.net_digest(),
            mean_loss: loss / seen.max(1) as f64,
            threads: rayon::current_num_threads(),
        }
    };
    with_train_pool(train_threads(cfg.threads), body)
}

/// Prints a `run_trainbench` result: rate, configuration, phase shares and the net digest.
pub(crate) fn print_trainbench(cfg: &TrainBenchConfig, r: &TrainBenchResult) {
    let total: f64 = r.phase_secs.iter().sum::<f64>().max(1e-12);
    let phases: Vec<String> = TRAIN_PHASE_NAMES.iter().zip(&r.phase_secs).map(|(n, s)| format!("{} {:.1}%", n, 100.0 * s / total)).collect();
    println!(
        "trainbench | {} | batch {} x {} timed (+{} warmup) | {} threads | {} | {:.0} pos/s (median batch {:.0}) | loss {:.6} | digest {:016x}",
        cfg.arch.describe(),
        cfg.batch,
        cfg.batches,
        cfg.warmup,
        r.threads,
        simd_description(),
        r.positions_per_sec,
        r.median_per_sec,
        r.mean_loss,
        r.digest
    );
    println!("trainbench phases: {}", phases.join(", "));
}

// ==========================================
// VALIDATION
// ==========================================

/// Game phases of the validation breakdown (`PosRec::game_phase`).
pub(crate) const PHASE_NAMES: [&str; 3] = ["opening", "middlegame", "endgame"];

impl PosRec {
    /// C7: game phase from the non-pawn material of both sides (knight / bishop 1, rook 2, queen
    /// 4, at most 24): 0 opening (>= 20), 2 endgame (<= 6), 1 middlegame in between.
    pub(crate) fn game_phase(&self) -> Option<usize> {
        let (pieces, n) = self.pieces()?;
        let ph: u32 = pieces[..n].iter().map(|&(p, _)| [0, 1, 1, 2, 4, 0][p as usize % 6]).sum::<u32>().min(24);
        Some(if ph >= 20 {
            0
        } else if ph <= 6 {
            2
        } else {
            1
        })
    }
}

/// Held-out statistics: the training loss (squared error, or |d|^loss_pow) on the target,
/// centipawn RMSE against the (scaled) search score (|score| < 2000 only), mean signed cp error,
/// calibration (mean predicted win probability vs. mean game result), and the C7 breakdown.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValStats {
    pub(crate) loss: f64,
    pub(crate) cp_rmse: f64,
    pub(crate) cp_bias: f64,
    pub(crate) pred_mean: f64,
    pub(crate) result_mean: f64,
    /// C7: mean loss and count per output bucket (stack) and per game phase (`PHASE_NAMES`).
    pub(crate) bucket_loss: [f64; MAX_BUCKETS],
    pub(crate) bucket_n: [u64; MAX_BUCKETS],
    pub(crate) phase_loss: [f64; 3],
    pub(crate) phase_n: [u64; 3],
    /// C7: squared error of the predicted win probability against the game result alone, and
    /// the share of results whose class the prediction picks (loss below 1/3, win above 2/3,
    /// draw between).
    pub(crate) result_mse: f64,
    pub(crate) result_acc: f64,
}

impl ValStats {
    pub(crate) const NAN: ValStats = ValStats {
        loss: f64::NAN,
        cp_rmse: f64::NAN,
        cp_bias: f64::NAN,
        pred_mean: f64::NAN,
        result_mean: f64::NAN,
        bucket_loss: [f64::NAN; MAX_BUCKETS],
        bucket_n: [0; MAX_BUCKETS],
        phase_loss: [f64::NAN; 3],
        phase_n: [0; 3],
        result_mse: f64::NAN,
        result_acc: f64::NAN,
    };

    /// The C7 breakdown as one log line.
    pub(crate) fn breakdown(&self) -> String {
        let buckets: Vec<String> = (0..MAX_BUCKETS).filter(|&b| self.bucket_n[b] > 0).map(|b| format!("{} {:.6} ({})", b, self.bucket_loss[b], self.bucket_n[b])).collect();
        let phases: Vec<String> = (0..3).filter(|&k| self.phase_n[k] > 0).map(|k| format!("{} {:.6} ({})", PHASE_NAMES[k], self.phase_loss[k], self.phase_n[k])).collect();
        format!("buckets {} | {} | result mse {:.6}, outcome accuracy {:.1}%", buckets.join(", "), phases.join(", "), self.result_mse, 100.0 * self.result_acc)
    }
}

/// Per-chunk validation sums (combined in chunk order).
#[derive(Clone, Copy)]
struct ValAcc {
    // loss, cp_sq, cp_err, cp_n, pred, result, result_n, n, result_sq, result_hit
    base: [f64; 10],
    bucket: [[f64; 2]; MAX_BUCKETS],
    phase: [[f64; 2]; 3],
}

impl ValAcc {
    const ZERO: ValAcc = ValAcc { base: [0.0; 10], bucket: [[0.0; 2]; MAX_BUCKETS], phase: [[0.0; 2]; 3] };

    fn add(&mut self, o: &ValAcc) {
        for (a, b) in self.base.iter_mut().zip(&o.base) {
            *a += b;
        }
        for (a, b) in self.bucket.iter_mut().flatten().zip(o.bucket.iter().flatten()) {
            *a += b;
        }
        for (a, b) in self.phase.iter_mut().flatten().zip(o.phase.iter().flatten()) {
            *a += b;
        }
    }
}

/// Validation of the net cached in `q` on `recs` (features built on the fly in parallel).
#[cfg(test)]
pub(crate) fn validation_stats(q: &QCache, recs: &[PosRec], lambda: f32) -> ValStats {
    validation_stats_obj(q, recs, &Objective::plain(lambda))
}

/// Validation of the net cached in `q` on `recs` under `obj` (features built on the fly in
/// parallel; the cp statistics compare against the scaled score). Chunk sums are combined in
/// chunk order, so the statistics do not depend on the thread count or on work stealing.
pub(crate) fn validation_stats_obj(q: &QCache, recs: &[PosRec], obj: &Objective) -> ValStats {
    if recs.is_empty() {
        return ValStats::NAN;
    }
    let arch = q.arch;
    let parts: Vec<ValAcc> = recs
        .par_chunks(256)
        .map(|chunk| {
            let mut f = Forward::new();
            let mut s = Box::new(TrainSample::EMPTY);
            let mut a = ValAcc::ZERO;
            for r in chunk {
                if !r.fill_sample_obj(obj, &arch, &mut s) {
                    continue;
                }
                qat_forward(q, &s, &mut f);
                let pred = sigmoid(f.z);
                let loss = f64::from(if obj.loss_pow == 2.0 { (pred - s.target).powi(2) } else { loss_and_grad(pred, s.target, obj.loss_pow).0 });
                a.base[0] += loss;
                if s.score_cp.is_finite() && s.score_cp.abs() < 2000.0 {
                    let e = f64::from(f.z * EVAL_SCALE - s.score_cp);
                    a.base[1] += e * e;
                    a.base[2] += e;
                    a.base[3] += 1.0;
                }
                if s.result.is_finite() {
                    a.base[4] += f64::from(pred);
                    a.base[5] += f64::from(s.result);
                    a.base[6] += 1.0;
                    a.base[8] += f64::from((pred - s.result).powi(2));
                    let class = if pred < 1.0 / 3.0 {
                        0.0
                    } else if pred > 2.0 / 3.0 {
                        1.0
                    } else {
                        0.5
                    };
                    a.base[9] += f64::from(u8::from(class == s.result));
                }
                a.base[7] += 1.0;
                let b = &mut a.bucket[s.bucket as usize];
                b[0] += loss;
                b[1] += 1.0;
                if let Some(ph) = r.game_phase() {
                    a.phase[ph][0] += loss;
                    a.phase[ph][1] += 1.0;
                }
            }
            a
        })
        .collect();
    let mut acc = ValAcc::ZERO;
    for p in &parts {
        acc.add(p);
    }
    let base = acc.base;
    if base[7] == 0.0 {
        return ValStats::NAN;
    }
    let mean = |s: f64, n: f64| if n > 0.0 { s / n } else { f64::NAN };
    ValStats {
        loss: base[0] / base[7],
        cp_rmse: (base[1] / base[3].max(1.0)).sqrt(),
        cp_bias: base[2] / base[3].max(1.0),
        pred_mean: base[4] / base[6].max(1.0),
        result_mean: base[5] / base[6].max(1.0),
        bucket_loss: std::array::from_fn(|b| mean(acc.bucket[b][0], acc.bucket[b][1])),
        bucket_n: std::array::from_fn(|b| acc.bucket[b][1] as u64),
        phase_loss: std::array::from_fn(|k| mean(acc.phase[k][0], acc.phase[k][1])),
        phase_n: std::array::from_fn(|k| acc.phase[k][1] as u64),
        result_mse: mean(base[8], base[6]),
        result_acc: mean(base[9], base[6]),
    }
}

// ==========================================
// SCHEDULES
// ==========================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum LrSchedule {
    /// Linear warm-up, then cosine decay from the peak to `lr_min` over the whole run.
    Cosine,
    /// Linear warm-up, then the peak times `gamma` per `every` epochs.
    Step { every: usize, gamma: f32 },
    /// C5 warmup-stable-decay: linear warm-up, the peak until the last `decay_frac` of the
    /// steps after warm-up, then a linear decay to `lr_min` at the final step.
    Wsd { decay_frac: f32 },
}

/// Learning rate at `step` of `total` steps (`epoch_f` = fractional epochs done).
pub(crate) fn schedule_lr(sched: LrSchedule, step: u64, total: u64, warmup: u64, peak: f32, lr_min: f32, epoch_f: f64) -> f32 {
    if step < warmup {
        return peak * (step + 1) as f32 / warmup as f32;
    }
    match sched {
        LrSchedule::Cosine => {
            let p = ((step - warmup) as f32 / total.saturating_sub(warmup).max(1) as f32).min(1.0);
            lr_min + 0.5 * (peak - lr_min) * (1.0 + (std::f32::consts::PI * p).cos())
        }
        LrSchedule::Step { every, gamma } => (peak * gamma.powi((epoch_f / every.max(1) as f64).floor() as i32)).max(lr_min),
        LrSchedule::Wsd { decay_frac } => {
            let span = total.saturating_sub(warmup);
            let decay = ((span as f64 * f64::from(decay_frac)).round() as u64).clamp(1, span.max(1));
            let start = total.saturating_sub(decay);
            if step < start {
                peak
            } else {
                let p = ((step - start + 1) as f32 / decay as f32).min(1.0);
                // lr_min exactly at the end of the run.
                lr_min + (peak - lr_min) * (1.0 - p)
            }
        }
    }
}

/// Lambda (score weight of the target) moving linearly from `start` to `end` over the run.
pub(crate) fn schedule_lambda(start: f32, end: f32, step: u64, total: u64) -> f32 {
    let p = (step as f32 / total.max(1) as f32).min(1.0);
    start + (end - start) * p
}

/// Default peak learning rate from the data-to-parameter ratio: small datasets relative to the
/// ~26M HalfKA feature-transformer weights overfit quickly (validation minimum after one epoch
/// at 1e-3 on 17.7M positions), so the peak shrinks with sqrt(positions / FT weights), and
/// fine-tuning an existing net uses 30% of that.
pub(crate) fn auto_lr(train_positions: u64, finetune: bool) -> f32 {
    let ft_weights = (TRAIN_INPUT * HIDDEN_SIZE) as f64;
    let ratio = (train_positions as f64 / ft_weights).sqrt().clamp(0.25, 1.0);
    let base = 1e-3 * ratio as f32;
    if finetune {
        base * 0.3
    } else {
        base
    }
}

// ==========================================
// DATA PIPELINE (bounded-memory shuffle across files, resumable)
// ==========================================

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FileState {
    pub(crate) path: PathBuf,
    pub(crate) total: u64,
    pub(crate) weight: f64,
    /// Records drawn from this file per epoch (weight x size, read cyclically).
    pub(crate) budget: u64,
    pub(crate) remaining: u64,
    /// Next record index in the file.
    pub(crate) offset: u64,
}

/// Every epoch draws `budget` records from each file in blocks of `block` consecutive records,
/// choosing the file of each block at random in proportion to its remaining budget; a full
/// buffer is shuffled before training. Memory is bounded by the buffer, the shuffle mixes all
/// files, and the state (offsets, budgets, RNG) is a few numbers, so a checkpoint resumes the
/// exact same sequence.
pub(crate) struct Pipeline {
    pub(crate) files: Vec<FileState>,
    pub(crate) rng: SeedRng,
    pub(crate) block: usize,
    pub(crate) readers: Vec<Option<SampleReader>>,
}

impl Pipeline {
    #[cfg(test)]
    pub(crate) fn new(paths: &[PathBuf], decay: f64, seed: u64, block: usize) -> Self {
        Self::weighted(paths, &[], decay, seed, block)
    }

    /// `weights[i]` (when given) is file i's own weight, outside the generation chain; the other
    /// files keep `decay` by their place among themselves, so with no weights this is `new`.
    pub(crate) fn weighted(paths: &[PathBuf], weights: &[Option<f64>], decay: f64, seed: u64, block: usize) -> Self {
        let own = |i: usize| weights.get(i).copied().flatten();
        let k = (0..paths.len()).filter(|&i| own(i).is_none()).count();
        let mut j = 0;
        let files = paths
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let total = SampleReader::count(p);
                let weight = own(i).unwrap_or_else(|| {
                    j += 1;
                    decay.powi((k - j) as i32)
                });
                FileState { path: p.clone(), total, weight, budget: (weight * total as f64).round() as u64, remaining: 0, offset: 0 }
            })
            .collect::<Vec<_>>();
        Self { readers: files.iter().map(|_| None).collect(), files, rng: SeedRng(splitmix64(seed)), block: block.max(1) }
    }

    pub(crate) fn begin_epoch(&mut self) {
        for f in &mut self.files {
            f.remaining = if f.total == 0 { 0 } else { f.budget };
        }
    }

    pub(crate) fn epoch_records(&self) -> u64 {
        self.files.iter().filter(|f| f.total > 0).map(|f| f.budget).sum()
    }

    pub(crate) fn remaining(&self) -> u64 {
        self.files.iter().map(|f| f.remaining).sum()
    }

    fn read(&mut self, i: usize, n: u64, filter: &RecordFilter, val_thr: u64, out: &mut Vec<PosRec>) -> io::Result<()> {
        let mut left = n;
        let mut chunk = Vec::new();
        while left > 0 {
            let f = &mut self.files[i];
            if f.offset >= f.total {
                f.offset = 0;
                self.readers[i] = None;
            }
            if self.readers[i].is_none() {
                let mut r = SampleReader::open(&f.path)?;
                r.skip(f.offset)?;
                self.readers[i] = Some(r);
            }
            let take = left.min(f.total - f.offset);
            let r = self.readers[i].as_mut().expect("reader opened above");
            chunk.clear();
            let got = r.read_chunk(take as usize, &mut chunk)? as u64;
            if got == 0 {
                // The file shrank since it was counted: wrap around.
                f.offset = f.total;
                continue;
            }
            out.extend(chunk.drain(..).filter(|r| !r.in_validation(val_thr) && filter.accepts(r)));
            f.offset += got;
            left -= got.min(left);
        }
        Ok(())
    }

    /// Fills `out` with up to `size` shuffled training records; returns false at epoch end.
    pub(crate) fn next_buffer(&mut self, size: usize, filter: &RecordFilter, val_thr: u64, out: &mut Vec<PosRec>) -> io::Result<bool> {
        out.clear();
        while out.len() < size {
            let total = self.remaining();
            if total == 0 {
                break;
            }
            let mut pick = self.rng.below(total);
            let i = self
                .files
                .iter()
                .position(|f| {
                    if pick < f.remaining {
                        true
                    } else {
                        pick -= f.remaining;
                        false
                    }
                })
                .expect("pick < total remaining");
            let n = (self.block as u64).min(self.files[i].remaining);
            self.files[i].remaining -= n;
            self.read(i, n, filter, val_thr, out)?;
        }
        self.rng.shuffle(out);
        Ok(!out.is_empty())
    }
}

// ==========================================
// CONFIGURATION
// ==========================================

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TrainConfig {
    pub(crate) epochs: usize,
    pub(crate) lambda: f32,
    pub(crate) lambda_end: f32,
    pub(crate) fresh: bool,
    /// Continue an interrupted run from `ckpt` (net, optimizer and data position).
    pub(crate) cont: bool,
    pub(crate) lr: Option<f32>,
    pub(crate) lr_min: f32,
    pub(crate) warmup: u64,
    pub(crate) sched: LrSchedule,
    pub(crate) batch: usize,
    pub(crate) buffer: usize,
    pub(crate) block: usize,
    pub(crate) wd_ft: f32,
    pub(crate) wd_x: f32,
    pub(crate) wd_dense: f32,
    pub(crate) clip: f32,
    /// B3: clip of every FT weight row and the FT bias (`ft_clip=`, default FT_CLIP).
    pub(crate) ft_clip: f32,
    /// B2: target score scaling (`wdl_scale=`, 0 = off).
    pub(crate) wdl_scale: f32,
    /// C5: loss exponent (`loss_pow=`, 2 = mean squared error).
    pub(crate) loss_pow: f32,
    /// Architecture of a fresh net.
    pub(crate) arch: NetArch,
    /// Explicit data files (otherwise every `training_data*.bin` in `data_dir`).
    pub(crate) files: Vec<PathBuf>,
    /// `data=a.bin,b.bin@0.4`: a file's own weight (records per epoch = weight x size), outside the
    /// `decay` chain of the others; empty or None = the chain.
    pub(crate) file_w: Vec<Option<f64>>,
    pub(crate) data_dir: PathBuf,
    /// Generation weight: the newest file has weight 1, each older one `decay` times less.
    pub(crate) decay: f64,
    pub(crate) filter: RecordFilter,
    pub(crate) val: u64,
    pub(crate) ckpt: PathBuf,
    pub(crate) ckpt_mins: u64,
    pub(crate) seed: u64,
    pub(crate) best_out: String,
    pub(crate) latest_out: String,
    /// Stop (and checkpoint) after this many shuffle buffers (0 = no limit).
    pub(crate) max_buffers: u64,
    /// Trainer threads (`threads=`; 0 = one per physical core). Not stored in checkpoints: a
    /// continued run uses the threads of its own invocation. Results are identical for every
    /// thread count with the same `train_slots`.
    pub(crate) threads: usize,
    /// C4: after every epoch also save the net as `<stem>_epNN.bin` (`snapshot_path`).
    pub(crate) save_epochs: bool,
    /// C4: snapshot directory (default: the directory of `best_out`).
    pub(crate) snap_dir: Option<PathBuf>,
    pub(crate) quiet: bool,
    /// Extra training-only factor levels (`xfac=`); folded into every saved net.
    pub(crate) fac: FactorSpec,
    /// Research options of the optimizer (`wd_row=`, `wd_xrow=`), off by default.
    pub(crate) ext: TrainExt,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 12,
            lambda: 0.5,
            lambda_end: 0.5,
            fresh: false,
            cont: false,
            lr: None,
            lr_min: LR_MIN,
            warmup: 200,
            sched: LrSchedule::Cosine,
            batch: TRAIN_BATCH,
            buffer: 1 << 22,
            block: 1 << 16,
            wd_ft: 1e-6,
            wd_x: 1e-6,
            wd_dense: 1e-5,
            clip: 0.0,
            ft_clip: FT_CLIP,
            wdl_scale: 0.0,
            loss_pow: 2.0,
            arch: NetArch::default(),
            files: Vec::new(),
            file_w: Vec::new(),
            data_dir: PathBuf::from("."),
            decay: 1.0,
            filter: RecordFilter::default(),
            val: VALIDATION_SAMPLES,
            ckpt: PathBuf::from("train.ckpt"),
            ckpt_mins: 30,
            seed: 0x5EED_0000_6400,
            best_out: "brain.bin".to_string(),
            latest_out: "brain_latest.bin".to_string(),
            max_buffers: 0,
            threads: 0,
            save_epochs: false,
            snap_dir: None,
            quiet: false,
            fac: FactorSpec::default(),
            ext: TrainExt::default(),
        }
    }
}

impl TrainConfig {
    /// `train [epochs] [lambda] [fresh|resume|continue] [lr_max] [key=value ...]`; the 6.3
    /// positional form keeps its meaning (defaults: 12 0.5 resume auto). The start words count
    /// wherever they stand; a number after one that follows the epochs is the learning rate.
    pub(crate) fn parse(tokens: &[&str]) -> Result<Self, String> {
        let mut c = Self::default();
        // The next number: 0 = epochs, 1 = lambda, 2 = learning rate.
        let mut slot = 0;
        for &t in tokens.iter().skip(1).filter(|t| !t.contains('=')) {
            match t {
                "fresh" => c.fresh = true,
                "resume" => c.fresh = false,
                "continue" => c.cont = true,
                _ => {
                    let x = t.parse::<f32>().map_err(|_| format!("unknown train option '{}'", t))?;
                    match slot {
                        0 => c.epochs = t.parse::<usize>().map_err(|_| format!("bad value '{}' for epochs", t))?.max(1),
                        1 if !x.is_nan() => c.lambda = x.clamp(0.0, 1.0),
                        1 => return Err(format!("bad value '{}' for lambda", t)),
                        2 if x.is_finite() && x > 0.0 => c.lr = Some(x.min(1e-1)),
                        2 => return Err(format!("bad value '{}' for lr", t)),
                        _ => return Err(format!("unexpected train value '{}'", t)),
                    }
                    slot += 1;
                    continue;
                }
            }
            if slot > 0 {
                slot = slot.max(2);
            }
        }
        let kv: Vec<(&str, &str)> = tokens.iter().filter_map(|t| t.split_once('=')).collect();
        c.arch = NetArch::parse_options(&kv, c.arch)?;
        let f32v = |k: &str, v: &str| v.parse::<f32>().map_err(|_| format!("bad value '{}' for {}", v, k));
        let u64v = |k: &str, v: &str| v.parse::<u64>().map_err(|_| format!("bad value '{}' for {}", v, k));
        let (mut step_every, mut step_gamma, mut decay_frac) = (4usize, 0.3f32, 0.2f32);
        let mut sched_name = "cosine".to_string();
        let mut lambda_end = None;
        for &(k, v) in &kv {
            match k {
                "buckets" | "threats" | "pawns" | "act" | "tdrop" | "xw" => {}
                "lambda_end" => lambda_end = Some(f32v(k, v)?.clamp(0.0, 1.0)),
                "lr" => c.lr = Some(f32v(k, v)?.clamp(1e-7, 1e-1)),
                "lr_min" => c.lr_min = f32v(k, v)?.clamp(0.0, 1e-1),
                "warmup" => c.warmup = u64v(k, v)?,
                "sched" => sched_name = v.to_string(),
                "step_every" => step_every = u64v(k, v)?.max(1) as usize,
                "step_gamma" => step_gamma = f32v(k, v)?.clamp(1e-3, 1.0),
                "decay_frac" => {
                    decay_frac = f32v(k, v)?;
                    if !(decay_frac > 0.0 && decay_frac <= 1.0) {
                        return Err(format!("decay_frac={} must be in (0, 1]", v));
                    }
                }
                "loss_pow" => c.loss_pow = parse_loss_pow(v)?,
                "batch" => c.batch = u64v(k, v)?.clamp(1, 1 << 20) as usize,
                "buffer" => c.buffer = u64v(k, v)?.clamp(1, 1 << 30) as usize,
                "block" => c.block = u64v(k, v)?.clamp(1, 1 << 24) as usize,
                "wd_ft" => c.wd_ft = f32v(k, v)?.max(0.0),
                "wd_x" => c.wd_x = f32v(k, v)?.max(0.0),
                "wd_dense" => c.wd_dense = f32v(k, v)?.max(0.0),
                "clip" => c.clip = f32v(k, v)?.max(0.0),
                "ft_clip" => c.ft_clip = parse_ft_clip(v)?,
                "wdl_scale" => c.wdl_scale = parse_wdl_scale(v)?,
                "data" => {
                    let p = PathBuf::from(v);
                    if p.is_dir() {
                        c.data_dir = p;
                        c.files.clear();
                        c.file_w.clear();
                    } else {
                        (c.files, c.file_w) = parse_weighted_files(v)?;
                    }
                }
                "decay" => c.decay = f64::from(f32v(k, v)?.clamp(0.0, 1.0)),
                "val" => c.val = u64v(k, v)?,
                "ckpt" => c.ckpt = PathBuf::from(v),
                "ckpt_mins" => c.ckpt_mins = u64v(k, v)?,
                "seed" => c.seed = u64v(k, v)?,
                "out" => c.best_out = v.to_string(),
                "latest" => c.latest_out = v.to_string(),
                "max_buffers" => c.max_buffers = u64v(k, v)?,
                "threads" => c.threads = u64v(k, v)?.min(1024) as usize,
                "save_epochs" => {
                    c.save_epochs = match v {
                        "0" => false,
                        "1" => true,
                        _ => return Err(format!("bad value '{}' for save_epochs (use 0 or 1)", v)),
                    }
                }
                "snap_dir" => c.snap_dir = Some(PathBuf::from(v)),
                "xfac" => c.fac.parse_option(k, v)?,
                "wd_row" => c.ext.wd_row = f32v(k, v)?.max(0.0),
                "wd_xrow" => c.ext.wd_xrow = f32v(k, v)?.max(0.0),
                _ => {
                    if !c.filter.parse_option(k, v)? {
                        return Err(format!("unknown train option '{}'", k));
                    }
                }
            }
        }
        c.lambda_end = lambda_end.unwrap_or(c.lambda);
        c.sched = match sched_name.as_str() {
            "cosine" => LrSchedule::Cosine,
            "step" => LrSchedule::Step { every: step_every, gamma: step_gamma },
            "wsd" => LrSchedule::Wsd { decay_frac },
            other => return Err(format!("unknown LR schedule '{}' (use cosine, step or wsd)", other)),
        };
        if c.ext.wd_xrow > 0.0 && !c.arch.threats {
            return Err("wd_xrow= decays threat rows: it needs threats=1".to_string());
        }
        Ok(c)
    }

    /// The options of this config in `parse` syntax (stored in checkpoints).
    pub(crate) fn to_args(&self) -> Vec<String> {
        let mut v = vec!["train".to_string(), self.epochs.to_string(), self.lambda.to_string(), if self.fresh { "fresh" } else { "resume" }.to_string()];
        let mut kv = |k: &str, val: String| v.push(format!("{}={}", k, val));
        kv("lambda_end", self.lambda_end.to_string());
        if let Some(lr) = self.lr {
            kv("lr", lr.to_string());
        }
        kv("lr_min", self.lr_min.to_string());
        kv("warmup", self.warmup.to_string());
        match self.sched {
            LrSchedule::Cosine => kv("sched", "cosine".to_string()),
            LrSchedule::Step { every, gamma } => {
                kv("sched", "step".to_string());
                kv("step_every", every.to_string());
                kv("step_gamma", gamma.to_string());
            }
            LrSchedule::Wsd { decay_frac } => {
                kv("sched", "wsd".to_string());
                kv("decay_frac", decay_frac.to_string());
            }
        }
        kv("batch", self.batch.to_string());
        kv("buffer", self.buffer.to_string());
        kv("block", self.block.to_string());
        kv("wd_ft", self.wd_ft.to_string());
        kv("wd_x", self.wd_x.to_string());
        kv("wd_dense", self.wd_dense.to_string());
        kv("clip", self.clip.to_string());
        // Written only when not the default, so default checkpoints keep the 6.6 arguments (and
        // a checkpoint without it continues at FT_CLIP).
        if self.ft_clip != FT_CLIP {
            kv("ft_clip", self.ft_clip.to_string());
        }
        if self.wdl_scale != 0.0 {
            kv("wdl_scale", self.wdl_scale.to_string());
        }
        if self.loss_pow != 2.0 {
            kv("loss_pow", self.loss_pow.to_string());
        }
        kv("buckets", self.arch.scheme.short().to_string());
        kv("threats", u8::from(self.arch.threats).to_string());
        kv("pawns", u8::from(self.arch.pawns).to_string());
        kv("act", self.arch.act.name().to_string());
        kv("tdrop", tdrop_name(self.arch.tdrop));
        // Only when set: other checkpoints keep the 6.9 arguments.
        if self.arch.xw != 0 {
            kv("xw", ["full", "half", "quarter"][usize::from(self.arch.xw)].to_string());
        }
        if self.files.is_empty() {
            kv("data", self.data_dir.display().to_string());
        } else {
            let w = |i: usize| self.file_w.get(i).copied().flatten().map(|w| format!("@{}", w)).unwrap_or_default();
            kv("data", self.files.iter().enumerate().map(|(i, p)| format!("{}{}", p.display(), w(i))).collect::<Vec<_>>().join(","));
        }
        kv("decay", self.decay.to_string());
        let f = &self.filter;
        kv("score_cap", f.score_cap.to_string());
        kv("min_hm", f.min_hm.to_string());
        kv("max_hm", f.max_hm.to_string());
        kv("min_pieces", f.min_pieces.to_string());
        kv("max_pieces", f.max_pieces.to_string());
        kv("skip_check", u8::from(f.skip_check).to_string());
        kv("min_ply", f.min_ply.to_string());
        kv("val", self.val.to_string());
        kv("ckpt", self.ckpt.display().to_string());
        kv("ckpt_mins", self.ckpt_mins.to_string());
        kv("seed", self.seed.to_string());
        kv("out", self.best_out.clone());
        kv("latest", self.latest_out.clone());
        kv("max_buffers", self.max_buffers.to_string());
        // Only when set: default checkpoints keep the 6.6 arguments.
        if self.save_epochs {
            kv("save_epochs", "1".to_string());
        }
        if let Some(d) = &self.snap_dir {
            kv("snap_dir", d.display().to_string());
        }
        // Only when set: other checkpoints keep the 6.9 arguments.
        if self.fac.any() {
            for (k, val) in self.fac.options() {
                kv(k, val);
            }
        }
        for (k, val) in [("wd_row", self.ext.wd_row), ("wd_xrow", self.ext.wd_xrow)] {
            if val != 0.0 {
                kv(k, val.to_string());
            }
        }
        v
    }

    /// C4: the snapshot file of `epoch` (`<stem of best_out>_epNN.bin` in `snap_dir`, or next to
    /// `best_out`), or `None` while `save_epochs` is off.
    pub(crate) fn snapshot_path(&self, epoch: usize) -> Option<PathBuf> {
        if !self.save_epochs {
            return None;
        }
        let out = Path::new(&self.best_out);
        let stem = out.file_stem().map_or_else(|| "brain".to_string(), |s| s.to_string_lossy().into_owned());
        let dir = match &self.snap_dir {
            Some(d) => d.clone(),
            None => out.parent().map(Path::to_path_buf).unwrap_or_default(),
        };
        Some(dir.join(format!("{}_ep{:02}.bin", stem, epoch)))
    }

    pub(crate) fn data_files(&self) -> Vec<PathBuf> {
        if self.files.is_empty() {
            discover_training_files_in(&self.data_dir)
        } else {
            self.files.clone()
        }
    }
}

/// `data=` list of files, each optionally `path@weight` (weight in (0, 8]).
pub(crate) fn parse_weighted_files(v: &str) -> Result<(Vec<PathBuf>, Vec<Option<f64>>), String> {
    let mut files = Vec::new();
    let mut weights = Vec::new();
    for item in v.split(',') {
        match item.rsplit_once('@') {
            Some((path, w)) => {
                let x = w.parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0 && *x <= 8.0).ok_or_else(|| format!("bad weight '{}' for data file {} (use path@w, 0 < w <= 8)", w, path))?;
                files.push(PathBuf::from(path));
                weights.push(Some(x));
            }
            None => {
                files.push(PathBuf::from(item));
                weights.push(None);
            }
        }
    }
    if weights.iter().all(Option::is_none) {
        weights.clear();
    }
    Ok((files, weights))
}

/// B3: `ft_clip=<f32>`, the clip of every FT weight row (real and factor rows) and of the FT
/// bias, within [FT_CLIP_MIN, FT_CLIP_MAX]. Above FT_CLIP a row reaches further on its own; a
/// folded sum (row + factor row) beyond 992 / 255 is clamped by `quant` identically in the
/// trainer's integer cache and in `QuantizedNet::from_f32`, so the QAT forward pass stays the
/// engine's integer network.
pub(crate) fn parse_ft_clip(v: &str) -> Result<f32, String> {
    let x = v.parse::<f32>().map_err(|_| format!("bad value '{}' for ft_clip", v))?;
    if x.is_finite() && (FT_CLIP_MIN..=FT_CLIP_MAX).contains(&x) {
        Ok(x)
    } else {
        Err(format!("ft_clip={} is outside [{}, {:.4}] (the quantised FT limit {} / {})", v, FT_CLIP_MIN, FT_CLIP_MAX, FT_QUANT_LIMIT, QA))
    }
}

// ==========================================
// CHECKPOINTS
// ==========================================

/// Training checkpoint magic and version (`save_checkpoint` / `load_checkpoint`).
pub(crate) const CKPT_MAGIC: &[u8; 8] = b"RNNUECKP";
pub(crate) const CKPT_VERSION: u32 = 1;

/// Everything besides the trainer that a resumed run needs.
pub(crate) struct RunState {
    pub(crate) epoch: usize,
    pub(crate) step: u64,
    pub(crate) best_val: f64,
    pub(crate) epoch_loss: f64,
    pub(crate) epoch_seen: u64,
    /// The current epoch's budgets are drawn (begin_epoch already happened).
    pub(crate) in_epoch: bool,
    pub(crate) peak_lr: f32,
    pub(crate) val_thr: u64,
    pub(crate) val: Vec<PosRec>,
}

/// Little-endian checkpoint field writers and readers.
fn put_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn put_u64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn put_bytes(w: &mut impl Write, b: &[u8]) -> io::Result<()> {
    put_u64(w, b.len() as u64)?;
    w.write_all(b)
}
fn get_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn get_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn get_bytes(r: &mut impl Read) -> io::Result<Vec<u8>> {
    let n = get_u64(r)? as usize;
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn get_f32s(r: &mut impl Read, n: usize) -> io::Result<Vec<f32>> {
    let mut b = vec![0u8; n * 4];
    r.read_exact(&mut b)?;
    Ok(b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
}

/// Writes `path` atomically (tmp + rename): config, net, Adam moments, run and pipeline state,
/// and the validation set.
pub(crate) fn save_checkpoint(path: &Path, cfg: &TrainConfig, t: &Trainer, st: &RunState, pipe: &Pipeline) -> io::Result<()> {
    let tmp = path.with_extension("ckpt.tmp");
    {
        let mut w = BufWriter::with_capacity(8 << 20, File::create(&tmp)?);
        w.write_all(CKPT_MAGIC)?;
        put_u32(&mut w, CKPT_VERSION)?;
        put_bytes(&mut w, cfg.to_args().join(" ").as_bytes())?;
        for h in t.net.arch.header() {
            put_u32(&mut w, h)?;
        }
        // With extra factor levels the rows are stored unfolded and the levels (rows and Adam moments) follow at the
        // end, so `train continue` resumes exactly: folded rows could exceed the clip that the next step applies.
        for tensor in t.net.tensors() {
            write_f32s(&mut w, tensor)?;
        }
        for a in &t.adam {
            write_f32s(&mut w, &a.m)?;
            write_f32s(&mut w, &a.v)?;
        }
        put_u32(&mut w, t.adam_t as u32)?;
        put_u64(&mut w, st.epoch as u64)?;
        put_u64(&mut w, st.step)?;
        put_u64(&mut w, st.best_val.to_bits())?;
        put_u64(&mut w, st.epoch_loss.to_bits())?;
        put_u64(&mut w, st.epoch_seen)?;
        put_u32(&mut w, u32::from(st.in_epoch))?;
        put_u32(&mut w, st.peak_lr.to_bits())?;
        put_u64(&mut w, st.val_thr)?;
        put_u64(&mut w, pipe.rng.0)?;
        put_u64(&mut w, pipe.files.len() as u64)?;
        for f in &pipe.files {
            put_bytes(&mut w, f.path.to_string_lossy().as_bytes())?;
            put_u64(&mut w, f.total)?;
            put_u64(&mut w, f.weight.to_bits())?;
            put_u64(&mut w, f.budget)?;
            put_u64(&mut w, f.remaining)?;
            put_u64(&mut w, f.offset)?;
        }
        let mut vb = Vec::with_capacity(st.val.len() * V3_RECORD);
        for r in &st.val {
            r.encode_as(DATA_VERSION_V4, &mut vb);
        }
        put_bytes(&mut w, &vb)?;
        if let Some(fac) = &t.fac {
            for l in &fac.x {
                write_f32s(&mut w, &l.w)?;
                write_f32s(&mut w, &l.adam.m)?;
                write_f32s(&mut w, &l.adam.v)?;
            }
        }
        w.flush()?;
        w.get_ref().sync_all()?;
    }
    fs::rename(&tmp, path)
}

/// Reads a checkpoint written by `save_checkpoint`: the stored options (parsed like the command
/// line, so options added later take their defaults), the net, the Adam moments and the run /
/// pipeline state. Truncated or foreign files are errors.
pub(crate) fn load_checkpoint(path: &Path) -> io::Result<(TrainConfig, Trainer, RunState, Pipeline)> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    let mut r = BufReader::with_capacity(8 << 20, File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != CKPT_MAGIC || get_u32(&mut r)? != CKPT_VERSION {
        return Err(bad(format!("{} is not a v{} training checkpoint", path.display(), CKPT_VERSION)));
    }
    let args = String::from_utf8(get_bytes(&mut r)?).map_err(|e| bad(e.to_string()))?;
    // The arguments are joined with spaces: a word without '=' after an option is the rest of a
    // path with a space in it.
    let mut toks: Vec<String> = Vec::new();
    for w in args.split(' ') {
        match toks.last_mut() {
            Some(t) if t.contains('=') && !w.contains('=') => {
                t.push(' ');
                t.push_str(w);
            }
            _ => toks.push(w.to_string()),
        }
    }
    let cfg = TrainConfig::parse(&toks.iter().map(String::as_str).collect::<Vec<_>>()).map_err(bad)?;
    let mut h = [0u32; NET_HEADER_WORDS];
    for x in &mut h {
        *x = get_u32(&mut r)?;
    }
    let arch = NetArch::from_header(&h).map_err(|e| bad(format!("{}: {}", path.display(), e)))?;
    let sizes = NeuralNet::sizes(&arch);
    let mut tensors = Vec::with_capacity(NET_TENSORS);
    for &n in &sizes {
        tensors.push(get_f32s(&mut r, n)?);
    }
    let mut it = tensors.into_iter();
    let mut next = || it.next().expect("NET_TENSORS tensors read above");
    let net = NeuralNet { arch, eval_k4: 0, ft_w: next(), ft_b: next(), psqt: next(), x_w: next(), l1_w: next(), l1_b: next(), l2_w: next(), l2_b: next(), l3_w: next(), l3_b: next() };
    // The rows are stored unfolded; the extra factor levels are read at the end.
    let mut t = Trainer::with_factors(net, cfg.batch, cfg.fac);
    for (a, &n) in t.adam.iter_mut().zip(&sizes) {
        a.m = get_f32s(&mut r, n)?;
        a.v = get_f32s(&mut r, n)?;
    }
    t.adam_t = get_u32(&mut r)? as i32;
    let epoch = get_u64(&mut r)? as usize;
    let step = get_u64(&mut r)?;
    let best_val = f64::from_bits(get_u64(&mut r)?);
    let epoch_loss = f64::from_bits(get_u64(&mut r)?);
    let epoch_seen = get_u64(&mut r)?;
    let in_epoch = get_u32(&mut r)? != 0;
    let peak_lr = f32::from_bits(get_u32(&mut r)?);
    let val_thr = get_u64(&mut r)?;
    let rng = SeedRng(get_u64(&mut r)?);
    let nfiles = get_u64(&mut r)? as usize;
    let mut files = Vec::with_capacity(nfiles);
    for _ in 0..nfiles {
        let path = PathBuf::from(String::from_utf8(get_bytes(&mut r)?).map_err(|e| bad(e.to_string()))?);
        let (total, weight, budget, remaining, offset) = (get_u64(&mut r)?, f64::from_bits(get_u64(&mut r)?), get_u64(&mut r)?, get_u64(&mut r)?, get_u64(&mut r)?);
        files.push(FileState { path, total, weight, budget, remaining, offset });
    }
    let vb = get_bytes(&mut r)?;
    let val = vb.as_chunks::<V3_RECORD>().0.iter().filter_map(|c| PosRec::decode_v4(c)).collect();
    if let Some(fac) = &mut t.fac {
        for l in &mut fac.x {
            let n = l.w.len();
            l.w = get_f32s(&mut r, n)?;
            l.adam.m = get_f32s(&mut r, n)?;
            l.adam.v = get_f32s(&mut r, n)?;
        }
        // The quantised rows the next forward pass reads include the level again.
        t.q.refresh_with(&t.net, Some(fac));
    }
    let pipe = Pipeline { readers: files.iter().map(|_| None).collect(), files, rng, block: cfg.block };
    Ok((cfg, t, RunState { epoch, step, best_val, epoch_loss, epoch_seen, in_epoch, peak_lr, val_thr, val }, pipe))
}

// ==========================================
// TRAINING LOOP
// ==========================================

/// Held-out records of every file (hash split, filters applied), at most 2x `target`.
pub(crate) fn collect_validation(files: &[PathBuf], thr: u64, target: u64, filter: &RecordFilter) -> Vec<PosRec> {
    let mut out = Vec::new();
    for p in files {
        let Ok(mut r) = SampleReader::open(p) else { continue };
        let mut chunk = Vec::new();
        while r.read_chunk(1 << 20, &mut chunk).unwrap_or(0) > 0 {
            out.extend(chunk.drain(..).filter(|r| r.in_validation(thr) && filter.accepts(r)));
            if out.len() as u64 >= 2 * target {
                out.truncate(2 * target as usize);
                return out;
            }
        }
    }
    out
}

/// Streaming training with the cross-file shuffle pipeline, LR / lambda schedules, held-out
/// validation, `brain.bin` (best) / `brain_latest.bin` (latest) and periodic checkpoints.
/// `existing` is the net to fine-tune (ignored for `fresh` and `continue`). Runs on a pool of
/// `train_threads(cfg.threads)` threads.
pub(crate) fn train_network(cfg: &TrainConfig, existing: Option<NeuralNet>) -> Option<NeuralNet> {
    match with_train_pool(train_threads(cfg.threads), || train_network_on_pool(cfg, existing)) {
        Ok(net) => net,
        Err(e) => {
            println!("[TRAIN] cannot start the training thread pool: {}", e);
            None
        }
    }
}

/// `train_network` on the training pool: resume / continue / fresh setup, then the epoch loop.
fn train_network_on_pool(cfg: &TrainConfig, existing: Option<NeuralNet>) -> Option<NeuralNet> {
    let quiet = cfg.quiet;
    let say = |s: String| {
        if !quiet {
            println!("{}", s);
            let _ = io::stdout().flush();
        }
    };
    let (cfg, mut trainer, mut st, mut pipe) = if cfg.cont {
        match load_checkpoint(&cfg.ckpt) {
            Ok((c, t, s, p)) => {
                say(format!("[TRAIN] continuing {} at epoch {} step {} ({})", cfg.ckpt.display(), s.epoch, s.step, t.net.arch.describe()));
                // The stored config continues, except for this invocation's stop limit.
                (TrainConfig { quiet, max_buffers: cfg.max_buffers, threads: cfg.threads, ..c }, t, s, p)
            }
            Err(e) => {
                say(format!("[TRAIN] cannot continue from {}: {}", cfg.ckpt.display(), e));
                return None;
            }
        }
    } else {
        let files = cfg.data_files();
        if files.is_empty() {
            say("[TRAIN] no training_data*.bin / .txt files found — run 'datagen' first".to_string());
            return None;
        }
        let pipe = Pipeline::weighted(&files, if cfg.files.is_empty() { &[] } else { &cfg.file_w }, cfg.decay, cfg.seed, cfg.block);
        let total = pipe.files.iter().map(|f| f.total).sum::<u64>();
        if total == 0 {
            say("[TRAIN] datasets are empty".to_string());
            return None;
        }
        let start = if cfg.fresh { None } else { existing };
        let finetune = start.is_some();
        let net = start.unwrap_or_else(|| NeuralNet::new_random_arch(cfg.arch));
        if finetune && net.arch != cfg.arch && cfg.arch != NetArch::default() {
            say(format!("[TRAIN] resume keeps the loaded net's architecture ({}); arch options apply to fresh nets", net.arch.describe()));
        }
        let val_thr = validation_threshold_for(total, cfg.val);
        let t0 = Instant::now();
        let val = collect_validation(&files, val_thr, cfg.val, &cfg.filter);
        say(format!("[TRAIN] held out {} validation positions in {:.1}s", val.len(), t0.elapsed().as_secs_f64()));
        let train_total = (pipe.epoch_records() as f64 * (1.0 - val_thr as f64 / u64::MAX as f64)) as u64;
        let peak = cfg.lr.unwrap_or_else(|| auto_lr(train_total, finetune));
        let trainer = Trainer::with_factors(net, cfg.batch, cfg.fac);
        let mut st = RunState { epoch: 1, step: 0, best_val: f64::INFINITY, epoch_loss: 0.0, epoch_seen: 0, in_epoch: false, peak_lr: peak, val_thr, val };
        if finetune {
            let v = validation_stats_obj(&trainer.q, &st.val, &Objective::best_selection(cfg)).loss;
            st.best_val = if v.is_finite() { v } else { f64::INFINITY };
        }
        (cfg.clone(), trainer, st, pipe)
    };
    // Every net this run saves carries its K, so the engine maps the scaled cp back to the
    // teacher's scale (an earlier K of a fine-tuned net is replaced by this run's).
    trainer.net.eval_k4 = eval_k4_of(cfg.wdl_scale);
    trainer.ext = cfg.ext;
    let arch = trainer.net.arch;
    let steps_per_epoch = pipe.epoch_records().div_ceil(cfg.batch as u64).max(1);
    let total_steps = steps_per_epoch * cfg.epochs as u64;
    say(format!(
        "[TRAIN] {} files, {} records/epoch | {} | QAT + factorisation | lambda {:.2} -> {:.2} | {} epochs | batch {} | lr {:.2e} -> {:.0e} ({:?}, warmup {}) | wd ft {:.0e} x {:.0e} dense {:.0e} | clip {} | buffer {} | decay {} | {} threads | {} kernels",
        pipe.files.len(), pipe.epoch_records(), arch.describe(), cfg.lambda, cfg.lambda_end, cfg.epochs, cfg.batch, st.peak_lr, cfg.lr_min, cfg.sched, cfg.warmup,
        cfg.wd_ft, cfg.wd_x, cfg.wd_dense, cfg.clip, cfg.buffer, cfg.decay, rayon::current_num_threads(), simd_description()
    ));
    if cfg.ft_clip != FT_CLIP {
        say(format!("[TRAIN] ft clip {} (default {})", cfg.ft_clip, FT_CLIP));
    }
    if cfg.fac.any() || cfg.ext != TrainExt::default() {
        say(format!("[TRAIN] {:?} {:?}", cfg.fac, cfg.ext));
    }
    if cfg.wdl_scale > 0.0 {
        say(format!(
            "[TRAIN] wdl_scale {}: scores x {:.4} (target sigmoid(score / {})); saved nets store K = {}, so the engine scales their output by K / 400 back to the data's cp",
            cfg.wdl_scale,
            EVAL_SCALE / cfg.wdl_scale,
            cfg.wdl_scale,
            f32::from(eval_k4_of(cfg.wdl_scale)) / 4.0
        ));
    }
    if cfg.loss_pow != 2.0 {
        say(format!("[TRAIN] loss |pred - target|^{} (training and validation)", cfg.loss_pow));
    }
    if let Some(first) = cfg.snapshot_path(1) {
        if let Some(dir) = first.parent().filter(|d| !d.as_os_str().is_empty()) {
            if let Err(e) = fs::create_dir_all(dir) {
                say(format!("[TRAIN] cannot create snapshot directory {}: {}", dir.display(), e));
            }
        }
        say(format!("[TRAIN] epoch snapshots -> {}", first.display().to_string().replace("_ep01.bin", "_epNN.bin")));
    }
    let mut buf = Vec::with_capacity(cfg.buffer.min(1 << 24));
    let mut last_ckpt = Instant::now();
    let mut buffers = 0u64;
    let mut best_net: Option<NeuralNet> = None;
    let lr_at = |step: u64| schedule_lr(cfg.sched, step, total_steps, cfg.warmup, st.peak_lr, cfg.lr_min.min(st.peak_lr), step as f64 / steps_per_epoch as f64);
    while st.epoch <= cfg.epochs {
        let t0 = Instant::now();
        if !st.in_epoch {
            pipe.begin_epoch();
            st.in_epoch = true;
            st.epoch_loss = 0.0;
            st.epoch_seen = 0;
        }
        loop {
            match pipe.next_buffer(cfg.buffer, &cfg.filter, st.val_thr, &mut buf) {
                Ok(true) => {}
                Ok(false) => break,
                Err(e) => {
                    say(format!("[TRAIN] read error: {}", e));
                    return None;
                }
            }
            let t_buf = Instant::now();
            let mut buf_seen = 0usize;
            for chunk in buf.chunks(cfg.batch) {
                let sp = StepParams {
                    lr: lr_at(st.step),
                    lambda: schedule_lambda(cfg.lambda, cfg.lambda_end, st.step, total_steps),
                    wd_ft: cfg.wd_ft,
                    wd_x: cfg.wd_x,
                    wd_dense: cfg.wd_dense,
                    clip: cfg.clip,
                    ft_clip: cfg.ft_clip,
                    wdl_scale: cfg.wdl_scale,
                    loss_pow: cfg.loss_pow,
                };
                let (l, n) = trainer.train_batch(chunk, &sp);
                st.epoch_loss += l;
                st.epoch_seen += n as u64;
                buf_seen += n;
                st.step += 1;
            }
            buffers += 1;
            say(format!(
                "[TRAIN] epoch {} | step {}/{} | {:.0} pos/s | train loss {:.6}",
                st.epoch,
                st.step,
                total_steps,
                buf_seen as f64 / t_buf.elapsed().as_secs_f64().max(1e-9),
                st.epoch_loss / st.epoch_seen.max(1) as f64
            ));
            let stop = cfg.max_buffers > 0 && buffers >= cfg.max_buffers;
            if stop || (cfg.ckpt_mins > 0 && last_ckpt.elapsed() >= Duration::from_secs(cfg.ckpt_mins * 60)) {
                if let Err(e) = save_checkpoint(&cfg.ckpt, &cfg, &trainer, &st, &pipe) {
                    say(format!("[TRAIN] checkpoint failed: {}", e));
                }
                last_ckpt = Instant::now();
            }
            if stop {
                say(format!("[TRAIN] stopped after {} buffers; continue with `train continue ckpt={}`", buffers, cfg.ckpt.display()));
                return Some(trainer.folded_net());
            }
        }
        let train_loss = st.epoch_loss / st.epoch_seen.max(1) as f64;
        let obj_now = Objective { lambda: schedule_lambda(cfg.lambda, cfg.lambda_end, st.step, total_steps), wdl_scale: cfg.wdl_scale, loss_pow: cfg.loss_pow };
        let vs = validation_stats_obj(&trainer.q, &st.val, &obj_now);
        // The best net is judged at the final lambda (see `Objective::best_selection`); with a
        // constant lambda that is the loss printed as `val`.
        let obj_best = Objective::best_selection(&cfg);
        let vs_best_loss = if obj_best.lambda == obj_now.lambda { vs.loss } else { validation_stats_obj(&trainer.q, &st.val, &obj_best).loss };
        let val_cmp = if vs_best_loss.is_nan() { train_loss } else { vs_best_loss };
        let mut marker = String::new();
        if obj_best.lambda != obj_now.lambda && !vs_best_loss.is_nan() {
            marker = format!(" | val at lambda {:.2} {:.6}", obj_best.lambda, vs_best_loss);
        }
        // Strict improvement only: brain.bin is never replaced by an equal or worse net.
        let folded = trainer.folded_net();
        if val_cmp < st.best_val {
            st.best_val = val_cmp;
            marker.push_str(&if folded.save(&cfg.best_out).is_ok() { format!(" [best -> {}]", cfg.best_out) } else { " [best, SAVE FAILED]".to_string() });
            best_net = Some(folded.clone());
        }
        let _ = folded.save(&cfg.latest_out);
        // C4: the same f32 file as brain.bin / brain_latest.bin (the engine quantises at load).
        if let Some(p) = cfg.snapshot_path(st.epoch) {
            marker.push_str(&match folded.save(&p.to_string_lossy()) {
                Ok(()) => format!(" [snapshot -> {}]", p.display()),
                Err(e) => format!(" [snapshot {} FAILED: {}]", p.display(), e),
            });
        }
        say(format!(
            "[TRAIN] epoch {}/{} | lr {:.2e} | train {:.6} | val {:.6} | cp rmse {:.1} bias {:+.1} | calib pred {:.3} vs result {:.3} | {} positions | {:.1}s{}",
            st.epoch,
            cfg.epochs,
            lr_at(st.step.saturating_sub(1)),
            train_loss,
            vs.loss,
            vs.cp_rmse,
            vs.cp_bias,
            vs.pred_mean,
            vs.result_mean,
            st.epoch_seen,
            t0.elapsed().as_secs_f32(),
            marker
        ));
        // C7: where the validation loss comes from.
        if !vs.loss.is_nan() {
            say(format!("[TRAIN] epoch {} validation | {}", st.epoch, vs.breakdown()));
        }
        st.epoch += 1;
        st.in_epoch = false;
        if cfg.ckpt_mins > 0 {
            if let Err(e) = save_checkpoint(&cfg.ckpt, &cfg, &trainer, &st, &pipe) {
                say(format!("[TRAIN] checkpoint failed: {}", e));
            }
            last_ckpt = Instant::now();
        }
    }
    say(format!("[TRAIN] finished, best validation loss {:.6}", st.best_val));
    Some(match best_net {
        Some(n) => n,
        None if st.best_val.is_infinite() => {
            let net = trainer.folded_net();
            let _ = net.save(&cfg.best_out);
            net
        }
        // A continued run whose best net was saved before the interruption.
        None => NeuralNet::load(&cfg.best_out).unwrap_or_else(|_| trainer.folded_net()),
    })
}

// ==========================================
// TEXEL TUNER for the classical evaluation
// ==========================================
//
// Uses `datagen_txt` files ("fen | white_cp | white_result"). Every position is reduced to
// its sparse term vector once, K is fitted, then all parameters are optimised jointly with
// full-batch Adam on the sigmoid-MSE. Result is written to `classical.params`.

/// `tune <positions> <epochs>`: Texel tuning of the classical evaluation on `datagen_txt`
/// files (see the section comment above).
pub(crate) fn run_texel_tuning(max_positions: usize, epochs: usize) -> Option<ClassicalParams> {
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = fs::read_dir(".") {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("training_data") && name.ends_with(".txt") {
                paths.push(PathBuf::from(name));
            }
        }
    }
    paths.sort();
    if paths.is_empty() {
        println!("[TUNE] no training_data*.txt files (run 'datagen_txt <games>' first)");
        return None;
    }

    let mut lines: Vec<String> = Vec::new();
    'outer: for p in &paths {
        if let Ok(f) = File::open(p) {
            for line in BufReader::with_capacity(4 << 20, f).lines().map_while(Result::ok) {
                lines.push(line);
                if lines.len() >= max_positions {
                    break 'outer;
                }
            }
        }
    }

    struct Pos {
        terms: Vec<(u16, i16)>,
        target: f32,
    }
    let data: Vec<Pos> = lines
        .par_iter()
        .filter_map(|line| {
            let mut parts = line.split('|');
            let pos = Board::from_fen(parts.next()?.trim())?;
            let _cp = parts.next()?;
            let target: f32 = parts.next()?.trim().parse().ok()?;
            let mut terms = Vec::with_capacity(96);
            classical_terms(&pos, |i, c| terms.push((i as u16, c as i16)));
            Some(Pos { terms, target })
        })
        .collect();
    drop(lines);
    if data.is_empty() {
        println!("[TUNE] no parsable positions");
        return None;
    }

    let (start, _) = ClassicalParams::load_or_default(CLASSICAL_PARAMS_FILE);
    let mut params: Vec<f64> = start.p.iter().map(|&v| f64::from(v)).collect();
    let eval_of = |params: &[f64], p: &Pos| -> f64 {
        p.terms
            .iter()
            .map(|&(i, c)| params[i as usize] * f64::from(c))
            .sum::<f64>()
            / f64::from(PHASE_MAX)
    };
    let mse = |params: &[f64], k: f64| -> f64 {
        data.par_iter()
            .map(|p| {
                let s = 1.0 / (1.0 + (-k * eval_of(params, p) / 400.0).exp());
                (s - f64::from(p.target)).powi(2)
            })
            .sum::<f64>()
            / data.len() as f64
    };

    // Fit the sigmoid scale K with a coarse-to-fine scan.
    let mut best_k = 1.0f64;
    let mut best_e = mse(&params, best_k);
    let mut step = 0.5;
    for _ in 0..4 {
        let centre = best_k;
        for i in -5..=5 {
            let k = (centre + f64::from(i) * step).max(0.05);
            let e = mse(&params, k);
            if e < best_e {
                best_e = e;
                best_k = k;
            }
        }
        step /= 5.0;
    }
    println!(
        "[TUNE] {} positions | {} params | K = {:.3} | initial MSE {:.6}",
        data.len(),
        N_CLASSICAL_PARAMS,
        best_k,
        best_e
    );

    let k = best_k;
    let mut m = vec![0f64; N_CLASSICAL_PARAMS];
    let mut v = vec![0f64; N_CLASSICAL_PARAMS];
    let lr = 1.0f64;
    let frozen = |i: usize| i == P_MAT_MG + 5 || i == P_MAT_EG + 5;
    for epoch in 1..=epochs {
        let grad = data
            .par_iter()
            .fold(
                || vec![0f64; N_CLASSICAL_PARAMS],
                |mut g, p| {
                    let e = eval_of(&params, p);
                    let s = 1.0 / (1.0 + (-k * e / 400.0).exp());
                    let d = 2.0 * (s - f64::from(p.target)) * s * (1.0 - s) * k / 400.0
                        / f64::from(PHASE_MAX);
                    for &(i, c) in &p.terms {
                        g[i as usize] += d * f64::from(c);
                    }
                    g
                },
            )
            .reduce(
                || vec![0f64; N_CLASSICAL_PARAMS],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(&b) {
                        *x += y;
                    }
                    a
                },
            );
        let n = data.len() as f64;
        let t = epoch as i32;
        for i in 0..N_CLASSICAL_PARAMS {
            if frozen(i) {
                continue;
            }
            let g = grad[i] / n;
            m[i] = 0.9 * m[i] + 0.1 * g;
            v[i] = 0.999 * v[i] + 0.001 * g * g;
            let mh = m[i] / (1.0 - 0.9f64.powi(t));
            let vh = v[i] / (1.0 - 0.999f64.powi(t));
            params[i] -= lr * mh / (vh.sqrt() + 1e-8);
        }
        if epoch % 25 == 0 || epoch == epochs {
            println!("[TUNE] epoch {}/{} | MSE {:.6}", epoch, epochs, mse(&params, k));
            let _ = io::stdout().flush();
        }
    }

    let tuned = ClassicalParams {
        p: params.iter().map(|&x| x.round() as i32).collect(),
    };
    match tuned.save(CLASSICAL_PARAMS_FILE) {
        Ok(()) => println!("[TUNE] saved {}", CLASSICAL_PARAMS_FILE),
        Err(e) => println!("[TUNE] failed to save {}: {}", CLASSICAL_PARAMS_FILE, e),
    }
    Some(tuned)
}
