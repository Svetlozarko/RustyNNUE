//! `SearchParams` registry (SPSA / OpenBench), `Tunables` with the derived LMR table, `spsa`
//! listing.

use crate::*;

// ==========================================
// SPSA / OPENBENCH TUNABLE PARAMETER REGISTRY
// ==========================================
//
// One table drives everything: the `SearchParams` struct, its defaults, UCI spin options,
// `setoption` parsing (clamped to [min, max]) and the OpenBench SPSA listing
// (`name, int, default, min, max, step, 0.002`). Search threads read the shared `Tunables`
// through a plain reference (never written while a search runs), so tuning never adds a lock or
// an atomic to the search loop.
//
// 6.9 defaults (2026-11-28): seventeen clock-tested candidates are on by default, D4-D7,
// D11-D16, D20, D22-D26 and T1 (pc_small_margin, qs_move_limit, rfp_quiet_tt, nmp_cut_only,
// lmp_check_guard, fp_check_guard, recapture_ext, pc_firm, lmp_hist_div, tm_recapture_pct,
// cont_sum_grav, prior_cut_only, se_exact_pct, qs_see_hist_div, lmr_corr_w, lmp_corr_thr,
// tt_fifty). Together they scored +13.8 +- 7.0 Elo against the 6.8.1 values at 8+0.08 (SPRT
// [0, 5] accepted after 3 654 games). The "off" value in each comment is the 6.8.1 behaviour.
//
// Values tuned 2026-11-30: SPSA over 69 of them (pruning, extensions, reductions, history, correction,
// quiescence; 57 600 games at 60 000 nodes a move with net4 on three machines, the states averaged after
// every round), 65 moved. Together +20.1 +- 5.9 Elo at 8+0.08 with net5 (4 000 games). Comments of single
// values that name a number may still name the one before the tuning.

pub(crate) struct ParamDesc {
    pub(crate) name: &'static str,
    pub(crate) default: i32,
    pub(crate) min: i32,
    pub(crate) max: i32,
    pub(crate) step: i32,
}

macro_rules! search_params {
    ($($field:ident = $def:expr, $min:expr, $max:expr, $step:expr;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) struct SearchParams {
            $(pub(crate) $field: i32,)*
        }

        impl Default for SearchParams {
            fn default() -> Self {
                Self { $($field: $def,)* }
            }
        }

        pub(crate) const PARAM_TABLE: &[ParamDesc] = &[
            $(ParamDesc { name: stringify!($field), default: $def, min: $min, max: $max, step: $step },)*
        ];

        // Compile-time sanity: every default inside its range, positive SPSA step.
        const _: () = {
            $(assert!($min <= $def && $def <= $max && $step > 0, stringify!($field));)*
        };

        impl SearchParams {
            pub(crate) fn get(&self, name: &str) -> Option<i32> {
                $(if name.eq_ignore_ascii_case(stringify!($field)) {
                    return Some(self.$field);
                })*
                None
            }

            /// Sets a parameter by (case-insensitive) name, clamped to its range.
            pub(crate) fn set(&mut self, name: &str, value: i32) -> bool {
                $(if name.eq_ignore_ascii_case(stringify!($field)) {
                    self.$field = value.clamp($min, $max);
                    return true;
                })*
                false
            }
        }
    };
}

search_params! {
    // Aspiration windows
    asp_min_depth = 4, 2, 8, 1;
    asp_delta = 10, 5, 40, 2;
    asp_widen_pct = 50, 20, 150, 10;
    // The window opens fully once delta exceeds asp_full_delta.
    asp_full_delta = 700, 300, 1500, 50;
    // S1: each consecutive fail-high re-searches the root asp_fh_red plies shallower (never below
    // 1; a fail-low resets the count). 0 = re-search at the iteration depth (6.5).
    asp_fh_red = 0, 0, 2, 1;
    // Reverse futility pruning: margin = (mult - improving - cut_node) * depth + correction term
    rfp_depth = 8, 4, 14, 1;
    rfp_mult = 70, 40, 130, 5;
    rfp_improving = 24, 0, 60, 4;
    rfp_cutnode = 8, 0, 30, 2;
    // ... plus rfp_ttpv cp per ply on positions that are (or were) on the PV, minus
    // rfp_worsening cp per ply when the opponent's last move worsened their static eval.
    rfp_ttpv = 36, 0, 120, 8;
    rfp_worsening = 17, 0, 60, 4;
    corr_margin_pct = 16, 0, 100, 5;
    // Razoring: qsearch decides when eval + razor_base + razor_mult * depth + razor_sq * depth^2
    // <= alpha at depth <= razor_depth. razor_base and razor_sq are 0 by default (the linear
    // 6.8.1 margin); Stockfish uses a quadratic margin (about 220 + 145 * depth^2 cp).
    razor_depth = 3, 1, 6, 1;
    razor_mult = 244, 0, 450, 15;
    razor_base = 0, 0, 600, 25;
    razor_sq = 0, 0, 400, 15;
    // Null-move pruning
    nmp_min_depth = 3, 2, 6, 1;
    nmp_base = 3, 2, 5, 1;
    nmp_depth_div = 3, 2, 6, 1;
    nmp_eval_div = 197, 80, 400, 15;
    nmp_eval_max = 3, 1, 6, 1;
    nmp_verify_depth = 12, 8, 20, 1;
    // ProbCut
    pc_depth = 5, 3, 8, 1;
    pc_margin = 198, 100, 350, 10;
    pc_improving = 46, 0, 120, 8;
    // ProbCut verification searches depth - pc_red (stored at depth - pc_red + 1) and is skipped
    // when a TT entry of depth >= depth - pc_tt_depth already scores below the ProbCut beta.
    pc_red = 4, 2, 6, 1;
    pc_tt_depth = 3, 1, 6, 1;
    // Internal iterative reduction
    iir_depth = 4, 2, 8, 1;
    // Late move pruning: limit = (base + depth^2) * (improving ? 1 : 1/2)
    lmp_base = 3, 1, 8, 1;
    // History pruning (quiets, non-PV)
    hp_depth = 3, 1, 6, 1;
    hp_mult = 3053, 1000, 6000, 200;
    // Futility pruning: static_eval + base + mult * lmr_depth + hist / hist_div <= alpha
    fp_depth = 6, 3, 10, 1;
    fp_base = 86, 30, 200, 10;
    fp_mult = 116, 60, 200, 8;
    fp_hist_div = 520, 128, 2048, 64;
    // S4: capture futility. At lmr depth <= fpc_depth (and not in check) a capture that gives no
    // check and is no promotion is skipped when static_eval + fpc_base + fpc_mult * lmr_depth +
    // victim value + capture history / fpc_hist_div + correction margin <= alpha. 0 = off (6.5).
    fpc_depth = 0, 0, 10, 1;
    fpc_base = 150, 0, 500, 20;
    fpc_mult = 130, 40, 400, 15;
    fpc_hist_div = 8, 2, 32, 1;
    // SEE pruning
    see_quiet = 26, 10, 60, 3;
    see_noisy = 87, 40, 160, 6;
    see_noisy_depth = 6, 3, 10, 1;
    see_cap_hist_div = 77, 16, 256, 8;
    // Move picker: good-noisy SEE threshold relaxed by capture history / div
    mp_see_hist_div = 56, 16, 256, 8;
    // Capture ordering: MVV * 8 + capture history / mp_caphist_div.
    mp_caphist_div = 4, 1, 16, 1;
    // Singular extensions: s_beta = tt_score - (base + ttpv * (tt_pv && !pv)) * depth / 64;
    // double / triple extensions below s_beta - margin (triple: non-PV, quiet TT move), both
    // limited to se_double_max per line.
    se_depth = 7, 5, 10, 1;
    se_tt_depth_margin = 3, 1, 5, 1;
    se_margin_base = 116, 64, 192, 8;
    se_margin_ttpv = 61, 0, 128, 8;
    se_double_margin = 19, 5, 50, 3;
    se_triple_margin = 92, 30, 200, 10;
    se_double_max = 8, 2, 16, 1;
    // Margin refinements: double / triple margins grow by these on TT-PV positions and by
    // (depth * se_*_depth / 16); a capture TT move needs se_triple_cap more for a triple.
    se_double_ttpv = 8, 0, 64, 4;
    se_double_depth = 0, 0, 32, 2;
    se_triple_ttpv = 16, 0, 96, 6;
    se_triple_depth = 0, 0, 48, 3;
    se_triple_cap = 10000, 0, 10000, 250;
    // A5: negative extension of a TT move that is not singular (no multi-cut): se_neg_ttbeta plies
    // when the TT score is at least beta, else se_neg_cut at cut nodes, else se_neg_alpha_ext when
    // the TT score is at most alpha (with se_neg_alpha on). 1 / 1 / 1 = 6.6.
    se_neg_ttbeta = 1, 0, 3, 1;
    se_neg_cut = 1, 0, 3, 1;
    se_neg_alpha_ext = 1, 0, 3, 1;
    // Hindsight depth adjustment from the parent's reduction (Stockfish's priorReduction): one
    // ply more when the parent reduced this node by >= hd_ext_r plies and the opponent's move
    // did not worsen their eval; one ply less when it reduced by >= hd_red_r plies and both
    // static evals sum above hd_red_sum (the position is quiet for both). 0 disables.
    hd_ext_r = 3, 0, 6, 1;
    hd_red_r = 1, 0, 4, 1;
    hd_red_sum = 224, 0, 600, 20;
    // LMR in 1/1024 ply. Table = (base + ln d * ln m / div) / 100 plies; history terms are
    // hist * 1024 / *_hist_div clamped to +-lmr_hist_max. Every other term below is in 1/1024
    // ply (1024 = one ply). With lmr_int = 1 the table and the history terms are truncated to
    // whole plies, which reproduces the 6.3 integer reductions exactly at these defaults.
    lmr_base = 77, 25, 150, 5;
    lmr_div = 219, 150, 350, 10;
    lmr_hist_div = 8201, 4096, 16384, 512;
    lmr_cap_div = 6055, 2000, 12000, 500;
    lmr_hist_max = 1938, 512, 4096, 128;
    // The quiet history a move needs before LMR reduces it less than the table (Stockfish's
    // statScore offset): a change that lifts every history (D3, D21) no longer cuts every
    // reduction once SPSA re-centres this. 0 = the 6.8.1 reductions.
    lmr_hist_offset = 101, -8192, 16384, 512;
    // D24: LMR reduces lmr_corr_w / 1024 ply less per cp of correction magnitude |corrected -
    // raw static eval| (Stockfish; 8: a 128 cp correction is one ply). 0 = off.
    lmr_corr_w = 9, 0, 32, 2;
    // Captures reduce by lmr_cap_pct % of the table. Added for non-PV nodes, removed for TT-PV
    // positions, added for cut nodes off the TT-PV, and added (lmr_cutoff_w) when more than
    // lmr_cutoff_cnt children of this node's parent level already failed high.
    lmr_cap_pct = 50, 25, 100, 5;
    lmr_nonpv = 881, 0, 2048, 128;
    lmr_ttpv = 1080, 0, 2048, 128;
    lmr_cut_nonpv = 1094, 0, 2048, 128;
    lmr_cutoff_cnt = 3, 1, 8, 1;
    lmr_cutoff_w = 841, 0, 2048, 128;
    // Cut node, improving (removed), capture TT move, killer / counter (removed), giving or
    // escaping check (removed).
    lmr_cut = 1097, 0, 2048, 128;
    lmr_improving = 1180, 0, 2048, 128;
    lmr_ttcap = 1109, 0, 2048, 128;
    lmr_killer = 1185, 0, 2048, 128;
    lmr_check = 934, 0, 2048, 128;
    // Moves after the TT move reduce lmr_tthist * tt_move_hist / 16384 more (the TT-move
    // history tracks how often the TT move turns out best); lmr_worsening is removed when the
    // opponent's last move worsened their eval.
    lmr_tthist = 231, 0, 2048, 64;
    lmr_worsening = 19, 0, 1024, 64;
    // After a reduced search fails high: re-search one ply deeper when the score beats the
    // best by deeper_margin + 2 * depth, one ply shallower when within shallower_margin.
    deeper_margin = 29, 10, 100, 5;
    shallower_margin = 10, 0, 30, 2;
    // History updates: bonus = min(mult * d^2 + lin * d, max). The ranges let SPSA reach a
    // linear bonus (mult 0, Stockfish's form) as well.
    hist_bonus_mult = 20, 0, 32, 2;
    hist_bonus_lin = 67, 0, 320, 16;
    hist_bonus_max = 1686, 800, 3200, 100;
    // Quiet alpha raises (no cutoff) get bonus / alpha_hist_div; fail-highs from a node whose
    // static eval was at or below alpha get + hist_low_eval_pct %.
    alpha_hist_div = 4, 2, 16, 1;
    hist_low_eval_pct = 30, 0, 100, 5;
    // Continuation-history weights in 1/64: opponent reply, own follow-up, 4 and 6 plies back.
    cont1_w = 72, 16, 128, 4;
    cont2_w = 66, 16, 128, 4;
    cont4_w = 32, 0, 96, 4;
    cont6_w = 32, 0, 96, 4;
    // Low-ply history weight in 1/16, divided by (1 + ply), for quiet ordering at plies < 4.
    lowply_w = 36, 0, 96, 4;
    // Quiet ordering: escaping an attack by a lesser piece to a square it does not attack.
    threat_queen = 10857, 0, 32000, 1000;
    threat_rook = 8364, 0, 24000, 800;
    threat_minor = 3764, 0, 16000, 500;
    // S3: quiet ordering. A move to a square from which the piece directly checks the enemy king
    // gets order_check; a queen / rook / minor moving onto a square attacked by a rook-or-less /
    // minor-or-less / pawn loses threat_into_*. All 0 = off (6.5).
    order_check = 0, 0, 16000, 500;
    threat_into_queen = 0, 0, 16000, 500;
    threat_into_rook = 0, 0, 12000, 400;
    threat_into_minor = 0, 0, 8000, 250;
    // Pawn-structure history (pawn hash bucket x piece x to) weight in 1/64 in quiet ordering,
    // LMR and history pruning.
    pawnhist_w = 29, 0, 96, 4;
    // A node that fails low rewards the parent's quiet move by prior_bonus % of the depth bonus.
    prior_bonus = 46, 0, 200, 10;
    // A quiet TT move that failed low gets ttmove_malus % of the depth bonus as extra malus.
    ttmove_malus = 58, 0, 200, 10;
    // S2: a TT fail-high cutoff at depth >= tt_cut_min_depth gives its quiet TT move
    // tt_cut_bonus_pct % of the depth bonus (quiet histories). 0 = off (6.5).
    tt_cut_bonus_pct = 0, 0, 200, 10;
    tt_cut_min_depth = 2, 1, 8, 1;
    // Extensions are only granted while ply + depth <= 2 * root_depth + ext_margin; check
    // extensions while ply < 2 * root_depth + ext_check_margin.
    ext_margin = 10, 4, 24, 1;
    ext_check_margin = 4, 0, 12, 1;
    // 50-move proximity: from fifty_start half-moves, TT cutoffs need fifty_tt_depth extra
    // depth, RFP margins grow by fifty_rfp cp per half-move, and NMP stops at 90.
    fifty_start = 80, 60, 95, 2;
    fifty_tt_depth = 1, 0, 4, 1;
    fifty_rfp = 4, 0, 16, 1;
    // Correction history weights (/ 256 / corr_div) and update depth cap
    corr_w_pawn = 110, 0, 192, 8;
    corr_w_np = 38, 0, 96, 4;
    corr_w_minor = 31, 0, 96, 4;
    corr_w_major = 33, 0, 96, 4;
    corr_w_cont = 38, 0, 96, 4;
    corr_w_cont2 = 16, 0, 96, 4;
    corr_div = 206, 128, 448, 16;
    corr_max_depth = 16, 8, 32, 1;
    // Quiescence
    qs_futility = 217, 80, 350, 10;
    qs_evasions = 3, 1, 8, 1;
    // Quiescence futility also grows by qs_corr_pct % of the correction magnitude; quiet check
    // evasions landing on attacked squares are ordered qs_evasion_threat history units later.
    qs_corr_pct = 25, 0, 100, 5;
    qs_evasion_threat = 4000, 0, 16000, 500;
    // D5: quiescence move-count pruning (Stockfish): out of check, with non-pawn material and a
    // non-losing score in hand, captures after the first qs_move_limit are searched only when they
    // recapture on the last move's square, promote or give check. 0 = off.
    qs_move_limit = 2, 0, 6, 1;
    // Quiescence SEE pruning keeps captures with SEE >= -qs_see_margin (0 = only non-losing
    // captures, 6.8.1; Stockfish keeps slightly losing ones, about -75 cp).
    qs_see_margin = 0, 0, 200, 10;
    // Time management (percentages / per-mille)
    tm_mtg = 30, 15, 50, 2;
    // Moves-to-go controls (40/15): the soft budget in percent of an even split of the clock over the
    // moves left. At 100 the engine used 71 % of an even share on moves 1-5 and 138 % on moves 36-40.
    tm_mtg_pct = 170, 50, 300, 10;
    tm_inc_pct = 75, 40, 100, 5;
    tm_soft_max_pct = 40, 20, 60, 2;
    tm_hard_mult_pct = 400, 200, 600, 25;
    tm_hard_max_pct = 75, 50, 90, 2;
    tm_node_base = 135, 100, 180, 5;
    tm_node_scale = 100, 50, 150, 5;
    tm_stab_base = 125, 100, 160, 3;
    tm_stab_step = 11, 0, 20, 1;
    tm_stab_min = 80, 50, 100, 3;
    tm_drop_margin = 25, 5, 60, 3;
    tm_drop_pct = 135, 100, 200, 5;
    tm_single_pct = 10, 1, 50, 2;
    // Mid-iteration stop: the previous best move is unchallenged, holds tm_dominate_pct % of
    // the root nodes, and tm_dominate_soft_pct % of the soft budget is spent.
    tm_dominate_pct = 88, 60, 99, 2;
    tm_dominate_soft_pct = 55, 30, 90, 3;
    // Best-move changes inside an iteration (decayed by half per iteration) buy
    // tm_instab_pct % more time each.
    tm_instab_pct = 30, 0, 100, 5;
    // T1: the soft budget is scaled by tm_recapture_pct % when the best move recaptures on the
    // square the opponent's last move captured on (Reckless #565: 90 %, +4.9 at 40+0.4;
    // Stockfish 886ed90: 95.5 %). 100 = off.
    tm_recapture_pct = 90, 70, 100, 3;
    // N1: NNUE material scaling, eval * (1024 + npm * eval_mat_npm / 64 + pawns * eval_mat_pawn)
    // / 1024 with npm the non-pawn material of both sides in cp (N, B 300, R 500, Q 900). Both 0 =
    // off (6.5); e.g. 3 / 8 scales the start position by about 1.41 and bare kings by 1.
    eval_mat_npm = 0, 0, 8, 1;
    eval_mat_pawn = 0, 0, 32, 2;
    // E1 optimism (Stormphrax #301: +4.1 at 40+0.4): the root side's evaluations gain
    // opt * (opt_base + non-pawn material) / 32768 (the opponent's lose it), with
    // opt = opt_scale * avg / (|avg| + opt_stretch) from the running average of the iteration
    // scores. Non-pawn material is 6200 at the start, so opt_base 2000 gives a quarter of opt
    // with all pieces on. 0 = off.
    opt_scale = 0, 0, 300, 12;
    opt_stretch = 100, 40, 250, 8;
    opt_base = 2000, 0, 12000, 400;
    // Draw scores are +-draw_jitter (from the node counter) to break repetition blindness.
    draw_jitter = 1, 0, 4, 1;
    // On/off switches for ablations (never SPSA-tuned): cuckoo upcoming-repetition detection,
    // and the Lazy SMP helper depth scheme: 0 every helper iterates every depth, 1 skip blocks
    // (helpers skip some iterations, the 6.4 default), 2 odd helpers search one ply deeper than
    // each iteration (no skipping).
    cuckoo = 1, 0, 1, 1;
    smp_skip = 1, 0, 2, 1;
    // Transposition table layout: 1 = compact (6 x 10-byte entries per 64-byte cluster),
    // 0 = the 6.3 layout (4 x 16-byte entries). Changing it rebuilds the table.
    tt_compact = 1, 0, 1, 1;
    // lmr_int: whole-ply LMR (6.3 behaviour). caphist_threat: capture history split by whether
    // the target square is attacked. qs_sp_blend: qsearch fail-high scores blend towards beta.
    // se_neg_alpha: negative extension when the TT score is at or below alpha.
    lmr_int = 0, 0, 1, 1;
    caphist_threat = 1, 0, 1, 1;
    qs_sp_blend = 1, 0, 1, 1;
    se_neg_alpha = 1, 0, 1, 1;
    // A8 simplification switches (default on = 6.6): ext_check extends every in-check node (within
    // ext_check_margin), mp_killers / mp_counter let the move picker try the two killers / the
    // countermove before the other quiets (LMR also reduces those moves less).
    ext_check = 1, 0, 1, 1;
    mp_killers = 1, 0, 1, 1;
    mp_counter = 1, 0, 1, 1;
    // A1: continuation histories keyed also by the regime of the keying move (quiet / capture x
    // no check / check), four tables instead of one. 0 = one table (6.6).
    cont_split = 0, 0, 1, 1;
    // A5: a multi-cut returns the exclusion search's own score (unless it is a TB / mate score)
    // instead of the singular beta. 0 = s_beta (6.6).
    se_multicut_value = 0, 0, 1, 1;
    // ---- 6.9 candidates (all off by default: the 6.8.1 tree) ----
    // D1: a node that fails high with a non-decisive score returns (score * depth + beta) /
    // (depth + 1) instead of the raw score (Stockfish's fail-high damping).
    fh_damp = 0, 0, 1, 1;
    // D2: after a reduced search fails high and the full-depth re-search runs, a quiet move's
    // continuation histories get lmr_cont_pct % of the depth bonus when the re-search still
    // reaches beta, and the same malus when it fails low. 0 = off.
    lmr_cont_pct = 0, 0, 300, 25;
    // D3: the previous quiet move's butterfly history learns from the static-eval swing it
    // caused: clamp(-hist_ed_w * (parent eval + this eval), hist_ed_lo, hist_ed_hi) +
    // hist_ed_base, cp in, history units out (Stockfish's eval-difference ordering). 0 = off.
    hist_ed_w = 0, 0, 60, 4;
    hist_ed_lo = -1700, -4000, 0, 200;
    hist_ed_hi = 1500, 0, 4000, 200;
    hist_ed_base = 800, 0, 2000, 100;
    // D4: small ProbCut in check: a non-PV node whose TT move is a capture with a lower bound
    // >= beta + pc_small_margin at depth >= depth - pc_small_depth returns that bound. 0 = off.
    pc_small_margin = 439, 0, 800, 25;
    pc_small_depth = 4, 1, 8, 1;
    // D6: no reverse futility pruning at a node whose TT move is quiet (Stockfish's
    // `!ttMove || ttCapture`): the quiet TT move may refute the threat RFP cannot see.
    rfp_quiet_tt = 1, 0, 1, 1;
    // D7: null-move pruning only at expected cut nodes (Stockfish since 16.1). 0 = every non-PV node.
    nmp_cut_only = 1, 0, 1, 1;
    // D8: at PV and cut nodes a move whose late-move reduction is at most -lmr_deeper_thr (1/1024
    // ply) is searched one ply deeper than its normal depth (Stockfish's LMR extension, 1024
    // there), within the extension budget. 0 = off (reductions never go below zero).
    lmr_deeper_thr = 0, 0, 4096, 256;
    // D9: a fail-high whose score beats beta by more than hist_fh_margin cp gives the best move
    // the history bonus of depth + 1 (the maluses keep the depth bonus). 0 = off.
    hist_fh_margin = 0, 0, 300, 20;
    // D10: at PV nodes the second move is searched unreduced as well (6.8); 0 reduces it like
    // every later move (Stockfish).
    lmr_pv_second = 1, 0, 1, 1;
    // D11: late-move pruning never prunes a quiet move that gives direct check (Reckless #818,
    // +9.5 at 40+0.4). 0 = off.
    lmp_check_guard = 1, 0, 1, 1;
    // D12: quiet futility pruning never prunes a direct check (Stormphrax #308, +6.7 LTC). 0 = off.
    fp_check_guard = 1, 0, 1, 1;
    // D13: at PV nodes a noisy TT move that recaptures on the square of the previous move's
    // capture is extended one ply when no singular search ran (Reckless #564, +6.1 LTC). 0 = off.
    recapture_ext = 1, 0, 1, 1;
    // D14: continuation-history updates share one gravity term: every entry moves by its bonus
    // minus (the weighted sum of the entries the move ordering reads) * |bonus| / MAX_HISTORY
    // (PlentyChess, Sirius #328: +14.4 at 40+0.4). 0 = each entry decays on its own value.
    cont_sum_grav = 1, 0, 1, 1;
    // D15: fail-firm ProbCut: a non-decisive ProbCut cutoff returns (3 * score + beta) / 4
    // (Reckless #759: +3.4 at 40+0.4). 0 = the verification score itself.
    pc_firm = 1, 0, 1, 1;
    // D16: the LMP move-count limit of a quiet move grows by its quiet history / lmp_hist_div
    // (shrinks for negative history) (Sirius #354, divisor 12288: +6.2 at 40+0.4). 0 = off.
    lmp_hist_div = 10893, 0, 32768, 1024;
    // D18: at an upcoming repetition (cuckoo) that lifts alpha to the draw score, the correction
    // histories learn the draw score as this node's exact result (Integral #241). 0 = off.
    corr_rep_draw = 1, 0, 1, 1;
    // D19: the pawn and non-pawn correction slots move with the fifty-move bucket (halfmoves -
    // 8) / 8, capped at 15 (Reckless #934: +2.3 at 40+0.4). 0 = off.
    corr_hm_buckets = 0, 0, 1, 1;
    // D20: the prior-move bonus after a fail-low only at cut and PV nodes, where the fail-low was
    // unexpected (Reckless #958: +5.2 at 40+0.4). 0 = at every node.
    prior_cut_only = 1, 0, 1, 1;
    // D21: the quiet malus after a fail-high shrinks with the move's place in the order:
    // (1024 / (1024 + malus_decay * index))^2 (Reckless #1038, 45: +5.2 at 40+0.4). 0 = off.
    malus_decay = 0, 0, 200, 8;
    // D22: the base singular margin of an exact TT bound in % (Reckless #821, 50: +4.9 at
    // 40+0.4: every move was searched, so the TT move is more surely the best). 100 = off.
    se_exact_pct = 50, 25, 100, 5;
    // D23: quiescence SEE pruning allows capture history / qs_see_hist_div more loss (Reckless
    // #1113, 48: +3.6 at 40+0.4). 0 = off.
    qs_see_hist_div = 67, 0, 256, 8;
    // D25: LMP treats a node as improving when its correction magnitude exceeds lmp_corr_thr cp
    // (Sirius #342: +2.7 at 40+0.4; corrections here are small: 60 changes 4 bench nodes, 30
    // cuts the bench to 547 333). 0 = off.
    lmp_corr_thr = 30, 0, 300, 10;
    // D26: the TT key includes the fifty-move bucket (halfmoves - 8) / 8, capped at 15, so
    // positions deep into the fifty-move count do not share entries with fresh ones (PlentyChess
    // #443: +4.4 at STC; Reckless hashes the same bucket). Repetition keys are unchanged. 0 = off.
    tt_fifty = 1, 0, 1, 1;
    // D27: quiet-ordering bonus for moving onto a safe square from which the piece attacks a
    // more valuable enemy piece (`Board::offense_squares`; Reckless's offense squares, the queen
    // part alone +5.7 at 40+0.4). 0 = off.
    order_offense = 0, 0, 16000, 500;
    // S1: Lazy SMP threads share the pawn, non-pawn, minor and major correction tables, kept by
    // the search controller across searches (Stockfish, Berserk, PlentyChess, Viridithas: +2.3
    // to +5.3 at 8+ threads, about +4 at 4). One thread searches exactly as without. 0 = off.
    corr_shared = 0, 0, 1, 1;
    // ---- 2026-11-27 candidates (all neutral by default: the 6.9 tree) ----
    // D28: LMR reduces lmr_alpha_raise / 1024 ply more for every time the node has already raised
    // alpha (Viridithas #431: 384, +5.4 at 40+0.4; Reckless #714: alpha-raise reductions moved
    // into LMR, +3.1). 0 = off.
    lmr_alpha_raise = 0, 0, 2048, 64;
    // D29: a TT cutoff with a score at or above beta needs an entry deeper than the node
    // (Stockfish's ttDepth > depth - (ttValue <= beta); Obsidian f90784d: +2.0 at 60+0.6). 0 = off.
    tt_cut_fh_deeper = 0, 0, 1, 1;
    // D30: at depth <= tt_cut_node_depth a TT cutoff needs the bound the node type expects, a
    // fail-high at cut nodes and a fail-low elsewhere (Stockfish a4edacb, 5: +2.0 LTC). 0 = off.
    tt_cut_node_depth = 0, 0, 8, 1;
    // D31: razoring only at expected all-nodes, the mirror of D7 (Stockfish 9c11e23: +2.6 LTC).
    razor_all_only = 0, 0, 1, 1;
    // D32: singular searches need se_formerpv_depth more depth at former-PV nodes (TT-PV, not PV
    // now) and se_nonttpv_red less off the TT-PV (Stormphrax #265: +4.3 and #305: +3.0 at 40+0.4;
    // Reckless #576: +2.8). 0 / 0 = off.
    se_formerpv_depth = 0, 0, 4, 1;
    se_nonttpv_red = 0, 0, 3, 1;
    // D33: quiescence never prunes (futility, SEE) a capture on the last move's square (Sirius
    // #268: +4.5 at STC). 0 = off.
    qs_recap_keep = 0, 0, 1, 1;
    // D34: quiet SEE pruning never prunes a direct check (Viridithas #474: +3.1). 0 = off.
    see_check_guard = 0, 0, 1, 1;
    // D35: no null-move pruning when a lower-bound TT move captures a knight or more (Reckless
    // #671, from Seer: +3.7 at 40+0.4). 0 = off.
    nmp_ttcap_guard = 0, 0, 1, 1;
    // D36: TT replacement value depth + 2 * TT-PV - tt_age_w per search generation of age
    // (Integral #176, old entries always replaced first: +7.1 at 40+0.4; Berserk #575: +5.8). 8 =
    // the 6.9 table.
    tt_age_w = 8, 0, 64, 4;
    // D37: at TT-PV nodes LMR reduces lmr_ttpv_val less when the TT score is above alpha and
    // lmr_ttpv_deep less when the TT entry is at least as deep as the node (Stockfish's ttPv
    // terms; Sirius #324, Viridithas #432). 0 = off.
    lmr_ttpv_val = 0, 0, 2048, 64;
    lmr_ttpv_deep = 0, 0, 2048, 64;
    // D38: LMR reduces lmr_cut_nott more at cut nodes without a TT move (Stockfish 9cc15b3: +3.4
    // LTC). 0 = off.
    lmr_cut_nott = 0, 0, 2048, 64;
    // D39: the prior-move bonus after a fail-low grows by prior_late_pct % when the parent's move
    // was its tenth or later, by prior_low_pct % when this node's best score is 106 cp or more
    // below its static eval, and by prior_opp_pct % when it is 68 cp or more below the negated
    // parent eval (Stockfish's prior-countermove bonus terms). 0 = off.
    prior_late_pct = 0, 0, 200, 10;
    prior_low_pct = 0, 0, 200, 10;
    prior_opp_pct = 0, 0, 200, 10;
    // D40: a ProbCut cutoff gives its capture pc_hist_pct % of the bonus of the verification depth
    // in capture history (Stockfish 69ad466: +1.5 LTC). 0 = off.
    pc_hist_pct = 0, 0, 200, 10;
    // D41: every search starts with the butterfly history scaled to hist_search_pct % (Stockfish
    // ced9f69: 75, +2.0 LTC). 100 = off.
    hist_search_pct = 100, 50, 100, 5;
    // D42: the first aspiration window of an iteration widens by avg^2 / asp_sq_div cp, avg the
    // running average of the iteration scores (Stockfish 5 + avg^2 / 11797; Integral #165: +3.1,
    // Obsidian b617839: +1.2). 0 = off.
    asp_sq_div = 0, 0, 40000, 1000;
    // D43: two-move continuation corrections in the corrected eval with weights corr_w_pair (the
    // move 2 plies back x the last move) and corr_w_pair4 (4 plies back x the last move), in the
    // units of the other correction weights (Stockfish's continuationCorrectionHistory at 2 and
    // 4 plies: +1.6 and +1.8 LTC; Stormphrax #327, a larger continuation correction: +4.0). 0 = off.
    corr_w_pair = 0, 0, 96, 4;
    corr_w_pair4 = 0, 0, 96, 4;
    // D44: at a non-PV quiescence node out of check whose TT move is quiet and whose TT bound is
    // not an upper bound, 1 also searches that TT move, 2 every quiet move as well (Integral #238:
    // +11.6 at 40+0.4 with 2, "largely inflated" by its author). One such quiet per quiescence
    // line (quiescence has no repetition check). 0 = off.
    qs_tt_quiet = 0, 0, 2, 1;
    // D45: the late-move pruning steps (history, futility, SEE) use the move's full LMR reduction,
    // history and node terms included (all but the gives-check term), plus lmr_depth_off, instead
    // of the table alone (Viridithas #455: +4.8 at 40+0.4, offset -400). 0 = the table.
    lmr_depth_hoist = 0, 0, 1, 1;
    lmr_depth_off = 0, -2048, 2048, 64;
    // D46: LMR reduces lmr_wide_window less when the node's window is wider than 33/128 of the
    // root's aspiration window (Reckless #1044: 549, +4.3 at 40+0.4; Stockfish 5f7348f). 0 = off.
    lmr_wide_window = 0, 0, 2048, 64;
    // D47: LMR reduces lmr_all_node more at expected all-nodes (Reckless #1022: 384, +4.1 at
    // 40+0.4; Stockfish 38c5fc3 / 1780c1f). 0 = off.
    lmr_all_node = 0, 0, 2048, 64;
    // D48: when a late move was searched unreduced and its zero-window score beat alpha by less
    // than shallower_margin over the best score, the PV re-search is one ply shallower (Stockfish
    // c19a6ea: +3.3 LTC). 0 = off.
    pv_shallower = 0, 0, 1, 1;
    // Speed, exact: the HalfKA and threat accumulators of a node whose king move changed the king bucket are built
    // at that node (and replayed from there) when a second descendant asks for them. 0 = always at the leaf.
    eval_refresh_src = 1, 0, 1, 1;
    // ---- KNOWN ports (card 21, on since 2026-12-03 with corr_rep_draw: +8.25 +- 5.75 Elo at 8+0.08 and +7.1 +- 6.5 at 20+0.2, net7rwx) ----
    // Stockfish cc5e425 (GPL-3): stats after a fail-high as one ply deeper when the static eval was
    // at or below the best score. 0 = off.
    hist_eval_bump = 1, 0, 1, 1;
    // Stockfish 7f531dc (GPL-3): pawn correction slots apart with and without queens. 0 = off.
    corr_pawn_q = 1, 0, 1, 1;
    // Integral #252 as an idea only (that repository has no licence): the singular margin shrinks
    // by se_tthist (1/64 cp per ply) at full TT-move history and widens at its minimum. 0 = off.
    se_tthist = 32, -64, 64, 8;
    // Port, not an invention: nearest source Stockfish (GPL-3), search.cpp: "improving |= ss->staticEval >= beta" with the
    // late-move limit (3 + depth * depth) / (2 - improving). Own narrower form: at nodes of depth <= lmp_ev_depth whose
    // static eval is not below alpha, the late-move limit grows by lmp_ev_add moves; 256 (the maximum) means no late-move
    // pruning there at all. 0 = off. +5.6 +- 3.3 Elo over 12,000 games at 8+0.08 (net7rwx, 2026-12-02/03).
    lmp_ev_add = 256, 0, 256, 1;
    lmp_ev_depth = 2, 1, 8, 1;
}

/// SPSA parameter groups in order (first match wins): `toggle` lists exact parameter names (a
/// switch such as `ext_check` must not capture `ext_check_margin`), every other group name
/// prefixes. `toggle` switches are listed only on request and never belong to `all`.
pub(crate) const PARAM_GROUPS: &[(&str, &[&str])] = &[
    ("toggle", &["cuckoo", "smp_skip", "tt_compact", "lmr_int", "caphist_threat", "qs_sp_blend", "se_neg_alpha", "ext_check", "mp_killers", "mp_counter", "cont_split", "se_multicut_value", "fh_damp", "rfp_quiet_tt", "nmp_cut_only", "lmr_pv_second", "lmp_check_guard", "fp_check_guard", "recapture_ext", "cont_sum_grav", "pc_firm", "corr_rep_draw", "corr_hm_buckets", "prior_cut_only", "tt_fifty", "corr_shared", "tt_cut_fh_deeper", "razor_all_only", "qs_recap_keep", "see_check_guard", "nmp_ttcap_guard", "lmr_depth_hoist", "pv_shallower", "eval_refresh_src", "hist_eval_bump", "corr_pawn_q"]),
    ("window", &["asp_"]),
    ("pruning", &["rfp_", "corr_margin", "razor_", "nmp_", "pc_", "iir_", "lmp_", "hp_", "fp_", "fpc_", "see_", "mp_", "qs_"]),
    ("extensions", &["se_", "ext_", "hd_"]),
    ("lmr", &["lmr_", "deeper_", "shallower_"]),
    ("history", &["hist_", "alpha_hist", "cont1_", "cont2_", "cont4_", "cont6_", "lowply_", "threat_", "pawnhist_", "prior_", "ttmove_", "tt_cut_", "order_", "malus_"]),
    ("correction", &["corr_"]),
    ("tt", &["tt_age"]),
    ("eval", &["eval_", "opt_"]),
    ("draw", &["fifty_", "draw_"]),
    ("time", &["tm_"]),
];

/// The group a parameter belongs to (`None` only if the table above misses it).
pub(crate) fn param_group(name: &str) -> Option<&'static str> {
    PARAM_GROUPS
        .iter()
        .find(|(g, keys)| keys.iter().any(|k| if *g == "toggle" { name == *k } else { name.starts_with(k) }))
        .map(|(g, _)| *g)
}

/// Parameters selected by an SPSA group name: a group from `PARAM_GROUPS`, or `all` (every
/// tunable parameter except the toggles). `None` for an unknown group.
pub(crate) fn params_in_group(group: &str) -> Option<Vec<&'static ParamDesc>> {
    let g = group.to_ascii_lowercase();
    if g != "all" && !PARAM_GROUPS.iter().any(|(n, _)| *n == g) {
        return None;
    }
    Some(PARAM_TABLE.iter().filter(|d| param_group(d.name).is_some_and(|pg| if g == "all" { pg != "toggle" } else { pg == g })).collect())
}

/// A parameter snapshot plus everything derived from it.
pub(crate) struct Tunables {
    pub(crate) p: SearchParams,
    /// Base LMR table in 1/1024 ply.
    pub(crate) lmr: [[i32; 64]; 64],
}

impl Tunables {
    pub(crate) fn new(p: SearchParams) -> Self {
        let mut lmr = [[0i32; 64]; 64];
        for (d, row) in lmr.iter_mut().enumerate().skip(1) {
            for (m, v) in row.iter_mut().enumerate().skip(1) {
                let plies = (f64::from(p.lmr_base) + (d as f64).ln() * (m as f64).ln() * 100.0 / f64::from(p.lmr_div) * 100.0) / 100.0;
                *v = if p.lmr_int != 0 { (plies as i32) * 1024 } else { (plies * 1024.0) as i32 };
            }
        }
        Self { p, lmr }
    }

    pub(crate) fn defaults() -> Arc<Self> {
        Arc::new(Self::new(SearchParams::default()))
    }
}

/// `name, int, default, min, max, step, 0.002` — one line per parameter of `group` (OpenBench
/// SPSA input); `None` for an unknown group.
pub(crate) fn spsa_listing(p: &SearchParams, group: &str) -> Option<Vec<String>> {
    Some(
        params_in_group(group)?
            .into_iter()
            .map(|d| format!("{}, int, {}, {}, {}, {}, 0.002", d.name, p.get(d.name).unwrap_or(d.default), d.min, d.max, d.step))
            .collect(),
    )
}

/// Names of every SPSA group, for usage messages.
pub(crate) fn spsa_group_names() -> String {
    let mut v: Vec<&str> = PARAM_GROUPS.iter().map(|(n, _)| *n).collect();
    v.push("all");
    v.join("|")
}
