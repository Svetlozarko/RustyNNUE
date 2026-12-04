#!/usr/bin/env bash
# Ablation series: one non-regression SPRT [-1.75, 0.25] per feature, each switching a single
# search feature off in the NEW engine against the unchanged binary. A feature whose ablation
# PASSES (removing it does not lose Elo) is a simplification candidate.
#
#   scripts/ablate.sh <binary> [feature ...]
#   scripts/ablate.sh <binary> --candidates [candidate ...]
#
# Without names every entry of FEATURES below is run in order (6.3 features first, then the 6.4,
# 6.7 and 6.9 additions). SMP features run in the 4-thread smp-ablate mode with the same non-regression
# bounds. --candidates runs the CANDIDATES list instead: features that are OFF by default, each
# switched ON in the NEW engine, as gainer SPRTs (stc mode, [0, 2]; "smp:" entries in smp mode).
# Candidates that change the evaluation (eval_mat_scale) need a network: put brain.bin in the
# working directory or set NEW_NET / BASE_NET. Environment variables are passed on to
# scripts/sprt.sh (FASTCHESS, BOOK, CONCURRENCY, ROUNDS, BASE_OPTS, NEW_NET, BASE_NET).
# Windows: Git Bash, or scripts/ablate.ps1 (PowerShell), which reads both lists below.
set -euo pipefail

[ $# -ge 1 ] || { sed -n '2,17p' "$0"; exit 1; }
BIN=$1; shift
HERE=$(cd "$(dirname "$0")" && pwd)
LIST=features
if [ "${1:-}" = "--candidates" ]; then LIST=candidates; shift; fi

# name | fastchess options that switch the feature off
FEATURES=(
  # ---- 6.3 ----
  "cuckoo|option.cuckoo=0"
  "draw_jitter|option.draw_jitter=0"
  "ttpv_lmr|option.lmr_ttpv=0 option.lmr_cut_nonpv=0"
  "ttpv_rfp|option.rfp_ttpv=0"
  "cutoff_cnt|option.lmr_cutoff_w=0"
  "deeper_shallower|option.deeper_margin=100 option.shallower_margin=0"
  "threat_escape|option.threat_queen=0 option.threat_rook=0 option.threat_minor=0"
  "low_ply|option.lowply_w=0"
  "cont_corr|option.corr_w_cont=0"
  "triple_ext|option.se_triple_margin=200"
  "ttpv_singular|option.se_margin_ttpv=0"
  "dominate_stop|option.tm_dominate_pct=99 option.tm_dominate_soft_pct=90"
  "instability|option.tm_instab_pct=0"
  "smp:smp_skip|option.smp_skip=0"
  # ---- 6.4 ----
  "tt_compact|option.tt_compact=0"
  "frac_lmr|option.lmr_int=1"
  "pawn_hist|option.pawnhist_w=0"
  "prior_bonus|option.prior_bonus=0"
  "ttmove_malus|option.ttmove_malus=0"
  "tt_move_hist|option.lmr_tthist=0"
  "cont2_corr|option.corr_w_cont2=0"
  "caphist_threat|option.caphist_threat=0"
  "hindsight_ext|option.hd_ext_r=0"
  "hindsight_red|option.hd_red_sum=0"
  "rfp_worsening|option.rfp_worsening=0"
  "qs_blend|option.qs_sp_blend=0"
  "qs_corr|option.qs_corr_pct=0"
  "qs_evasion|option.qs_evasion_threat=0"
  "se_neg_alpha|option.se_neg_alpha=0"
  "se_ttpv_margins|option.se_double_ttpv=0 option.se_triple_ttpv=0"
  # ---- 6.7 (A8: simplification candidates, on by default) ----
  "ext_check|option.ext_check=0"
  "killers|option.mp_killers=0"
  "countermove|option.mp_counter=0"
  # ---- 6.9 (on by default since 2026-11-28: together +13.8 +- 7.0 at 8+0.08) ----
  "small_probcut|option.pc_small_margin=0"
  "qs_move_count|option.qs_move_limit=0"
  "rfp_quiet_tt|option.rfp_quiet_tt=0"
  "nmp_cut_only|option.nmp_cut_only=0"
  "lmp_check_guard|option.lmp_check_guard=0"
  "fp_check_guard|option.fp_check_guard=0"
  "recapture_ext|option.recapture_ext=0"
  "cont_sum_grav|option.cont_sum_grav=0"
  "pc_firm|option.pc_firm=0"
  "lmp_hist|option.lmp_hist_div=0"
  "recapture_time|option.tm_recapture_pct=100"
  "prior_cut_only|option.prior_cut_only=0"
  "se_exact|option.se_exact_pct=100"
  "qs_see_hist|option.qs_see_hist_div=0"
  "lmr_corr|option.lmr_corr_w=0"
  "lmp_corr|option.lmp_corr_thr=0"
  "tt_fifty|option.tt_fifty=0"
)

# name | fastchess options that switch the (off by default) feature ON
CANDIDATES=(
  # ---- 6.6 ----
  "asp_fh_red|option.asp_fh_red=1"
  "tt_cut_bonus|option.tt_cut_bonus_pct=100"
  "quiet_check_order|option.order_check=6000"
  "threat_into|option.threat_into_queen=8000 option.threat_into_rook=6000 option.threat_into_minor=3000"
  "capture_futility|option.fpc_depth=6"
  "eval_mat_scale|option.eval_mat_npm=3 option.eval_mat_pawn=8"
  # ---- 6.7 ----
  "cont_split|option.cont_split=1"
  "se_multicut_value|option.se_multicut_value=1"
  # ---- 6.9 (the seventeen adopted on 2026-11-28 are in FEATURES now) ----
  "fh_damp|option.fh_damp=1"
  "lmr_cont|option.lmr_cont_pct=100"
  "eval_diff_hist|option.hist_ed_w=20"
  "lmr_deeper|option.lmr_deeper_thr=1024"
  "hist_fh_bonus|option.hist_fh_margin=80"
  "lmr_pv_second|option.lmr_pv_second=0"
  "optimism|option.opt_scale=150"
  "corr_rep_draw|option.corr_rep_draw=1"
  "corr_hm_buckets|option.corr_hm_buckets=1"
  "malus_decay|option.malus_decay=45"
  "offense|option.order_offense=6000"
  # ---- 6.9, 2026-11-27 ----
  "lmr_alpha_raise|option.lmr_alpha_raise=384"
  "tt_cut_fh_deeper|option.tt_cut_fh_deeper=1"
  "tt_cut_node|option.tt_cut_node_depth=5"
  "razor_all_only|option.razor_all_only=1"
  "se_depths|option.se_formerpv_depth=1 option.se_nonttpv_red=1"
  "qs_recap_keep|option.qs_recap_keep=1"
  "see_check_guard|option.see_check_guard=1"
  "nmp_ttcap_guard|option.nmp_ttcap_guard=1"
  "tt_age|option.tt_age_w=32"
  "lmr_ttpv_terms|option.lmr_ttpv_val=512 option.lmr_ttpv_deep=512"
  "lmr_cut_nott|option.lmr_cut_nott=512"
  "prior_terms|option.prior_late_pct=50 option.prior_low_pct=40 option.prior_opp_pct=40"
  "pc_hist|option.pc_hist_pct=100"
  "hist_search_damp|option.hist_search_pct=75"
  "asp_avg_window|option.asp_sq_div=12000"
  "pair_corr|option.corr_w_pair=32 option.corr_w_pair4=16"
  "qs_tt_quiet|option.qs_tt_quiet=2"
  "lmr_depth_hoist|option.lmr_depth_hoist=1 option.lmr_depth_off=-400"
  "lmr_wide_window|option.lmr_wide_window=512"
  "lmr_all_node|option.lmr_all_node=384"
  "pv_shallower|option.pv_shallower=1"
)

if [ "$LIST" = candidates ]; then ENTRIES=("${CANDIDATES[@]}"); else ENTRIES=("${FEATURES[@]}"); fi
want=("$@")
for entry in "${ENTRIES[@]}"; do
  name=${entry%%|*}; opts=${entry#*|}
  if [ "$LIST" = candidates ]; then mode=stc; else mode=ablate; fi
  if [[ $name == smp:* ]]; then
    if [ "$LIST" = candidates ]; then mode=smp; else mode=smp-ablate; fi
    name=${name#smp:}
  fi
  if [ ${#want[@]} -gt 0 ] && [[ ! " ${want[*]} " =~ " ${name} " ]]; then continue; fi
  tag=ablate; [ "$LIST" = candidates ] && tag=candidate
  echo "=== $tag: $name ($opts, mode $mode)"
  # shellcheck disable=SC2086 # opts is a list of separate fastchess arguments
  PGN="${tag}_${name}.pgn" "$HERE/sprt.sh" "$mode" "$BIN" "$BIN" $opts | tee "${tag}_${name}.log" || true
done
