# Data Dictionary

## Study 1 (`results/study1/`)
- `final_codes.csv`: One row per exam-guide statement (`item_id`, `domain`, `task`, `kind` K/S, `text`, `task_title`) with adjudicated codes D1–D7. D2: 1 remember to 6 create. D3: 2 direct, 1 indirect, 0 not observable. D4/D5: comma-separated labels (`SEC`, `REL`, `PERF`, `COST`, `OPS`, `SUS`; facets `A1`–`A7` in Supplementary Table S1). D6: 2 core, 1 optional, 0 outside. D7: 2 vendor-specific, 1 neutral with vendor examples, 0 neutral.
- `rule_codes.csv`: Deterministic verb-rule codes for cognitive process (`R2`) and observability (`R3`).
- `study1_metrics_v2.csv`: Metrics (`eval_create`, `create`, `understand`, `indirect`, `proj_core`, `proj_opt`, `proj_out`, `vendor_specific`, `facet_A1`..`A7`, `*_direct`, `pillar_*`) across `final` (adjudicated, domain-weighted), `run_min`/`run_max` (four single-coder runs), `rule` (verb rule), `unweighted`, and `task` (task-level weights). Used by Main Table 1 and Main Figure 1 (`fig2_alignment`).
- `agreement.csv`: Krippendorff's alpha and percentage agreement for inter-coder (`A1-B1`) and test-retest runs.
- `rule_agreement.json`: Agreement between verb-rule and adjudicated codes.
- `lexical_checks.json`: Case-insensitive stem counts in the full exam-guide text and count of disputed statements.

## Study 2 (`results/study2/`)
- `grade_sensitivity.csv`: Baseline and 25 one-way variants across four conversion rules (`R1`–`R4`).
- `grade_grid.csv`: 36-cell grid crossing conversion rule, all-cohort pass rate (`pass_rate_all`), and credential value (`v_cred`).
- `grade_zero_learning.csv`: Zero-learning-gain counterfactual across rules.
- `c0.json`: Calibrated baseline choice intercept.
- Key columns used in Main Table 2 and Main Figure 2 (`fig3_grades`): `uptake`, `pass_among_takers`, `takers_thK`, `takers_thD`, `comp_gain_takers`, `band_change_takers`, `band_change_parallel_takers`, `fail_policy`, `fail_design`, `hd_policy`, `hd_design`, `rho_total_base_policy`/`design`, `rho_total_post_policy`/`design`, `no_design_task`, `uptake_lowD`, and `uptake_rest`.

## Study 3 (`results/study3/`)
- `mc_performance.csv`: Cell x information set (`rec`, `rec_prac`, `rec_asp`, `rec_asp_prac`, `rec_diag2`, `oracle`) x estimator (`naive`, `ols`, `ipw_ate`, `ipw_att`, `ow`, `aipw_ate`, `aipw_att`, `aipw_trim`, `aipw_flex_ate`, `aipw_flex_att`, `naiveP`, `aipwP_*`, `naiveR_placed`, `aipwR_placed`). Columns include `R`, `truth`, `bias`, `mcse_bias`, `empSE`, `modelSE`, `rmse`, `coverage`, `mcse_cov`, `ciw`, `reject0`, `wrong_sign_sig`, and SD-scaled variants (`*_sd`). Used by Main Table 3, Main Figure 3 (`fig4_mc`), and Supplementary Tables S4–S7.
- `mc_performance_hgb.csv`: Summary metrics for histogram gradient-boosted AIPW cells (`aipw_hgb_ate`, `aipw_hgb_att`).
- `mc_sensitivity.csv`: Sensitivity-analysis summaries (`ols_wrong_sig`, `aipw_wrong_sig`, `rv05_med`, `rv_med`, `informal_fragile`, `bench_r2d_med`, `bench_r2y_med`, `orc_r2dz_med`, `orc_r2yz_med`, `orc_ratio_d_med`, `orc_ratio_y_med`, `survives_k1..3`, `covers_truth_k1..3`, `bench_j_mode`). Used by Main Figure 3c and Supplementary Table S10.
- `mc_lee.csv`: Weighted Lee bounds and bootstrap Imbens–Manski interval summaries (`truth_sd`, `share_P0only`, `any_violation`, `lo_sd`, `hi_sd`, `point_contains`, `im_cover`, `im_width_sd`, `im_excl0`). Used by Supplementary Table S9.
- `mc_iv.csv`: Encouragement design summaries (`complier`, `defier`, `F_med`, `F_lt10`, `truth_sd`, `bias_sd`, `empSE_sd`, `wald_cover`, `ar_cover`, `ar_bounded`, `itt_*`, `mde80_sd`). Used by Supplementary Table S8.
- `outcome_scales.csv`: Outcome standard deviations used for SD scaling across cells.
- `ipw_att_propensity_check.json`: Propensity-model misspecification check under the oracle information set.

## Validation and Search (`results/validation/`, `results/search/`)
- `validation_packet_blank.csv`, `README_validation.md`, `validation_key_do_not_share_with_raters.csv`: 79-statement stratified expert-validation packet.
- `results/search/`: OpenAlex scoped-search query records.
