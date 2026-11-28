"""Regenerate every number macro (numbers.tex) and the main-text and appendix tables from the result files.

Usage (from the archive root): python code/scripts/09_manuscript_numbers.py results tex_out
Expects results/study1 (scripts 03 and 07), results/study2 (script 04), results/study3 (script 05 + summarize_mc).
"""
import json, os, sys
import numpy as np, pandas as pd

NUM = {}
def nm(k, v): NUM[k] = v
def put(k, v): NUM[k] = v.replace("-", "$-$", 1) if v.startswith("-") else v
pc = lambda x, d=0: f"{100 * x:.{d}f}"
sg = lambda x, d=2: f"{x:+.{d}f}"


def study1(res):
    s1 = pd.read_csv(os.path.join(res, "study1", "study1_metrics_v2.csv"), index_col=0)
    F = pd.read_csv(os.path.join(res, "study1", "final_codes.csv"), dtype=str)
    R = pd.read_csv(os.path.join(res, "study1", "rule_codes.csv"))
    ag = pd.read_csv(os.path.join(res, "study1", "agreement.csv"))
    ra = json.load(open(os.path.join(res, "study1", "rule_agreement.json")))
    names = {"EvCr": "eval_create", "Cr": "create", "Und": "understand", "Ind": "indirect", "PCore": "proj_core",
             "POpt": "proj_opt", "POut": "proj_out", "Vend": "vendor_specific"}
    names.update({f"Fa{c}": f"facet_A{i}" for i, c in enumerate("ABCDEF", 1)})
    names.update({f"Fa{c}d": f"facet_A{i}_direct" for i, c in enumerate("ABCDE", 1)})
    names.update({"PiSec": "pillar_SEC", "PiRel": "pillar_REL", "PiPerf": "pillar_PERF", "PiCost": "pillar_COST", "PiOps": "pillar_OPS"})
    for m, k in names.items():
        r = s1.loc[k]
        nm(m, pc(r.final)); nm(m + "Lo", pc(r.run_min)); nm(m + "Hi", pc(r.run_max)); nm(m + "Unw", pc(r.unweighted)); nm(m + "Task", pc(r.task))
        if pd.notna(r.rule): nm(m + "Rule", pc(r.rule))
    nm("SusHi", pc(s1.loc["pillar_SUS", "run_max"]))
    nm("TaskMaxDiff", f"{(100 * (s1.task - s1.final)).abs().max():.0f}")
    nm("AlphaRuleDtwo", f"{ra['alpha_D2']:.2f}"); nm("AlphaRuleDthree", f"{ra['alpha_D3']:.2f}")
    nm("AgreeRuleDthree", pc(ra["pct_agree_D3"])); nm("NdisRuleDthree", str(ra["n_model_indirect_rule_direct"]))
    nm("NdisRuleAll", str(ra["n_disagree_D3"]))
    M = F.merge(R, on="item_id"); dis = M[(M.D3.astype(int) == 2) != (M.R3 == 2)]
    nm("NdisRuleVerb", str(int(dis.text.str.split().str[0].isin(["Determining", "Selecting"]).sum())))
    ia = ag[ag.comparison == "inter A1-B1"].set_index("dim").alpha
    mp = {"D1": "AlKnow", "D2": "AlProc", "D3": "AlObs", "D6": "AlProj", "D7": "AlVend", "D4:SEC": "AlSec", "D4:REL": "AlRel",
          "D4:PERF": "AlPerf", "D4:COST": "AlCost", "D4:OPS": "AlOps", "D4:SUS": "AlSus", "D5:A1": "AlFA", "D5:A2": "AlFB",
          "D5:A3": "AlFC", "D5:A4": "AlFD", "D5:A5": "AlFE", "D5:A6": "AlFF"}
    fa = lambda x: f"{x:.2f}".replace("0.", ".").replace("-.", "$-$.")
    for k, m in mp.items(): nm(m, fa(ia[k]))
    rt = ag[ag.comparison != "inter A1-B1"].groupby("comparison").alpha.median()
    nm("AlRetA", fa(rt["retest A"])); nm("AlRetB", fa(rt["retest B"]))
    D2 = F.D2.astype(int); D3 = F.D3.astype(int)
    nm("NCreate", str((D2 == 6).sum())); nm("NCreateInd", str(((D2 == 6) & (D3 < 2)).sum()))
    nm("NEval", str((D2 == 5).sum())); nm("NEvalInd", str(((D2 == 5) & (D3 < 2)).sum()))
    lex = json.load(open(os.path.join(res, "study1", "lexical_checks.json")))
    nm("NDisputed", str(lex["n_disputed"]))
    val = pd.read_csv(os.path.join(res, "validation", "validation_key_do_not_share_with_raters.csv"))
    nm("NValid", str(len(val))); vc = val.stratum.value_counts()
    nm("NValidDis", str(vc["observability_disagreement"])); nm("NValidCre", str(vc["create"])); nm("NValidRand", str(vc["random"]))
    return s1, F


def study2(res):
    gs = pd.read_csv(os.path.join(res, "study2", "grade_sensitivity.csv")); gg = pd.read_csv(os.path.join(res, "study2", "grade_grid.csv"))
    c0 = json.load(open(os.path.join(res, "study2", "c0.json")))["c0"]
    B = gs[gs.spec == "baseline"].set_index("rule")
    for r, L in zip(["R1", "R2", "R3", "R4"], "ABCD"):
        b = B.loc[r]
        nm(f"SUp{L}", pc(b.uptake)); nm(f"SPass{L}", pc(b.pass_among_takers)); nm(f"SBand{L}", pc(b.band_change_takers))
        nm(f"SBandPar{L}", pc(b.band_change_parallel_takers)); nm(f"SFail{L}", pc(b.fail_policy, 1)); nm(f"SHD{L}", pc(b.hd_policy, 1))
        nm(f"SNoDes{L}", pc(b.no_design_task)); nm(f"SUpLow{L}", pc(b.uptake_lowD)); nm(f"SUpRest{L}", pc(b.uptake_rest))
        nm(f"STakFail{L}", pc(b.takers_failed_exam)); nm(f"SThK{L}", sg(b.takers_thK)); nm(f"SThD{L}", sg(b.takers_thD))
        nm(f"SRho{L}", f"{b.rho_total_base_policy:.2f}"); nm(f"SRhoPost{L}", f"{b.rho_total_post_policy:.2f}")
        nm(f"SGain{L}", f"{b.comp_gain_takers:.1f}"); nm(f"SGainSD{L}", f"{b.comp_gain_sd_takers:.1f}")
    b = B.loc["R1"]
    nm("SFailDes", pc(b.fail_design, 1)); nm("SHDDes", pc(b.hd_design, 1)); nm("SRhoDes", f"{b.rho_total_base_design:.2f}")
    A = pd.concat([gs, gg], ignore_index=True)
    nm("SGapMax", f"{(A.rho_total_base_policy - A.rho_total_base_design).max():.3f}".replace("-", "$-$"))
    nm("SGapPostMax", f"{(A.rho_total_post_policy - A.rho_total_post_design).max():.3f}".replace("-", "$-$"))
    r1 = A[A.rule == "R1"]; nm("SBcExRAmin", pc((r1.band_change_takers - r1.band_change_parallel_takers).min()))
    nm("SNdTaskLo", pc(A.no_design_task.min())); nm("SNdTaskHi", pc(A.no_design_task.max()))
    nm("SCorrChoiceGain", f"{b.corr_choice_gain:.2f}"); nm("SNspecs", str((gs.spec != "baseline").sum() // gs.rule.nunique()))
    nm("ScZero", f"{c0:.2f}".replace("-", "$-$"))
    Z = pd.read_csv(os.path.join(res, "study2", "grade_zero_learning.csv")).set_index("rule")
    nm("SZlRhoA", f"{Z.loc['R1', 'rho_total_base_policy']:.2f}"); nm("SZlRhoC", f"{Z.loc['R3', 'rho_total_base_policy']:.2f}")
    nm("SZlRhoDes", f"{Z.loc['R1', 'rho_total_base_design']:.2f}")
    nm("SZlBandExA", pc(Z.loc["R1", "band_change_takers"] - Z.loc["R1", "band_change_parallel_takers"]))
    return B


def study3(res):
    d = os.path.join(res, "study3")
    P = pd.read_csv(os.path.join(d, "mc_performance.csv")); S = pd.read_csv(os.path.join(d, "mc_sensitivity.csv"))
    L = pd.read_csv(os.path.join(d, "mc_lee.csv")).set_index(["cell", "obs"]); I = pd.read_csv(os.path.join(d, "mc_iv.csv")).set_index("cell")
    H = pd.read_csv(os.path.join(d, "mc_performance_hgb.csv")); chk = json.load(open(os.path.join(d, "ipw_att_propensity_check.json")))
    g = lambda c, o, e, s="bias_sd", T=P: float(T[(T.cell == c) & (T.obs == o) & (T.estimator == e)][s].iloc[0])
    sv = lambda c, o, col: float(S[(S.cell == c) & (S.obs == o)][col].iloc[0])
    main = [f"{a}_{b}_n{n}" for a in ("mod", "str") for b in ("good", "limited") for n in (700, 2100)]
    mod = [c for c in main if c.startswith("mod")]; st = [c for c in main if c.startswith("str")]
    mech = ["M_none", "M_choice", "M_comp", "M_out", "M_choice_out", "M_all", "E_null", "E_pos", "H_het", "S_cross",
            "Sel_weak", "Sel_overconf", "Self_precise", "Self_vague", "Rel_low"]
    def rng(e, o, cc, s="bias_sd", pct_=False):
        v = P[(P.estimator == e) & (P.obs == o) & P.cell.isin(cc)][s]
        f = (lambda x: f"{100 * x:.0f}") if pct_ else (lambda x: f"{x:.2f}")
        return f(v.min()), f(v.max())
    put("TAttMod", f"{g('mod_good_n2100', 'oracle', 'aipw_att', 'truth_sd'):.2f}"); put("TAttStr", f"{g('str_good_n2100', 'oracle', 'aipw_att', 'truth_sd'):.2f}")
    lo, hi = rng("naive", "rec", main); put("NaiveLo", lo); put("NaiveHi", hi)
    for key, obs in [("Rec", "rec"), ("Prac", "rec_prac"), ("Asp", "rec_asp"), ("AspPrac", "rec_asp_prac"), ("Diag", "rec_diag2"), ("Orc", "oracle")]:
        for grp, cc in [("Mod", mod), ("Str", st), ("All", main)]:
            lo, hi = rng("aipw_att", obs, cc); put(f"B{key}{grp}Lo", lo); put(f"B{key}{grp}Hi", hi)
            lo, hi = rng("aipw_att", obs, cc, "coverage", True); put(f"C{key}{grp}Lo", lo); put(f"C{key}{grp}Hi", hi)
    for c, n in [("M_none", "None"), ("M_choice_out", "ChOut"), ("M_all", "All"), ("Self_vague", "Vague"), ("Self_precise", "Precise"),
                 ("S_cross", "Cross"), ("Rel_low", "RelLow"), ("Sel_overconf", "Overc"), ("E_null", "Null"), ("E_pos", "Pos")]:
        for o, sfx in [("rec", "R"), ("rec_asp", "A"), ("rec_asp_prac", "AP")]:
            put(f"Mech{n}{sfx}", f"{g(c, o, 'aipw_att'):.2f}")
    put("MechPosTruth", f"{g('E_pos', 'oracle', 'aipw_att', 'truth_sd'):.2f}"); put("MechNullTruth", f"{g('E_null', 'oracle', 'aipw_att', 'truth_sd'):.2f}")
    put("MechNullWrong", pc(sv("E_null", "rec", "ols_wrong_sig")))
    lo, hi = rng("ipw_att", "oracle", main); put("IpwAttOrcLo", lo); put("IpwAttOrcHi", hi)
    lo, hi = rng("ipw_att", "oracle", main, "coverage", True); put("IpwAttOrcCovLo", lo); put("IpwAttOrcCovHi", hi)
    put("IpwChkParam", f"{chk['bias_param_sd']:.2f}"); put("IpwChkFlex", f"{chk['bias_flex_sd']:.3f}")
    ow = P[(P.estimator == "ow") & P.cell.isin(main)]; r = ow.modelSE / ow.empSE
    put("OwRatioLo", f"{r.min():.2f}"); put("OwRatioHi", f"{r.max():.2f}")
    v = ow[ow.obs.isin(["oracle", "rec_asp_prac"])].coverage; put("OwCovLo", pc(v.min())); put("OwCovHi", pc(v.max()))
    fl = P[(P.estimator == "aipw_flex_att") & P.cell.isin(main)]; r = fl.modelSE / fl.empSE
    put("FlexRatioLo", f"{r.min():.2f}"); put("FlexRatioHi", f"{r.max():.2f}")
    for c, s_ in [("mod_good_n2100", "Mod"), ("str_good_n2100", "Str")]:
        for o, o_ in [("rec", "R"), ("rec_asp_prac", "AP")]:
            put(f"Wrong{s_}{o_}", pc(sv(c, o, "ols_wrong_sig"))); put(f"Frag{s_}{o_}", pc(sv(c, o, "informal_fragile")))
            put(f"CovK{s_}{o_}", pc(sv(c, o, "covers_truth_k1"))); put(f"RatD{s_}{o_}", f"{sv(c, o, 'orc_ratio_d_med'):.1f}")
            put(f"RatY{s_}{o_}", f"{sv(c, o, 'orc_ratio_y_med'):.1f}")
    Sm = S[S.cell.isin(main)]
    put("SurvMainMax", pc(Sm.survives_k1.max())); put("SurvMechMax", pc(S[S.cell.isin(mech)].survives_k1.max()))
    put("SurvPosR", pc(sv("E_pos", "rec", "survives_k1")))
    v = Sm[Sm.obs == "rec"]; put("FragRecLo", pc(v.informal_fragile.min())); put("FragRecHi", pc(v.informal_fragile.max()))
    put("FragValidLo", pc(Sm[Sm.obs == "rec_asp_prac"].informal_fragile.min()))
    put("PlTruth", f"{g('mod_good_n2100', 'oracle', 'aipwP_att', 'truth'):.2f}")
    put("PlRecMod", f"{g('mod_good_n2100', 'rec', 'aipwP_att', 'bias'):.2f}"); put("PlRecStr", f"{g('str_good_n2100', 'rec', 'aipwP_att', 'bias'):.2f}")
    put("PlAPMod", f"{g('mod_good_n2100', 'rec_asp_prac', 'aipwP_att', 'bias'):.3f}"); put("PlAPStr", f"{g('str_good_n2100', 'rec_asp_prac', 'aipwP_att', 'bias'):.3f}")
    put("PlNaiveMod", f"{g('mod_good_n2100', 'rec', 'naiveP', 'bias'):.2f}"); put("PlNaiveStr", f"{g('str_good_n2100', 'rec', 'naiveP', 'bias'):.2f}")
    put("LeeTruth", f"{L.loc[('LEE_mono_oracle', 'oracle'), 'truth_sd']:.2f}")
    for c, o, s_ in [("LEE_mono_oracle", "oracle", "MO"), ("LEE_nonmono_oracle", "oracle", "NO"), ("LEE_mono_rec", "rec", "MR")]:
        r = L.loc[(c, o)]
        put(f"LeeCov{s_}", pc(r.im_cover)); put(f"LeeW{s_}", f"{r.im_width_sd:.2f}"); put(f"LeeEx{s_}", pc(r.im_excl0))
        put(f"LeeLo{s_}", f"{r.lo_sd:.2f}"); put(f"LeeHi{s_}", f"{r.hi_sd:.2f}")
    put("LeeViolCohorts", pc(L.loc[("LEE_nonmono_oracle", "oracle"), "any_violation"]))
    put("LeeViolShare", f"{100 * L.loc[('LEE_nonmono_oracle', 'oracle'), 'share_P0only']:.2f}")
    for c, s_ in [("IV_g2_n700", "WS"), ("IV_g2_n2100", "WL"), ("IV_g6_n700", "SS"), ("IV_g6_n2100", "SL"), ("IVexcl_g6_n700", "XS"), ("IVexcl_g6_n2100", "XL")]:
        r = I.loc[c]
        put(f"Iv{s_}Comp", pc(r.complier)); put(f"Iv{s_}F", f"{r.F_med:.0f}"); put(f"Iv{s_}Weak", pc(r.F_lt10)); put(f"Iv{s_}Bias", f"{r.bias_sd:.2f}")
        put(f"Iv{s_}Se", f"{r.empSE_sd:.2f}"); put(f"Iv{s_}Wald", pc(r.wald_cover)); put(f"Iv{s_}Ar", pc(r.ar_cover)); put(f"Iv{s_}ArB", pc(r.ar_bounded))
        put(f"Iv{s_}IttT", f"{r.itt_truth_sd:.3f}"); put(f"Iv{s_}IttSe", f"{r.itt_empSE_sd:.3f}"); put(f"Iv{s_}IttCov", pc(r.itt_cover))
        put(f"Iv{s_}Mde", f"{r.mde80_sd:.2f}"); put(f"Iv{s_}Aipw", f"{r.aipw_bias_sd:.2f}")
    put("IvTruth", f"{I.loc['IV_g6_n2100', 'truth_sd']:.2f}")
    se1 = g("mod_good_n700", "rec_asp_prac", "aipw_att", "empSE_sd"); se3 = g("mod_good_n2100", "rec_asp_prac", "aipw_att", "empSE_sd")
    put("AttSeOne", f"{se1:.3f}"); put("AttSeThree", f"{se3:.3f}"); put("MdeOne", f"{2.8 * se1:.2f}"); put("MdeThree", f"{2.8 * se3:.2f}")
    put("MdeItt", f"{2.8 * I.loc['IV_g6_n2100', 'itt_empSE_sd']:.2f}"); put("ZcritMult", "2.80")
    gh = lambda c, o, e, s="bias_sd": g(c, o, e, s, H)
    put("HgbAttRecMod", f"{gh('HGB_mod_good_n2100', 'rec', 'aipw_hgb_att'):.2f}"); put("HgbAttRecStr", f"{gh('HGB_str_good_n2100', 'rec', 'aipw_hgb_att'):.2f}")
    put("HgbAteRecMod", f"{gh('HGB_mod_good_n2100', 'rec', 'aipw_hgb_ate'):.2f}"); put("HgbAteRecStr", f"{gh('HGB_str_good_n2100', 'rec', 'aipw_hgb_ate'):.2f}")
    put("HgbAteOrcMod", f"{gh('HGB_mod_good_n2100', 'oracle', 'aipw_hgb_ate'):.2f}"); put("HgbAteOrcStr", f"{gh('HGB_str_good_n2100', 'oracle', 'aipw_hgb_ate'):.2f}")
    put("ParAteRecMod", f"{gh('HGB_mod_good_n2100', 'rec', 'aipw_ate'):.2f}"); put("ParAteRecStr", f"{gh('HGB_str_good_n2100', 'rec', 'aipw_ate'):.2f}")
    put("HgbAteCovRecMod", pc(gh('HGB_mod_good_n2100', 'rec', 'aipw_hgb_ate', 'coverage'))); put("HgbAteCovRecStr", pc(gh('HGB_str_good_n2100', 'rec', 'aipw_hgb_ate', 'coverage')))


def main(res, out):
    study1(res); study2(res); study3(res)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "numbers.tex"), "w", encoding="utf-8") as f:
        f.write("% generated by code/scripts/09_manuscript_numbers.py; do not edit by hand\n")
        for k, v in NUM.items():
            f.write(f"\\newcommand{{\\V{k}}}{{{v}}}\n")
    print(len(NUM), "macros written")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
