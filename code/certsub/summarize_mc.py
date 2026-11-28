"""Summarise version-2 Monte Carlo part files into performance and diagnostic tables (CSV).

Usage (from code/): python -m certsub.summarize_mc <results_root> <cells_dir>
Reads every part_*.csv under <results_root>/mc (deduplicating on cell, rep, obs), computes population
outcome SDs for each cell from a 200,000-student draw, and writes:
  mc_performance.csv  - bias, SEs, RMSE, coverage etc. per cell x observation set x estimator (raw and SD units)
  mc_sensitivity.csv  - wrong-sign rates, robustness values, formal benchmark outcomes, oracle confounder strength
  mc_lee.csv          - Lee-bound validation (point-bound containment, Imbens-Manski coverage)
  mc_iv.csv           - encouragement design: 2SLS, Anderson-Rubin, ITT, first stage
  outcome_scales.csv  - population SDs used for standardisation
"""
import sys, os, glob, json
import numpy as np
import pandas as pd
from . import model as M

EST = {"naive": "true_SATE_G", "ols": "true_SATE_G", "ipw_ate": "true_SATE_G", "ipw_att": "true_SATT_G",
       "ow": "true_ATO_G", "aipw_ate": "true_SATE_G", "aipw_att": "true_SATT_G", "aipw_trim": "true_trim_G",
       "aipw_flex_ate": "true_SATE_G", "aipw_flex_att": "true_SATT_G", "aipw_hgb_ate": "true_SATE_G",
       "aipw_hgb_att": "true_SATT_G", "naiveP": "true_SATE_P", "aipwP_ate": "true_SATE_P", "aipwP_att": "true_SATT_P",
       "naiveR_placed": "true_AP_R", "aipwR_placed": "true_AP_R"}
G_EST = [k for k, v in EST.items() if v.endswith("_G")]
R_EST = ["naiveR_placed", "aipwR_placed"]
Z95 = 1.959964


def load(root):
    fs = sorted(glob.glob(os.path.join(root, "part_*.csv")))
    D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if "error" in D:
        D = D[D["error"].isna()]
    key = [c for c in ["cell", "rep", "obs"] if c in D]
    return D.drop_duplicates(key)


def scales(cells):
    out = {}
    for c in cells:
        p = M.Params(**c["params"])
        d = M.draw(200_000, np.random.default_rng(99), p)
        out[c["id"]] = dict(sdG=float(d["G"].std()), sdR=float(d["R"].std()))
    return pd.DataFrame(out).T


def perf(D, est, truth):
    ok = D[est].notna() & D[truth].notna() & D[est + "_se"].notna()
    x, t, se = D.loc[ok, est], D.loc[ok, truth], D.loc[ok, est + "_se"]
    R = len(x); err = x - t; lo, hi = x - Z95 * se, x + Z95 * se
    cov = ((lo <= t) & (t <= hi)).mean()
    return dict(R=R, truth=t.mean(), bias=err.mean(), mcse_bias=err.std() / np.sqrt(R), empSE=x.std(),
                modelSE=se.mean(), rmse=np.sqrt((err ** 2).mean()), coverage=cov,
                mcse_cov=np.sqrt(cov * (1 - cov) / R), ciw=(hi - lo).mean(), reject0=((lo > 0) | (hi < 0)).mean(),
                wrong_sign_sig=(((lo > 0) & (t < 0)) | ((hi < 0) & (t > 0))).mean())


def performance(D, sc):
    rows = []
    D = D.copy()
    if "obs" not in D:
        D["obs"] = "rec"
    D["obs"] = D["obs"].fillna("rec")
    for (cell, obs), g in D.groupby(["cell", "obs"]):
        for est, tr in EST.items():
            if est in g and est + "_se" in g and g[est].notna().any():
                r = perf(g, est, tr)
                f = sc.loc[cell, "sdG"] if est in G_EST else (sc.loc[cell, "sdR"] if est in R_EST else 1.0)
                for k in ["truth", "bias", "mcse_bias", "empSE", "modelSE", "rmse", "ciw"]:
                    r[k + "_sd"] = r[k] / f
                r.update(cell=cell, obs=obs, estimator=est, target=tr)
                rows.append(r)
    return pd.DataFrame(rows)


def sensitivity(D, sc):
    g = D[D["sm_est"].notna()].copy() if "sm_est" in D else D.iloc[0:0]
    if g.empty:
        return g
    t = g["true_SATE_G"]
    sig_pos = g.sm_est - Z95 * g.sm_se > 0
    sig_neg = g.sm_est + Z95 * g.sm_se < 0
    g["ols_wrong_sig"] = (sig_pos & (t < 0)) | (sig_neg & (t > 0))
    a_pos = g.aipw_ate - Z95 * g.aipw_ate_se > 0
    a_neg = g.aipw_ate + Z95 * g.aipw_ate_se < 0
    g["aipw_wrong_sig"] = (a_pos & (t < 0)) | (a_neg & (t > 0))
    g["informal_fragile"] = g.rv05 < np.minimum(g.bench_r2d, g.bench_r2y)
    for k in (1, 2, 3):
        lo, hi = g[f"adj_k{k}_lo"], g[f"adj_k{k}_hi"]
        same_sign = np.sign(g[f"adj_k{k}"]) == np.sign(g.sm_est)
        g[f"survives_k{k}"] = ((lo > 0) | (hi < 0)) & same_sign          # conclusion survives k x benchmark
        g[f"covers_truth_k{k}"] = (lo <= t) & (t <= hi)
    g["orc_ratio_d"] = g.orc_r2dz / g.bench_r2d
    g["orc_ratio_y"] = g.orc_r2yz / g.bench_r2y
    agg = dict(R=("rep", "size"), ols_wrong_sig=("ols_wrong_sig", "mean"), aipw_wrong_sig=("aipw_wrong_sig", "mean"),
               rv05_med=("rv05", "median"), rv_med=("rv", "median"), informal_fragile=("informal_fragile", "mean"),
               bench_r2d_med=("bench_r2d", "median"), bench_r2y_med=("bench_r2y", "median"),
               orc_r2dz_med=("orc_r2dz", "median"), orc_r2yz_med=("orc_r2yz", "median"),
               orc_ratio_d_med=("orc_ratio_d", "median"), orc_ratio_y_med=("orc_ratio_y", "median"))
    for k in (1, 2, 3):
        agg[f"survives_k{k}"] = (f"survives_k{k}", "mean")
        agg[f"covers_truth_k{k}"] = (f"covers_truth_k{k}", "mean")
    out = g.groupby(["cell", "obs"]).agg(**agg).reset_index()
    out["bench_j_mode"] = g.groupby(["cell", "obs"]).bench_j.agg(lambda s: s.mode().iloc[0]).values
    out["bench_impl_share"] = g.groupby(["cell", "obs"]).bench_j.agg(lambda s: (s == 4).mean()).values
    return out


def lee_summary(D, sc):
    rows = []
    for (cell, obs), g in D.groupby(["cell", "obs"]):
        t = g.true_AP_R
        f = sc.loc[cell, "sdR"]
        w = "leew" if ("leew_lo" in g and g["leew_lo"].notna().any()) else "lee"
        lo, hi = g[w + "_lo"], g[w + "_hi"]
        row = dict(cell=cell, obs=obs, R=len(g), truth_sd=t.mean() / f,
                   share_P0only=g.share_P0only.mean(), any_violation=(g.share_P0only > 0).mean(),
                   lo_sd=lo.mean() / f, hi_sd=hi.mean() / f,
                   point_contains=((lo <= t) & (t <= hi)).mean())
        if "im_lo" in g and g["im_lo"].notna().any():
            row["im_cover"] = ((g.im_lo <= t) & (t <= g.im_hi)).mean()
            row["im_width_sd"] = (g.im_hi - g.im_lo).mean() / f
            row["im_excl0"] = ((g.im_hi < 0) | (g.im_lo > 0)).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def iv_summary(D, sc):
    rows = []
    for cell, g in D.groupby("cell"):
        f = sc.loc[cell, "sdG"]
        t = g.true_LATE_G
        wl, wh = g.iv - Z95 * g.iv_se, g.iv + Z95 * g.iv_se
        r = dict(cell=cell, R=len(g), complier=g.complier_share.mean(), defier=g.defier_share.mean(),
                 F_med=g.iv_F.median(), F_lt10=(g.iv_F < 10).mean(), truth_sd=t.mean() / f,
                 bias_sd=(g.iv - t).mean() / f, empSE_sd=g.iv.std() / f, wald_cover=((wl <= t) & (t <= wh)).mean(),
                 ar_cover=((g.ar_lo <= t) & (t <= g.ar_hi)).mean(), ar_bounded=g.ar_bounded.mean(),
                 ar_width_sd_bounded=((g.ar_hi - g.ar_lo)[g.ar_bounded == 1]).median() / f,
                 itt_truth_sd=g.true_ITT_G.mean() / f, itt_bias_sd=(g.itt - g.true_ITT_G).mean() / f,
                 itt_empSE_sd=g.itt.std() / f,
                 itt_cover=(((g.itt - Z95 * g.itt_se) <= g.true_ITT_G) & (g.true_ITT_G <= (g.itt + Z95 * g.itt_se))).mean(),
                 aipw_bias_sd=(g.aipw_ate - g.true_SATE_G).mean() / f)
        r["mde80_sd"] = 2.8016 * r["empSE_sd"]
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # usage: python -m certsub.summarize_mc <cells_dir> <raw_dir> <out_dir> [<hgb_raw_dir>]
    cdir, raw, out = sys.argv[1], sys.argv[2], sys.argv[3]
    hgb = sys.argv[4] if len(sys.argv) > 4 else None
    os.makedirs(out, exist_ok=True)
    cells = []
    for fpath in sorted(glob.glob(os.path.join(cdir, "cells_*.json"))):
        if "all" in os.path.basename(fpath):
            continue                      # cells_all.json repeats the other files (used only to launch one run)
        cells += json.load(open(fpath))
    main_cells = [c for c in cells if not c["id"].startswith("HGB")]
    sc = scales(main_cells)
    sc.to_csv(os.path.join(out, "outcome_scales.csv"))
    D = load(raw)
    types = {c["id"]: c.get("type", "main") for c in cells}
    D["type"] = D.cell.map(types)
    main = D[D.type == "main"]
    performance(main, sc).to_csv(os.path.join(out, "mc_performance.csv"), index=False)
    sensitivity(main, sc).to_csv(os.path.join(out, "mc_sensitivity.csv"), index=False)
    lee = pd.concat([lee_summary(D[D.type == "lee"], sc), lee_summary(main, sc)], ignore_index=True)
    lee.to_csv(os.path.join(out, "mc_lee.csv"), index=False)
    iv_summary(D[D.type == "iv"], sc).to_csv(os.path.join(out, "mc_iv.csv"), index=False)
    if hgb:
        H = load(hgb); H["type"] = "main"
        sch = scales([c for c in cells if c["id"].startswith("HGB")])
        performance(H, sch).to_csv(os.path.join(out, "mc_performance_hgb.csv"), index=False)
    print("written to", out)
