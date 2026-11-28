"""Monte Carlo worker : python -m certsub.sim_worker <cells.json> <shard> <nshards> <outdir>

Each (cell, replicate) draws ONE simulated cohort; every observation set listed in the cell is analysed
on that same cohort (matched draws for nested information sets). Seeds depend only on (cell id, replicate),
so results do not depend on the number of shards. Cell types:
  main  - grade, placement and rating outcomes; regression, IPW, overlap weights, AIPW (parametric,
          spline; boosting if cell['hgb']), Lee bounds, formal sensitivity benchmarks, oracle partial R2
  iv    - randomised encouragement: first stage, ITT, 2SLS, Anderson-Rubin set, AIPW
  lee   - Lee-bound validation with bootstrap Imbens-Manski intervals
"""
import sys, json, time, zlib, os
import numpy as np
import pandas as pd
from scipy.stats import norm
from . import model as M
from . import estimators as E


def seed_of(cell_id, rep):
    return zlib.crc32(f"{cell_id}|{rep}".encode()) & 0x7FFFFFFF


def _truths(d):
    a = d["A"]
    tG = d["G1"] - d["G0"]; tP = d["pP1"] - d["pP0"]
    ap = (d["P1"] == 1) & (d["P0"] == 1)
    return dict(uptake=a.mean(), true_SATE_G=tG.mean(), true_SATT_G=tG[a == 1].mean(),
                true_SATE_P=tP.mean(), true_SATT_P=tP[a == 1].mean(), place_rate=d["P"].mean(),
                true_AP_R=(d["R1"] - d["R0"])[ap].mean(), share_AP=ap.mean(),
                share_P1only=((d["P1"] == 1) & (d["P0"] == 0)).mean(),
                share_P0only=((d["P1"] == 0) & (d["P0"] == 1)).mean(),
                sdG_sample=d["G"].std(), sdR_sample=d["R"].std())


def run_main(cell, rep):
    p = M.Params(**cell["params"])
    rng = np.random.default_rng(seed_of(cell["id"], rep))
    d = M.draw(cell["n"], rng, p)
    a = d["A"]; y = d["G"]; P = d["P"].astype(float); R = d["R"]; pl = d["P"] == 1
    tG = d["G1"] - d["G0"]
    out = dict(cell=cell["id"], rep=rep, **_truths(d))
    if a.sum() < 30 or (1 - a).sum() < 30:
        out["skipped"] = 1
        return [out]
    r = E.naive(y, a); out.update(naive=r["est"], naive_se=r["se"])
    r = E.naive(P, a); out.update(naiveP=r["est"], naiveP_se=r["se"])
    r = E.naive(R[pl], a[pl]); out.update(naiveR_placed=r["est"], naiveR_placed_se=r["se"])
    rows = []
    oracleZ = {"U": d["U"], "thK": d["thK"], "thD": d["thD"]}
    for obs in cell["obs_sets"]:
        o = dict(out, obs=obs)
        X = M.covariates(d, obs)
        r = E.ols_adjust(y, a, X); o.update(ols=r["est"], ols_se=r["se"])
        ate, att, e_ipw = E.ipw(y, a, X)
        o.update(ipw_ate=ate["est"], ipw_ate_se=ate["se"], ipw_att=att["est"], ipw_att_se=att["se"])
        ow, _ = E.overlap_weights(y, a, X, e=e_ipw)
        w_o = e_ipw * (1 - e_ipw)
        o.update(ow=ow["est"], ow_se=ow["se"], true_ATO_G=np.sum(w_o * tG) / np.sum(w_o),
                 frac_ps_out=np.mean((e_ipw < 0.1) | (e_ipw > 0.9)))
        e, m1, m0 = E.nuisances(y, a, X, "param", 5, rep)
        ate, att = E.aipw_from(y, a, e, m1, m0)
        o.update(aipw_ate=ate["est"], aipw_ate_se=ate["se"], aipw_att=att["est"], aipw_att_se=att["se"])
        ec = np.clip(e, 0.01, 0.99); keep = (ec >= 0.1) & (ec <= 0.9)
        ate_t, _ = E.aipw_from(y, a, e, m1, m0, keep)
        o.update(aipw_trim=ate_t["est"], aipw_trim_se=ate_t["se"], true_trim_G=tG[keep].mean(), frac_kept=keep.mean())
        if cell.get("flex", True) and obs in cell.get("flex_sets", M.OBS_SETS):
            e2, m12, m02 = E.nuisances(y, a, X, "flex", 5, rep)
            ate, att = E.aipw_from(y, a, e2, m12, m02)
            o.update(aipw_flex_ate=ate["est"], aipw_flex_ate_se=ate["se"], aipw_flex_att=att["est"], aipw_flex_att_se=att["se"])
        if cell.get("hgb", False):
            e3, m13, m03 = E.nuisances(y, a, X, "hgb", 5, rep)
            ate, att = E.aipw_from(y, a, e3, m13, m03)
            o.update(aipw_hgb_ate=ate["est"], aipw_hgb_ate_se=ate["se"], aipw_hgb_att=att["est"], aipw_hgb_att_se=att["se"])
        # placement
        eP, m1P, m0P = E.nuisances(P, a, X, "param", 5, rep, binary=True)
        ate, att = E.aipw_from(P, a, eP, m1P, m0P)
        o.update(aipwP_ate=ate["est"], aipwP_ate_se=ate["se"], aipwP_att=att["est"], aipwP_att_se=att["se"])
        # rating: AIPW among placed (conditions on a post-treatment variable) and weighted Lee bounds
        try:
            e4, m14, m04 = E.nuisances(R[pl], a[pl], X[pl], "param", 5, rep)
            ate, _ = E.aipw_from(R[pl], a[pl], e4, m14, m04)
            o.update(aipwR_placed=ate["est"], aipwR_placed_se=ate["se"])
        except Exception:
            pass
        w = np.where(a == 1, 1 / ec, 1 / (1 - ec))
        lb = E.lee_bounds_exact(R, d["P"], a, w)
        o.update(leew_lo=lb["lo"], leew_hi=lb["hi"], lee_q=lb["q"])
        # sensitivity analysis on the regression estimate (classical OLS, as in Cinelli & Hazlett)
        if obs != "oracle":
            for k in (1, 2, 3):
                sb = E.sensemakr_bounds(y, a.astype(float), X, kd=k)
                if k == 1:
                    o.update(sm_est=sb["est"], sm_se=sb["se"], rv=sb["rv"], rv05=sb["rv05"],
                             bench_j=sb["bench_j"], bench_r2d=sb["bench_r2d"], bench_r2y=sb["bench_r2y"])
                o.update({f"adj_k{k}": sb["adj"], f"adj_k{k}_lo": sb["adj_lo"], f"adj_k{k}_hi": sb["adj_hi"]})
            Z = np.column_stack([v for kk, v in oracleZ.items() if kk not in M.OBS_SETS[obs]])
            r2dz, r2yz = E.oracle_partial_r2(y, a, X, Z)
            o.update(orc_r2dz=r2dz, orc_r2yz=r2yz)
            if obs == cell["obs_sets"][0]:
                pass
        rows.append(o)
    return rows


def run_iv(cell, rep):
    p = M.Params(**cell["params"])
    rng = np.random.default_rng(seed_of(cell["id"], rep))
    d = M.draw(cell["n"], rng, p)
    X = M.covariates(d, cell.get("obs", "rec"))
    a, z = d["A"], d["Z"]
    y = d["G"] + cell.get("direct_Z", 0.0) * z
    tG = d["G1"] - d["G0"]
    comp = d["A1"] > d["A0"]
    out = dict(cell=cell["id"], rep=rep, obs=cell.get("obs", "rec"), uptake=a.mean(),
               first_stage=a[z == 1].mean() - a[z == 0].mean(), complier_share=comp.mean(),
               defier_share=(d["A1"] < d["A0"]).mean(),
               true_LATE_G=tG[comp].mean() if comp.any() else np.nan, true_SATE_G=tG.mean(),
               true_SATT_G=tG[a == 1].mean(), true_ITT_G=(tG * (d["A1"] - d["A0"])).mean() + cell.get("direct_Z", 0.0))
    r = E.tsls(y, a.astype(float), z.astype(float), X)
    out.update(iv=r["est"], iv_se=r["se"], iv_F=r["F"])
    lo, hi, bounded, empty = E.ar_confidence_set(y, a, z, X)
    out.update(ar_lo=lo, ar_hi=hi, ar_bounded=int(bounded), ar_empty=int(empty))
    itt = E.ols_adjust(y, z.astype(float), X); out.update(itt=itt["est"], itt_se=itt["se"])
    e, m1, m0 = E.nuisances(y, a, X, "param", 5, rep)
    ate, att = E.aipw_from(y, a, e, m1, m0)
    out.update(aipw_ate=ate["est"], aipw_ate_se=ate["se"])
    P = d["P"].astype(float); tP = d["pP1"] - d["pP0"]
    out["true_LATE_P"] = tP[comp].mean() if comp.any() else np.nan
    r = E.tsls(P, a.astype(float), z.astype(float), X); out.update(ivP=r["est"], ivP_se=r["se"])
    return [out]


def run_lee(cell, rep):
    """Lee-bound validation: exact weighted bounds with bootstrap Imbens-Manski 95% interval."""
    p = M.Params(**cell["params"])
    rng = np.random.default_rng(seed_of(cell["id"], rep))
    d = M.draw(cell["n"], rng, p)
    X = M.covariates(d, cell.get("obs", "oracle"))
    a, R, P = d["A"], d["R"], d["P"]
    out = dict(cell=cell["id"], rep=rep, obs=cell.get("obs", "oracle"), **_truths(d))

    def bounds(idx):
        e = np.clip(E.propensity(a[idx], X[idx]).predict_proba(X[idx])[:, 1], 0.01, 0.99)
        w = np.where(a[idx] == 1, 1 / e, 1 / (1 - e))
        lb = E.lee_bounds_exact(R[idx], P[idx], a[idx], w)
        return lb["lo"], lb["hi"]
    n = len(a)
    lo, hi = bounds(np.arange(n))
    brng = np.random.default_rng(seed_of(cell["id"] + "boot", rep))
    B = np.array([bounds(brng.integers(0, n, n)) for _ in range(cell.get("B", 199))])
    s_lo, s_hi = B[:, 0].std(ddof=1), B[:, 1].std(ddof=1)
    # Imbens & Manski (2004) critical value
    delta = max(hi - lo, 0.0); smax = max(s_lo, s_hi)
    from scipy.optimize import brentq
    f = lambda c: norm.cdf(c + delta / smax) - norm.cdf(-c) - 0.95
    c = brentq(f, 0.0, 5.0)
    out.update(lee_lo=lo, lee_hi=hi, im_lo=lo - c * s_lo, im_hi=hi + c * s_hi, boot_sd_lo=s_lo, boot_sd_hi=s_hi)
    return [out]


def main():
    cells_path, shard, nshards, outdir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    cells = json.load(open(cells_path))
    tasks = [(c, r) for c in cells for r in range(c["reps"])]
    mine = tasks[shard::nshards]
    rows = []; t0 = time.time()
    log = open(os.path.join(outdir, f"log_{shard}.txt"), "w")
    fn = {"main": run_main, "iv": run_iv, "lee": run_lee}
    for k, (c, r) in enumerate(mine):
        try:
            rows += fn[c.get("type", "main")](c, r)
        except Exception as ex:
            rows.append(dict(cell=c["id"], rep=r, error=repr(ex)[:300]))
        if k % 10 == 0:
            log.write(f"{k}/{len(mine)} {time.time() - t0:.0f}s\n"); log.flush()
            pd.DataFrame(rows).to_csv(os.path.join(outdir, f"part_{shard}.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(outdir, f"part_{shard}.csv"), index=False)
    log.write(f"DONE {len(mine)} {time.time() - t0:.0f}s\n"); log.close()


if __name__ == "__main__":
    main()
