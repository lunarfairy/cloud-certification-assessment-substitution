"""Grade and evidence consequences of a certification-substitution policy (Study 2)."""
import numpy as np
from scipy.stats import spearmanr
from . import model as M

BANDS = np.array([50, 60, 70, 80])     # P, C, D, HD lower bounds (Australian scale); <50 = fail


def band(x):
    return np.searchsorted(BANDS, x, side="right")


def other_marks(d, p, rng):
    """Marks out of 70 for labs, tests and implementation stages (identical under both routes)."""
    z = p.o_impl * d["impl"] + p.o_K * d["thK"] + p.o_D * d["thD"] + p.o_noise * rng.standard_normal(len(d["thK"]))
    z = (z - z.mean()) / z.std()
    return np.clip(70 * (0.66 + 0.11 * z), 0, 70)


def summarize(p: M.Params, n=200_000, seed=11):
    rng = np.random.default_rng(seed)
    d = M.draw(n, rng, p)
    O = other_marks(d, p, np.random.default_rng(seed + 1))
    A = d["A"] == 1
    total_policy = O + d["comp"]          # unit mark under the substitution policy
    total_design = O + d["comp0"]         # counterfactual: everyone completes the design task
    # parallel-form reassessment: same students, an equivalent design task with independent assessment error
    sd_r = np.sqrt(d["D0"].var() * (1 / p.rel_design - 1))
    design2 = np.clip(p.design_mean + p.design_sd * (d["D0"] + sd_r * np.random.default_rng(seed + 2).standard_normal(n)), 0, 30)
    bp, bd, b2 = band(total_policy), band(total_design), band(O + design2)
    passed = d["passed"] == 1
    lowD = d["thD"] < np.quantile(d["thD"], 0.25)
    no_design = A & ~((p.rule == "R2") & ~passed & (d["comp"] == d["design"]))   # did not submit a design task
    res = dict(
        uptake=A.mean(),
        pass_among_takers=d["passed"][A].mean() if A.any() else np.nan,
        comp_gain_takers=(d["comp1"] - d["comp0"])[A].mean() if A.any() else np.nan,
        comp_gain_sd_takers=(d["comp1"] - d["comp0"])[A].std() if A.any() else np.nan,
        mean_total_shift=(total_policy - total_design).mean(),
        band_change=(bp != bd).mean(), band_change_parallel=(b2 != bd).mean(),
        band_change_takers=(bp != bd)[A].mean() if A.any() else np.nan,
        band_change_parallel_takers=(b2 != bd)[A].mean() if A.any() else np.nan,
        band_up=(bp > bd).mean(), band_down=(bp < bd).mean(),
        fail_policy=(total_policy < 50).mean(), fail_design=(total_design < 50).mean(),
        hd_policy=(total_policy >= 80).mean(), hd_design=(total_design >= 80).mean(),
        rho_comp_base_policy=spearmanr(d["comp"], d["thD"])[0],
        rho_comp_base_design=spearmanr(d["comp0"], d["thD"])[0],
        rho_total_base_policy=spearmanr(total_policy, d["thD"])[0],
        rho_total_base_design=spearmanr(total_design, d["thD"])[0],
        # post-unit (route-specific) design competence as the target
        rho_total_post_policy=spearmanr(total_policy, d["D_post"])[0],
        rho_total_post_design=spearmanr(total_design, d["D0"])[0],
        mean_Dpost_policy=d["D_post"].mean(), mean_Dpost_design=d["D0"].mean(),
        no_design_task=no_design.mean(),
        takers_thK=d["thK"][A].mean(), takers_thD=d["thD"][A].mean(), takers_gpa=d["gpa"][A].mean(),
        takers_U=d["U"][A].mean(), takers_work=d["work"][A].mean(), nontakers_work=d["work"][~A].mean(),
        takers_failed_exam=(A & ~passed).mean(),
        uptake_lowD=A[lowD].mean(), uptake_rest=A[~lowD].mean(),
        corr_choice_gain=np.corrcoef(A, d["comp1"] - d["comp0"])[0, 1],
    )
    return res
