"""Generative model of certification-for-assessment substitution in one course unit.

Every quantity is a scenario parameter, not an estimate from student data. The model encodes the
policy facts that are public: the design component is worth 30% of the unit, the certification exam
reports a scaled score of 100-1000 with a pass mark of 720 on a compensatory, pass/fail basis, and
students choose between the two pathways.


Units: latent competences are in population SD units; marks are in unit-mark points.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.special import expit
from scipy.stats import norm

PASS = 720.0
SMIN, SMAX = 100.0, 1000.0


@dataclass(frozen=True)
class Params:
    # --- latent structure
    rho_e: float = 0.45          # residual correlation of exam-type and design-type competence
    load_gpa: float = 0.50       # loading of prior GPA on both competences
    load_U: float = 0.20         # loading of unobserved aspiration U on both competences
    # --- measurement
    rel_exam: float = 0.85       # reliability of the exam performance index
    rel_design: float = 0.70     # reliability of the design mark (rater + task sampling)
    pass_rate_all: float = 0.50  # pass rate if every student sat the exam after preparation
    scale_per_sd: float = 110.0  # scaled-score points per SD of the exam index
    design_mean: float = 18.15   # location of the design mark (out of 30); realised mean ~19.5 after learning
    design_sd: float = 4.5       # scale of design mark (out of 30) per SD of design competence
    lam_exD: float = 0.0         # cross-loading: share of the exam construct that is design competence
    # --- learning effects of each pathway (SD units)
    delta_K: float = 0.20        # exam preparation broadens service knowledge
    delta_D: float = 0.30        # design task strengthens design reasoning
    delta_KD: float = 0.0        # cross-learning: exam preparation also builds design competence
    delta_DK: float = 0.0        # cross-learning: design task also builds service knowledge
    het: float = 0.30            # gains shrink with baseline competence: d*(1-het*theta)
    # --- rest of the unit (70 marks): loadings on the two competences and noise
    o_impl: float = 0.50         # the implementation-stage marks (observed before the choice) are part of these 70
    o_K: float = 0.25
    o_D: float = 0.25
    o_noise: float = 0.45
    # --- choice
    rule: str = "R1"             # conversion rule for certification candidates
    fallback_rate: float = 1.0   # R2 only: probability that a failing candidate completes the design task
    self_noise: float = 0.60     # SD of students' self-assessment error
    overconf: float = 0.00       # mean overconfidence about exam readiness (SD units)
    v_cred: float = 3.0          # value of holding the credential, in mark-equivalents (accrues if passed)
    beta_U: float = 0.5          # how strongly aspiration scales the credential value
    c_work: float = 2.0          # extra cost (marks) of exam route for students working >=15 h
    c0: float = 0.0              # intercept, calibrated to hit a target uptake
    choice_scale: float = 3.0    # logistic scale of idiosyncratic taste (marks)
    p_block: float = 0.10        # probability that booking/timing makes the exam infeasible
    gamma_Z: float = 0.0         # encouragement: mark-equivalent utility shift when Z = 1
    z_unblocks: bool = True      # encouragement also removes the booking constraint
    p_Z: float = 0.5
    # --- downstream outcomes
    g_K: float = 0.35; g_D: float = 0.45; g_gpa: float = 0.20; g_U: float = 0.20
    pl_0: float = 0.75; pl_gpa: float = 0.50; pl_K: float = 0.30; pl_D: float = 0.20
    pl_U: float = 0.40; tau_cred: float = 0.40
    monotone_place: bool = False # if True, certification never lowers an individual's placement
    r_K: float = 0.25; r_D: float = 0.45; r_U: float = 0.15; rel_rating: float = 0.52
    # --- pre-choice diagnostics available to an analyst (used only when an observation set asks for them)
    rel_practice: float = 0.80   # reliability of a practice-exam score (measures service knowledge)
    rel_diag_D: float = 0.70     # reliability of a short design diagnostic (measures design competence)


def _std(x):
    return (x - x.mean()) / x.std()


def _pieces(rule):
    """(A_fail, B_fail, A_pass, B_pass): mark = A + B*S on each side of the pass mark. R2's fail side is
    handled separately (design fallback)."""
    if rule == "R1":
        return 0.0, 0.0, 30.0, 0.0
    if rule == "R2":
        return 0.0, 0.0, 30.0, 0.0
    if rule == "R3":
        b = 30.0 / 900.0
        return -100.0 * b, b, -100.0 * b, b
    if rule == "R4":
        bf, bp = 15.0 / 620.0, 7.5 / 280.0
        return -100.0 * bf, bf, 22.5 - PASS * bp, bp
    raise ValueError(rule)


def component_cert(S, rule, design_fallback=None, fallback_ok=None):
    """Mark out of 30 awarded to a certification candidate with scaled score S."""
    passed = S >= PASS
    if rule == "R2":
        fb = design_fallback if fallback_ok is None else np.where(fallback_ok, design_fallback, 0.0)
        return np.where(passed, 30.0, fb)
    Af, Bf, Ap, Bp = _pieces(rule)
    return np.where(passed, Ap + Bp * S, Af + Bf * S)


def _seg(m, s, lo, hi):
    """P(lo<q<hi) and E[q 1{lo<q<hi}] for q~N(m, s^2) (vectorised in m)."""
    a, b = (lo - m) / s, (hi - m) / s
    P = norm.cdf(b) - norm.cdf(a)
    Eq = m * P + s * (norm.pdf(a) - norm.pdf(b))
    return P, Eq


def expected_cert(m, s, kappa, scale, rule, design_exp=None, fallback_rate=1.0):
    """Exact E[mark] and P(pass) when the exam index q ~ N(m, s^2) and
    S = clip(720 + scale*(q - kappa), 100, 1000). Piecewise-linear payoff integrated in closed form."""
    q_lo = kappa + (SMIN - PASS) / scale
    q_hi = kappa + (SMAX - PASS) / scale
    inf = np.inf
    P1, _ = _seg(m, s, -inf, q_lo)                 # S = 100
    P2, E2 = _seg(m, s, q_lo, kappa)               # failing, interior
    P3, E3 = _seg(m, s, kappa, q_hi)               # passing, interior
    P4, _ = _seg(m, s, q_hi, inf)                  # S = 1000
    S_int = lambda P, E: PASS * P + scale * (E - kappa * P)   # E[S 1{segment}] on interior segments
    p_pass = P3 + P4
    if rule == "R2":
        fail_mark = fallback_rate * design_exp * (P1 + P2)
        return 30.0 * p_pass + fail_mark, p_pass
    Af, Bf, Ap, Bp = _pieces(rule)
    e = (Af + Bf * SMIN) * P1 + Af * P2 + Bf * S_int(P2, E2) + Ap * P3 + Bp * S_int(P3, E3) + (Ap + Bp * SMAX) * P4
    return e, p_pass


def draw(n, rng, p: Params, Z=None):
    """Draw one cohort with both potential pathways fully simulated. The order of random draws is fixed,
    so every observation set evaluated on a draw refers to the same simulated students."""
    gpa = rng.standard_normal(n)
    netpre = rng.random(n) < expit(0.85 + 0.4 * gpa)
    major_cs = rng.random(n) < 0.6
    work = rng.random(n) < expit(-0.6 - 0.2 * gpa)
    U = rng.standard_normal(n)
    e = rng.multivariate_normal([0, 0], [[1, p.rho_e], [p.rho_e, 1]], size=n)
    thK = _std(p.load_gpa * gpa + 0.25 * netpre + 0.20 * major_cs + p.load_U * U + 0.8 * e[:, 0])
    thD = _std(p.load_gpa * gpa + 0.15 * netpre + p.load_U * U + 0.8 * e[:, 1])
    impl = _std(0.45 * thD + 0.40 * thK + 0.55 * rng.standard_normal(n))   # stage 1-3 marks (pre-choice)
    # route-specific learning (heterogeneous in baseline competence)
    gK = 1 - p.het * thK
    gD = 1 - p.het * thD
    K1, D1 = thK + p.delta_K * gK, thD + p.delta_KD * gD          # certification route
    K0, D0 = thK + p.delta_DK * gK, thD + p.delta_D * gD          # design route
    # exam construct: service knowledge with an optional design cross-loading
    lam = p.lam_exD
    w_ex = np.array([1 - lam, lam])
    sd_E = np.sqrt(w_ex[0] ** 2 + w_ex[1] ** 2 + 2 * w_ex[0] * w_ex[1] * np.corrcoef(thK, thD)[0, 1])
    E_post = (w_ex[0] * K1 + w_ex[1] * D1) / sd_E
    # measurement error scaled to the variance of the post-learning true score, so that the population
    # reliability of the exam index equals rel_exam exactly
    sd_ex = np.sqrt(E_post.var() * (1 / p.rel_exam - 1))
    mE, sE = E_post.mean(), np.sqrt(E_post.var() + sd_ex ** 2)
    kappa = mE + norm.ppf(1 - p.pass_rate_all) * sE              # pass_rate_all of the cohort would pass
    q = E_post + sd_ex * rng.standard_normal(n)
    S = np.clip(PASS + p.scale_per_sd * (q - kappa), SMIN, SMAX)
    passed = S >= PASS
    sd_r = np.sqrt(D0.var() * (1 / p.rel_design - 1))          # reliability of the design mark = rel_design
    eps_d = rng.standard_normal(n)
    design = np.clip(p.design_mean + p.design_sd * (D0 + sd_r * eps_d), 0, 30)
    # ---- choice: students form beliefs from noisy self-assessments
    selfK = thK + p.overconf + p.self_noise * rng.standard_normal(n)
    selfD = thD + p.self_noise * rng.standard_normal(n)
    bK1 = selfK + p.delta_K * (1 - p.het * selfK)
    bD1 = selfD + p.delta_KD * (1 - p.het * selfD)
    bE = (w_ex[0] * bK1 + w_ex[1] * bD1) / sd_E
    s_belief = np.sqrt(sd_ex ** 2 + p.self_noise ** 2)
    dmean = np.clip(p.design_mean + p.design_sd * (selfD + p.delta_D * (1 - p.het * selfD)), 0, 30)
    E_cert, p_pass_subj = expected_cert(bE, s_belief, kappa, p.scale_per_sd, p.rule, dmean, p.fallback_rate)
    taste = p.choice_scale * rng.logistic(size=n)
    base = (E_cert - dmean + p.v_cred * (1 + p.beta_U * U) * p_pass_subj
            - p.c_work * work + p.c0 + taste)
    block = rng.random(n) < p.p_block
    if Z is None:
        Z = (rng.random(n) < p.p_Z).astype(int) if p.gamma_Z > 0 else np.zeros(n, int)
    A0 = (base > 0) & ~block
    if p.gamma_Z > 0:
        A1 = ((base + p.gamma_Z) > 0) & (~block | p.z_unblocks)
    else:
        A1 = A0.copy()
    A = np.where(Z == 1, A1, A0).astype(int)
    cred1 = passed.astype(float)
    fallback_ok = rng.random(n) < p.fallback_rate
    comp1 = component_cert(S, p.rule, design_fallback=design, fallback_ok=fallback_ok)
    comp0 = design
    # under R2, failing candidates who complete the fallback also receive the design-route learning
    if p.rule == "R2":
        fb = (~passed) & fallback_ok
        K1 = np.where(fb, K1 + p.delta_DK * gK, K1)
        D1 = np.where(fb, D1 + p.delta_D * gD, D1)
    # ---- downstream potential outcomes (shared noise across arms)
    eG = rng.standard_normal(n) * 0.75
    G1 = p.g_K * K1 + p.g_D * D1 + p.g_gpa * gpa + p.g_U * U + eG
    G0 = p.g_K * K0 + p.g_D * D0 + p.g_gpa * gpa + p.g_U * U + eG
    eta0 = p.pl_0 + p.pl_gpa * gpa + p.pl_K * K0 + p.pl_D * D0 + p.pl_U * U
    eta1 = p.pl_0 + p.pl_gpa * gpa + p.pl_K * K1 + p.pl_D * D1 + p.pl_U * U + p.tau_cred * cred1
    pP0, pP1 = expit(eta0), expit(eta1)
    if p.monotone_place:
        pP1 = np.maximum(pP1, pP0)
    V = rng.random(n)
    P1 = (V < pP1).astype(int); P0 = (V < pP0).astype(int)
    tr0 = p.r_K * K0 + p.r_D * D0 + p.r_U * U
    eR = rng.standard_normal(n) * np.std(tr0) * np.sqrt(1 / p.rel_rating - 1)
    R1 = p.r_K * K1 + p.r_D * D1 + p.r_U * U + eR
    R0 = tr0 + eR
    # pre-choice diagnostics (drawn last so earlier draws are unchanged)
    practice = thK + np.sqrt(1 / p.rel_practice - 1) * rng.standard_normal(n)
    diag_D = thD + np.sqrt(1 / p.rel_diag_D - 1) * rng.standard_normal(n)
    out = dict(gpa=gpa, netpre=netpre.astype(int), major_cs=major_cs.astype(int), work=work.astype(int),
               U=U, impl=impl, thK=thK, thD=thD, K1=K1, D1=D1, K0=K0, D0=D0, S=S, passed=passed.astype(int),
               design=design, Z=np.asarray(Z), A=A, A0=A0.astype(int), A1=A1.astype(int), block=block.astype(int),
               comp1=comp1, comp0=comp0, G1=G1, G0=G0, pP1=pP1, pP0=pP0, P1=P1, P0=P0, R1=R1, R0=R0,
               practice=practice, diag_D=diag_D, p_pass_subj=p_pass_subj)
    out["G"] = np.where(A == 1, G1, G0)
    out["P"] = np.where(A == 1, P1, P0)
    out["R"] = np.where(A == 1, R1, R0)
    out["comp"] = np.where(A == 1, comp1, comp0)
    out["D_post"] = np.where(A == 1, D1, D0)
    return out


OBS_SETS = {
    "rec": [],                         # routinely held records only
    "rec_prac": ["practice"],          # + pre-choice practice-exam score
    "rec_asp": ["U"],                  # + aspiration measured without error (survey)
    "rec_asp_prac": ["U", "practice"], # + both
    "rec_diag2": ["practice", "diag_D"],  # + practice score and design diagnostic (no aspiration)
    "oracle": ["U", "thK", "thD"],     # all simulated common causes of route and outcomes
}


def covariates(d, obs="rec"):
    cols = [d["gpa"], d["netpre"], d["major_cs"], d["work"], d["impl"]] + [d[k] for k in OBS_SETS[obs]]
    return np.column_stack(cols).astype(float)


def calibrate_c0(p: Params, target_uptake, n=200_000, seed=1):
    """Choice intercept that yields a target uptake (bisection on a large draw, no encouragement)."""
    lo, hi = -60.0, 60.0
    q = replace(p, gamma_Z=0.0)
    for _ in range(34):
        mid = (lo + hi) / 2
        d = draw(n, np.random.default_rng(seed), replace(q, c0=mid))
        if d["A"].mean() < target_uptake:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
