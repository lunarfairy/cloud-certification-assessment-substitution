"""Estimators for the effect of choosing certification over the design component.

All functions take numpy arrays: y (outcome), a (0/1 treatment = certification route),
X (pre-choice covariates, n x k), and return dicts with estimate, se, and extras.
Standard errors are influence-function or heteroskedasticity-robust (HC1) based.
"""
import numpy as np
from scipy.special import expit
from scipy.stats import norm, t as tdist
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer


class _FlexMap:
    """Cubic B-splines (4 knots) for continuous columns + raw binaries + pairwise products of raw columns."""
    def fit(self, X, y=None):
        self.cont = [j for j in range(X.shape[1]) if len(np.unique(X[:, j])) > 2]
        self.spl = SplineTransformer(n_knots=4, degree=3).fit(X[:, self.cont])
        self.sc = StandardScaler().fit(self._raw(X))
        return self
    def _raw(self, X):
        k = X.shape[1]
        prods = [X[:, i] * X[:, j] for i in range(k) for j in range(i + 1, k)]
        return np.column_stack([self.spl.transform(X[:, self.cont]), X, np.column_stack(prods)])
    def transform(self, X):
        return self.sc.transform(self._raw(X))
    def get_params(self, deep=True):
        return {}
    def set_params(self, **k):
        return self


def _flex_features(X):
    return _FlexMap()


Z95 = norm.ppf(0.975)


def _design(X, a=None):
    cols = [np.ones(len(X)), X] if a is None else [np.ones(len(X)), a, X]
    return np.column_stack(cols)


def ols_hc1(y, D, w=None):
    if w is None:
        w = np.ones(len(y))
    Wd = D * w[:, None]
    XtWX = D.T @ Wd
    beta = np.linalg.solve(XtWX, Wd.T @ y)
    r = y - D @ beta
    n, k = D.shape
    meat = (Wd * r[:, None]).T @ (Wd * r[:, None])
    inv = np.linalg.inv(XtWX)
    V = inv @ meat @ inv * n / (n - k)
    return beta, np.sqrt(np.diag(V)), r


def naive(y, a):
    m1, m0 = y[a == 1].mean(), y[a == 0].mean()
    se = np.sqrt(y[a == 1].var(ddof=1) / (a == 1).sum() + y[a == 0].var(ddof=1) / (a == 0).sum())
    return dict(est=m1 - m0, se=se)


def ols_adjust(y, a, X):
    D = _design(X, a)
    beta, se, r = ols_hc1(y, D)
    n, k = D.shape
    tstat = beta[1] / se[1]
    return dict(est=beta[1], se=se[1], t=tstat, df=n - k)


def propensity(a, X, learner="param", seed=0):
    if learner == "param":
        m = LogisticRegression(C=1e6, max_iter=2000)
    elif learner == "flex":
        m = make_pipeline(_flex_features(X), LogisticRegression(C=1.0, max_iter=3000))
    else:
        m = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, max_leaf_nodes=15,
                                           min_samples_leaf=30, random_state=seed)
    m.fit(X, a)
    return m


def ipw(y, a, X, clip=0.01):
    e = np.clip(propensity(a, X).predict_proba(X)[:, 1], clip, 1 - clip)
    w1, w0 = a / e, (1 - a) / (1 - e)
    mu1 = np.sum(w1 * y) / np.sum(w1); mu0 = np.sum(w0 * y) / np.sum(w0)
    n = len(y)
    psi = w1 * (y - mu1) / np.mean(w1) - w0 * (y - mu0) / np.mean(w0)
    ate = dict(est=mu1 - mu0, se=np.std(psi, ddof=1) / np.sqrt(n))
    # ATT (odds weights on controls)
    wt0 = (1 - a) * e / (1 - e)
    m1 = y[a == 1].mean(); m0 = np.sum(wt0 * y) / np.sum(wt0)
    p1 = a.mean()
    psi_t = (a * (y - m1) - wt0 * (y - m0) / np.mean(wt0) * p1) / p1
    att = dict(est=m1 - m0, se=np.std(psi_t, ddof=1) / np.sqrt(n))
    return ate, att, e


def overlap_weights(y, a, X, e=None):
    if e is None:
        e = propensity(a, X).predict_proba(X)[:, 1]
    w = np.where(a == 1, 1 - e, e)
    D = np.column_stack([np.ones(len(y)), a])
    beta, se, _ = ols_hc1(y, D, w)
    return dict(est=beta[1], se=se[1]), e


def _fit_outcome(y, X, learner, seed):
    if learner == "param":
        return LinearRegression().fit(X, y)
    if learner == "flex":
        return make_pipeline(_flex_features(X), Ridge(alpha=1.0)).fit(X, y)
    return HistGradientBoostingRegressor(max_iter=80, learning_rate=0.1, max_leaf_nodes=15,
                                         min_samples_leaf=30, random_state=seed).fit(X, y)


def _fit_binary(y, X, learner, seed):
    if learner == "param":
        return LogisticRegression(C=1e6, max_iter=2000).fit(X, y)
    if learner == "flex":
        return make_pipeline(_flex_features(X), LogisticRegression(C=1.0, max_iter=3000)).fit(X, y)
    return HistGradientBoostingClassifier(max_iter=80, learning_rate=0.1, max_leaf_nodes=15,
                                          min_samples_leaf=30, random_state=seed).fit(X, y)


def nuisances(y, a, X, learner="param", folds=5, seed=0, binary=False):
    n = len(y)
    fold = np.random.default_rng(seed).permutation(np.arange(n) % folds)
    e = np.zeros(n); m1 = np.zeros(n); m0 = np.zeros(n)
    for k in range(folds):
        tr, te = fold != k, fold == k
        e[te] = propensity(a[tr], X[tr], learner, seed).predict_proba(X[te])[:, 1]
        for arm, store in ((1, m1), (0, m0)):
            idx = tr & (a == arm)
            if binary:
                store[te] = _fit_binary(y[idx], X[idx], learner, seed).predict_proba(X[te])[:, 1]
            else:
                store[te] = _fit_outcome(y[idx], X[idx], learner, seed).predict(X[te])
    return e, m1, m0


def aipw_from(y, a, e, m1, m0, keep=None, clip=0.01):
    e = np.clip(e, clip, 1 - clip)
    if keep is None:
        keep = np.ones(len(y), bool)
    y_, a_, e_, m1_, m0_ = y[keep], a[keep], e[keep], m1[keep], m0[keep]
    nk = keep.sum()
    phi = m1_ - m0_ + a_ * (y_ - m1_) / e_ - (1 - a_) * (y_ - m0_) / (1 - e_)
    ate = dict(est=phi.mean(), se=phi.std(ddof=1) / np.sqrt(nk))
    p1 = a_.mean()
    phit = (a_ * (y_ - m0_) - (1 - a_) * e_ / (1 - e_) * (y_ - m0_)) / p1
    est_t = phit.mean()
    att = dict(est=est_t, se=(phit - a_ * est_t / p1).std(ddof=1) / np.sqrt(nk))
    return ate, att


def aipw(y, a, X, learner="param", folds=5, seed=0, binary=False, clip=0.01, trim=None):
    """Cross-fitted AIPW for ATE and ATT. trim=(lo,hi) applies Crump-style trimming on e."""
    e, m1, m0 = nuisances(y, a, X, learner, folds, seed, binary)
    ec = np.clip(e, clip, 1 - clip)
    keep = np.ones(len(y), bool) if trim is None else (ec >= trim[0]) & (ec <= trim[1])
    ate, att = aipw_from(y, a, e, m1, m0, keep, clip)
    return ate, att, ec, keep


def tsls(y, a, z, X):
    """2SLS of y on a instrumented by z, with covariates; HC1 SE."""
    W = _design(X)
    Zm = np.column_stack([W, z])
    Dm = np.column_stack([W, a])
    # first stage
    g, _, _ = ols_hc1(a, Zm)
    ahat = Zm @ g
    fs_beta, fs_se, _ = ols_hc1(a, Zm)
    F = (fs_beta[-1] / fs_se[-1]) ** 2
    Xh = np.column_stack([W, ahat])
    beta = np.linalg.solve(Xh.T @ Xh, Xh.T @ y)
    r = y - Dm @ beta
    n, k = Dm.shape
    inv = np.linalg.inv(Xh.T @ Xh)
    meat = (Xh * r[:, None]).T @ (Xh * r[:, None])
    V = inv @ meat @ inv * n / (n - k)
    return dict(est=beta[-1], se=np.sqrt(V[-1, -1]), F=F)


def lee_bounds(r, placed, a, w=None):
    """Lee (2009) bounds on the effect on r among always-placed units, assuming
    monotonicity (treatment never reduces placement). Optional weights w (e.g. IPW)."""
    if w is None:
        w = np.ones(len(r))
    p1 = np.sum(w * a * placed) / np.sum(w * a)
    p0 = np.sum(w * (1 - a) * placed) / np.sum(w * (1 - a))
    hi_arm = 1 if p1 >= p0 else 0
    q = (max(p1, p0) - min(p1, p0)) / max(p1, p0)
    sel_t = (a == hi_arm) & (placed == 1)
    sel_c = (a != hi_arm) & (placed == 1)
    rt, wt = r[sel_t], w[sel_t]
    o = np.argsort(rt); rt, wt = rt[o], wt[o]
    cw = np.cumsum(wt) / wt.sum()
    keep_low = cw <= 1 - q + 1e-12           # drop the top q share
    keep_high = cw >= q - 1e-12              # drop the bottom q share
    mean_low = np.sum(rt[keep_low] * wt[keep_low]) / np.sum(wt[keep_low])
    mean_high = np.sum(rt[keep_high] * wt[keep_high]) / np.sum(wt[keep_high])
    mc = np.sum(r[sel_c] * w[sel_c]) / np.sum(w[sel_c])
    sign = 1 if hi_arm == 1 else -1
    lo, hi = (mean_low - mc, mean_high - mc) if sign == 1 else (mc - mean_high, mc - mean_low)
    return dict(lo=lo, hi=hi, q=q, p1=p1, p0=p0)


def evalue_rr(rr):
    rr = np.where(rr < 1, 1 / rr, rr)
    return rr + np.sqrt(rr * (rr - 1))


def evalue_smd(d, se_d):
    """E-value for a standardized mean difference (VanderWeele & Ding approximation RR = exp(0.91 d))."""
    est = evalue_rr(np.exp(0.91 * abs(d)))
    lcl = abs(d) - Z95 * se_d
    ci = 1.0 if lcl <= 0 else evalue_rr(np.exp(0.91 * lcl))
    return float(est), float(ci)


def robustness_value(t, df, q=1.0, alpha=None):
    f = q * abs(t) / np.sqrt(df)
    if alpha is not None:
        fcrit = tdist.ppf(1 - alpha / 2, df - 1) / np.sqrt(df - 1)
        f = f - fcrit
        if f <= 0:
            return 0.0
    return 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)


def partial_r2_benchmarks(y, a, X):
    """Partial R2 of each covariate with treatment (given other X) and with outcome (given a and other X)."""
    out = []
    n = len(y)
    for j in range(X.shape[1]):
        Xo = np.delete(X, j, axis=1)
        # treatment model (linear probability, as in Cinelli & Hazlett)
        Dfull = _design(X); Dred = _design(Xo)
        rf = a - Dfull @ np.linalg.lstsq(Dfull, a, rcond=None)[0]
        rr = a - Dred @ np.linalg.lstsq(Dred, a, rcond=None)[0]
        r2d = 1 - rf @ rf / (rr @ rr)
        Dfull = _design(X, a); Dred = _design(Xo, a)
        rf = y - Dfull @ np.linalg.lstsq(Dfull, y, rcond=None)[0]
        rr = y - Dred @ np.linalg.lstsq(Dred, y, rcond=None)[0]
        r2y = 1 - rf @ rf / (rr @ rr)
        out.append((r2d, r2y))
    return np.array(out)



# ---------------------------------------------------------------- Sensitivity and partial-identification helpers
def ols_classical(y, D):
    """OLS with classical (homoskedastic) standard errors; returns beta, se, residual df."""
    n, k = D.shape
    XtX = D.T @ D
    beta = np.linalg.solve(XtX, D.T @ y)
    r = y - D @ beta
    s2 = r @ r / (n - k)
    return beta, np.sqrt(np.diag(np.linalg.inv(XtX)) * s2), n - k


def _partial_r2(y, D_full, cols):
    """Partial R2 of the columns `cols` of D_full with y, given the remaining columns."""
    red = np.delete(D_full, cols, axis=1)
    rf = y - D_full @ np.linalg.lstsq(D_full, y, rcond=None)[0]
    rr = y - red @ np.linalg.lstsq(red, y, rcond=None)[0]
    return 1 - (rf @ rf) / (rr @ rr)


def sensemakr_bounds(y, a, X, kd=1.0, ky=None):
    """Cinelli & Hazlett (2020) formal benchmark bounds, using each observed covariate in turn as the
    benchmark for a confounder kd times as strong with the treatment and ky times as strong with the
    outcome (ky = kd by default). Returns the OLS estimate, its classical SE and df, the robustness
    values, and for the covariate giving the largest bias: the bias-adjusted estimate and 95% CI."""
    ky = kd if ky is None else ky
    n = len(y)
    D = np.column_stack([np.ones(n), a, X])
    beta, se, df = ols_classical(y, D)
    est, se_ = beta[1], se[1]
    t = est / se_
    f = abs(t) / np.sqrt(df)
    rv = 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
    fq = f - tdist.ppf(0.975, df - 1) / np.sqrt(df - 1)
    rv05 = 0.0 if fq <= 0 else 0.5 * (np.sqrt(fq ** 4 + 4 * fq ** 2) - fq ** 2)
    Dx = np.column_stack([np.ones(n), X])
    best = None
    for j in range(X.shape[1]):
        r2dxj = _partial_r2(a, Dx, [1 + j])                  # covariate j with treatment | other X
        r2yxj = _partial_r2(y, D, [2 + j])                   # covariate j with outcome | a, other X
        r2dz = kd * r2dxj / (1 - r2dxj)
        if r2dz >= 1:
            continue
        r2zxj = kd * r2dxj ** 2 / ((1 - kd * r2dxj) * (1 - r2dxj))
        if r2zxj >= 1:
            continue
        r2yz = min(1.0, ((np.sqrt(ky) + np.sqrt(r2zxj)) / np.sqrt(1 - r2zxj)) ** 2 * (r2yxj / (1 - r2yxj)))
        bias = np.sqrt(r2yz * r2dz / (1 - r2dz)) * se_ * np.sqrt(df)
        adj_se = np.sqrt((1 - r2yz) / (1 - r2dz)) * se_ * np.sqrt(df / (df - 1))
        if best is None or bias > best[0]:
            best = (bias, adj_se, j, r2dxj, r2yxj)
    bias, adj_se, j, r2dxj, r2yxj = best
    adj = est - np.sign(est) * bias
    tc = tdist.ppf(0.975, df - 1)
    return dict(est=est, se=se_, df=df, t=t, rv=rv, rv05=rv05, adj=adj, adj_lo=adj - tc * adj_se,
                adj_hi=adj + tc * adj_se, bench_j=j, bench_r2d=r2dxj, bench_r2y=r2yxj)


def oracle_partial_r2(y, a, X, Z):
    """Partial R2 of the omitted set Z with the treatment (given X) and with the outcome (given a, X)."""
    n = len(y)
    Dd = np.column_stack([np.ones(n), X, Z])
    r2dz = _partial_r2(a.astype(float), Dd, list(range(1 + X.shape[1], Dd.shape[1])))
    Dy = np.column_stack([np.ones(n), a, X, Z])
    r2yz = _partial_r2(y, Dy, list(range(2 + X.shape[1], Dy.shape[1])))
    return r2dz, r2yz


def lee_bounds_exact(r, placed, a, w=None):
    """Lee (2009) trimming bounds with exact fractional trimming of the (weighted) outcome distribution.
    Assumes monotone selection in the direction of the arm with the higher (weighted) observation rate.
    Returns the bounds on the effect among units observed under both arms."""
    w = np.ones(len(r)) if w is None else np.asarray(w, float)
    p1 = np.sum(w * a * placed) / np.sum(w * a)
    p0 = np.sum(w * (1 - a) * placed) / np.sum(w * (1 - a))
    hi_arm = 1 if p1 >= p0 else 0
    q = (max(p1, p0) - min(p1, p0)) / max(p1, p0)
    sel_t = (a == hi_arm) & (placed == 1)
    sel_c = (a != hi_arm) & (placed == 1)
    rt, wt = r[sel_t], w[sel_t]
    o = np.argsort(rt, kind="mergesort"); rt, wt = rt[o], wt[o]
    W = wt.sum(); keep = (1 - q) * W

    def trimmed_mean(vals, wts):
        cw = np.cumsum(wts)
        prev = np.concatenate([[0.0], cw[:-1]])
        frac = np.clip((keep - prev) / wts, 0, 1)                 # fractional weight at the threshold
        ww = wts * frac
        return np.sum(vals * ww) / np.sum(ww)
    m_low = trimmed_mean(rt, wt)                                   # keep the lowest (1-q) mass
    m_high = trimmed_mean(rt[::-1], wt[::-1])                      # keep the highest (1-q) mass
    mc = np.sum(r[sel_c] * w[sel_c]) / np.sum(w[sel_c])
    if hi_arm == 1:
        lo, hi = m_low - mc, m_high - mc
    else:
        lo, hi = mc - m_high, mc - m_low
    return dict(lo=lo, hi=hi, q=q, p1=p1, p0=p0)


def ar_confidence_set(y, a, z, X, grid=np.linspace(-6, 6, 4801), level=0.95):
    """Anderson-Rubin confidence set for the 2SLS coefficient (HC1-robust), by test inversion on a grid.
    Returns (lo, hi, bounded, empty)."""
    n = len(y)
    W = np.column_stack([np.ones(n), X])
    P = lambda v: v - W @ np.linalg.lstsq(W, v, rcond=None)[0]
    yt, at, zt = P(y), P(a.astype(float)), P(z.astype(float))
    zz = zt @ zt
    c = (zt @ yt - grid * (zt @ at)) / zz                          # reduced-form coefficient at each beta
    E = yt[:, None] - grid[None, :] * at[:, None] - c[None, :] * zt[:, None]
    V = (zt[:, None] ** 2 * E ** 2).sum(0) / zz ** 2 * n / (n - W.shape[1] - 1)
    acc = c ** 2 <= norm.ppf(0.5 + level / 2) ** 2 * V
    if not acc.any():
        return np.nan, np.nan, True, True
    lo, hi = grid[acc].min(), grid[acc].max()
    bounded = not (acc[0] or acc[-1])
    return lo, hi, bounded, False
