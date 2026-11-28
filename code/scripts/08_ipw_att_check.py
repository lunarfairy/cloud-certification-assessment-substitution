"""Check that the IPW-ATT bias under the oracle covariate set comes from propensity misspecification.
Usage: python scripts/08_ipw_att_check.py <outdir>"""
import json, os, sys
import numpy as np
from certsub import model as M, estimators as E

def main(out, reps=40, n=2100):
    p = M.Params(c0=-2.689)
    res = {}
    for learner in ("param", "flex"):
        b = []
        for r in range(reps):
            d = M.draw(n, np.random.default_rng(1000 + r), p)
            X = M.covariates(d, "oracle"); a = d["A"]; y = d["G"]
            e = np.clip(E.propensity(a, X, learner).predict_proba(X)[:, 1], 0.01, 0.99)
            w0 = (1 - a) * e / (1 - e)
            b.append(y[a == 1].mean() - np.sum(w0 * y) / np.sum(w0) - (d["G1"] - d["G0"])[a == 1].mean())
        res[learner] = float(np.mean(b))
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "ipw_att_propensity_check.json"), "w"), indent=1)
    print(res)

if __name__ == "__main__":
    main(sys.argv[1])
