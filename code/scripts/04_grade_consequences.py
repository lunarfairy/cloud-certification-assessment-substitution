"""Study 2: grade and evidence consequences of four conversion rules.

Usage (from code/): python scripts/04_grade_consequences.py <out_dir>
Calibrates the choice intercept to 30% uptake under rule R1, then runs the 36-cell grid
(rule x pass rate x credential value), one-way sensitivity analyses and structural alternatives,
100,000 simulated students each. Writes grade_grid.csv, grade_sensitivity.csv, c0.json.
"""
import sys, os, json
from dataclasses import replace
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from certsub import model as M, grades as G

N = 100_000
RULES = ["R1", "R2", "R3", "R4"]
SPECS = [("baseline", {})] + \
    [("self_noise", {"self_noise": v}) for v in (0.3, 1.0)] + \
    [("overconf", {"overconf": v}) for v in (0.3, 0.6)] + \
    [("rho_e", {"rho_e": v}) for v in (0.2, 0.7)] + \
    [("rel_exam", {"rel_exam": v}) for v in (0.75, 0.92)] + \
    [("rel_design", {"rel_design": v}) for v in (0.55, 0.85)] + \
    [("p_block", {"p_block": v}) for v in (0.0, 0.3)] + \
    [("v_cred", {"v_cred": v}) for v in (0.0, 6.0)] + \
    [("learning", {"delta_K": 0.4, "delta_D": 0.15}), ("learning", {"delta_K": 0.1, "delta_D": 0.5})] + \
    [("cross_loading", {"lam_exD": 0.3}), ("cross_loading", {"lam_exD": 0.5})] + \
    [("cross_learning", {"delta_KD": 0.1, "delta_DK": 0.1}), ("cross_learning", {"delta_KD": 0.2, "delta_DK": 0.2})] + \
    [("other_marks", {"o_K": 0.6, "o_D": 0.0}), ("other_marks", {"o_K": 0.0, "o_D": 0.6}), ("other_marks", {"o_noise": 1.0})] + \
    [("fallback", {"fallback_rate": 0.7}), ("fallback", {"fallback_rate": 0.4})]


def main(out):
    os.makedirs(out, exist_ok=True)
    base = M.Params()
    c0 = round(M.calibrate_c0(base, 0.30, n=N), 3)
    base = replace(base, c0=c0)
    json.dump({"c0": c0}, open(os.path.join(out, "c0.json"), "w"))
    rows = []
    for rule in RULES:
        for pr in (0.3, 0.5, 0.7):
            for v in (0.0, 3.0, 6.0):
                r = G.summarize(replace(base, rule=rule, pass_rate_all=pr, v_cred=v), n=N)
                r.update(rule=rule, pass_rate_all=pr, v_cred=v); rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(out, "grade_grid.csv"), index=False)
    sens = []
    for rule in RULES:
        for name, kw in SPECS:
            r = G.summarize(replace(base, rule=rule, **kw), n=N)
            r.update(rule=rule, spec=name, setting=json.dumps(kw)); sens.append(r)
    pd.DataFrame(sens).to_csv(os.path.join(out, "grade_sensitivity.csv"), index=False)
    # pure grading effect: no learning gain on either route (intercept not recalibrated)
    zl = []
    for rule in RULES:
        r = G.summarize(replace(base, rule=rule, delta_K=0.0, delta_D=0.0), n=N); r.update(rule=rule); zl.append(r)
    pd.DataFrame(zl).to_csv(os.path.join(out, "grade_zero_learning.csv"), index=False)
    print("done", c0)


if __name__ == "__main__":
    main(sys.argv[1])
