"""Study 1, robustness of the audit: single-run ranges, alternative weights and a deterministic verb-rule coder.

Usage (from code/): python scripts/07_robustness_coding.py <data_dir> <study1_results_dir>
Reads saa_c03_items.csv, raw_codes.json (data_dir) and final_codes.csv (results dir, from script 03);
writes rule_codes.csv, study1_metrics_v2.csv and rule_agreement.json.
"""
import json, os, re, sys, importlib.util
import numpy as np, pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s03", os.path.join(here, "03_alignment_analysis.py"))
s03 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s03)

CREATE = {"Designing", "Developing", "Creating", "Building"}
SELECT = {"Determining", "Selecting", "Choosing", "Identifying", "Aligning", "Recommending"}
APPLY = {"Configuring", "Implementing", "Integrating", "Using", "Applying", "Managing", "Securing", "Migrating",
         "Transforming", "Decoupling", "Rotating", "Encrypting"}
CRIT = re.compile(r"\b(meet|requirement|requirements|based on|appropriate|when to|needs|demands|compliance|business|cost|optimi|future|strateg)")
DW = {1: .30, 2: .26, 3: .24, 4: .20}


def rule_code(kind, text):
    """(cognitive process D2, observability D3) from the leading verb, following the codebook's verb rules."""
    if kind == "K":
        return 2, 2
    v = text.split()[0]
    if v in CREATE:
        return 6, 1
    if v == "Reviewing":
        return 5, 1
    if v == "Comparing":
        return 4, 2
    if v in SELECT:
        return (5 if CRIT.search(text) else 3), 2
    return 3, 1          # apply-type and all remaining verbs


def weights(items):
    w_dom = items.domain.map(DW) / items.groupby("domain").item_id.transform("count")
    ntask = items.groupby("domain").task.transform("nunique")
    w_task = items.domain.map(DW) / ntask / items.groupby("task").item_id.transform("count")
    return pd.DataFrame({"item_id": items.item_id, "w_dom": w_dom, "w_task": w_task, "w_unw": 1 / len(items)})


def metr(C, W, wcol):
    C = C.merge(W, on="item_id"); w = C[wcol]
    for d in ["D2", "D3", "D6", "D7"]:
        C[d] = C[d].astype(int)
    has = lambda col, L: C[col].astype(str).str.split(",").apply(lambda s: L in s)
    m = {"eval_create": (w * (C.D2 >= 5)).sum(), "create": (w * (C.D2 == 6)).sum(), "understand": (w * (C.D2 == 2)).sum(),
         "indirect": (w * (C.D3 < 2)).sum(), "proj_core": (w * (C.D6 == 2)).sum(), "proj_opt": (w * (C.D6 == 1)).sum(),
         "proj_out": (w * (C.D6 == 0)).sum(), "vendor_specific": (w * (C.D7 == 2)).sum()}
    for L in [f"A{i}" for i in range(1, 8)]:
        h = has("D5", L); m[f"facet_{L}"] = (w * h).sum(); m[f"facet_{L}_direct"] = (w * h * (C.D3 == 2)).sum()
    for L in ["SEC", "REL", "PERF", "COST", "OPS", "SUS"]:
        m[f"pillar_{L}"] = (w * has("D4", L)).sum()
    return m


def main(data, res):
    items = pd.read_csv(os.path.join(data, "saa_c03_items.csv")); ids = set(items.item_id)
    F = pd.read_csv(os.path.join(res, "final_codes.csv"), dtype=str)
    W = weights(items)
    raw = json.load(open(os.path.join(data, "raw_codes.json")))
    runs = {}
    for x in raw:
        runs.setdefault((x["coder"], x["run"]), {}).update(s03.parse(x["text"], ids))
    rc = [rule_code(k, t) for k, t in zip(items.kind, items.text)]
    R = items[["item_id"]].copy(); R["R2"] = [a for a, _ in rc]; R["R3"] = [b for _, b in rc]
    R.to_csv(os.path.join(res, "rule_codes.csv"), index=False)
    fin = metr(F, W, "w_dom")
    rows = {k: {"final": v} for k, v in fin.items()}
    for key, codes in runs.items():
        C = pd.DataFrame.from_dict(codes, orient="index").reset_index(drop=True)
        for k, v in metr(C, W, "w_dom").items():
            rows[k].setdefault("runs", []).append(v)
    for k, v in metr(F, W, "w_unw").items():
        rows[k]["unweighted"] = v
    for k, v in metr(F, W, "w_task").items():
        rows[k]["task"] = v
    FR = F.drop(columns=["D2", "D3"]).merge(R, on="item_id").rename(columns={"R2": "D2", "R3": "D3"})
    rule = metr(FR, W, "w_dom")
    out = pd.DataFrame({k: dict(final=r["final"], run_min=min(r["runs"]), run_max=max(r["runs"]),
                                rule=(rule[k] if k in ("eval_create", "create", "understand", "indirect") else np.nan),
                                unweighted=r["unweighted"], task=r["task"]) for k, r in rows.items()}).T
    out.to_csv(os.path.join(res, "study1_metrics_v2.csv"))
    M = F.merge(R, on="item_id")
    d2, r2 = M.D2.astype(int), M.R2; d3, r3 = (M.D3.astype(int) == 2).astype(int), (M.R3 == 2).astype(int)
    agree = dict(alpha_D2=s03.kalpha([[a, b] for a, b in zip(d2, r2)], "ordinal"),
                 alpha_D3=s03.kalpha([[a, b] for a, b in zip(M.D3.astype(int), M.R3)], "ordinal"),
                 pct_agree_D3=float((d3 == r3).mean()), n_disagree_D3=int((d3 != r3).sum()),
                 n_model_indirect_rule_direct=int(((d3 == 0) & (r3 == 1)).sum()))
    json.dump(agree, open(os.path.join(res, "rule_agreement.json"), "w"), indent=1)
    print(out.round(3)); print(agree)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
