"""Study 1, step 3: parse coder outputs, adjudicate, compute agreement and alignment metrics.

Usage: python 03_alignment_analysis.py <data_dir> <out_dir>
<data_dir> must contain saa_c03_items.csv, guide_text.txt, raw_codes.json, raw_adjudication.json.
"""
import json, os, re, sys
import numpy as np
import pandas as pd

DIMS = ["D1", "D2", "D3", "D4", "D5", "D6", "D7"]
VALID = {"D1": set("FCPM"), "D2": set("123456"), "D3": set("012"), "D6": set("012"), "D7": set("012")}
PIL = {"SEC", "REL", "PERF", "COST", "OPS", "SUS", "NONE"}
FAC = {f"A{i}" for i in range(1, 8)} | {"NONE"}
DW = {1: .30, 2: .26, 3: .24, 4: .20}


def parse(text, ids):
    out = {}
    for ln in (text or "").splitlines():
        f = [x.strip() for x in ln.split("|")]
        if len(f) != 8 or f[0] not in ids:
            continue
        d = dict(zip(["item_id"] + DIMS, f))
        d4, d5 = set(d["D4"].split(",")), set(d["D5"].split(","))
        ok = all(d[k] in v for k, v in VALID.items()) and d4 <= PIL and d5 <= FAC \
            and not ("NONE" in d4 and len(d4) > 1) and not ("NONE" in d5 and len(d5) > 1)
        if ok:
            out[f[0]] = d
    return out


def kalpha(data, level="nominal"):
    vals = sorted({v for u in data for v in u}); idx = {v: i for i, v in enumerate(vals)}; K = len(vals)
    o = np.zeros((K, K))
    for u in data:
        m = len(u)
        for i in range(m):
            for j in range(m):
                if i != j:
                    o[idx[u[i]], idx[u[j]]] += 1 / (m - 1)
    n_c = o.sum(1); n = n_c.sum()
    if level == "nominal":
        d = 1 - np.eye(K)
    else:  # ordinal
        d = np.zeros((K, K))
        for a in range(K):
            for b in range(K):
                lo, hi = min(a, b), max(a, b)
                d[a, b] = (n_c[lo:hi + 1].sum() - (n_c[a] + n_c[b]) / 2) ** 2
    De = (np.outer(n_c, n_c) * d).sum() / (n * (n - 1))
    return 1 - ((o * d).sum() / n) / De if De > 0 else np.nan


def same(a, b, d):
    return set(a[d].split(",")) == set(b[d].split(",")) if d in ("D4", "D5") else a[d] == b[d]


def metrics(C, items):
    C = C.merge(items[["item_id", "domain"]], on="item_id")
    for d in ["D2", "D3", "D6", "D7"]:
        C[d] = C[d].astype(int)
    w = C.domain.map(DW) / C.groupby("domain").item_id.transform("count")
    has = lambda col, L: C[col].str.split(",").apply(lambda s: L in s)
    m = {"w_eval_create": (w * (C.D2 >= 5)).sum(), "w_create": (w * (C.D2 == 6)).sum(),
         "w_direct": (w * (C.D3 == 2)).sum(), "w_indirect": (w * (C.D3 == 1)).sum(), "w_notobs": (w * (C.D3 == 0)).sum()}
    for L in [f"A{i}" for i in range(1, 8)]:
        h = has("D5", L); m[f"w_{L}"] = (w * h).sum(); m[f"w_{L}_direct"] = (w * h * (C.D3 == 2)).sum()
    for L in ["SEC", "REL", "PERF", "COST", "OPS", "SUS"]:
        m[f"w_{L}"] = (w * has("D4", L)).sum()
    m.update(w_proj_core=(w * (C.D6 == 2)).sum(), w_proj_opt=(w * (C.D6 == 1)).sum(), w_proj_out=(w * (C.D6 == 0)).sum(),
             w_vendor2=(w * (C.D7 == 2)).sum(), w_vendor0=(w * (C.D7 == 0)).sum())
    return m


def main(data, out):
    items = pd.read_csv(os.path.join(data, "saa_c03_items.csv")); ids = set(items.item_id)
    raw = json.load(open(os.path.join(data, "raw_codes.json")))
    codes = {}
    for x in raw:
        codes.setdefault((x["coder"], x["run"]), {}).update(parse(x["text"], ids))
    A1, B1 = codes[("A", 1)], codes[("B", 1)]
    adj = {}
    for x in json.load(open(os.path.join(data, "raw_adjudication.json"))):
        adj.update(parse(x["text"], ids))
    order = sorted(ids)
    dis = {i: [d for d in DIMS if not same(A1[i], B1[i], d)] for i in order}
    final = {i: {d: (adj[i][d] if d in dis[i] else A1[i][d]) for d in DIMS} for i in order}
    F = items.merge(pd.DataFrame.from_dict(final, orient="index").rename_axis("item_id").reset_index(), on="item_id")
    os.makedirs(out, exist_ok=True); F.to_csv(os.path.join(out, "final_codes.csv"), index=False)
    # agreement
    rows = []
    comps = {"inter A1-B1": (("A", 1), ("B", 1)), "retest A": (("A", 1), ("A", 2)), "retest B": (("B", 1), ("B", 2))}
    for d, lvl in [("D1", "nominal"), ("D2", "ordinal"), ("D3", "ordinal"), ("D6", "ordinal"), ("D7", "ordinal")]:
        for lab, (c1, c2) in comps.items():
            pr = [[codes[c1][i][d], codes[c2][i][d]] for i in order]
            rows.append((d, lab, kalpha(pr, lvl), np.mean([a == b for a, b in pr])))
    for d, labs in [("D4", ["SEC", "REL", "PERF", "COST", "OPS", "SUS"]), ("D5", [f"A{i}" for i in range(1, 8)])]:
        for L in labs:
            for lab, (c1, c2) in comps.items():
                pr = [[int(L in codes[c1][i][d].split(",")), int(L in codes[c2][i][d].split(","))] for i in order]
                al = kalpha(pr) if len({v for u in pr for v in u}) > 1 else np.nan
                rows.append((f"{d}:{L}", lab, al, np.mean([a == b for a, b in pr])))
    pd.DataFrame(rows, columns=["dim", "comparison", "alpha", "pct_agree"]).to_csv(os.path.join(out, "agreement.csv"), index=False)
    srcs = {"final": F[["item_id"] + DIMS]}
    for k, v in {"coderA": ("A", 1), "coderB": ("B", 1), "coderA_rep": ("A", 2), "coderB_rep": ("B", 2)}.items():
        srcs[k] = pd.DataFrame.from_dict(codes[v], orient="index").reset_index(drop=True)
    M = pd.DataFrame({k: metrics(v, items) for k, v in srcs.items()})
    M.to_csv(os.path.join(out, "audit_metrics.csv"))
    # lexical checks
    T = open(os.path.join(data, "guide_text.txt"), encoding="utf-8").read()
    stems = ["sustainab", "justif", "explain", "communicat", "present", "defend", "rationale", "review"]
    lex = {kw: len(re.findall(kw, T, flags=re.IGNORECASE)) for kw in stems}       # case-insensitive, full text
    lex["statements_with_review"] = int(items.text.str.contains("review", case=False).sum())
    lex["n_disputed"] = sum(1 for v in dis.values() if v)
    json.dump(lex, open(os.path.join(out, "lexical_checks.json"), "w"), indent=1)
    print(M.round(3).loc[["w_eval_create", "w_indirect", "w_A2", "w_A5", "w_A7", "w_SUS", "w_proj_core", "w_vendor2"]])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
