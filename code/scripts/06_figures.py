"""Regenerate Figures 2-4 (PDF and PNG) from the released result files.

Usage (from the archive root): python code/scripts/06_figures.py results figures
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
FOC, GR, RU, LB = "#1f4e79", "#9a9a9a", "#d08c2a", "#8fb3d9"


def letter(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")


def fig2(res, out):
    s1 = pd.read_csv(os.path.join(res, "study1", "study1_metrics_v2.csv"), index_col=0)
    groups = [("Process and observability", [("eval_create", "Evaluate or create"), ("create", "Create"), ("understand", "Understand"), ("indirect", "Only indirectly observable")]),
              ("Design facets", [(f"facet_A{i}", l) for i, l in enumerate(["Requirements analysis", "Service/pattern selection", "Architecture synthesis",
                                  "Trade-off evaluation", "Cost estimation", "Critique and improvement", "Rationale communication"], 1)]),
              ("Pillars and scope", [("pillar_SEC", "Security pillar"), ("pillar_REL", "Reliability pillar"), ("pillar_PERF", "Performance pillar"),
                                     ("pillar_COST", "Cost pillar"), ("pillar_OPS", "Operational excellence"), ("pillar_SUS", "Sustainability"),
                                     ("proj_core", "Project core"), ("proj_out", "Outside project"), ("vendor_specific", "AWS-specific")])]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.4), gridspec_kw=dict(wspace=1.05))
    for ai, (ax, (ttl, items)) in enumerate(zip(axes, groups)):
        ys = np.arange(len(items))[::-1]
        for y, (k, _) in zip(ys, items):
            r = s1.loc[k]
            ax.hlines(y, 100 * r.run_min, 100 * r.run_max, color=GR, lw=3.2, alpha=.7, zorder=1)
            if k + "_direct" in s1.index:
                ax.plot(100 * s1.loc[k + "_direct", "final"], y, marker="o", mfc="white", mec=FOC, ms=4.5, ls="none", zorder=3)
            ax.plot(100 * r.final, y, marker="o", color=FOC, ms=4.5, ls="none", zorder=4)
            if pd.notna(r.rule):
                ax.plot(100 * r.rule, y, marker="D", color=RU, ms=4, ls="none", zorder=5)
        ax.set_yticks(ys); ax.set_yticklabels([l for _, l in items]); ax.set_xlim(-3, 100); ax.set_ylim(-0.7, len(items) - 0.3)
        ax.set_title(ttl, loc="left"); letter(ax, "abc"[ai])
    h = [Line2D([], [], marker="o", color=FOC, ls="none", label="Adjudicated"), Line2D([], [], color=GR, lw=3.2, alpha=.7, label="Range of 4 single-coder runs"),
         Line2D([], [], marker="D", color=RU, ls="none", label="Deterministic verb rule"),
         Line2D([], [], marker="o", mfc="white", mec=FOC, ls="none", label="Facet, directly observable part")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.supxlabel("Blueprint-weighted share of scored content (%)", y=0.1, fontsize=8)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.9, bottom=0.25)
    for ext in ("pdf", "png"): fig.savefig(os.path.join(out, f"fig2_alignment.{ext}"), dpi=300)


def fig3(res, out):
    gs = pd.read_csv(os.path.join(res, "study2", "grade_sensitivity.csv")); B = gs[gs.spec == "baseline"].set_index("rule").loc[["R1", "R2", "R3", "R4"]]
    x = np.arange(4); rules = list(B.index)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0), gridspec_kw=dict(hspace=0.65, wspace=0.35))
    a = axs[0, 0]; a.bar(x - .18, 100 * B.uptake, .36, color=FOC, label="Uptake"); a.bar(x + .18, 100 * B.uptake_lowD, .36, color=LB, label="Uptake, lowest design quartile")
    a.set_ylabel("Students choosing exam (%)"); a.set_ylim(0, 75); a.set_title("R3 alone draws weak designers in", loc="left"); a.legend(frameon=False, fontsize=6.5)
    a = axs[0, 1]; a.plot(x, B.takers_thK, marker="s", color=FOC, label=r"Service knowledge $\theta_K$"); a.plot(x, B.takers_thD, marker="o", color=RU, label=r"Design competence $\theta_D$")
    a.axhline(0, color=GR, lw=.8); a.set_ylabel("Takers' mean (SD units)"); a.set_ylim(-.3, .9); a.set_title("Takers are selected on knowledge", loc="left"); a.legend(frameon=False, fontsize=6.5)
    a = axs[1, 0]; a.bar(x, 100 * B.band_change_takers, .55, color=FOC, label="Under the rule")
    a.scatter(x, 100 * B.band_change_parallel_takers, marker="_", s=260, color="black", lw=1.6, zorder=3, label="Parallel-form reassessment")
    a.set_ylabel("Takers whose band changes (%)"); a.set_ylim(0, 85); a.set_title("Band changes exceed reassessment noise", loc="left"); a.legend(frameon=False, fontsize=6.5)
    a = axs[1, 1]; a.plot(x, B.rho_total_base_policy, marker="o", color=FOC, label="Baseline competence")
    a.plot(x, B.rho_total_post_policy, marker="o", mfc="white", color=FOC, label="Post-unit competence")
    ref = B.rho_total_base_design.iloc[0]; a.axhline(ref, color="black", ls="--", lw=.9); a.text(3.0, ref + .006, "All complete design", ha="right", va="bottom", fontsize=6.5)
    a.set_ylabel(r"Spearman $\rho$ with $\theta_D$"); a.set_ylim(.62, .9); a.set_title("Every rule weakens the grade's meaning", loc="left"); a.legend(frameon=False, fontsize=6.5, loc="lower right")
    for a, l in zip(axs.flat, "abcd"):
        a.set_xticks(x); a.set_xticklabels(rules); a.set_xlabel("Conversion rule"); letter(a, l)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.93, bottom=0.1)
    for ext in ("pdf", "png"): fig.savefig(os.path.join(out, f"fig3_grades.{ext}"), dpi=300)


def fig4(res, out):
    P = pd.read_csv(os.path.join(res, "study3", "mc_performance.csv")); S = pd.read_csv(os.path.join(res, "study3", "mc_sensitivity.csv"))
    g = lambda c, o: float(P[(P.cell == c) & (P.obs == o) & (P.estimator == "aipw_att")].bias_sd.iloc[0])
    obs = ["rec", "rec_prac", "rec_asp", "rec_asp_prac", "rec_diag2", "oracle"]
    short = dict(zip(obs, ["Records", "+ practice", "+ aspiration", "+ aspiration, practice", "+ practice, diagnostic", "Oracle"]))
    scen = [("mod_good_n2100", "Moderate, good overlap", FOC, "o"), ("mod_limited_n2100", "Moderate, limited overlap", FOC, "s"),
            ("str_good_n2100", "Strong, good overlap", RU, "o"), ("str_limited_n2100", "Strong, limited overlap", RU, "s")]
    mech = ["M_none", "M_choice", "M_comp", "M_out", "M_choice_out", "M_all", "E_null", "E_pos", "H_het", "S_cross", "Sel_weak", "Sel_overconf", "Self_precise", "Self_vague", "Rel_low"]
    lab = dict(zip(mech, ["No aspiration", "Choice only", "Competence only", "Outcomes only", "Choice + outcomes", "All three", "Null effect", "Positive effect",
                          "Strong heterogeneity", "Cross-loadings", "Weak selection", "Overconfidence", "Precise self-knowledge", "Vague self-knowledge", "Unreliable diagnostics"]))
    main = [c for c in S.cell.unique() if c.startswith(("mod_", "str_"))]
    fig = plt.figure(figsize=(7.2, 6.6)); G = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=.75, wspace=.95)
    ax = fig.add_subplot(G[0, 0]); y = np.arange(len(obs))[::-1]
    for j, (c, l, col, mk) in enumerate(scen):
        ax.plot([g(c, o) for o in obs], y + (j - 1.5) * .14, ls="none", marker=mk, color=col, mfc=col if "good" in c else "white", ms=4, label=l)
    ax.axvline(0, color=GR, lw=.8); ax.set_yticks(y); ax.set_yticklabels([short[o] for o in obs]); ax.set_xlabel("Bias of AIPW for the ATT (SD)")
    ax.set_title("Bias depends on what is measured", loc="left"); ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(.3, -.2)); ax.set_xlim(-.05, .33); letter(ax, "a")
    ax = fig.add_subplot(G[0, 1]); y = np.arange(len(mech))[::-1]
    for j, (o, col, mk, l) in enumerate([("rec", FOC, "o", "Records only"), ("rec_asp", LB, "o", "+ aspiration"), ("rec_asp_prac", RU, "D", "+ aspiration, practice")]):
        ax.plot([g(c, o) for c in mech], y + (j - 1) * .22, ls="none", marker=mk, color=col, ms=3.4, label=l)
    ax.axvline(0, color=GR, lw=.8); ax.set_yticks(y); ax.set_yticklabels([lab[c] for c in mech], fontsize=6); ax.set_xlabel("Bias of AIPW for the ATT (SD)")
    ax.set_title("Choice on competence alone biases", loc="left"); ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(.4, -.2)); letter(ax, "b")
    ax = fig.add_subplot(G[1, :]); A = S[S.cell.isin(main + mech)]
    for fam, sel, col, mk in [("Records only", A.obs == "rec", FOC, "o"), ("Records + pre-choice measures", A.obs != "rec", RU, "D")]:
        h = A[sel]; ax.scatter(100 * h.ols_wrong_sig, 100 * h.informal_fragile, color=col, marker=mk, s=13, zorder=3, label=fam + ": informal heuristic flags fragile")
    ax.scatter(100 * A.ols_wrong_sig, 100 * A.survives_k1, facecolors="none", edgecolors="black", s=13, lw=.7, zorder=2, label="All information sets: formal bounds ($k=1$) certify")
    ax.set_xlabel("Replicates with a significant wrong-signed estimate (%)"); ax.set_ylabel("Replicates (%)")
    ax.set_title("Informal heuristic reassures most when estimates are most wrong", loc="left"); ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(.02, .45))
    ax.set_xlim(-4, 104); ax.set_ylim(-4, 104); letter(ax, "c")
    fig.subplots_adjust(left=.2, right=.97, top=.95, bottom=.08)
    for ext in ("pdf", "png"): fig.savefig(os.path.join(out, f"fig4_mc.{ext}"), dpi=300)


if __name__ == "__main__":
    res, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    fig2(res, out); fig3(res, out); fig4(res, out); print("figures written to", out)
