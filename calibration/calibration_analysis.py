"""
Personalized Machine Learning for Driver Cognitive
Distraction Detection

Authors: Achala Aponso, Craig Speelman,
         Michael N. Johnstone
Institution: Edith Cowan University,
             Joondalup, WA, Australia
Contact: aaponso@our.ecu.edu.au

Dataset: https://doi.org/10.5281/zenodo.20233645
Code: https://github.com/achalac/
      driver-distraction-calibration

License: CC BY-NC 4.0

CALIBRATION ANALYSIS

Produces the calibration tables, statistics and figures from the
experiment results and the drivers' physiological profiles.

Inputs:
  <project_root>/calibration_results/calibration_results.csv
  <project_root>/SHAP_RESULTS/analysis/Table2_participant_clusters.csv

Outputs:
  <project_root>/calibration_results/analysis/
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ----------------------------
# Settings
# ----------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "calibration_results", "calibration_results.csv")
CLUSTERS = os.path.join(ROOT, "SHAP_RESULTS", "analysis", "Table2_participant_clusters.csv")
OUT = os.path.join(ROOT, "calibration_results", "analysis")

LOW_DATA = [1, 15, 37, 43]       # fewer than 100 windows in a condition
PROFILE_EXCLUDE = [13]           # profile derived without HR
METRICS = ["balanced_accuracy", "mcc", "f1"]

# metric: (mean threshold, lower CI bound, type)
RULES = {
    "f1": (0.85, 0.80, "Pre-specified"),
    "balanced_accuracy": (0.85, 0.80, "Secondary"),
    "mcc": (0.70, 0.60, "Secondary"),
}

# mean F1 from the earlier calibration analysis
EARLIER_F1 = {5: 0.848, 10: 0.875, 20: 0.874, 40: 0.915, 70: 0.913}

PROFILE_NAME = {0: "A", 1: "B", 2: "C"}


# ----------------------------
# Helpers
# ----------------------------
def boot(x, rng, B=10000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(t):
    return f"{t[0]:.3f} ({t[1]:.3f}, {t[2]:.3f})"


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def minutes_per_state(g):
    return ((g.n_cal_normal + g.n_cal_load) / 2 * 5 / 60).mean()


# ----------------------------
# Tables
# ----------------------------
def calibration_tables(s, rng):
    table1, viab = [], {}
    for name, d in [("all", s), ("adequate", s[~s.participant_id.isin(LOW_DATA)])]:
        viab[name] = {}
        for pct, g in d.groupby("fraction_pct"):
            r = {m: boot(g[m], rng) for m in METRICS}
            mins = minutes_per_state(g)
            if name == "all":
                table1.append({
                    "Calibration (% of pool)": pct,
                    "Minutes per state": round(mins, 1),
                    "Balanced accuracy": fmt(r["balanced_accuracy"]),
                    "MCC": fmt(r["mcc"]),
                    "F1": fmt(r["f1"]),
                    "F1 median": round(g.f1.median(), 3),
                    "Drivers with F1 >= 0.90": f"{(g.f1 >= 0.90).mean():.0%}",
                    "Drivers with F1 < 0.50": f"{(g.f1 < 0.50).mean():.0%}",
                })
            for m, (mu, lo, _) in RULES.items():
                if m not in viab[name] and r[m][0] > mu and r[m][1] > lo:
                    viab[name][m] = f"{pct}% ({mins:.1f} min per state)"

    n_all = s.participant_id.nunique()
    n_adq = s[~s.participant_id.isin(LOW_DATA)].participant_id.nunique()
    table2 = pd.DataFrame([{
        "Metric": m,
        "Criterion": f"mean > {mu}, lower CI > {lo}",
        "Type": kind,
        f"All drivers (N = {n_all})": viab["all"].get(m, "Not reached"),
        f"Adequate data (N = {n_adq})": viab["adequate"].get(m, "Not reached"),
    } for m, (mu, lo, kind) in RULES.items()])
    return pd.DataFrame(table1), table2


def comparison_table(s):
    means = s.groupby("fraction_pct").f1.mean()
    n = s.participant_id.nunique()
    return pd.DataFrame([{
        "Calibration (%)": k,
        "Earlier analysis, N = 50": v,
        f"This study, N = {n}": round(means[k], 3),
        "Difference": round(means[k] - v, 3),
    } for k, v in EARLIER_F1.items()])


def profile_analysis(s, clusters):
    p = s[~s.participant_id.isin(PROFILE_EXCLUDE)].merge(clusters, on="participant_id")
    p["profile"] = p.cluster.map(PROFILE_NAME)

    rows, raw = [], {"balanced_accuracy": [], "f1": []}
    for pct in sorted(p.fraction_pct.unique()):
        g = p[p.fraction_pct == pct]
        row = {"Calibration (%)": pct}
        for m in ["balanced_accuracy", "f1"]:
            means = g.groupby("profile")[m].mean()
            H, pv = stats.kruskal(*[x[m].values for _, x in g.groupby("profile")])
            mw = stats.mannwhitneyu(g[g.profile == "B"][m], g[g.profile != "B"][m]).pvalue
            raw[m].append(pv)
            row[f"{m} A / B / C"] = " / ".join(f"{means[k]:.3f}" for k in "ABC")
            row[f"{m} H"] = round(H, 2)
            row[f"{m} p_raw"] = pv
            row[f"{m} MWU B vs A+C (unadjusted)"] = mw
        rows.append(row)

    t = pd.DataFrame(rows)
    for m in raw:
        t[f"{m} p (Holm)"] = holm(raw[m]).round(3)
    return p, t


# ----------------------------
# Robustness and attribution
# ----------------------------
def robustness_and_attribution(p, clusters):
    lines = [f"Profile analyses: N = {p.participant_id.nunique()} (participant 13 excluded)"]

    full = p[p.fraction_pct == 100]
    lines.append("Low-data drivers per profile: " + ", ".join(
        f"{k}={int(full[full.profile == k].participant_id.isin(LOW_DATA).sum())}" for k in "ABC"))

    w = full.copy()
    w["windows"] = w[["n_cal_normal", "n_cal_load"]].min(axis=1) / 0.7
    H, pv = stats.kruskal(*[g.windows for _, g in w.groupby("profile")])
    lines.append(f"Usable windows by profile: Kruskal-Wallis H = {H:.2f}, p = {pv:.3f}")

    q = p[~p.participant_id.isin(LOW_DATA)]
    for m in ["balanced_accuracy", "f1"]:
        kw = [stats.kruskal(*[x[m] for _, x in g.groupby("profile")]).pvalue
              for _, g in q.groupby("fraction_pct")]
        mw = [stats.mannwhitneyu(g[g.profile == "B"][m], g[g.profile != "B"][m]).pvalue
              for _, g in q.groupby("fraction_pct")]
        lines.append(f"Without low-data drivers (N = {q.participant_id.nunique()}), {m}: "
                     f"max Kruskal-Wallis p = {max(kw):.4f}, max Mann-Whitney p = {max(mw):.4f}")

    c = clusters[~clusters.participant_id.isin(PROFILE_EXCLUDE)].copy()
    c["profile"] = c.cluster.map(PROFILE_NAME)
    lines.append("Mean EEG attribution by profile: " + ", ".join(
        f"{k}={c[c.profile == k].EEG_prop.mean():.3f}" for k in "ABC"))

    b = c[c.profile == "B"]
    per_ch = ((b.EEG_prop / 14 > b.GSR_prop) & (b.EEG_prop / 14 > b.HR_prop)).sum()
    lines.append(f"Profile B drivers with per-channel EEG attribution above GSR and HR: "
                 f"{per_ch} of {len(b)}")

    ba = p.pivot_table(index="participant_id", columns="fraction_pct", values="balanced_accuracy")
    ba = ba.join(c.set_index("participant_id")[["EEG_prop", "profile"]])
    for pct in (5, 100):
        r = stats.spearmanr(ba.EEG_prop, ba[pct])
        lines.append(f"Spearman EEG share vs balanced accuracy at {pct}%: "
                     f"rho = {r.statistic:.2f}, p = {r.pvalue:.4f}")

    # balanced accuracy at 5% adjusted for balanced accuracy at 100%
    y, x = ba[5].values, ba[100].values
    res = y - np.polyval(np.polyfit(x, y, 1), x)
    grp = {k: res[(ba.profile == k).values] for k in "ABC"}
    H, pv = stats.kruskal(*grp.values())
    lines.append(f"Balanced accuracy at 5% adjusted for 100%, by profile: H = {H:.2f}, "
                 f"p = {pv:.3f}; mean residuals " +
                 ", ".join(f"{k}={v.mean():+.3f}" for k, v in grp.items()))
    return "\n".join(lines)


# ----------------------------
# Figures
# ----------------------------
def fig1(path):
    fig, ax = plt.subplots(figsize=(7.16, 2.7), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 40)
    ax.axis("off")

    def box(x, y, w, h, fc, txt, fs=7.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    fc=fc, ec="#333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)

    for yy, lab in [(33, "Normal recording"), (24, "Load recording")]:
        ax.text(1, yy + 3, lab, fontsize=7.5, va="center", weight="bold")
        box(19, yy, 49, 6, "#cfe2f3", "Calibration pool (first 70%)")
        box(69, yy, 22, 6, "#e6e6e6", "Test set (last 30%)")

    ax.annotate("", xy=(92, 20.5), xytext=(19, 20.5), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(55, 18.3, "time within each session", fontsize=6.5, ha="center", style="italic")
    ax.text(1, 10, "Calibration set\n(fraction α of pool)", fontsize=7.5, va="center", weight="bold")
    box(19, 7, 15, 6, "#d9ead3", "fit (80%)", 7)
    box(35, 7, 5, 6, "#fce5cd", "val", 6.5)
    ax.text(42, 10, "α ∈ {5, 10, 20, 40, 70, 100}% of pool, earliest first;\n"
                    "scaler fitted on calibration set only", fontsize=6.5, va="center")
    box(19, -0.3, 21, 5, "#fff2cc", "Personalized MLP", 7)
    box(69, -0.3, 22, 5, "#e6e6e6", "Evaluate on fixed test set", 7)
    ax.annotate("", xy=(29, 4.9), xytext=(29, 6.8), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("", xy=(69, 2.2), xytext=(40.4, 2.2), arrowprops=dict(arrowstyle="->", lw=0.8))

    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig2_fig3(s, out):
    rng = np.random.default_rng(42)
    fr = sorted(s.fraction_pct.unique())

    # Fig 2: mean curves with bootstrap CIs
    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    for m, col, lab in [("balanced_accuracy", "#1f77b4", "Balanced accuracy"),
                        ("f1", "#d62728", "F1-score (Load)")]:
        r = np.array([boot(s[s.fraction_pct == p][m], rng) for p in fr])
        ax.plot(fr, r[:, 0], "o-", color=col, lw=1.5, ms=3.5, label=lab)
        ax.fill_between(fr, r[:, 1], r[:, 2], color=col, alpha=.15)
    ax.axhline(0.85, ls="--", lw=0.8, color="k")
    ax.text(5.2, 0.855, "0.85", fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xticks(fr)
    ax.set_xticklabels(fr)
    ax.set_ylim(0.6, 1.0)
    ax.set_xlabel("Calibration data (% of pool, log scale)")
    ax.set_ylabel("Score (mean, 95% bootstrap CI)")
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    ax.grid(alpha=.3)
    sec = ax.secondary_xaxis("top")
    mins = [minutes_per_state(g) for _, g in s.groupby("fraction_pct")]
    sec.set_xticks(fr)
    sec.set_xticklabels([f"{v:.1f}" for v in mins], fontsize=6.5)
    sec.set_xlabel("Minutes per state", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "Fig2_calibration_curves.png"), dpi=300)
    plt.close(fig)

    # Fig 3: F1 of each driver
    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    for i, p in enumerate(fr):
        y = s[s.fraction_pct == p].f1.values
        ax.scatter(rng.normal(i, 0.07, len(y)), y, s=6, alpha=.55, color="#d62728", lw=0)
        ax.plot([i - .25, i + .25], [np.median(y)] * 2, color="k", lw=1.2)
        ax.plot([i - .25, i + .25], [y.mean()] * 2, color="#1f77b4", lw=1.2, ls="--")
    ax.axhline(0.5, lw=0.6, color="grey", ls=":")
    ax.set_xticks(range(len(fr)))
    ax.set_xticklabels(fr)
    ax.set_xlabel("Calibration data (% of pool)")
    ax.set_ylabel("F1-score per driver")
    ax.plot([], [], color="k", label="Median")
    ax.plot([], [], color="#1f77b4", ls="--", label="Mean")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "Fig3_driver_distribution.png"), dpi=300)
    plt.close(fig)


def fig4(p, out):
    rng = np.random.default_rng(42)
    fr = sorted(p.fraction_pct.unique())
    cols = {"A": "#2ca02c", "B": "#1f77b4", "C": "#ff7f0e"}
    names = {"A": "A: mixed/HR-influenced", "B": "B: EEG-dominant", "C": "C: GSR-influenced"}

    fig, axs = plt.subplots(2, 1, figsize=(3.5, 4.6), dpi=300, sharex=True)
    for ax, (m, lab) in zip(axs, [("balanced_accuracy", "Balanced accuracy"),
                                  ("f1", "F1-score (Load)")]):
        for k in "ABC":
            g = p[p.profile == k]
            r = np.array([boot(g[g.fraction_pct == q][m], rng) for q in fr])
            ax.plot(fr, r[:, 0], "o-", color=cols[k], lw=1.4, ms=3,
                    label=f"{names[k]} (n = {g.participant_id.nunique()})")
            ax.fill_between(fr, r[:, 1], r[:, 2], color=cols[k], alpha=.12)
        ax.axhline(0.85, ls="--", lw=0.8, color="k")
        ax.set_xscale("log")
        ax.set_xticks(fr)
        ax.set_xticklabels(fr)
        ax.set_ylim(0.5, 1.02)
        ax.grid(alpha=.3)
        ax.set_ylabel(lab)
    axs[1].set_xlabel("Calibration data (% of pool, log scale)")
    axs[1].legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "Fig4_profile_curves.png"), dpi=300)
    plt.close(fig)


# ----------------------------
# MAIN
# ----------------------------
def main():
    os.makedirs(OUT, exist_ok=True)

    s = pd.read_csv(RESULTS)
    s = s[s.condition == "scratch"].drop_duplicates(["participant_id", "fraction_pct"], keep="last")
    clusters = pd.read_csv(CLUSTERS)[["participant_id", "EEG_prop", "GSR_prop", "HR_prop", "cluster"]]
    rng = np.random.default_rng(42)

    t1, t2 = calibration_tables(s, rng)
    t3 = comparison_table(s)
    p, t4 = profile_analysis(s, clusters)
    txt = robustness_and_attribution(p, clusters)

    tables = [("Table1_calibration", t1), ("Table2_viability", t2),
              ("Table3_vs_earlier", t3), ("Table4_profiles", t4)]
    for name, t in tables:
        t.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    with open(os.path.join(OUT, "robustness_statistics.txt"), "w") as f:
        f.write(txt)
    with pd.ExcelWriter(os.path.join(OUT, "CALIBRATION_RESULTS.xlsx")) as xw:
        for name, t in tables:
            t.to_excel(xw, sheet_name=name.split("_")[0], index=False)

    fig1(os.path.join(OUT, "Fig1_protocol.png"))
    fig2_fig3(s, OUT)
    fig4(p, OUT)

    pd.set_option("display.width", 220)
    for name, t in tables:
        print(f"\n=== {name} ===\n{t.to_string(index=False)}")
    print("\n=== Robustness and attribution ===\n" + txt)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
