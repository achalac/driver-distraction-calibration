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

CALIBRATION ANALYSIS, EXTENDED

  A. Reproduction check: models on all 16 channels against the
     published calibration results.
  B. Adaptive calibration: each driver's calibration stops at the first
     amount whose VALIDATION balanced accuracy reaches a target, so the
     rule uses only data a deployed system would have. Test performance
     and calibration time are compared with fixed schedules.
  C. Skin conductance and heart rate only (no EEG): performance by
     calibration amount and by physiological profile.

Inputs:
  <project_root>/calibration_results/calibration_results_extended.csv
  <project_root>/SHAP_RESULTS/analysis/Table2_participant_clusters.csv

Outputs:
  <project_root>/calibration_results/analysis_extended/
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "calibration_results", "calibration_results_extended.csv")
CLUSTERS = os.path.join(ROOT, "SHAP_RESULTS", "analysis", "Table2_participant_clusters.csv")
OUT = os.path.join(ROOT, "calibration_results", "analysis_extended")

PROFILE_EXCLUDE = [13]
PROFILE_NAME = {0: "A", 1: "B", 2: "C"}
FRACTIONS = [5, 10, 20, 40, 70, 100]

# published values (all 16 channels, N = 50)
PUBLISHED = {
    ("balanced_accuracy", 5): 0.837, ("balanced_accuracy", 100): 0.973,
    ("mcc", 5): 0.674, ("mcc", 100): 0.929,
    ("f1", 40): 0.900,
}

TARGETS = [0.85, 0.90, 0.95]      # validation balanced accuracy targets
MAIN_TARGET = 0.90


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


def minutes(g):
    return (g.n_cal_normal + g.n_cal_load) / 2 * 5 / 60


# ----------------------------
# A. Reproduction check
# ----------------------------
def reproduction_check(a):
    lines = ["A. REPRODUCTION CHECK (all 16 channels)"]
    ok = True
    for (m, pct), pub in PUBLISHED.items():
        v = a[a.fraction_pct == pct][m].mean()
        match = abs(round(v, 3) - pub) <= 0.001
        ok &= match
        lines.append(f"  {m} at {pct}%: this run {v:.3f}, published {pub:.3f}  "
                     f"{'MATCH' if match else 'DIFFERENT'}")
    lines.append("  RESULT: " + ("reproduces the published results." if ok else
                 "does NOT exactly reproduce the published results; report before using."))
    return "\n".join(lines), ok


# ----------------------------
# B. Adaptive calibration
# ----------------------------
def adaptive_schedule(a, target):
    rows = []
    for pid, g in a.groupby("participant_id"):
        g = g.set_index("fraction_pct").sort_index()
        stop = 100
        for pct in FRACTIONS:
            if g.loc[pct, "val_balanced_accuracy"] >= target:
                stop = pct
                break
        r = g.loc[stop]
        rows.append({"participant_id": pid, "stop_pct": stop,
                     "minutes_per_state": float(minutes(r)),
                     "balanced_accuracy": r.balanced_accuracy, "f1": r.f1, "mcc": r.mcc})
    return pd.DataFrame(rows)


def adaptive_analysis(a, rng):
    summary, detail = [], {}
    for target in TARGETS:
        s = adaptive_schedule(a, target)
        detail[target] = s
        summary.append({
            "Schedule": f"Adaptive, validation balanced accuracy >= {target:.2f}",
            "Mean minutes per state": round(s.minutes_per_state.mean(), 1),
            "Median minutes per state": round(s.minutes_per_state.median(), 1),
            "Balanced accuracy": fmt(boot(s.balanced_accuracy, rng)),
            "F1": fmt(boot(s.f1, rng)),
            "MCC": fmt(boot(s.mcc, rng)),
            "Drivers with test balanced accuracy < 0.80": f"{(s.balanced_accuracy < 0.80).mean():.0%}",
        })
    for pct in FRACTIONS:
        g = a[a.fraction_pct == pct]
        summary.append({
            "Schedule": f"Fixed, {pct}% of pool",
            "Mean minutes per state": round(minutes(g).mean(), 1),
            "Median minutes per state": round(minutes(g).median(), 1),
            "Balanced accuracy": fmt(boot(g.balanced_accuracy, rng)),
            "F1": fmt(boot(g.f1, rng)),
            "MCC": fmt(boot(g.mcc, rng)),
            "Drivers with test balanced accuracy < 0.80": f"{(g.balanced_accuracy < 0.80).mean():.0%}",
        })
    t = pd.DataFrame(summary)

    s = detail[MAIN_TARGET]
    stops = s.stop_pct.value_counts().reindex(FRACTIONS, fill_value=0)
    lines = [f"B. ADAPTIVE CALIBRATION (main rule: validation balanced accuracy >= {MAIN_TARGET})",
             "  Drivers stopping at each amount: " +
             ", ".join(f"{k}%: {v}" for k, v in stops.items())]

    # fixed schedule with the closest mean calibration time
    fixed = {pct: minutes(a[a.fraction_pct == pct]).mean() for pct in FRACTIONS}
    near = min(fixed, key=lambda k: abs(fixed[k] - s.minutes_per_state.mean()))
    g = a[a.fraction_pct == near].set_index("participant_id").loc[s.participant_id]
    w = stats.wilcoxon(s.balanced_accuracy.values, g.balanced_accuracy.values)
    lines.append(f"  Adaptive mean {s.minutes_per_state.mean():.1f} min per state vs fixed {near}% "
                 f"({fixed[near]:.1f} min): balanced accuracy {s.balanced_accuracy.mean():.3f} vs "
                 f"{g.balanced_accuracy.mean():.3f}, Wilcoxon p = {w.pvalue:.4f}")

    # time needed by a fixed schedule to match the adaptive schedule's accuracy
    match = [p for p in FRACTIONS
             if a[a.fraction_pct == p].balanced_accuracy.mean() >= s.balanced_accuracy.mean()]
    if match:
        p = match[0]
        saved = 1 - s.minutes_per_state.mean() / fixed[p]
        lines.append(f"  Smallest fixed schedule with at least the adaptive mean balanced accuracy: "
                     f"{p}% ({fixed[p]:.1f} min per state); adaptive saves {saved:.0%} of calibration time")
    else:
        lines.append("  No fixed schedule reaches the adaptive mean balanced accuracy.")
    return t, s, "\n".join(lines)


# ----------------------------
# C. Skin conductance and heart rate only
# ----------------------------
def gsr_hr_analysis(d, clusters, rng):
    a = d[d.feature_set == "all16"].set_index(["participant_id", "fraction_pct"])
    g = d[d.feature_set == "gsr_hr"].set_index(["participant_id", "fraction_pct"])
    both = a.join(g, lsuffix="_all", rsuffix="_gh", how="inner").reset_index()

    rows, praw = [], []
    for pct in FRACTIONS:
        x = both[both.fraction_pct == pct]
        p = stats.wilcoxon(x.balanced_accuracy_all, x.balanced_accuracy_gh).pvalue
        praw.append(p)
        rows.append({"Calibration (%)": pct,
                     "Minutes per state": round(minutes(a.xs(pct, level=1)).mean(), 1),
                     "All 16: balanced accuracy": fmt(boot(x.balanced_accuracy_all, rng)),
                     "GSR+HR: balanced accuracy": fmt(boot(x.balanced_accuracy_gh, rng)),
                     "GSR+HR: F1": fmt(boot(x.f1_gh, rng)),
                     "GSR+HR: MCC": fmt(boot(x.mcc_gh, rng)),
                     "Wilcoxon p (raw)": p})
    t1 = pd.DataFrame(rows)
    t1["Wilcoxon p (Holm)"] = holm(praw).round(4)

    c = clusters[~clusters.participant_id.isin(PROFILE_EXCLUDE)].copy()
    c["profile"] = c.cluster.map(PROFILE_NAME)
    pb = both.merge(c[["participant_id", "profile"]], on="participant_id")
    rows, praw = [], []
    for pct in FRACTIONS:
        x = pb[pb.fraction_pct == pct]
        H, p = stats.kruskal(*[v.balanced_accuracy_gh.values for _, v in x.groupby("profile")])
        praw.append(p)
        r = {"Calibration (%)": pct}
        for k in "ABC":
            v = x[x.profile == k]
            r[f"{k}: GSR+HR"] = round(v.balanced_accuracy_gh.mean(), 3)
            r[f"{k}: all 16"] = round(v.balanced_accuracy_all.mean(), 3)
        r["Kruskal-Wallis H (GSR+HR)"] = round(H, 2)
        r["p (raw)"] = p
        rows.append(r)
    t2 = pd.DataFrame(rows)
    t2["p (Holm)"] = holm(praw).round(4)

    lines = ["C. SKIN CONDUCTANCE AND HEART RATE ONLY",
             f"  Profiles: N = {pb.participant_id.nunique()} (participant 13 excluded)"]
    for k in "ABC":
        v = pb[(pb.profile == k) & (pb.fraction_pct == 5)]
        w = pb[(pb.profile == k) & (pb.fraction_pct == 100)]
        lines.append(f"  Profile {k} (n = {v.participant_id.nunique()}): GSR+HR balanced accuracy "
                     f"{v.balanced_accuracy_gh.mean():.3f} at 5%, {w.balanced_accuracy_gh.mean():.3f} at 100% "
                     f"(all 16: {v.balanced_accuracy_all.mean():.3f}, {w.balanced_accuracy_all.mean():.3f})")
    return t1, t2, "\n".join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = pd.read_csv(RESULTS).drop_duplicates(["participant_id", "fraction_pct", "feature_set"], keep="last")
    clusters = pd.read_csv(CLUSTERS)
    rng = np.random.default_rng(42)

    n = d.groupby("feature_set").participant_id.nunique().to_dict()
    print(f"Drivers per feature set: {n}")
    a = d[d.feature_set == "all16"]

    txt_a, ok = reproduction_check(a)
    t_adapt, s_adapt, txt_b = adaptive_analysis(a, rng)
    t_gh, t_gh_prof, txt_c = gsr_hr_analysis(d, clusters, rng)

    tables = [("TableA_adaptive_vs_fixed", t_adapt), ("TableA_adaptive_per_driver", s_adapt),
              ("TableB_gsr_hr_by_amount", t_gh), ("TableC_gsr_hr_by_profile", t_gh_prof)]
    for name, t in tables:
        t.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    txt = "\n\n".join([txt_a, txt_b, txt_c])
    with open(os.path.join(OUT, "extended_statistics.txt"), "w") as f:
        f.write(txt)
    with pd.ExcelWriter(os.path.join(OUT, "EXTENDED_RESULTS.xlsx")) as xw:
        for name, t in tables:
            t.to_excel(xw, sheet_name=name[:31], index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for name, t in tables:
        if "per_driver" not in name:
            print(f"\n=== {name} ===\n{t.to_string(index=False)}")
    print("\n" + txt)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
