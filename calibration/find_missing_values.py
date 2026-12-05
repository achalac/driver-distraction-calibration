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

DATA CHECK: MISSING VALUES

Lists participants and channels that still contain missing or
infinite values after cleaning and 5 s windowing. Read-only.

Outputs:
  <project_root>/missing_values_report.csv
"""

import os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data", "ALLDATAFINALPAS")

FS = 128
WINDOW_SEC = 5
N_FEATURES = 16


def main():
    win_len = FS * WINDOW_SEC
    rows = []

    for pid in range(1, 51):
        for cond in ("Normal", "Load"):
            path = os.path.join(DATA, f"GAC{pid:03d}_{cond}_F.csv")
            if not os.path.exists(path):
                continue

            raw = pd.read_csv(path, usecols=range(N_FEATURES))
            df = raw[raw["GSR"] >= 0] if "GSR" in raw.columns else raw
            df = df.reset_index(drop=True)
            df = df.fillna(df.median(numeric_only=True))

            n_win = len(df) // win_len
            vals = df.iloc[:n_win * win_len].to_numpy(dtype=float)
            win = vals.reshape(n_win, win_len, N_FEATURES).mean(axis=1) if n_win else vals[:0]

            for j, col in enumerate(df.columns[:N_FEATURES]):
                raw_missing = raw[col].isna().mean()
                nan_win = int(np.isnan(win[:, j]).sum()) if n_win else 0
                inf_win = int(np.isinf(win[:, j]).sum()) if n_win else 0
                non_numeric = not pd.api.types.is_numeric_dtype(raw[col])
                if nan_win or inf_win or non_numeric or raw_missing == 1.0:
                    rows.append({
                        "participant": pid, "condition": cond, "channel": col,
                        "windows": n_win, "NaN windows": nan_win, "inf windows": inf_win,
                        "raw missing %": round(100 * raw_missing, 1),
                        "non-numeric column": non_numeric,
                    })
        print(f"checked {pid:03d}")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "missing_values_report.csv"), index=False)
    if len(out):
        print("\n=== PROBLEMS FOUND ===")
        print(out.to_string(index=False))
    else:
        print("\nNo missing or infinite values found.")
    print("\nSaved: missing_values_report.csv")


if __name__ == "__main__":
    main()
