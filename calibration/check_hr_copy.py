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

DATA CHECK: PARTICIPANT 13 HEART RATE

Checks that the heart-rate signal in a candidate file for
participant 13 is not a copy of any other participant's recording,
by comparing the sequence of HR values and how long each value is
held. Read-only.

Usage:
  python check_hr_copy.py "path/to/GAC013_Normal_F_found.csv"
"""

import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data", "ALLDATAFINALPAS")


def hr_signature(path, n_changes=60):
    hr = pd.read_csv(path, usecols=["HR"])["HR"].dropna().to_numpy()
    if len(hr) < 1000:
        return None
    change = np.flatnonzero(np.diff(hr) != 0) + 1
    starts = np.r_[0, change]
    vals = hr[starts]
    lens = np.diff(np.r_[starts, len(hr)])
    return [(float(v), int(l)) for v, l in zip(vals, lens)][:n_changes], hr


def contains(seq, sub):
    # ignore the first and last run, which may be cut
    core = sub[1:-1]
    n = len(core)
    for i in range(len(seq) - n + 1):
        if seq[i:i + n] == core:
            return True
    return False


def main():
    if len(sys.argv) < 2:
        sys.exit("Give the path of the candidate participant 13 file.")
    cand = sys.argv[1]
    sig, hr13 = hr_signature(cand, n_changes=80)
    print(f"Candidate: {cand}")
    print(f"HR values present: {len(hr13)}, mean {hr13.mean():.1f} bpm")

    matches = []
    for pid in range(1, 51):
        for cond in ("Normal", "Load"):
            f = os.path.join(DATA, f"GAC{pid:03d}_{cond}_F.csv")
            if not os.path.exists(f) or (pid == 13 and cond == "Normal"):
                continue
            res = hr_signature(f, n_changes=10 ** 9)
            if res is None:
                continue
            if contains(res[0], sig):
                matches.append(f"GAC{pid:03d}_{cond}")
                print(f"  MATCH: HR pattern found in GAC{pid:03d}_{cond}_F.csv")
        print(f"checked {pid:03d}", end="\r")

    print()
    if matches:
        print("RESULT: the HR in the candidate file matches another recording:", ", ".join(matches))
        print("Do not use this HR for participant 13.")
    else:
        print("RESULT: no other participant has this HR pattern. "
              "The HR appears to be an independent recording.")


if __name__ == "__main__":
    main()
