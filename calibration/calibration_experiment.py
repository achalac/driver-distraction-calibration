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

CALIBRATION EXPERIMENT

Trains a personalized MLP for each of the 50 drivers on the earliest
5, 10, 20, 40, 70 and 100% of their calibration data and tests it on
a fixed, chronologically later test set.

Outputs:
  <project_root>/calibration_results/calibration_results.csv
"""

import os
import re
import gc
import time
import logging
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, accuracy_score, balanced_accuracy_score, matthews_corrcoef
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
tf.get_logger().setLevel("ERROR")

# ----------------------------
# Settings
# ----------------------------
SEED = 42
tf.keras.utils.set_random_seed(SEED)
SCRIPT_VERSION = "v4.0"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_FOLDER = os.path.join(PROJECT_ROOT, "data", "ALLDATAFINALPAS")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "calibration_results")
RESULTS_FILE = "calibration_results.csv"

N_PARTICIPANTS = 50
TRUNCATE_AT_HR_END = (13,)   # HR recording ends early for participant 13

FS = 128
WINDOW_SEC = 5
N_FEATURES = 16

FRACTIONS = [0.05, 0.10, 0.20, 0.40, 0.70, 1.00]
TEST_START = 0.70            # last 30% of each recording is the test set
VAL_FRAC = 0.20              # last 20% of each calibration set is validation

MLP_SETTINGS = dict(lr=1e-3, l2=1e-3, hidden1=128, hidden2=64, dropout=0.30)
MAX_EPOCHS = 200
PATIENCE = 15
MAX_BATCH = 256
LR = 1e-3


# ----------------------------
# Data loading
# ----------------------------
def load_file_windows(file_id):
    """5 s mean windows for one recording."""
    csv_path = os.path.join(DATA_FOLDER, file_id)
    if not os.path.exists(csv_path):
        logging.warning(f"Missing file: {csv_path}")
        return None

    df = pd.read_csv(csv_path, usecols=range(N_FEATURES))
    pid = int(re.search(r"GAC(\d{3})_", file_id).group(1))
    if pid in TRUNCATE_AT_HR_END:
        last = df[df.columns[15]].last_valid_index()
        df = df.iloc[:last + 1]
    n_raw = len(df)

    if "GSR" in df.columns:
        df = df[df["GSR"] >= 0]
    df = df.reset_index(drop=True)
    df = df.fillna(df.median(numeric_only=True))

    win_len = FS * WINDOW_SEC
    n_win = len(df) // win_len
    vals = df.iloc[:n_win * win_len, :N_FEATURES].to_numpy(dtype=np.float64)
    Xw = vals.reshape(n_win, win_len, N_FEATURES).mean(axis=1)

    if not np.isfinite(Xw).all():
        bad = [str(c) for j, c in enumerate(df.columns[:N_FEATURES])
               if not np.isfinite(Xw[:, j]).all()]
        raise ValueError(f"Missing or infinite values remain in {file_id}, channels {bad}")

    logging.info(f"{file_id}: raw rows={n_raw}, after GSR filter={len(df)}, windows={len(Xw)}")
    return Xw.astype(np.float32)


def participant_windows(pid):
    X_normal = load_file_windows(f"GAC{pid:03d}_Normal_F.csv")
    X_load = load_file_windows(f"GAC{pid:03d}_Load_F.csv")
    return X_normal, X_load


# ----------------------------
# Helpers
# ----------------------------
def balance_windows(X, y, seed=SEED):
    rng = np.random.default_rng(seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    if len(idx0) == 0 or len(idx1) == 0:
        return X, y
    n = min(len(idx0), len(idx1))
    sel = np.concatenate([rng.choice(idx0, n, replace=False),
                          rng.choice(idx1, n, replace=False)])
    rng.shuffle(sel)
    return X[sel], y[sel]


def choose_threshold(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return 0.5
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        f = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t


def split_train_val(X_normal, X_load, val_frac=VAL_FRAC):
    def cut(X):
        n_val = max(int(round(len(X) * val_frac)), 1)
        return X[:-n_val], X[-n_val:]
    tr_n, va_n = cut(X_normal)
    tr_l, va_l = cut(X_load)
    return (tr_n, tr_l), (va_n, va_l)


def stack(X_normal, X_load):
    X = np.concatenate([X_normal, X_load]).astype(np.float32)
    y = np.concatenate([np.zeros(len(X_normal)), np.ones(len(X_load))])
    return X, y.astype(int)


def compute_metrics(y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    if len(np.unique(pred)) > 1 and len(np.unique(y_true)) > 1:
        mcc = matthews_corrcoef(y_true, pred)
    else:
        mcc = 0.0
    return {
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "mcc": float(mcc),
    }


# ----------------------------
# MLP model
# ----------------------------
def build_mlp(lr, l2, hidden1, hidden2, dropout):
    reg = tf.keras.regularizers.l2(l2)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(N_FEATURES,)),
        tf.keras.layers.Dense(hidden1, activation="relu", kernel_regularizer=reg),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(hidden2, activation="relu", kernel_regularizer=reg),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy")
    return model


def train_personalized(template, data, run_seed):
    tf.keras.utils.set_random_seed(run_seed)
    model = tf.keras.models.clone_model(template)
    model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="binary_crossentropy")

    batch = int(min(MAX_BATCH, max(8, len(data["X_fit"]) // 10)))
    early = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True)

    hist = model.fit(
        data["X_fit"], data["y_fit"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=MAX_EPOCHS, batch_size=batch, shuffle=True, verbose=0,
        callbacks=[early]
    )

    thr = choose_threshold(data["y_val"], model.predict(data["X_val"], verbose=0).ravel())
    prob = model.predict(data["X_test"], verbose=0).ravel()
    res = compute_metrics(data["y_test"], prob, thr)
    res.update(threshold=thr, epochs_trained=len(hist.history["loss"]), batch_size=batch)

    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return res


# ----------------------------
# MAIN
# ----------------------------
def append_row(row, path):
    out = pd.DataFrame([row])
    if os.path.exists(path):
        out = out.reindex(columns=pd.read_csv(path, nrows=0).columns.tolist())
        out.to_csv(path, mode="a", index=False, header=False)
    else:
        out.to_csv(path, index=False)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, RESULTS_FILE)

    done = set()
    if os.path.exists(path):
        r = pd.read_csv(path)
        done = set(zip(r.participant_id.astype(int), r.fraction_pct.astype(int)))
        logging.info(f"Resuming: {len(done)} results already done.")

    for pid in range(1, N_PARTICIPANTS + 1):
        if all((pid, int(round(f * 100))) in done for f in FRACTIONS):
            continue
        logging.info(f"--- Participant {pid:03d} ---")

        X_normal, X_load = participant_windows(pid)
        tn0 = int(len(X_normal) * TEST_START)
        tl0 = int(len(X_load) * TEST_START)
        X_test_raw, y_test = stack(X_normal[tn0:], X_load[tl0:])

        for f_idx, frac in enumerate(FRACTIONS):
            pct = int(round(frac * 100))
            if (pid, pct) in done:
                continue

            cal_n = X_normal[:max(int(tn0 * frac), 2)]
            cal_l = X_load[:max(int(tl0 * frac), 2)]
            (fit_n, fit_l), (val_n, val_l) = split_train_val(cal_n, cal_l)
            X_fit, y_fit = stack(fit_n, fit_l)
            X_val, y_val = stack(val_n, val_l)

            scaler = StandardScaler().fit(np.vstack([X_fit, X_val]))
            X_fit, y_fit = balance_windows(scaler.transform(X_fit), y_fit)
            data = {
                "X_fit": X_fit.astype(np.float32), "y_fit": y_fit,
                "X_val": scaler.transform(X_val).astype(np.float32), "y_val": y_val,
                "X_test": scaler.transform(X_test_raw).astype(np.float32), "y_test": y_test,
            }

            template = build_mlp(**MLP_SETTINGS)
            t0 = time.time()
            res = train_personalized(template, data, SEED + pid * 1000 + f_idx)

            append_row({
                "participant_id": pid, "architecture": "MLP",
                "fraction": frac, "fraction_pct": pct, "condition": "scratch",
                "n_cal_normal": len(cal_n), "n_cal_load": len(cal_l),
                "n_test": len(y_test), "n_test_load": int(y_test.sum()),
                "calibration_minutes": round((len(cal_n) + len(cal_l)) * WINDOW_SEC / 60, 2),
                "script_version": SCRIPT_VERSION, **res,
                "seconds": round(time.time() - t0, 2),
                "timestamp": datetime.now().isoformat(),
            }, path)
            logging.info(f"{pct:3d}%  F1={res['f1']:.4f}  BalAcc={res['balanced_accuracy']:.4f}")

    logging.info("Calibration experiment complete.")


if __name__ == "__main__":
    main()
