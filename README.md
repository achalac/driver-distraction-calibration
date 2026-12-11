# Personalized Machine Learning for Driver Cognitive Distraction Detection

Achala Aponso, Craig Speelman, Michael N. Johnstone
Edith Cowan University, Joondalup, WA, Australia

Code for detecting driver cognitive distraction from EEG, galvanic skin response (GSR) and heart rate (HR), using personalized and group machine learning models, and for measuring how much individual calibration data personalized models need.

## Dataset

50 drivers, simulated driving with and without a secondary cognitive task: https://doi.org/10.5281/zenodo.20233645

## Repository layout

```
driver-distraction-calibration/
  data/ALLDATAFINALPAS/          dataset files (download from Zenodo, not included)
  calibration/                   calibration experiment, analysis and data checks
  models/                        group and personalized models, six architectures
  SHAP_RESULTS/analysis/         physiological profile of each driver
  requirements.txt
```

All scripts read the data from `data/ALLDATAFINALPAS/` and write their results to the repository folder.

## Calibration

| Script | Purpose |
|---|---|
| `calibration_experiment.py` | Trains a personalized MLP for each driver on 5 to 100% of their calibration data and tests it on a fixed, later test set |
| `calibration_analysis.py` | Produces the calibration tables, statistics and figures |
| `find_missing_values.py` | Data check: missing or infinite values after preprocessing |
| `check_hr_copy.py` | Data check: participant 13 heart-rate recording |
| `calibration_experiment_extended.py` | Same protocol, also saves validation scores and trains every model on skin conductance and heart rate only (GSR + HR) |
| `calibration_analysis_extended.py` | Reproduction check, adaptive calibration (validation-based stopping) and GSR + HR analysis |

```
pip install -r requirements.txt
cd calibration
python calibration_experiment.py     # about 1 to 2 hours on a CPU, resumable
python calibration_analysis.py

python calibration_experiment_extended.py   # about 6 hours on a CPU, resumable
python calibration_analysis_extended.py
```

Results are saved to `calibration_results/` (extended analyses in `calibration_results/analysis_extended/`).

Participant 13: heart-rate recording ended before the end of both sessions, so both recordings are used up to the last heart-rate sample. This participant is excluded from the profile analyses only.

## Models

Group models are trained on 49 drivers and tested on the held-out driver (leave-one-participant-out). Personalized models are trained on the first 70% of each driver's recordings and tested on the last 30%.

| Architecture | Group | Personalized |
|---|---|---|
| Single-layer perceptron | `slp_group.py` | `slp_individual.py` |
| Multilayer perceptron | `mlp_group.py` | `mlp_individual.py` |
| LSTM | `lstm_group.py` | `lstm_individual.py` |
| GRU | `gru_group.py` | `gru_individual.py` |
| Transformer | `transformer_group.py` | `transformer_individual.py` |
| Gaussian naive Bayes | `naive_bayes_group.py` | `naive_bayes_individual.py` |

```
cd models
python mlp_individual.py
```

## Preprocessing

Samples with negative or missing GSR are removed, remaining gaps are median-imputed, and each recording is divided into non-overlapping 5 s windows (640 samples at 128 Hz) of 16 channels (14 EEG, GSR, HR).

## License

CC BY-NC 4.0
