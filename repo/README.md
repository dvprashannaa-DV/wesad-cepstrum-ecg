# Cepstral Features for ECG-Based Affective State Classification (WESAD)

Code for the paper **"Improving the Performance of ECG-Based Affective Classification Systems Using Cepstral Features"**
(R Yazhini, S R K Madhavh, D V Prashannaa, S Dharun, H Haritha, C Santhosh Kumar; Amrita Vishwa Vidyapeetham, Coimbatore; presented 27-28 March 2026, [[venue + DOI link]]).

## What this project does
Classifies five affective states (transient, baseline, stress, amusement, meditation) from **single-lead chest ECG only**
using the WESAD dataset. The idea is to turn the ECG power spectrum into **cepstral features** (and apply cepstral mean
subtraction) so that a CNN sees less person-specific variation than with raw time- or frequency-domain input.

## Data
- **WESAD** (Schmidt et al., ICMI 2018): 15 usable subjects, RespiBAN chest ECG at 700 Hz. Raw data is **not** included; get it from the original source.
- ECG is cut into **non-overlapping 3-minute windows** (126,000 samples).
- Labels: 0 transient, 1 baseline, 2 stress, 3 amusement, 4 meditation.
- Class imbalance is handled with **SMOTE** (about 110 windows per class afterwards, per Fig. 1 of the paper).

## Method (as implemented in `src/`)
1. Welch PSD of each window (`fs=700`, scipy default `nperseg=256` -> 129 PSD bins).
2. `log(PSD + 1e-8)`, then `ifft(...).real` -> 129 cepstral coefficients (`src/features.py`).
3. Optional cepstral mean subtraction (`mean_subtract_per_window`, exactly what the notebook does), then `StandardScaler` fitted on the training set.
4. 1-D CNN: Conv(64,k3) -> MaxPool -> residual block (2x Conv k7 + BN, 64 filters) -> Conv(128,k3) -> MaxPool -> Dense(128) -> softmax(5) (`src/model.py`).
5. Adam, sparse categorical cross-entropy, batch size 8, 20 epochs.
6. Metrics: accuracy, macro one-vs-rest sensitivity and specificity, macro one-vs-rest ROC-AUC (`src/evaluate.py`).

## Results reported in the paper
| System | Accuracy | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|
| SVM baseline (HRV, TD+FD, linear) | 64.41% | 49.70% | 89.27% | 0.812 |
| CNN, time domain | 80.91% | 80.87% | 95.23% | 0.954 |
| CNN, frequency domain | 81.82% | 81.73% | 95.46% | 0.966 |
| CNN, log PSD | 85.45% | 85.57% | 96.38% | 0.981 |
| CNN, cepstrum | 91.82% | 91.86% | 97.96% | 0.991 |
| CNN, cepstrum mean subtraction (CMS) | 93.64% | 93.68% | 98.04% | 0.990 |

[[TODO before publishing: confirm which script/run produced the 93.64% CMS row. The notebook in this repo (Welch + mean subtraction) produced 91.82% accuracy (sens 0.9177, spec 0.9795, AUC 0.9892) in the development slides, so add the exact script, seed and output that give 93.64%, or state that results vary between runs.]]

Development runs (single run each, test set of 110 windows, 22 per class):

| Variant | Accuracy | Macro sens. | Macro spec. | ROC-AUC |
|---|---|---|---|---|
| DCT cepstrum | 80.00% | 79.96% | 95.00% | 0.957 |
| DCT cepstrum + mean subtraction | 84.55% | 84.46% | 96.14% | 0.950 |
| Welch cepstrum | 87.27% | 87.31% | 96.82% | 0.989 |
| Welch cepstrum + mean subtraction (this notebook) | 91.82% | 91.77% | 97.95% | 0.989 |

Seeds were not fixed in the original runs, so results change from run to run. `src/train.py` sets a seed (`--seed`).

## Evaluation protocol and limitations (please read)
- **SMOTE was applied to the full windowed dataset before the train/test split** (Fig. 2 of the paper), and the CNN's test set is a balanced 22 windows per class. Synthetic windows, which make up most of the minority classes (for example amusement had roughly 17 real windows), can therefore appear in both train and test, and neighbouring synthetic samples are interpolations of each other. [[confirm how train/test CSVs were produced]]
- The split is over windows, **not over subjects**, so windows from the same person appear in both sets. The paper's CNN numbers are therefore not subject-independent estimates. The SVM baseline was described as subject-independent and evaluated on a different, smaller test set, so the SVM-to-CNN gains are not like-for-like.
- Cepstral features computed from 256-sample Welch segments describe waveform shape (spectral envelope), not beat-to-beat HRV, and can carry subject identity.
- Cepstral mean subtraction in the code removes a **per-window** mean (`mean_axis=1`). This equals `log_psd[0] / N`, a constant offset per window, and is not a subject-level mean cepstrum as in Eq. (5) of the paper. `mean_subtract_per_group` implements the per-group version.
- The paper's Eq. (4) writes the cepstrum with a DCT, while this notebook uses `ifft`; the DCT variants are in the development table above.

### Planned corrected evaluation
1. Split by subject (leave-one-subject-out) and apply SMOTE **only to the training fold**.
2. Multiple seeds, report mean and standard deviation.
3. Compare per-window vs per-subject cepstral mean subtraction.
4. Report per-class results and a confusion matrix.

## Reproducing
```bash
git clone https://github.com/[[username]]/[[repo]].git
cd [[repo]]
pip install -r requirements.txt
# put train/test CSVs in data/ (format in data/README.md)
python src/train.py --train data/train.csv --test data/test.csv --features cms --seed 0
```
The original Colab notebook is in `notebooks/cnn_welch_cepstrum_mean_sub.ipynb` (it reads CSVs from Google Drive).

## Repository layout
```
src/         features.py, model.py, evaluate.py, train.py
notebooks/   original Colab notebook
results/     metrics output
docs/        extra notes
data/        local data (git-ignored)
```

## Citation
See `CITATION.cff`. WESAD: P. Schmidt et al., "Introducing WESAD, a multimodal dataset for wearable stress and affect detection," ICMI 2018.

## License
MIT (see `LICENSE`). WESAD has its own terms of use.
