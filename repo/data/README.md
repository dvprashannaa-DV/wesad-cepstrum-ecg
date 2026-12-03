Place your data here (this folder is git-ignored).

Download WESAD from the original source: Schmidt et al., ICMI 2018.
`src/train.py` expects two CSV files (train / test), one row per 3-minute
chest-ECG window (126,000 samples at 700 Hz), with the integer class label
in the last column: 0 transient, 1 baseline, 2 stress, 3 amusement, 4 meditation.
