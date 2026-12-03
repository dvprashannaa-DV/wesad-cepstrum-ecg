"""Cepstral feature extraction used in the paper (Welch PSD -> log -> inverse FFT)."""
import numpy as np
from scipy.signal import welch
from scipy.fft import ifft


def welch_cepstrum(X, fs=700, nperseg=None, eps=1e-8):
    """Real cepstrum of the Welch PSD for each window.

    X: (n_windows, n_samples) raw ECG windows.
    nperseg=None uses scipy's default (256 samples) -> 129 one-sided PSD bins,
    so each window becomes a 129-coefficient vector (this is what the
    notebook does).
    """
    feats = []
    for x in X:
        _, pxx = welch(x, fs=fs, nperseg=nperseg)
        feats.append(ifft(np.log(pxx + eps)).real)
    return np.asarray(feats)


def mean_subtract_per_window(C):
    """Notebook behaviour (mean_axis=1): subtract each window's mean over quefrency bins.

    NOTE: sum_n ifft(x)[n] equals x[0], so this mean is just log_psd[0] / N,
    i.e. a per-window constant offset. It does not remove a subject-level
    mean cepstrum.
    """
    return C - C.mean(axis=1, keepdims=True)


def mean_subtract_per_group(C, groups=None):
    """Cepstral mean subtraction as written in Eq. (5) of the paper:
    subtract the mean cepstrum over frames, separately for each group
    (e.g. each subject). With groups=None the mean is taken over all windows.
    """
    C = np.asarray(C, dtype=float)
    if groups is None:
        return C - C.mean(axis=0, keepdims=True)
    groups = np.asarray(groups)
    out = C.copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] = C[m] - C[m].mean(axis=0, keepdims=True)
    return out
