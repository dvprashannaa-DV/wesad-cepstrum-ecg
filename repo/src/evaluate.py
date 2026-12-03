"""Metrics used in the paper: accuracy, macro sensitivity/specificity (one-vs-rest), macro OvR AUC."""
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, roc_auc_score


def evaluate(y_true, y_prob, n_classes=5):
    y_pred = np.argmax(y_prob, axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    sens, spec = [], []
    for i in range(n_classes):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sens.append(tp / (tp + fn) if (tp + fn) else 0.0)
        spec.append(tn / (tn + fp) if (tn + fp) else 0.0)
    y_onehot = np.eye(n_classes)[y_true]
    try:
        auc = roc_auc_score(y_onehot, y_prob, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity_macro": float(np.mean(sens)),
        "specificity_macro": float(np.mean(spec)),
        "auc_macro_ovr": auc,
        "sensitivity_per_class": [float(s) for s in sens],
        "specificity_per_class": [float(s) for s in spec],
        "confusion_matrix": cm.tolist(),
    }
