import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

def binary_metrics(y_true, y_pred, y_prob=None) -> dict:
    """
    Subject-level metrics, high resilience = 1 (positive class).
    AUC is left as NaN when only one class is present in y_true.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    out = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float("nan"),
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        out["auc"] = float(roc_auc_score(y_true, np.asarray(y_prob, dtype=float)))
    return out
