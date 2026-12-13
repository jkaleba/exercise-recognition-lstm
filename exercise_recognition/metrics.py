import numpy as np

from .data import CLASSES


def classification(truth, predicted):
    truth, predicted = np.asarray(truth, dtype=int), np.asarray(predicted, dtype=int)
    if truth.shape != predicted.shape or not np.isin(truth, CLASSES).all() or not np.isin(predicted, CLASSES).all():
        raise ValueError("Classification expects one prediction in 1–16 per exercise label")
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    np.add.at(matrix, (truth - 1, predicted - 1), 1)
    support = matrix.sum(axis=1)
    denominator = support + matrix.sum(axis=0)
    f1 = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(len(CLASSES)), where=denominator > 0)
    return {
        "windows": len(truth),
        "macro_f1": float(f1.mean()) if len(truth) else None,
        "accuracy": float(matrix.trace() / len(truth)) if len(truth) else None,
        "per_class": {str(label): {"f1": float(score), "windows": int(count)}
                      for label, score, count in zip(CLASSES, f1, support)},
        "confusion_matrix": matrix.tolist(),
    }
