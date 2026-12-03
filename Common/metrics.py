"""Classification metrics in NumPy (same definitions as scikit-learn; sklearn's SciPy is blocked on the local machine)."""
import numpy as np


def per_class_f1(y, p, classes):
    out = {}
    for c in classes:
        tp = float(np.sum((y == c) & (p == c)))
        fp = float(np.sum((y != c) & (p == c)))
        fn = float(np.sum((y == c) & (p != c)))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[int(c)] = (prec, rec, 2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return out


def compute_metrics(y, p, positive_class=None):
    """y, p: 1-d int arrays of gold labels and predictions (padding already removed). Scores in percent."""
    y, p = np.asarray(y), np.asarray(p)
    if len(y) == 0:
        return {'n': 0}
    classes = np.union1d(y, p)
    pc = per_class_f1(y, p, classes)
    support = np.array([np.sum(y == c) for c in classes], dtype=float)
    f1s = np.array([pc[int(c)][2] for c in classes])
    m = {'n': int(len(y)),
         'acc': 100 * float(np.mean(y == p)),
         'wf1': 100 * float(np.sum(f1s * support) / support.sum()),
         'macro_f1': 100 * float(np.mean(f1s))}
    if positive_class is not None:
        prec, rec, f1 = pc.get(positive_class, (0.0, 0.0, 0.0))
        m.update({'pos_p': 100 * prec, 'pos_r': 100 * rec, 'pos_f1': 100 * f1})
    return m
