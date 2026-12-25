"""Shared off-diagonal support metrics; undefined ratios are zero."""
import numpy as np

def metrics(A, truth, skeleton=False):
    A, truth = np.asarray(A, bool), np.asarray(truth, bool)
    if A.shape != truth.shape or A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError('Invalid adjacency shape')
    if skeleton:
        A, truth = A | A.T, truth | truth.T
        mask = np.triu(np.ones(A.shape, bool), 1)
    else:
        mask = ~np.eye(len(A), dtype=bool)
    a, t = A[mask], truth[mask]
    tp, fp, fn, tn = map(int, ((a&t).sum(), (a&~t).sum(), (~a&t).sum(), (~a&~t).sum()))
    ratio = lambda x, y: x/y if y else 0.
    return dict(precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn), hamming=fp+fn,
                specificity=ratio(tn,tn+fp), tp=tp, fp=fp, fn=fn, tn=tn,
                n_true=tp+fn, n_selected=tp+fp)
