"""Operating-point analysis (Section 4.1.4, Table 15, Figure 9).

All detectors output a robust z-score z(r) relative to source normal reference recordings of the same operation
(Section 3.1.3). A label-free alarm rule therefore needs no target data: flag r when z(r) > tau. With tau = 2 the
threshold sits roughly at Tukey's upper fence of the source reference scores (Q3 + 1.5 IQR, i.e. about
0.5 + 1.5 = 2 robust-z units for a symmetric reference distribution). tau is fixed in advance, never tuned on target labels.
"""
import os
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score
from . import paths
from .data import load_index

TAU = 2.0
# names used in fusion.npz -> names used in the paper
ALIAS = {'Ours-B + DANN, lambda=1 (Ours-C)': 'Ours-C'}


def load_scores(sfx=''):
    """Per-recording scores as a DataFrame (method, k, seed, machine, idx, score, y).
    Uses results/scores/main<sfx>.npz (written by 10_main.py) and falls back to fusion<sfx>.npz,
    which holds Ours-B, Ours-C, DANN and CORAL + LR."""
    for name in ('main', 'fusion'):
        f = os.path.join(paths.SCORE_DIR, f'{name}{sfx}.npz')
        if os.path.exists(f):
            break
    else:
        return None, None
    _, y, _, _ = load_index(); z = np.load(f)
    n = len([k for k in z.files if k.startswith('key_')]); rows = []
    for j in range(n):
        meth, k, seed, mach = str(z[f'key_{j}']).split('|')
        idx = z[f'idx_{j}']
        rows.append(pd.DataFrame(dict(method=ALIAS.get(meth, meth), k=int(k), seed=int(seed), machine=mach,
                                      idx=idx, score=z[f'score_{j}'], y=y[idx])))
    return pd.concat(rows, ignore_index=True), os.path.basename(f)


def _counts(df, tau):
    d = df.assign(tp=(df.score > tau) & (df.y == 1), fn=(df.score <= tau) & (df.y == 1),
                  fp=(df.score > tau) & (df.y == 0), tn=(df.score <= tau) & (df.y == 0))
    return d.groupby(['method', 'k', 'seed'])[['tp', 'fn', 'fp', 'tn']].sum().astype(float)


def confusion(df, tau=TAU):
    """Confusion counts summed over the three target machines, averaged over seeds; one row per (method, k)."""
    return _counts(df, tau).groupby(['method', 'k']).mean()


def metrics_table(df, taus=(TAU,), methods=None):
    """Precision, recall (= sensitivity), specificity, false-positive rate and F1 at fixed thresholds.
    Counts are summed over the three target machines for each seed; metrics are then averaged over seeds."""
    out = []
    for tau in taus:
        c = _counts(df if not methods else df[df.method.isin(methods)], tau)
        prec = c.tp / (c.tp + c.fp).where(c.tp + c.fp > 0); rec = c.tp / (c.tp + c.fn)
        m = pd.DataFrame(dict(precision=prec, recall=rec, specificity=c.tn / (c.tn + c.fp), fpr=c.fp / (c.fp + c.tn),
                              f1=(2 * prec * rec / (prec + rec)).fillna(0.0), alarms=c.tp + c.fp, tp=c.tp, fp=c.fp))
        m = m.groupby(['method', 'k']).mean(); m.insert(0, 'tau', tau); out.append(m.reset_index())
    return pd.concat(out, ignore_index=True).set_index(['tau', 'method', 'k'])


def pr_curve(df, method, k):
    """Precision-recall curve pooled over target machines and seeds (scores are on a common robust-z scale)."""
    g = df[(df.method == method) & (df.k == k)]
    p, r, _ = precision_recall_curve(g.y, g.score)
    return p, r, average_precision_score(g.y, g.score), g.y.mean()
