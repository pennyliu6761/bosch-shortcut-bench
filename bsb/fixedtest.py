"""Revision R1: evaluation on a test set that does not change with k (docs/PROTOCOL_R1.md, Section 2).

For every seed, the first `pool` recordings of the shuffled normal recordings of a (machine, operation) cell form the shot
pool. k shots are the first k of them, as in harness.make_shots, and the whole pool is left out of the test set for every
k <= pool. For k > pool (k = 10) the k shots themselves are left out, so that k has its own test set.

A recording's score does not depend on which other recordings are tested. One run therefore also gives the metrics on the
test set of the submitted version (all target recordings that are not shots); they are stored in the columns *_var.
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from . import harness as H, cfg, methods_linear

POOL = 5


def relative_duration():
    """Length of each recording divided by the median normal length of its machine and operation, as in (3)."""
    d = H.d; med = d[d.label == 'good'].groupby(['m', 'op']).n.median()
    return np.array([n / med[(m, g)] for n, m, g in zip(d.n, d.m, d.op)])


DELTA = relative_duration()
ANOM_DELTA = DELTA[H.y == 1].copy()      # fixed here, because H.y is replaced for a while in the whole-method permutation


def is_stochastic(meth):
    """True if training uses random numbers (a neural model, alone or as a part of a fusion)."""
    if isinstance(meth, methods_linear.Fuse):
        return is_stochastic(meth.a) or is_stochastic(meth.b)
    return bool(getattr(meth, 'stochastic', False))


def trim_spec(i, label, seed):
    """(start, fraction) of a trim, both relative to the recording length. label = '<source>:<mode>:<fraction>' with
    source 'w' (keep a subset of the windows) or 'r' (cut the raw signal, then window again), mode 'rand' (random start:
    both ends are cut by random amounts), 'both' (both ends cut equally), 'end' or 'start', and fraction a number or
    'delta' (drawn from the relative durations of the anomalous recordings). 'w' and 'r' use the same draws.
    Mode 'drop' is a reference, not a trim: the same share of central windows is removed at random positions, so only the
    number of windows changes."""
    _, mode, frac = label.split(':')
    # the fraction does not depend on the mode, so every mode shortens a recording by the same amount
    rho = float(np.random.default_rng([seed, i, 1000]).choice(ANOM_DELTA)) if frac == 'delta' else float(frac)
    rng = np.random.default_rng([seed, i, 2000])
    a = {'rand': rng.uniform(0, 1 - rho), 'both': (1 - rho) / 2, 'end': 0.0, 'start': 1 - rho, 'drop': np.nan}[mode]
    return a, rho


def trim_rows(i, label, seed):
    if label[0] == 'r':
        return H.RAWTRIM[(label, seed)][i]
    a, rho = trim_spec(i, label, seed); r = H._ALL[i]
    if ':drop:' in label:
        c = H.ROWS[i]; n = min(len(c), max(1, len(trim_rows(i, label.replace(':drop:', ':rand:'), seed))))     # as many windows as the trim keeps
        return np.sort(np.random.default_rng([seed, i, 99]).choice(c, n, replace=False))       # in temporal order: DTW depends on it
    return H.central(r[(H.WP[r] >= a) & (H.WP[r] <= a + rho)])


def evaluate(method, name, ks=(0, 1, 3, 5, 10), seeds=5, pool=POOL, extra=(), groups=None, control=True, keep=True, verbose=True, vary_init=True):
    """Same protocol as harness.evaluate with a fixed test set.
    method: a method object, or a function that returns one when `groups` is given.
    groups: lists of operations whose anomaly labels are hidden together (Confirmation 1); None = no hiding.
    extra : trim labels, see trim_spec.
    vary_init: the neural models are initialised with the shot seed; False = always seed 0, as in the submitted version."""
    d, y, OP, M = H.d, H.y, H.OP, H.M; res = []; ytrue = y.copy()
    parts = [(None, method)] if groups is None else [(list(g), method()) for g in groups]
    rerun_k0 = vary_init and any(is_stochastic(p) for _, p in parts)
    try:
        for k in ks:
            stored = None
            for sd in range(seeds):
                S = H.make_shots(k, sd); P = H.make_shots(max(pool, k), sd)
                if k > 0 or stored is None or rerun_k0:   # without shots and without random training one run serves all seeds
                    H.INIT_SEED = sd if vary_init else None
                    rng = np.random.default_rng(1000 + sd); stored = {}
                    out = {m: {c: np.full(len(d), np.nan) for c in ('s', 'st', *extra)} for m in H.MACH}
                    for grp, meth in parts:
                        cfg.LABEL_OPS = None if grp is None else [g for g in H.OPS if g not in grp]
                        for m in H.MACH:
                            if cfg.FULL_Y is not None:
                                y[:] = np.where(M == m, ytrue, cfg.FULL_Y)
                            meth.fit_fold(m, S, k); o = out[m]
                            for g in (H.OPS if grp is None else grp):
                                src = np.where((OP == g) & (M != m) & (y == 0))[0]; shots = S[(m, g)]
                                I = np.setdiff1d(np.where((OP == g) & (M == m))[0], shots)
                                if len(I) == 0 or len(src) < 5:
                                    continue
                                ctx = meth.prepare(m, g, src, shots, k); ref = np.asarray(meth.ref(ctx))
                                med = np.median(ref); iqr = np.subtract(*np.percentile(ref, [75, 25])) + 1e-9
                                f = lambda r: (H.pool(meth.score(r, ctx)) - med) / iqr if len(r) else np.nan
                                for i in I:
                                    o['s'][i] = f(H.ROWS[i])
                                for i in I[ytrue[I] == 0]:
                                    if control:
                                        o['st'][i] = f(H.trimmed_rows(i, 'rand', 0.85, rng))
                                    for e in extra:
                                        o[e][i] = f(trim_rows(i, e, sd))
                    y[:] = ytrue; cfg.LABEL_OPS = None; stored = out
                for m in H.MACH:
                    o = stored[m]; s = o['s']; te_all = ~np.isnan(s)
                    te = te_all.copy(); te[np.concatenate([P[(m, g)] for g in H.OPS])] = False
                    n = te & (ytrue == 0); lng = te & ((ytrue == 0) | (DELTA >= 0.9))
                    row = dict(method=name, k=k, seed=sd, machine=m, auroc=roc_auc_score(ytrue[te], s[te]),
                               ap=average_precision_score(ytrue[te], s[te]), trim=H._auc_ctrl(s[n], o['st'][n]) if control else np.nan,
                               feat=H.FEAT, clo=H.CLO, chi=H.CHI, q=H.Q, cols=str(H.COLS), pool=max(pool, k),
                               n_test=int(te.sum()), n_anom=int(ytrue[te].sum()),
                               auroc_var=roc_auc_score(ytrue[te_all], s[te_all]), ap_var=average_precision_score(ytrue[te_all], s[te_all]),
                               n_test_var=int(te_all.sum()), ap_d90=average_precision_score(ytrue[lng], s[lng]), n_anom_d90=int(ytrue[lng].sum()))
                    for e in extra:
                        ok = n & ~np.isnan(o[e]); row[f'trim_{e}'] = H._auc_ctrl(s[ok], o[e][ok])
                        mix = np.where(ytrue == 1, s, o[e]); q = te & ~np.isnan(mix)       # anomalies vs trimmed normals
                        row[f'ap_{e}'] = average_precision_score(ytrue[q], mix[q])
                    if keep:
                        x = te_all & ~te
                        row.update(idx=np.where(te)[0], score=s[te], arr_tscore=o['st'][te], arr_xidx=np.where(x)[0], arr_xscore=s[x])
                        row.update({f'arr_ex:{e}': o[e][te] for e in extra})
                    res.append(row)
            if verbose:
                r = pd.DataFrame([{c: v for c, v in x.items() if np.ndim(v) == 0} for x in res if x['k'] == k]).groupby('seed')[['auroc', 'ap', 'trim', 'ap_var']].mean()
                print(f'{name:36s} k={k}: AUROC {r.auroc.mean():.3f}  AP {r.ap.mean():.3f}±{r.ap.std() if len(r) > 1 else 0:.3f}  '
                      f'trim {r.trim.mean():.3f}  (AP on the k-dependent test set {r.ap_var.mean():.3f})', flush=True)
    finally:
        y[:] = ytrue; cfg.LABEL_OPS = None; H.INIT_SEED = None
    return res


def add_raw_trims(labels, seeds):
    """Load the features of recordings that were trimmed before windowing (features.extract_trimmed, called by step X4) and append
    their windows to the feature matrix, so that methods can score them like any other window rows."""
    import os
    from . import paths
    from .features import column_view
    X, F, P = [H.WX], [H.WF], [H.WP]; n = len(H.WX); todo = []
    for e in labels:
        for sd in seeds:
            z = np.load(os.path.join(paths.FEAT_DIR, f'{H.FEAT}_{e.replace(":", "-")}_s{sd}.npz'))
            x = z['X'] if H.COLS is None else z['X'][:, column_view(H.FEAT, H.COLS)]
            X.append(x); F.append(z['fid']); P.append(z['pos']); todo.append(((e, sd), n, z['fid'])); n += len(x)
    H.WX = np.vstack(X); H.WF = np.concatenate(F); H.WP = np.concatenate(P)
    for key, start, fid in todo:
        b = np.flatnonzero(np.r_[True, fid[1:] != fid[:-1], True])
        H.RAWTRIM[key] = {int(fid[lo]): H.central(np.arange(start + lo, start + hi)) for lo, hi in zip(b[:-1], b[1:])}
