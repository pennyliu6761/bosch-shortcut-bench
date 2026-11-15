"""Confirmation 1 (Section 4.3.1): unseen machine AND unseen anomaly operations.
The 15 operations are split into 5 groups (seed 2026). For each group, source anomaly labels of its operations are
hidden during training (their normal recordings stay available) and the group is evaluated on the target machine."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from . import harness as H, cfg, methods_linear

GROUPS = np.array_split(np.random.default_rng(2026).permutation(H.OPS), 5)


def evaluate_crossop(factory, name, ks=(0, 1, 3, 5), seeds=5, verbose=True):
    d, y, OP, M = H.d, H.y, H.OP, H.M
    res = []
    for k in ks:
        for sd in (range(seeds) if k > 0 else [0]):
            S = H.make_shots(k, sd); rng = np.random.default_rng(1000 + sd)
            s = {m: np.full(len(d), np.nan) for m in H.MACH}; st = {m: np.full(len(d), np.nan) for m in H.MACH}
            for grp in GROUPS:
                cfg.LABEL_OPS = [g for g in H.OPS if g not in grp]
                methods_linear.clear_cache()
                meth = factory()
                for m in H.MACH:
                    meth.fit_fold(m, S, k)
                    for g in grp:
                        src = np.where((OP == g) & (M != m) & (y == 0))[0]; shots = S[(m, g)]
                        I = np.setdiff1d(np.where((OP == g) & (M == m))[0], shots)
                        if len(I) == 0 or len(src) < 5:
                            continue
                        ctx = meth.prepare(m, g, src, shots, k); ref = np.asarray(meth.ref(ctx))
                        med = np.median(ref); iqr = np.subtract(*np.percentile(ref, [75, 25])) + 1e-9
                        for i in I:
                            s[m][i] = (H.pool(meth.score(H.ROWS[i], ctx)) - med) / iqr
                        for i in I[y[I] == 0]:
                            st[m][i] = (H.pool(meth.score(H.trimmed_rows(i, 'rand', 0.85, rng), ctx)) - med) / iqr
            cfg.LABEL_OPS = None
            for m in H.MACH:
                te = ~np.isnan(s[m]); n = te & (y == 0)
                res.append(dict(method=name, k=k, seed=sd, machine=m, auroc=roc_auc_score(y[te], s[m][te]),
                                ap=average_precision_score(y[te], s[m][te]), trim=H._auc_ctrl(s[m][n], st[m][n]),
                                feat=H.FEAT, clo=H.CLO, chi=H.CHI, q=H.Q))
        if verbose:
            r = pd.DataFrame([x for x in res if x['k'] == k]).groupby('seed')[['auroc', 'ap', 'trim']].mean()
            print(f'{name:36s} k={k}: AUROC {r.auroc.mean():.3f}  AP {r.ap.mean():.3f}  trim {r.trim.mean():.3f}', flush=True)
    methods_linear.clear_cache()
    return res
