"""Revision R1: representations with one vector per recording, as reproducible counterparts of the ones that were tried and
discarded during the development of the submitted version (the original code of those trials was not kept).

mode='segment': band energies computed once over the central 70% (feature sets 'segment' and
                'segment_norm', one row per recording).

mode='global' : mean, standard deviation and maximum of every band over the windows of a recording.
mode='aligned': the windows of a recording are divided into five parts of equal relative length; the mean of every band in each
                part gives the features, so feature j always describes the same relative position.
One vector per recording, standardised per (machine, operation) with source statistics (used at k = 0 only), then the same
class-balanced logistic regression as the window methods. score() returns one value, which pooling leaves unchanged.
"""
import numpy as np
from . import harness as H, cfg
from .methods_linear import fit_logit, src_machines

PARTS = 5


class RecordingLR:
    def __init__(s, mode, C): s.mode = mode; s.C = C; s.cache = {}

    def vec(s, r):
        X = H.WX[r]
        if s.mode == 'segment':
            return X[0].astype(float)
        if s.mode == 'global':
            return np.concatenate([X.mean(0), X.std(0), X.max(0)]).astype(float)
        n = len(r); cut = np.arange(PARTS) * n / PARTS
        return np.concatenate([X[int(a):max(int(a) + 1, int(np.ceil(a + n / PARTS)))].mean(0) for a in cut]).astype(float)

    def stats(s, idx):
        V = np.array([s.vec(H.ROWS[i]) for i in idx]); return V.mean(0), V.std(0, ddof=1) + 1e-6

    def fit_fold(s, m, S, k):
        assert k == 0, 'source statistics only'
        key = tuple(H.sources(m))
        if key not in s.cache:
            Z, L = [], []; y = cfg.train_y(H.y)
            for mm in H.sources(m):
                for g in cfg.label_ops(H.OPS):
                    i = np.where((H.M == mm) & (H.OP == g))[0]; n = i[H.y[i] == 0]
                    if len(n) < 3:
                        continue
                    mu, sd = s.stats(n); Z += [(s.vec(H.ROWS[q]) - mu) / sd for q in i]; L += list(y[i])
            s.cache[key] = fit_logit(s.C, np.array(Z), np.array(L))
        s.clf = s.cache[key]

    def prepare(s, m, g, src, shots, k):
        sm = src_machines(src); st = {mm: s.stats(src[H.M[src] == mm]) for mm in sm}
        return dict(mu=np.mean([a for a, _ in st.values()], 0), sd=np.mean([b for _, b in st.values()], 0), src=src, sm=sm, st=st)

    def score(s, r, c): return s.clf.decision_function(((s.vec(r) - c['mu']) / c['sd'])[None])

    def ref(s, c):
        return [H.pool(s.clf.decision_function(((s.vec(H.ROWS[i]) - c['st'][mm][0]) / c['st'][mm][1])[None]))
                for mm in c['sm'] for i in c['src'][H.M[c['src']] == mm]]
