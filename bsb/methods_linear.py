"""Normal-only baselines, linear source-supervised scorers, EB shrinkage (Ours-A/B), EB ablations and late fusion.
Paper: Sections V-B to V-F, VII-B, IX-A/B/E."""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from . import harness as H
from . import cfg

y, OP, M = H.y, H.OP, H.M
_tcache = {}


def clear_cache():
    _tcache.clear()


def stats(files):
    R = H.WX[H.rows(files)]
    return R.mean(0), R.std(0) + 1e-6


class MultiLinear:
    """Revision R1: several linear classifiers at once; decision_function returns one column per classifier."""
    def __init__(s, clfs): s.W = np.stack([c.coef_[0] for c in clfs], 1); s.b = np.array([c.intercept_[0] for c in clfs])
    def decision_function(s, Z): return Z @ s.W + s.b


def fit_logit(C, Z, L):
    """Class-balanced logistic regression; a tuple of C values gives a MultiLinear (used by nested selection)."""
    if isinstance(C, (tuple, list)):
        return MultiLinear([fit_logit(c, Z, L) for c in C])
    return LogisticRegression(C=C, class_weight='balanced', max_iter=3000).fit(Z, L)


def src_machines(src):
    return [mm for mm in np.unique(M[src]) if (M[src] == mm).sum() >= 3] or list(np.unique(M[src]))


# ------------------------------------------------------------------ normal-only baselines
class WZ:
    """Window Z-distance: RMS z-score of a window w.r.t. normal windows of the same operation."""
    def fit_fold(s, m, S, k): pass
    def prepare(s, m, g, src, shots, k):
        mu, sd = stats(np.r_[src, shots]); return dict(mu=mu, sd=sd, src=src)
    def score(s, r, c): return np.sqrt((((H.WX[r] - c['mu']) / c['sd']) ** 2).mean(1))
    def ref(s, c): return [H.pool(s.score(H.ROWS[i], c)) for i in c['src']]


class WPCA(WZ):
    """Window PCA reconstruction error (90% explained variance)."""
    def prepare(s, m, g, src, shots, k):
        c = WZ.prepare(s, m, g, src, shots, k)
        c['p'] = PCA(n_components=0.9).fit((H.WX[H.rows(np.r_[src, shots])] - c['mu']) / c['sd']); return c
    def score(s, r, c):
        Z = (H.WX[r] - c['mu']) / c['sd']; return ((Z - c['p'].inverse_transform(c['p'].transform(Z))) ** 2).mean(1)


class WKNN:
    """Window kNN memory bank (1-NN distance) with cross-fitted reference scores."""
    def fit_fold(s, m, S, k): pass
    def prepare(s, m, g, src, shots, k):
        B = H.WX[H.rows(np.r_[src, shots])]; mu = B.mean(0); sd = B.std(0) + 1e-6
        nn = NearestNeighbors(n_neighbors=1).fit((B - mu) / sd)
        perm = np.random.default_rng(0).permutation(src); A, Bf = perm[:len(perm) // 2], perm[len(perm) // 2:]; ref = []
        for P_, Q_ in [(A, Bf), (Bf, A)]:
            n2 = NearestNeighbors(n_neighbors=1).fit((H.WX[H.rows(np.r_[P_, shots])] - mu) / sd)
            ref += [H.pool(n2.kneighbors((H.WX[H.ROWS[i]] - mu) / sd)[0][:, 0]) for i in Q_]
        return dict(mu=mu, sd=sd, nn=nn, refs=ref)
    def score(s, r, c): return c['nn'].kneighbors((H.WX[r] - c['mu']) / c['sd'])[0][:, 0]
    def ref(s, c): return c['refs']


# ------------------------------------------------------------------ linear source-supervised scorers
def domain_norm_training(m, norm=True, exclude=()):
    """Normalised source windows and their (bag) labels. exclude: further machines left out (nested validation)."""
    Z, L = [], []
    if not norm:
        allr = H.rows(np.where(H.src_mask(m))[0]); mu = H.WX[allr].mean(0); sd = H.WX[allr].std(0) + 1e-6
    for g in cfg.label_ops(H.OPS):
        for mm in H.MACH:
            if mm == m or mm in exclude or mm in H.EXCL:
                continue
            nf = np.where((OP == g) & (M == mm) & (y == 0))[0]
            if len(nf) < 3:
                continue
            if norm:
                mu, sd = stats(nf)
            r = H.rows(np.where((OP == g) & (M == mm))[0])
            Z.append((H.WX[r] - mu) / sd); L.append(cfg.train_y(y)[H.WF[r]])
    return np.vstack(Z), np.concatenate(L)


def _domain_norm_training_excl(m, val, norm):
    """Training set for nested validation (as in the original runs: per-(machine, op) normalisation, or none)."""
    Z, L = [], []
    for g in cfg.label_ops(H.OPS):
        for mm in H.MACH:
            if mm in (m, val):
                continue
            nf = np.where((OP == g) & (M == mm) & (y == 0))[0]
            if len(nf) < 3:
                continue
            mu, sd = stats(nf) if norm else (0, 1)
            r = H.rows(np.where((OP == g) & (M == mm))[0])
            Z.append((H.WX[r] - mu) / sd); L.append(cfg.train_y(y)[H.WF[r]])
    return np.vstack(Z), np.concatenate(L)


class LRDir:
    """Window-level class-balanced logistic regression (bag label -> windows).
    norm=True : per-(machine, operation) domain normalisation (Ours-A when used with shots-only target statistics)
    norm=False: global standardisation with source statistics ("LR, global norm").
    C=None    : nested leave-one-source-machine-out selection of C over `grid` (no target data used)."""
    def __init__(s, C=None, norm=True, grid=(0.001, 0.003, 0.01, 0.03, 0.1)):
        s.C = C; s.norm = norm; s.grid = grid; s.cache = {}; s.chosen = {}

    def choose_C(s, m):
        srcm = [mm for mm in H.MACH if mm != m]; best = None
        for C in s.grid:
            aps = []
            for val in srcm:
                Z, L = _domain_norm_training_excl(m, val, s.norm)
                clf = LogisticRegression(C=C, class_weight='balanced', max_iter=3000).fit(Z, L)
                sc, lab = [], []
                for g in cfg.label_ops(H.OPS):
                    nf = np.where((OP == g) & (M == val) & (y == 0))[0]
                    if len(nf) < 3:
                        continue
                    mu, sd = stats(nf)
                    for i in np.where((OP == g) & (M == val))[0]:
                        sc.append(H.pool(clf.decision_function((H.WX[H.ROWS[i]] - mu) / sd))); lab.append(cfg.train_y(y)[i])
                if sum(lab) > 0:
                    aps.append(average_precision_score(lab, sc))
            v = np.mean(aps)
            if best is None or v > best[0]:
                best = (v, C)
        return best[1]

    def fit_fold(s, m, S, k):
        key = m if not H.EXCL else ('inner', *H.sources(m))   # the classifier depends on its training machine(s) only
        if key in s.cache:
            s.clf = s.cache[key]; return
        C = s.C if s.C is not None else s.choose_C(m); s.chosen[m] = C
        Z, L = domain_norm_training(m, s.norm)
        s.clf = fit_logit(C, Z, L); s.cache[key] = s.clf

    def _pooled(s, src, sm):
        st = [stats(src[M[src] == mm]) for mm in sm]
        return np.mean([a for a, _ in st], 0), np.mean([b for _, b in st], 0)

    def prepare(s, m, g, src, shots, k):
        sm = src_machines(src)
        if not s.norm:
            allr = H.rows(np.where(H.src_mask(m))[0]); mu = H.WX[allr].mean(0); sd = H.WX[allr].std(0) + 1e-6
            return dict(mu=mu, sd=sd, src=src, sm=sm, raw=(mu, sd))
        if k > 0:
            mu, sd = stats(shots)
        else:
            mu, sd = s._pooled(src, sm)
        return dict(mu=mu, sd=sd, src=src, sm=sm)

    def score(s, r, c): return s.clf.decision_function((H.WX[r] - c['mu']) / c['sd'])

    def ref(s, c):
        out = []
        for mm in c['sm']:
            f = c['src'][M[c['src']] == mm]; mu, sd = (c['raw'] if not s.norm else stats(f))
            out += [H.pool(s.clf.decision_function((H.WX[H.ROWS[i]] - mu) / sd)) for i in f]
        return out


def eb_ratio(m):
    """Per-feature between/within-machine variance ratio t_hat (Section 3.3.4), from SOURCE machines only.
    Within-machine variance = variance of recording means of normal recordings; median over operations."""
    if H.EXCL:          # revision R1, nested validation: use the ratio of the outer fold (its two source machines)
        m = H.EXCL[0]
    if m in _tcache:
        return _tcache[m]
    srcm = [mm for mm in H.MACH if mm != m]; R = []
    for g in H.OPS:
        mus, vs, ns = [], [], []
        for mm in srcm:
            f = np.where((OP == g) & (M == mm) & (y == 0))[0]
            if len(f) < 5:
                continue
            fm = np.array([H.WX[H.ROWS[i]].mean(0) for i in f]); mus.append(fm.mean(0)); vs.append(fm.var(0)); ns.append(len(f))
        if len(mus) < 2:
            continue
        mus = np.array(mus); w = np.mean(vs, 0) + 1e-9
        b = np.var(mus, 0, ddof=1) - w * np.mean(1 / np.array(ns))
        R.append(np.maximum(b, 0) / w)
    t = np.median(np.array(R), 0); _tcache[m] = t
    return t


class LRDirEB(LRDir):
    """Ours-B: domain normalisation whose target statistics are EB-shrunk toward pooled source statistics,
    w = k t/(k t + 1) per feature (mean and variance use the same weight)."""
    def prepare(s, m, g, src, shots, k):
        sm = src_machines(src); mu0, sd0 = s._pooled(src, sm)
        if k > 0:
            t = eb_ratio(m); w = k * t / (k * t + 1); mus, sds = stats(shots)
            mu = w * mus + (1 - w) * mu0; sd = np.sqrt(w * sds ** 2 + (1 - w) * sd0 ** 2)
        else:
            mu, sd = mu0, sd0
        return dict(mu=mu, sd=sd, src=src, sm=sm)


def between_recording_var(src, sm):
    """Revision R1: variance of the recording means of normal recordings within a source machine (mean over machines)."""
    return np.mean([np.var([H.WX[H.ROWS[i]].mean(0) for i in src[M[src] == mm]], axis=0, ddof=1) for mm in sm], 0)


class EBNormOnly(LRDirEB):
    """Revision R1: label-free baseline in the feature space of Ours-B. Window score = mean squared z-score after
    EB normalisation; same pooling, same source reference (each source machine with its own statistics), no classifier."""
    def __init__(s): super().__init__(C=0.0)
    def fit_fold(s, m, S, k): s.clf = _MeanSquare()


class _MeanSquare:
    def decision_function(s, Z): return (Z ** 2).mean(1)


class EBVar(LRDirEB):
    """EB ablation (Table 18). mode: 'eb' per-feature t (= Ours-B), 'scalar' median t, 't1' t = 1, 'fixed' w = wf,
    'mean_only' shrink the mean but keep the shot scale, 'pooled' w = 0.
    Revision R1 adds 'var_only' (shot mean, shrunk scale), 'recvar' (EB, with the between-recording variance that k shots
    miss added to the shot variance) and 'recvar_shots' (shot mean and the corrected shot scale, no shrinkage)."""
    def __init__(s, mode='eb', wf=0.5, C=1e-5):
        super().__init__(C=C); s.mode = mode; s.wf = wf

    def prepare(s, m, g, src, shots, k):
        sm = src_machines(src); mu0, sd0 = s._pooled(src, sm)
        if k == 0 or s.mode == 'pooled':
            return dict(mu=mu0, sd=sd0, src=src, sm=sm)
        t = eb_ratio(m); mus, sds = stats(shots)
        if s.mode == 'scalar': t = np.full_like(t, np.median(t))
        if s.mode == 't1': t = np.ones_like(t)
        w = k * t / (k * t + 1)
        if s.mode == 'fixed': w = np.full_like(t, s.wf)
        if s.mode in ('recvar', 'recvar_shots'):
            sds = np.sqrt(sds ** 2 + between_recording_var(src, sm) / k)
            if s.mode == 'recvar_shots':
                return dict(mu=mus, sd=sds, src=src, sm=sm)
        mu = mus if s.mode == 'var_only' else w * mus + (1 - w) * mu0
        sd = sds if s.mode == 'mean_only' else np.sqrt(w * sds ** 2 + (1 - w) * sd0 ** 2)
        return dict(mu=mu, sd=sd, src=src, sm=sm)


class Fuse:
    """Late fusion (Section 3.3.5): z_a + lam * z_b, each robust-z normalised with its own reference scores.
    Both members must return reference scores for the same source recordings in the same order."""
    def __init__(s, a, b, lam=1.0):
        s.a = a; s.b = b; s.lam = lam

    def fit_fold(s, m, S, k):
        s.a.fit_fold(m, S, k); s.b.fit_fold(m, S, k)

    def prepare(s, m, g, src, shots, k):
        ca = s.a.prepare(m, g, src, shots, k); cb = s.b.prepare(m, g, src, shots, k)
        ra = np.asarray(s.a.ref(ca)); rb = np.asarray(s.b.ref(cb)); assert len(ra) == len(rb)
        na = (np.median(ra), np.subtract(*np.percentile(ra, [75, 25])) + 1e-9)
        nb = (np.median(rb), np.subtract(*np.percentile(rb, [75, 25])) + 1e-9)
        return dict(ca=ca, cb=cb, na=na, nb=nb, ref=(ra - na[0]) / na[1] + s.lam * (rb - nb[0]) / nb[1])

    def score(s, r, c):
        za = (H.pool(s.a.score(r, c['ca'])) - c['na'][0]) / c['na'][1]
        zb = (H.pool(s.b.score(r, c['cb'])) - c['nb'][0]) / c['nb'][1]
        return np.array([za + s.lam * zb])   # one value: pool() of a single value is the value itself

    def ref(s, c): return c['ref']
