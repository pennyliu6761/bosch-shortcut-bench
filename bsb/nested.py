"""Revision R1: one hyper-parameter selection rule for every supervised method (docs/PROTOCOL_R1.md, Section 3).

For target machine m and shot number k, each source machine is treated once as a pseudo-target ("inner target") while the
other source machine is the only labelled source. The inner run repeats the final procedure: k normal shots per operation,
the same normalisation, pooling and per-operation robust z-score. The setting with the highest AP, averaged over the inner
shot draws and then over the two inner targets, is used. The real target machine is hidden during selection.

Settings that share a training run are scored together (one score column per setting).
"""
import json, os
import numpy as np
from sklearn.metrics import average_precision_score
from . import harness as H, cfg, paths

C_GRID = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)     # shared by all logistic scorers
ALPHA_GRID = (0.03, 0.1, 0.3, 1.0)                                   # CORAL covariance shrinkage
LAM_GRID = (0.1, 0.3, 1.0)                                           # DANN adversarial weight
EPOCH_GRID = (6, 12, 24)                                             # DANN and MLP
EXTEND = {'C': (3e-7, 3e-2), 'a': (0.01, None), 'lam': (0.03, 3.0), 'epochs': (3, 48)}   # one step beyond each end
DRAWS = 5            # inner shot draws (seeds 100, 101, ...); one is enough for k = 0
DRAW_SEED = 100
SELECT_K_DEEP = 3    # DANN and MLP: one selection per fold at this k, used for every k and seed
CACHE_FILE = 'selected_hyperparameters.json'
FRESH = False        # True (--redo): selections stored by earlier runs are not used
_mem = {}


def _state():
    ops = 'all' if cfg.LABEL_OPS is None else '+'.join(cfg.LABEL_OPS)
    return f'{H.FEAT}|{H.COLS}|{H.CLO}-{H.CHI}-{H.Q}|{ops}|{cfg.TAG}'


def _load():
    f = os.path.join(paths.RAW_DIR, CACHE_FILE)
    if not _mem and os.path.exists(f) and not FRESH:
        _mem.update(json.load(open(f, encoding='utf-8')))
    return f


def _store(f):
    old = json.load(open(f, encoding='utf-8')) if os.path.exists(f) else {}
    tmp = f + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as h:
        json.dump({**old, **_mem}, h, indent=0)
    os.replace(tmp, f)


def inner_ap(meth, m, val, k, draws):
    """AP of every setting held by `meth`, target m hidden, inner target val. Returns (draws, settings) or None."""
    y, OP, M = H.y, H.OP, H.M; lab = cfg.train_y(y); out = []; init = H.INIT_SEED
    H.EXCL = (m,)
    try:
        for dr in range(draws if k > 0 else 1):
            S = H.make_shots(k, DRAW_SEED + dr); H.INIT_SEED = DRAW_SEED + dr      # neural models: one initialisation per draw
            meth.fit_fold(val, S, k); sc, yy = [], []
            for g in cfg.label_ops(H.OPS):
                src = np.where((OP == g) & H.src_mask(val) & (y == 0))[0]
                I = np.setdiff1d(np.where((OP == g) & (M == val))[0], S[(val, g)])
                if len(I) == 0 or len(src) < 5:
                    continue
                ctx = meth.prepare(val, g, src, S[(val, g)], k); ref = np.asarray(meth.ref(ctx))
                med = np.median(ref, 0); iqr = np.subtract(*np.percentile(ref, [75, 25], axis=0)) + 1e-9
                sc += [(H.pool(meth.score(H.ROWS[i], ctx)) - med) / iqr for i in I]; yy += list(lab[I])
            if sum(yy) == 0:
                return None
            sc = np.array(sc).reshape(len(yy), -1)
            out.append([average_precision_score(yy, sc[:, j]) for j in range(sc.shape[1])])
    finally:
        H.EXCL = (); H.INIT_SEED = init
    return np.array(out)


class Nested:
    """Wraps a method family. final(**setting) builds the method; inner(settings) yields (settings, method) groups whose
    methods score several settings at once. chosen[(m, k)] keeps the selected settings for reporting."""
    def __init__(s, family, final, inner, grid, select_k=None, draws=None, extend=None):
        s.family = family; s.final = final; s.inner = inner; s.grid = grid; s.select_k = select_k
        s.extend = {**EXTEND, **(extend or {})}; s.stochastic = family in ('DANN', 'MLP'); s.draws = DRAWS if draws is None else draws; s.chosen = {}; s._final = {}; s._inner = {}

    def _settings(s):
        out = [{}]
        for p, vals in s.grid.items():
            out = [{**o, p: v} for o in out for v in vals]
        return out

    def _score(s, settings, m, k):
        """Mean AP per setting (dict keyed by the sorted setting tuple)."""
        res = {}
        for sub, make in s.inner(settings):
            key = (_state(), repr(sub))
            if key not in s._inner:
                s._inner[key] = make()
            meth = s._inner[key]
            per = [inner_ap(meth, m, v, k, s.draws) for v in H.sources(m)]
            per = [p.mean(0) for p in per if p is not None]
            for c, v in zip(sub, np.mean(per, 0)):
                res[tuple(sorted(c.items()))] = float(v)
        return res

    def select(s, m, k):
        ks = k if s.select_k is None else s.select_k
        key = f'{s.family}|{_state()}|grid={s.grid}|draws={s.draws}|code={paths.code_version()}|m={m}|k={ks}'
        f = _load()
        if key not in _mem:
            settings = s._settings(); r = s._score(settings, m, ks)
            order = [tuple(sorted(c.items())) for c in settings]
            best = max(order, key=lambda c: r[c])                       # ties: first in the grid (strongest regularisation)
            edge, extra = {}, []
            for p, vals in s.grid.items():
                for side, at in ((0, vals[0]), (1, vals[-1])):
                    if dict(best)[p] == at:
                        edge[p] = 'low' if side == 0 else 'high'
                        if s.extend[p][side] is None:
                            edge[p] += ' (natural limit)'
                        else:
                            extra.append({**dict(best), p: s.extend[p][side]})
            if extra:                                                   # one step beyond the grid, once
                r2 = s._score(extra, m, ks); r.update(r2)
                top = max(r2, key=r2.get)
                if r2[top] > r[best]:
                    best = top
            _mem[key] = dict(setting=dict(best), ap=r[best], grid_edge=edge, all=[[dict(c), v] for c, v in r.items()])
            _store(f)
        s.chosen[(m, k)] = _mem[key]['setting']
        return s.chosen[(m, k)]

    def fit_fold(s, m, S, k):
        c = s.select(m, k); key = (_state(), repr(sorted(c.items())))
        if key not in s._final:
            s._final[key] = s.final(**c)
        s.cur = s._final[key]
        s.cur.fit_fold(m, S, k)

    def final_for(s, m, k):
        """The final method object of a fold that has been evaluated."""
        return s._final[(_state(), repr(sorted(s.chosen[(m, k)].items())))]

    def prepare(s, m, g, src, shots, k): return s.cur.prepare(m, g, src, shots, k)
    def score(s, r, c): return s.cur.score(r, c)
    def ref(s, c): return s.cur.ref(c)


# ------------------------------------------------------------------ families
def _by_c(final):
    """Group settings that differ in C only (one fit per C, scored together)."""
    def inner(settings):
        groups = {}
        for c in settings:
            groups.setdefault(tuple((p, v) for p, v in c.items() if p != 'C'), []).append(c)
        for rest, sub in groups.items():
            Cs = tuple(c['C'] for c in sub)
            yield sub, (lambda Cs=Cs, rest=rest: final(C=Cs, **dict(rest)))
    return inner


def _by_epoch(make):
    """Group settings that differ in the number of epochs only (one long run with snapshots)."""
    def inner(settings):
        groups = {}
        for c in settings:
            groups.setdefault(c.get('lam'), []).append(c)
        for lam, sub in groups.items():
            sub = sorted(sub, key=lambda c: c['epochs']); snap = tuple(c['epochs'] for c in sub)
            kw = {} if lam is None else {'lam': lam}
            yield sub, (lambda snap=snap, kw=kw: make(epochs=max(snap), snap=snap, **kw))
    return inner


def linear(family, final, **kw): return Nested(family, final, _by_c(final), {'C': C_GRID}, **kw)


def ours_a(**kw):
    from .methods_linear import LRDir
    return linear('Ours-A', lambda C: LRDir(C=C), **kw)


def ours_b(**kw):
    from .methods_linear import LRDirEB
    return linear('Ours-B', lambda C: LRDirEB(C=C), **kw)


def eb_variant(mode, wf=0.5, **kw):
    from .methods_linear import EBVar
    return linear(f'EBVar-{mode}-{wf:g}', lambda C: EBVar(mode, wf, C=C), **kw)


def lr_global(**kw):
    from .methods_linear import LRDir
    return linear('LR-global', lambda C: LRDir(C=C, norm=False), select_k=0, **kw)      # uses no shots: one selection per fold


def recording(mode, **kw):
    from .methods_recording import RecordingLR
    final = lambda C: RecordingLR(mode, C)      # one sample per recording instead of many windows: the grid goes further up
    return Nested(f'Recording-{mode}', final, _by_c(final), {'C': C_GRID + (3e-2, 1e-1, 3e-1, 1.0)}, select_k=0, extend={'C': (3e-7, 3.0)}, **kw)


def coral(**kw):
    from .methods_deep import CORALLR
    final = lambda C, a: CORALLR(C=C, a=a)
    return Nested('CORAL', final, _by_c(final), {'a': ALPHA_GRID, 'C': C_GRID}, **kw)


def dann(device='cpu', **kw):
    from .methods_deep import DeepWin
    make = lambda **q: DeepWin('dann', device=device, **q)
    return Nested('DANN', make, _by_epoch(make), {'lam': LAM_GRID, 'epochs': EPOCH_GRID}, select_k=SELECT_K_DEEP, **kw)


def mlp(device='cpu', **kw):
    from .methods_deep import DeepWin
    make = lambda **q: DeepWin('mlp_dn', device=device, **q)
    return Nested('MLP', make, _by_epoch(make), {'epochs': EPOCH_GRID}, select_k=SELECT_K_DEEP, **kw)


def ours_c(device='cpu', **kw):
    from .methods_linear import Fuse
    return Fuse(ours_b(**kw), dann(device, **kw))
