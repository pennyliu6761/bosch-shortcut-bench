"""Revision R1 experiments (docs/PROTOCOL_R1.md). Scripts 00-44 still produce the submitted version and are not needed here,
except 00 and 01 (index and features). Results go to <work>/results_r1/, never to <work>/results/.

    uv run python scripts/50_r1_experiments.py --dry-run             list the steps
    uv run python scripts/50_r1_experiments.py --quick               smoke test (1 seed, few settings) -> results_r1_quick/
    uv run python scripts/50_r1_experiments.py --only X0             one or more steps
    uv run python scripts/50_r1_experiments.py                       everything that is not finished yet

An interrupted run continues where it stopped: finished (step, method) pairs are skipped if they have all k
and seeds. --redo runs the chosen steps again, including the selection of hyper-parameters and the trimmed features. Every row
stores a fingerprint of the code; a warning appears when finished rows come from another version.
Steps
  X0   main comparison: fixed test set, shared C grid, one nested selection rule, label-free EB baseline, duration rule
  X0S  the submitted settings and the submitted inner selection, on the same fixed test set
  X0V  the submitted DANN and Ours-C settings with a new initialisation per seed (added after X0, exploratory)
  X0D  DANN training curves for 30 epochs
  X0I  spread caused by the initialisation of the neural models alone
  X1   shrinkage rules (adds variance-only and between-recording variants), and accuracy of the target statistics
  X1F  fusion pairs and weights      X1C  fixed-C sweep      X1P  window range and pooling
  X3   permuted source labels: classifier only / whole method, independent permutations
  X4   trimming control: windows removed vs raw signal cut; fractions drawn from the anomalies; both ends cut
  X5   representations with one vector per recording (whole-segment spectrum, window statistics, position-aligned windows)
  X6   representation parameters: original 48 bands per axis; bands above 75 Hz; 24 bands; 4,096-sample windows
  X7   confirmations 1 and 2 with the revised settings
  X8   run time: offline selection and training vs scoring one recording
"""
import os, sys
_QUICK = '--quick' in sys.argv
os.environ['BSB_RESULTS'] = 'results_r1_quick' if _QUICK else 'results_r1'
import _common, argparse, json, time
import numpy as np, pandas as pd
from _common import Timer
from bsb import harness as H, cfg, paths, nested as N, fixedtest as X

VIEW = 'merged'                       # feature view of the revised main analysis (FFT-empty bands merged)
KS = (0, 1, 3, 5, 10)
SUB = ('w:rand:0.75', 'w:rand:0.95', 'w:end:0.85', 'w:start:0.85', 'w:end:0.70', 'w:rand:delta', 'w:both:delta', 'w:drop:0.85', 'w:drop:delta')
RAW = ('r:rand:0.85', 'r:rand:delta', 'r:both:delta')
W_RAW_PAIR = ('w:rand:0.85',)         # same draws as r:rand:0.85, for a direct comparison
STEPS = ('X0', 'X0S', 'X0V', 'X0D', 'X0I', 'X1', 'X1F', 'X1C', 'X1P', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8')
N_PERM = 20
N_INIT = 10
MATCHED = ('r:rand:delta',)           # primary shortening for the AP comparison (protocol, Section 5)
REF = ('w:drop:0.85',)                # reference with fewer windows, for the primary trimming control


def run(exp, methods, ks, a, after=None, **kw):
    """Evaluate (name, factory) pairs, save after each method, skip the finished ones. after(name, method) is called once per
    method that was run."""
    sv = H.Saver(exp, append=True); res = []; code = paths.code_version()
    ks = tuple(k for k in ks if k in (0, 3)) if a.quick else tuple(ks); seeds = 1 if a.quick else a.seeds
    done = set() if sv.prev is None or a.redo else set(zip(sv.prev.method, sv.prev.k, sv.prev.seed))
    if done and set(sv.prev.get('code', ['?'])) != {code}:
        print(f'   WARNING {exp}: finished rows come from another version of the code; use --redo to replace them', flush=True)
    for name, make in methods:
        if a.methods and name not in a.methods:
            continue
        if all((name, k, sd) in done for k in ks for sd in range(seeds)):
            print(f'{exp} | {name}: already finished', flush=True); continue
        with Timer(f'{exp} | {name}'):
            me = make if kw.get('groups') is not None else make()
            r = X.evaluate(me, name, ks=ks, seeds=seeds, **kw)
        for x in r:
            x['code'] = code
        res += r; sv(res)
        if after:
            after(name, me)


def singles(a):
    from bsb.methods_linear import WZ, WPCA, WKNN, EBNormOnly
    return [('Window Z-distance', WZ), ('Window PCA reconstruction', WPCA), ('Window kNN bank', WKNN),
            ('EB norm only', EBNormOnly), ('LR, global norm', N.lr_global), ('CORAL + LR', N.coral),
            ('MLP + domain norm', lambda: N.mlp(a.device)), ('DANN', lambda: N.dann(a.device)),
            ('Ours-A', N.ours_a), ('Ours-B', N.ours_b), ('Ours-C', lambda: N.ours_c(a.device))]


def pick(a, *names):
    d = dict(singles(a)); return [(n, d[n]) for n in names]


def duration_rule(ks, seeds):
    """Duration-only rule on the fixed test set: minus length over the median length of the k shots (k = 0: source)."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    y, OP, M = H.y, H.OP, H.M; n = H.d.n.values.astype(float); out = []
    for k in ks:
        for sd in range(seeds):
            S = H.make_shots(k, sd); P = H.make_shots(max(X.POOL, k), sd)
            for m in H.MACH:
                s = np.full(len(y), np.nan)
                for g in H.OPS:
                    ref = S[(m, g)] if k > 0 else np.where((OP == g) & (M != m) & (y == 0))[0]
                    I = np.setdiff1d(np.where((OP == g) & (M == m))[0], P[(m, g)]); s[I] = -n[I] / np.median(n[ref])
                te = np.where(~np.isnan(s))[0]
                out.append(dict(method='Duration only', k=k, seed=sd, machine=m, auroc=roc_auc_score(y[te], s[te]),
                                ap=average_precision_score(y[te], s[te]), idx=te, score=s[te], arr_tscore=np.full(len(te), np.nan)))
    return out


# ------------------------------------------------------------------ steps
def x0(a):
    H.setup('main', cols=VIEW)
    from bsb.methods_dtw import DTWTemplate
    run('main', singles(a), KS, a, extra=REF)
    H.Saver('duration', append=False)(duration_rule((0, 3) if a.quick else KS, 1 if a.quick else a.seeds))
    from bsb.features import band_table
    band_table().to_csv(os.path.join(paths.TABLE_DIR, 'frequency_bands.csv'), index=False)
    if not a.skip_dtw:
        run('main', [('DTW templates', DTWTemplate)], KS, a, extra=REF)


def x0s(a):
    from bsb.methods_linear import LRDir, LRDirEB, Fuse
    from bsb.methods_deep import CORALLR, DeepWin
    H.setup('main')                                       # submitted settings, submitted features (48 bands per axis)
    dann = lambda: DeepWin('dann', device=a.device)
    run('submitted_settings', [
        ('LR, global norm', lambda: LRDir(C=None, norm=False)), ('CORAL + LR', lambda: CORALLR(C=1e-3)), ('DANN', dann),
        ('Ours-A', lambda: LRDir(C=None, grid=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2))),
        ('Ours-B', lambda: LRDirEB(C=None, grid=(1e-5, 3e-5, 1e-4, 3e-4, 1e-3))),
        ('Ours-C', lambda: Fuse(LRDirEB(C=1e-5), dann()))], KS, a, vary_init=False)
    H.setup('main', cols=VIEW)                            # shared grid, submitted inner selection
    G = N.C_GRID; f = os.path.join(paths.TABLE_DIR, 'submitted_inner_selection_C.csv')
    def keep(name, me):             # written after every method and merged, so that an interrupted run loses nothing
        new = pd.DataFrame([dict(method=name, target=m, C=C) for m, C in me.chosen.items()])
        if os.path.exists(f):
            old = pd.read_csv(f); new = pd.concat([old[old.method != name], new])
        new.to_csv(f, index=False)
    run('submitted_inner_selection', [
        ('LR, global norm', lambda: LRDir(C=None, norm=False, grid=G)), ('Ours-A', lambda: LRDir(C=None, grid=G)),
        ('Ours-B', lambda: LRDirEB(C=None, grid=G))], KS, a, after=keep)


def x0v(a):
    """Added after X0 (protocol, Amendments): same as X0S for DANN and Ours-C, but initialised with the shot seed."""
    from bsb.methods_linear import LRDirEB, Fuse
    from bsb.methods_deep import DeepWin
    H.setup('main'); dann = lambda: DeepWin('dann', device=a.device)
    run('submitted_settings_new_init', [('DANN', dann), ('Ours-C', lambda: Fuse(LRDirEB(C=1e-5), dann()))], KS, a)
    H.setup('main', cols=VIEW)


def x0d(a):
    """Curves for the selected lambda: training loss and discriminator accuracy, and inner validation AP after every epoch."""
    from bsb.methods_deep import DeepWin
    H.setup('main', cols=VIEW); rows = []; sel = N.dann(a.device, **({'draws': 1} if a.quick else {})); E = 8 if a.quick else 30
    for m in H.MACH:
        lam = sel.select(m, N.SELECT_K_DEEP)['lam']
        for val in H.sources(m):
            meth = DeepWin('dann', epochs=E, lam=lam, device=a.device, snap=range(1, E + 1), log=True)
            v = N.inner_ap(meth, m, val, N.SELECT_K_DEEP, 1 if a.quick else N.DRAWS)
            if v is not None:
                rows += [dict(target=m, inner_target=val, draw=q, lam=lam, **h, inner_ap=v[q, e]) for q, r in enumerate(meth.runs) for e, h in enumerate(r)]
        full = DeepWin('dann', epochs=E, lam=lam, device=a.device, log=True)
        for sd in range(1 if a.quick else a.seeds):
            H.INIT_SEED = sd; full.fit_fold(m, H.make_shots(N.SELECT_K_DEEP, sd), N.SELECT_K_DEEP)
        H.INIT_SEED = None
        rows += [dict(target=m, inner_target='(final model)', draw=q, lam=lam, **h) for q, r in enumerate(full.runs) for h in r]
        print('X0D', m, 'done', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(paths.RAW_DIR, 'dann_curves.csv'), index=False)


def x0i(a):
    """k = 3, shots of seed 0 fixed; only the initialisation (and batch order) of the neural models changes."""
    H.setup('main', cols=VIEW); f = os.path.join(paths.RAW_DIR, 'init_seeds.csv'); rows = []; shots = H.make_shots; n = 2 if a.quick else N_INIT
    H.make_shots = lambda k, seed: shots(k, seed if seed >= N.DRAW_SEED else 0)        # inner draws (seeds from 100) are unchanged
    try:
        for name, make in pick(a, 'MLP + domain norm', 'DANN', 'Ours-C'):
            with Timer(f'init_seeds | {name}'):
                rows += X.evaluate(make(), name, ks=(3,), seeds=n, control=False, keep=False, verbose=False)
            pd.DataFrame(rows).rename(columns={'seed': 'init_seed'}).to_csv(f, index=False)
    finally:
        H.make_shots = shots


def x1(a):
    from bsb import analysis as A
    H.setup('main', cols=VIEW)
    V = [('EB per-feature t (Ours-B)', N.ours_b), ('EB scalar t', lambda: N.eb_variant('scalar')), ('EB t=1', lambda: N.eb_variant('t1')),
         ('EB mean only', lambda: N.eb_variant('mean_only')), ('EB variance only', lambda: N.eb_variant('var_only')),
         ('EB + between-recording variance', lambda: N.eb_variant('recvar')),
         ('Shots + between-recording variance, no shrinkage', lambda: N.eb_variant('recvar_shots')),
         ('Pooled only (w=0)', lambda: N.eb_variant('pooled')), ('Fixed w=0.25', lambda: N.eb_variant('fixed', 0.25)),
         ('Fixed w=0.5', lambda: N.eb_variant('fixed', 0.5)), ('Fixed w=0.75', lambda: N.eb_variant('fixed', 0.75)),
         ('Shots only (w=1, = Ours-A)', N.ours_a)]
    run('eb_ablation', V, (1, 3, 5, 10), a)
    T = paths.TABLE_DIR
    w = A.eb_weight_table(); t = A.eb_t_values(); w['median_w_k10'] = [np.median(10 * t[m] / (10 * t[m] + 1)) for m in w.target]
    w.to_csv(os.path.join(T, 'eb_weights.csv'), index=False); t.to_csv(os.path.join(T, 'eb_t_per_feature.csv'), index=False)
    A.worked_example().T.to_csv(os.path.join(T, 'worked_example.csv'), header=['value'])
    A.mechanism(ks=(1,) if a.quick else (1, 3, 5, 10), seeds=1 if a.quick else a.seeds, pool=X.POOL).to_csv(os.path.join(T, 'mechanism.csv'), index=False)


def x1f(a):
    from bsb.methods_linear import Fuse
    H.setup('main', cols=VIEW); D = lambda: N.dann(a.device)
    run('fusion', [('Ours-B + DANN, lambda=0.5', lambda: Fuse(N.ours_b(), D(), 0.5)), ('Ours-B + DANN, lambda=2', lambda: Fuse(N.ours_b(), D(), 2.0)),
                   ('Ours-A + DANN', lambda: Fuse(N.ours_a(), D())), ('CORAL + DANN', lambda: Fuse(N.coral(), D())),
                   ('Ours-B + CORAL', lambda: Fuse(N.ours_b(), N.coral())), ('EB norm only + DANN', lambda: Fuse(dict(singles(a))['EB norm only'](), D()))],
        (1, 3, 5, 10), a)


def x1c(a):
    from bsb.methods_linear import LRDir, LRDirEB
    H.setup('main', cols=VIEW)
    run('c_sweep', [(f'{n} C={C:g}', lambda c=c, C=C: c(C=C)) for C in ((1e-5,) if a.quick else N.C_GRID) for n, c in (('Ours-A', LRDir), ('Ours-B', LRDirEB))],
        (0, 1, 3), a, control=False)


def x1p(a):
    C = [('All (0-100%), max', 0.0, 1.0, 1), ('All (0-100%), top-3', 0.0, 1.0, 3), ('5-95%, top-3', 0.05, 0.95, 3), ('15-85%, max', 0.15, 0.85, 1),
         ('15-85%, top-3 (default)', 0.15, 0.85, 3), ('15-85%, top-5', 0.15, 0.85, 5), ('15-85%, mean', 0.15, 0.85, 0), ('25-75%, top-3', 0.25, 0.75, 3)]
    seeds = range(1 if a.quick else a.seeds); raw_trims(a, seeds, MATCHED)
    for label, lo, hi, q in C[-2:-1] if a.quick else C:
        H.setup('main', lo, hi, q, cols=VIEW); X.add_raw_trims(MATCHED, seeds)
        run('representation', [(f'{n} | {label}', f) for n, f in pick(a, 'EB norm only', 'Ours-B', 'CORAL + LR')], (0, 3), a, extra=REF + MATCHED)
    H.setup('main', cols=VIEW)


def x3(a):
    """Permuted source labels. scope 'classifier': only training and model selection see permuted labels (as submitted).
    scope 'full': on the source machines the permuted labels replace the true ones everywhere. DANN keeps the submitted
    lambda and epochs here, because repeating its selection for every permutation is too expensive. The neural models are
    initialised with the shot seed, as in the other steps."""
    from bsb.methods_linear import Fuse, EBNormOnly, LRDir, clear_cache
    from bsb.methods_deep import DeepWin
    H.setup('main', cols=VIEW); f = os.path.join(paths.RAW_DIR, 'permutation.csv'); g = os.path.join(paths.RAW_DIR, 'permutation_weights.npz')
    code = paths.code_version(); old = None if a.redo or not os.path.exists(f) else pd.read_csv(f, dtype={'scope': str})   # 'true' is a label, not a boolean
    if old is not None and set(old.get('code', ['?'])) != {code}:       # never mix permutations of two versions in one table
        tag = str(old.get('code', ['unknown'])[0])
        nr = 1
        while any(os.path.exists(q.replace('permutation', f'old{nr}_{tag}_permutation')) for q in (f, g)):
            nr += 1                                                     # never overwrite an earlier backup
        for q in (f, g):
            if os.path.exists(q):
                os.replace(q, q.replace('permutation', f'old{nr}_{tag}_permutation'))
        print(f'   WARNING X3: finished permutations come from another version of the code ({tag}); they were renamed and are run again', flush=True); old = None
    W = {} if old is None or not os.path.exists(g) else dict(np.load(g))
    rows = [] if old is None else [r for r in old.to_dict('records')        # a permutation without its weight vectors is run again
                                   if r['scope'] == 'full' or all(f"same_C|{r['scope']}|{r['perm']}|{m}" in W for m in H.MACH)]
    dann = lambda: DeepWin('dann', device=a.device); ks = (0, 3); true_y = H.y.copy()
    done = {(r['scope'], r['perm']) for r in rows}
    jobs = [('true', -1)] + [(s, p) for p in range(1 if a.quick else a.n_perm) for s in ('classifier', 'full')]
    for scope, p in jobs:
        if (scope, p) in done:
            continue
        t0 = time.time(); clear_cache()
        if scope != 'true':
            ty = true_y.copy(); rng = np.random.default_rng([2027, p])
            for m in H.MACH:
                i = np.where(H.M == m)[0]; ty[i] = rng.permutation(true_y[i])
            cfg.TRAIN_Y = ty; cfg.TAG = f'perm-{scope}-{p}'; cfg.FULL_Y = ty if scope == 'full' else None
        try:
            b = N.ours_b(); M = [('Ours-B', b), ('CORAL + LR', N.coral()), ('DANN (submitted setting)', dann()),
                                 ('Ours-C (DANN: submitted setting)', Fuse(N.ours_b(), dann()))]
            if scope != 'classifier':
                M.append(('EB norm only', EBNormOnly()))      # not affected by the labels of the classifier
            for name, me in M:
                for r in X.evaluate(me, name, ks=ks, seeds=1 if a.quick else 2, keep=False, verbose=False):
                    rows.append(dict(scope=scope, perm=p, code=code, **r))
            if scope != 'full':                               # same normalised training data as with true labels
                for m in H.MACH:
                    W[f'selected|{scope}|{p}|{m}'] = b.final_for(m, 3).cache[m].coef_[0]
                    c = N.ours_b(); tag, cfg.TAG = cfg.TAG, ''; keep_y, cfg.TRAIN_Y = cfg.TRAIN_Y, None
                    C0 = c.select(m, 3)['C']; cfg.TAG = tag; cfg.TRAIN_Y = keep_y
                    lr = LRDir(C=C0); lr.fit_fold(m, None, 3); W[f'same_C|{scope}|{p}|{m}'] = lr.clf.coef_[0]
        finally:
            cfg.TRAIN_Y = cfg.FULL_Y = None; cfg.TAG = ''; clear_cache()
        np.savez(g[:-4] + '_tmp.npz', **W); os.replace(g[:-4] + '_tmp.npz', g)      # weights first: the table marks a permutation as finished
        pd.DataFrame(rows).to_csv(f + '.tmp', index=False); os.replace(f + '.tmp', f)
        q = pd.DataFrame(rows).query('scope == @scope and perm == @p').groupby('method')[['auroc', 'ap']].mean().round(3)
        print(f'X3 {scope} permutation {p}: {q.to_dict("index")}  [{time.time() - t0:.0f} s]', flush=True)


def raw_trims(a, seeds, labels=RAW, feat='main'):
    """Features of the raw-signal trims; computed again when they are missing or come from another version of the code."""
    from bsb.features import extract_trimmed
    for e in labels:
        for sd in seeds:
            ff = os.path.join(paths.FEAT_DIR, f'{feat}_{e.replace(":", "-")}_s{sd}.npz')
            if a.redo or not os.path.exists(ff) or str(np.load(ff).get('code', '')) != paths.code_version(('features', 'fixedtest')):
                with Timer(f'raw trims {feat} {e} seed {sd}'):
                    extract_trimmed(e, sd, feat)


def x4(a):
    from bsb.methods_dtw import DTWTemplate
    seeds = range(1 if a.quick else a.seeds); raw_trims(a, seeds)
    H.setup('main', cols=VIEW); X.add_raw_trims(RAW, seeds)
    M = singles(a)              # every method of X0, because the reading of its TC may need the AP comparison
    run('trim', M + ([] if a.skip_dtw else [('DTW templates', DTWTemplate)]), (3,), a, extra=SUB + W_RAW_PAIR + RAW)
    H.setup('main', cols=VIEW)


def x5(a):
    """Representations with one vector per recording. k = 0: source statistics only. One draw of the trims (seed 0); the five
    seeds change the test set. The raw-signal trims are common to all four representations."""
    from bsb.features import extract_segment
    raw_trims(a, (0,)); H.setup('main', cols=VIEW); X.add_raw_trims(RAW, (0,))
    run('length_aware', [('Window statistics of a recording', lambda: N.recording('global')), ('Position-aligned windows', lambda: N.recording('aligned'))],
        (0,), a, extra=RAW + ('w:drop:0.85', 'w:rand:delta', 'w:both:delta', 'w:drop:delta'))
    note = os.path.join(paths.FEAT_DIR, 'segment_code.txt'); ver = paths.code_version(('features', 'fixedtest'))
    if a.redo or not os.path.exists(note) or open(note, encoding='utf-8').read() != ver:
        with Timer('spectra of the whole central segment'):
            extract_segment(RAW, (0,)); open(note, 'w', encoding='utf-8').write(ver)
    for feat, name in (('segment', 'Whole-segment spectrum, total energy'), ('segment_norm', 'Whole-segment spectrum, energy / length^2')):
        H.setup(feat, 0.0, 1.0); X.add_raw_trims(RAW, (0,))
        run('length_aware', [(name, lambda: N.recording('segment'))], (0,), a, extra=RAW, control=False)
    H.setup('main', cols=VIEW)


def x6(a):
    for view, exp in ((None, 'bands_original'), ('ge75', 'bands_above75hz')):
        H.setup('main', cols=view)
        run(exp, pick(a, 'EB norm only', 'CORAL + LR', 'DANN', 'Ours-B', 'Ours-C'), (0, 1, 3, 5), a)
    from bsb.features import extract
    for feat, exp in (('w4096', 'window_4096'),) + (() if a.skip_b24 else (('b24', 'bands_24'),)):       # without the neural models, to limit the run time
        note = os.path.join(paths.FEAT_DIR, f'{feat}_code.txt'); ver = paths.code_version(('features',))
        if a.redo or not os.path.exists(note) or open(note, encoding='utf-8').read() != ver:
            extract(feat, verbose=False); open(note, 'w', encoding='utf-8').write(ver)
        H.setup(feat, cols=VIEW)
        run(exp, pick(a, 'EB norm only', 'CORAL + LR', 'Ours-A', 'Ours-B'), (0, 1, 3, 5), a)
    H.setup('main', cols=VIEW)


def x7(a):
    from bsb.crossop import GROUPS
    names = ('Window kNN bank', 'EB norm only', 'CORAL + LR', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C')
    seeds = range(1 if a.quick else a.seeds)
    raw_trims(a, seeds, MATCHED); H.setup('main', cols=VIEW); X.add_raw_trims(MATCHED, seeds)
    run('conf1', pick(a, *names), (0, 1, 3, 5), a, groups=GROUPS, extra=REF + MATCHED)
    raw_trims(a, seeds, MATCHED, 'alt'); H.setup('alt'); X.add_raw_trims(MATCHED, seeds)
    run('conf2', pick(a, *names), (0, 1, 3, 5), a, extra=REF + MATCHED)
    H.setup('main', cols=VIEW)


def x8(a):
    """Offline cost (nested selection, final training) and online cost per recording (features, scoring). Run it alone."""
    from bsb.features import FEATURE_SETS, _bands, window_features
    from bsb.data import load_signal
    H.setup('main', cols=VIEW); rows = []; c = FEATURE_SETS['main']; B = _bands(c['win'], c['edges'], False)
    x = [load_signal(f) for f in H.d.f[::20]]; t = time.perf_counter()
    for s in x:
        window_features(s, c['win'], c['hop'], B)
    feat = (time.perf_counter() - t) / len(x)
    saved = dict(N._mem); k = 3; S = H.make_shots(k, 0); tmp = N.CACHE_FILE; N.CACHE_FILE = 'timing_selection.json'
    kw = {'draws': 1} if a.quick else {}
    try:
        for name, make in (('LR, global norm', lambda: N.lr_global(**kw)), ('CORAL + LR', lambda: N.coral(**kw)), ('DANN', lambda: N.dann(a.device, **kw)),
                           ('Ours-A', lambda: N.ours_a(**kw)), ('Ours-B', lambda: N.ours_b(**kw))):
            for m in H.MACH:
                f = os.path.join(paths.RAW_DIR, N.CACHE_FILE); N._mem.clear(); N._mem['timing'] = {}
                me = make(); t0 = time.perf_counter(); me.select(m, k); t1 = time.perf_counter(); me.fit_fold(m, S, k); t2 = time.perf_counter()
                n = 0; tp = ts = 0.0
                for g in H.OPS:
                    src = np.where((H.OP == g) & (H.M != m) & (H.y == 0))[0]; I = np.where((H.OP == g) & (H.M == m))[0]
                    a0 = time.perf_counter(); ctx = me.prepare(m, g, src, S[(m, g)], k); me.ref(ctx); a1 = time.perf_counter()
                    for i in I:
                        H.pool(me.score(H.ROWS[i], ctx))
                    tp += a1 - a0; ts += time.perf_counter() - a1; n += len(I)
                rows.append(dict(method=name, target=m, k=k, selection_s=t1 - t0, training_s=t2 - t1, setup_all_operations_s=tp,
                                 scoring_ms_per_recording=1000 * ts / n, features_ms_per_recording=1000 * feat))
                if os.path.exists(f):
                    os.remove(f)
            print('X8', name, 'done', flush=True)
    finally:
        N.CACHE_FILE = tmp; N._mem.clear(); N._mem.update(saved)
    pd.DataFrame(rows).to_csv(os.path.join(paths.RAW_DIR, 'runtime.csv'), index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--only', nargs='+', choices=STEPS); p.add_argument('--quick', action='store_true'); p.add_argument('--dry-run', action='store_true')
    p.add_argument('--redo', action='store_true', help='run finished methods again'); p.add_argument('--methods', nargs='+', help='only these methods')
    p.add_argument('--seeds', type=int, default=5); p.add_argument('--n-perm', type=int, default=N_PERM)
    p.add_argument('--skip-dtw', action='store_true'); p.add_argument('--skip-b24', action='store_true', help='leave out the 24-band variant of X6'); p.add_argument('--device', default='cpu')
    a = p.parse_args(); todo = a.only or STEPS; N.FRESH = a.redo
    if a.quick:
        N.DRAWS = 1; N.C_GRID = (1e-5, 1e-4, 1e-3); N.ALPHA_GRID = (0.1, 0.3); N.LAM_GRID = (0.3, 1.0); N.EPOCH_GRID = (2, 4)
        N.EXTEND['epochs'] = (1, 6); a.n_perm = 1
    if a.dry_run:
        print('steps:', *todo, '\nresults:', os.path.dirname(paths.RAW_DIR)); sys.exit()
    for s in STEPS:
        if s in todo:
            print(f'\n=== {s} ({time.strftime("%Y-%m-%d %H:%M")})', flush=True); t0 = time.time()
            globals()[s.lower()](a); print(f'=== {s} finished in {(time.time() - t0) / 60:.1f} min', flush=True)
