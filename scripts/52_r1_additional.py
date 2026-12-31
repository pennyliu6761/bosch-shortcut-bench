"""Revision R1, additional exploratory runs (docs/PROTOCOL_R1.md, Amendment 5). Linear models only; needs steps X0-X8.
Raw results go to <work>/results_r1/raw/x9_*.csv, tables to <work>/results_r1/paper_tables/X_*.md.

    uv run python scripts/52_r1_additional.py            run everything that is missing, then write the tables
    uv run python scripts/52_r1_additional.py --tables   tables only
"""
import os, sys
os.environ['BSB_RESULTS'] = 'results_r1'
import _common, importlib, time
import numpy as np, pandas as pd
from bsb import harness as H, cfg, paths, nested as N, fixedtest as X
from bsb.methods_linear import LRDir, LRDirEB, EBVar, stats, src_machines, clear_cache
from bsb.methods_deep import CORALLR

E50 = importlib.import_module('50_r1_experiments')
OP, M, KS = H.OP, H.M, (0, 1, 3, 5)
MEAN = 'mean of the 3 machines'


class Args: quick = False; seeds = 5; redo = False; methods = None; device = 'cpu'


# ------------------------------------------------------------------ variants
_c = {}


def eb_ratio_calibrated(m):
    """Ratio of the between- to the within-machine variance, each averaged over the operations before dividing. The between-machine
    estimate of one operation has a single degree of freedom, so the median of the ratios (eb_ratio) is biased downward."""
    m = H.EXCL[0] if H.EXCL else m
    if m not in _c:
        srcm = [q for q in H.MACH if q != m]; b, w = [], []
        for g in H.OPS:
            F = [np.where((OP == g) & (M == q) & (H.y == 0))[0] for q in srcm]
            if min(map(len, F)) < 5:
                continue
            R = [np.array([H.WX[H.ROWS[i]].mean(0) for i in f]) for f in F]; v = np.mean([r.var(0) for r in R], 0)
            b.append(np.var([r.mean(0) for r in R], 0, ddof=1) - v * np.mean([1 / len(f) for f in F])); w.append(v)
        _c[m] = np.maximum(np.mean(b, 0), 0) / (np.mean(w, 0) + 1e-9)
    return _c[m]


class Weighted(EBVar):
    """mode 'cal': calibrated EB weight. The pooled source mean is the average of two machines, so the variance of the target level
    around it is 1.5 times the between-machine variance. mode 'fixed_mean' / 'fixed_var': fixed weight for one moment only."""
    def prepare(s, m, g, src, shots, k):
        sm = src_machines(src); mu0, sd0 = s._pooled(src, sm)
        if k == 0:
            return dict(mu=mu0, sd=sd0, src=src, sm=sm)
        mus, sds = stats(shots); t = 1.5 * k * eb_ratio_calibrated(m); w = t / (t + 1) if s.mode == 'cal' else s.wf
        mu = mus if s.mode == 'fixed_var' else w * mus + (1 - w) * mu0
        sd = sds if s.mode == 'fixed_mean' else np.sqrt(w * sds ** 2 + (1 - w) * sd0 ** 2)
        return dict(mu=mu, sd=sd, src=src, sm=sm)


def weighted(mode, wf=0.25): return N.linear(f'X9-{mode}-{wf:g}', lambda C: Weighted(mode, wf, C=C))


def inner_t1():
    """Ours-B whose C is selected with t = 1, so that no statistic of the inner target enters the weight."""
    return N.Nested('X9-innert1', lambda C: LRDirEB(C=C), N._by_c(lambda C: EBVar('t1', C=C)), {'C': N.C_GRID})


def coral_wide():
    f = lambda C, a: CORALLR(C=C, a=a)
    return N.Nested('CORAL-wide', f, N._by_c(f), {'a': (0.0003, 0.001, 0.003, 0.01) + N.ALPHA_GRID, 'C': (1e-7, 3e-7) + N.C_GRID}, extend={'a': (0.0001, None), 'C': (3e-8, 3e-2)})


# ------------------------------------------------------------------ runs
def permutations():
    """Ours-B, permuted labels for the classifier. The permutation of the original confirmation (generator seed 7) with the
    settings of this study, and 20 permutations (seeds [2027, p]) with the original settings (48 bands, original selection of C)."""
    f = os.path.join(paths.RAW_DIR, 'x9_permutation.csv'); rows = pd.read_csv(f).to_dict('records') if os.path.exists(f) else []
    done = {(r['settings'], r['perm']) for r in rows}; y0 = H.y.copy()
    for settings, view in (('this study', 'merged'), ('original', None)):
        todo = [p for p in [-7] + (list(range(20)) if settings == 'original' else []) if (settings, p) not in done]
        if not todo:
            continue
        H.setup('main', cols=view)
        for p in todo:
            clear_cache(); rng = np.random.default_rng(7 if p == -7 else [2027, p]); ty = y0.copy()
            for m in H.MACH:
                i = np.where(M == m)[0]; ty[i] = rng.permutation(y0[i])
            cfg.TRAIN_Y = ty; cfg.TAG = f'x9-{settings}-{p}'
            try:
                me = N.ours_b() if settings == 'this study' else LRDirEB(C=None, grid=(1e-5, 3e-5, 1e-4, 3e-4, 1e-3))
                rows += [dict(settings=settings, perm=p, **r) for r in X.evaluate(me, 'Ours-B', ks=(0, 3), seeds=2, control=False, keep=False, verbose=False)]
            finally:
                cfg.TRAIN_Y = None; cfg.TAG = ''; clear_cache()
            pd.DataFrame(rows).to_csv(f, index=False); print('   permutation', settings, p, flush=True)


def experiments():
    a = Args; t0 = time.time(); H.setup('main', cols='merged')
    E50.run('x9_weights', [('Calibrated EB weight', lambda: weighted('cal')), ('Fixed w = 0.25, mean only', lambda: weighted('fixed_mean')),
                           ('Fixed w = 0.25, variance only', lambda: weighted('fixed_var')), ('Ours-B, C selected with ratio = 1', inner_t1)], (1, 3, 5), a, control=False)
    E50.run('x9_coral', [('CORAL + LR, wider grid', coral_wide)], KS, a, control=False)
    for view, exp in ((None, 'x9_bands48'), ('ge75', 'x9_bands75')):
        H.setup('main', cols=view); E50.run(exp, [('Ours-A', N.ours_a)], KS, a, control=False)
    permutations(); H.setup('main', cols='merged'); print(f'runs finished in {(time.time() - t0) / 60:.0f} min', flush=True)


# ------------------------------------------------------------------ tables
def tables():
    P = importlib.import_module('70_r1_paper_tables'); S = P.S; f, iv = P.f, P.iv; B = S.Boot(2000, 5)
    get = lambda *n: [r for q in n for r in S.scores(q)]
    main, eb, dur, w9, c9 = get('main'), get('eb_ablation'), get('duration'), get('x9_weights'), get('x9_coral')

    def diff(A, a, ka, Bq, b, kb):
        """Mean over ks of AP(a) - AP(b), averaged over the machines; ka and kb may differ (k = 1 against k = 0)."""
        ga, gb = S.group(A), S.group(Bq); D = []
        for m in H.MACH:
            D.append(np.mean([B.metric(ga[(a, i, m)], 'ap')[0] - B.metric(gb[(b, j, m)], 'ap')[0] for i, j in zip(ka, kb)], 0))
        d = np.mean(D, 0); c = S.ci(d); return f'{f(d[0], sign=True)} {iv(c["ci_low"], c["ci_high"])}'

    def ap(recs, a, k):
        q = pd.DataFrame([(r['seed'], r['ap'] if 'ap' in r else np.nan) for r in recs if r['method'] == a and r['k'] == k]); return q

    def cell(name, a, k):
        d = pd.read_csv(os.path.join(paths.RAW_DIR, name + '.csv')); q = d[(d.method == a) & (d.k == k)].groupby('seed').ap.mean()
        return f'{f(q.mean())} ± {f(q.std())}' if q.std() > 1e-12 else f(q.mean())
    # 1 rules at k = 1 against methods that use no target recording
    R = [(eb, 'Shots only (w=1, = Ours-A)', 'Shots only (Ours-A)'), (eb, 'EB per-feature t (Ours-B)', 'EB, per-feature ratio (Ours-B)'), (eb, 'EB t=1', 'Ratio = 1 (w = k / (k + 1))'), (eb, 'Fixed w=0.5', 'Fixed w = 0.50'),
         (eb, 'Fixed w=0.25', 'Fixed w = 0.25'), (w9, 'Calibrated EB weight', 'EB, calibrated ratio'), (eb, 'EB scalar t', 'EB, one ratio for all features'), (eb, 'EB mean only', 'EB, mean only'),
         (eb, 'EB variance only', 'EB, variance only'), (eb, 'EB + between-recording variance', 'EB, corrected shot variance'), (eb, 'Shots + between-recording variance, no shrinkage', 'Shots only, corrected shot variance'),
         (eb, 'Fixed w=0.75', 'Fixed w = 0.75'), (eb, 'Pooled only (w=0)', 'Pooled source (w = 0)')]
    P.md('X_k1_vs_no_target', 'Rules at k = 1 against methods without target recordings', pd.DataFrame([[lab, diff(q, m, (1,), main, 'Ours-B', (0,)), diff(q, m, (1,), main, 'LR, global norm', (0,)), diff(q, m, (1,), eb, 'Pooled only (w=0)', (1,))] for q, m, lab in R],
         columns=['Rule at k = 1', 'minus Ours-A/B, k = 0', 'minus LR-global', 'minus pooled source (w = 0)']))
    # 2 weights
    s0 = 'Shots only (w=1, = Ours-A)'; e0 = 'EB per-feature t (Ours-B)'; rows = []
    for m in dict.fromkeys(r['method'] for r in w9):
        for k in (1, 3, 5):
            rows.append([m, k, cell('x9_weights', m, k), diff(w9, m, (k,), eb, s0, (k,)), diff(w9, m, (k,), eb, e0, (k,))])
    q = []
    for m in dict.fromkeys(r['method'] for r in w9):
        q.append([m, diff(w9, m, (1, 3, 5), eb, e0, (1, 3, 5))])
    P.md('X_weights_mean', 'Additional rules minus Ours-B, mean of k = 1, 3, 5', pd.DataFrame(q, columns=['Rule', 'minus Ours-B']))
    P.md('X_one_moment', 'Fixed w = 0.25: both moments minus one moment', pd.DataFrame([[k] + [diff(eb, 'Fixed w=0.25', (k,), w9, f'Fixed w = 0.25, {o} only', (k,)) for o in ('variance', 'mean')] for k in (1, 3, 5)], columns=['k', 'Both − variance only', 'Both − mean only']))
    P.md('X_source_only', 'CORAL + LR minus LR-global', pd.DataFrame([[lab, diff(get('main'), 'CORAL + LR', q, get('main'), 'LR, global norm', q)] for lab, q in (('Mean of k = 1, 3, 5', (1, 3, 5)), ('k = 1', (1,)), ('k = 3', (3,)), ('k = 5', (5,)))], columns=['k', 'Difference']))
    P.md('X_one_shot_loss', 'Ours-A, k = 1 minus k = 0', pd.DataFrame([[lab, diff(get(n), 'Ours-A', (1,), get(n), 'Ours-A', (0,))] for lab, n in (('Main run', 'main'), ('Confirmation 1', 'conf1'), ('Confirmation 2', 'conf2'))], columns=['Run', 'Difference']))
    P.md('X_weights', 'Additional rules for the target statistics', pd.DataFrame(rows, columns=['Rule', 'k', 'AP', 'minus shots only', 'minus Ours-B']))
    # 3 Ours-A and Ours-B under other bands
    rows = []
    for lab, x, o in (('48 bands, not merged', 'x9_bands48', 'bands_original'), ('Bands above 75 Hz', 'x9_bands75', 'bands_above75hz')):
        rows.append([lab, 'Ours-A'] + [cell(x, 'Ours-A', k) for k in KS]); rows.append([lab, 'Ours-B'] + [cell(o, 'Ours-B', k) for k in KS])
        rows.append([lab, 'Ours-B − Ours-A', '–'] + [diff(get(o), 'Ours-B', (k,), get(x), 'Ours-A', (k,)) for k in KS[1:]])
        rows.append([lab, 'Ours-A, k − Ours-A, k = 0', '–'] + [diff(get(x), 'Ours-A', (k,), get(x), 'Ours-A', (0,)) for k in KS[1:]])
    rows.append(['46 merged bands (main)', 'Ours-A, k − Ours-A, k = 0', '–'] + [diff(main, 'Ours-A', (k,), main, 'Ours-A', (0,)) for k in KS[1:]])
    P.md('X_bands_ours_a', 'Ours-A under other bands', pd.DataFrame(rows, columns=['Features', 'Quantity'] + [f'k = {k}' for k in KS]))
    # 4 CORAL with a wider grid
    P.md('X_coral_wide', 'CORAL + LR with a wider grid', pd.DataFrame([['Common grid'] + [cell('main', 'CORAL + LR', k) for k in KS], ['Wider grid'] + [cell('x9_coral', 'CORAL + LR, wider grid', k) for k in KS],
         ['Ours-C − wider grid'] + [diff(main, 'Ours-C', (k,), c9, 'CORAL + LR, wider grid', (k,)) for k in KS]], columns=['CORAL + LR'] + [f'k = {k}' for k in KS]),
         'Mean of k = 1, 3, 5, Ours-C − wider grid: ' + diff(main, 'Ours-C', (1, 3, 5), c9, 'CORAL + LR, wider grid', (1, 3, 5)))
    q = []
    for lab, n, m in (('Common grid', 'main', 'CORAL + LR'), ('Wider grid', 'x9_coral', 'CORAL + LR, wider grid')):
        d = pd.read_csv(os.path.join(paths.RAW_DIR, n + '.csv')); d = d[d.method == m]
        q += [[lab, t] + [f(d[(d.machine == t) & (d.k == k)].ap.mean()) for k in KS] for t in H.MACH]
    P.md('X_coral_wide_machines', 'CORAL + LR per target machine', pd.DataFrame(q, columns=['Grid', 'Target'] + [f'k = {k}' for k in KS]))
    # 5 duration rule
    w4 = get('window_4096'); P.md('X_duration', 'Duration rule minus CORAL + LR', pd.DataFrame([[lab] + [diff(dur, 'Duration only', (k,), q, 'CORAL + LR', (k,)) for k in KS] + [diff(dur, 'Duration only', (1, 3, 5), q, 'CORAL + LR', (1, 3, 5))] for lab, q in (('Main features', main), ('4,096-sample windows', w4))],
         columns=['Features of CORAL + LR'] + [f'k = {k}' for k in KS] + ['Mean of k = 1, 3, 5']))
    # 6 paired trimming control: share of normal recordings whose own score rises when they are trimmed
    tr = [r for r in S.scores('trim') if r['k'] == 3]; rows = []
    for m in P.order(list(dict.fromkeys(r['method'] for r in tr))):
        v = [f(np.mean([np.mean((t > s) + 0.5 * (t == s)) for r in tr if r['method'] == m for s, t in [(r['score'][~np.isnan(r[e])], r[e][~np.isnan(r[e])])]])) for e in ('arr_ex:r:rand:0.85', 'arr_ex:w:drop:0.85')]
        rows.append([P.nm(m)] + v)
    P.md('X_paired_tc', 'Share of normal test recordings whose own score rises, k = 3', pd.DataFrame(rows, columns=['Method', 'Raw signal cut to 85%', 'Same share of windows removed at random']))
    # 7 AP after length matching, with the rank of each method
    a = P.tab('ap_length_matched_effects'); a = a[(a.role == 'primary') & (a.target == MEAN) & (a.k == 3)].set_index('method'); r1, r2 = a.ap.rank(ascending=False), a.ap_matched.rank(ascending=False)
    P.md('X_matched_rank', 'AP and rank before and after length matching, k = 3', pd.DataFrame([[P.nm(m), f(a.ap[m]), int(r1[m]), f(a.ap_matched[m]), int(r2[m])] for m in P.order(list(a.index))], columns=['Method', 'AP', 'Rank', 'AP, matched', 'Rank, matched']))
    # 8 permutations
    d = pd.read_csv(os.path.join(paths.RAW_DIR, 'x9_permutation.csv')); d = d.groupby(['settings', 'perm', 'k'])[['auroc', 'ap']].mean().reset_index(); rows = []
    for st, grp in d.groupby('settings', sort=False):
        for k, g in grp.groupby('k'):
            o = g[g.perm == -7].iloc[0]; z = g[g.perm != -7]
            rows.append([st, k, f(o.auroc), f(o.ap)] + ([f'{f(z.auroc.mean())} ± {f(z.auroc.std())}', f'{f(z.auroc.min())}–{f(z.auroc.max())}', int((z.auroc >= o.auroc).sum())] if len(z) else ['–'] * 3))
    P.md('X_permutation', 'Permuted labels: original permutation and original settings, Ours-B', pd.DataFrame(rows, columns=['Settings', 'k', 'Original permutation, AUROC', 'AP', '20 permutations, AUROC', 'Range', 'At or above original']))
    # 9 EB weights (needs the feature files; skipped if they are missing)
    try:
        H.setup('main', cols='merged')
    except FileNotFoundError:
        print('X_eb_calibration skipped: feature files not found'); return
    from bsb.methods_linear import eb_ratio
    q = []
    for m in H.MACH:
        a, b = eb_ratio(m), eb_ratio_calibrated(m); q.append([m, f(np.median(a), 2), f(np.median(b), 2)] + [f(np.median(x), 2) for k in (1, 3, 5) for x in (k * a / (k * a + 1), 1.5 * k * b / (1.5 * k * b + 1))])
    P.md('X_eb_calibration', 'EB weight and calibrated EB weight', pd.DataFrame(q, columns=['Target', 'Median t̂', 'Median calibrated ratio'] + [f'{n}, k = {k}' for k in (1, 3, 5) for n in ('w', 'calibrated w')]))


if __name__ == '__main__':
    if '--tables' not in sys.argv:
        experiments()
    tables(); print('tables -> results_r1/paper_tables/X_*.md')
