"""Revision R1: checks to run before the experiments (about 5-10 minutes; needs steps 00 and 01).

    uv run python scripts/51_r1_checks.py

A. The unchanged defaults still give the submitted numbers (Ours-A, Ours-B, CORAL + LR, Z-distance; k = 0 and 3).
B. The R1 options do what the protocol says. Every line must end with 'ok'.
"""
import os, sys
os.environ['BSB_RESULTS'] = 'results_r1_checks'
import _common
import numpy as np, pandas as pd
from bsb import harness as H, nested as N, fixedtest as X, paths
from bsb.features import column_view, FEATURE_SETS, _bands

bad = []


def check(text, ok, info=''):
    print(f'{text:88s} {info:28s} {"ok" if ok else "FAILED"}', flush=True)
    if not ok:
        bad.append(text)


if __name__ == '__main__':
    from bsb.methods_linear import WZ, LRDir, LRDirEB, EBVar, stats
    from bsb.methods_deep import CORALLR, DeepWin
    ref = pd.read_csv(os.path.join(os.path.dirname(paths.__file__), '..', 'results', 'raw', 'main.csv')).set_index(['method', 'k', 'seed', 'machine'])
    H.setup('main')
    for name, me in (('Window Z-distance', WZ()), ('CORAL + LR', CORALLR(C=1e-3)), ('Ours-A', LRDir(C=None, grid=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2))),
                     ('Ours-B', LRDirEB(C=None, grid=(1e-5, 3e-5, 1e-4, 3e-4, 1e-3)))):
        r = pd.DataFrame(H.evaluate(me, name, ks=(0, 3), verbose=False)).set_index(['method', 'k', 'seed', 'machine'])
        q = (r.ap.groupby(['k', 'seed']).mean().groupby('k').mean() - ref.loc[[name]].ap.groupby(['k', 'seed']).mean().groupby('k').mean()).abs().max()
        check(f'A  {name}: mean AP equals the submitted value within 0.002', q <= 0.002, f'max difference {q:.4f}')

    n = np.array([b.sum() for b in _bands(2048, FEATURE_SETS['main']['edges'], False)]); full = H.WX
    empty = np.setdiff1d(np.arange(144), column_view('main', 'merged'))
    check('B1 the merged view leaves out exactly the constant (FFT-empty) columns', np.array_equal(empty, np.where(np.ptp(full, 0) == 0)[0]), f'{len(empty)} columns')
    i = np.where((H.OP == 'OP07') & (H.M == 'M01') & (H.y == 0))[0]; mu, sd = stats(i)
    print(f'      z-score of these constant columns in the submitted code: {((full[0] - mu) / sd)[empty][0]:.3f} (0 without rounding)')
    H.setup('main', cols='merged'); check('B2 number of features in the merged view', H.WX.shape[1] == 138, str(H.WX.shape[1]))

    S1, S5 = H.make_shots(1, 2), H.make_shots(5, 2)
    check('B3 k = 1 shots are the first shots of the k = 5 pool', all(np.array_equal(S1[c], S5[c][:1]) for c in S1))
    r = pd.DataFrame([{a: v for a, v in x.items() if np.ndim(v) == 0} for x in X.evaluate(LRDir(C=1e-3, norm=False), 'LR', ks=(0, 1, 3, 5), seeds=2, verbose=False)])
    v = r.groupby(['seed', 'machine']); check('B4 the test set does not change with k', (v.n_test.nunique() == 1).all() and (v.n_anom.nunique() == 1).all())
    check('B5 LR-global has the same AP for every k on the fixed test set', (np.ptp(r.pivot_table(index=['seed', 'machine'], columns='k', values='ap'), 1) < 1e-9).all())

    N.DRAWS = 2; f = os.path.join(paths.RAW_DIR, N.CACHE_FILE)
    if os.path.exists(f):
        os.remove(f)
    A_, B_ = N.ours_a(), N.ours_b(); ra, rb = X.evaluate(A_, 'A', ks=(0,), seeds=1, verbose=False), X.evaluate(B_, 'B', ks=(0,), seeds=1, verbose=False)
    check('B6 Ours-A and Ours-B are identical at k = 0', all(np.array_equal(p['score'], q['score']) for p, q in zip(ra, rb)))
    H.EXCL = ('M01',); hid = H.src_mask('M02'); s = H.sources('M02'); H.EXCL = ()
    check('B7 the target machine is hidden during selection', not (hid & (H.M == 'M01')).any() and s == ['M03'])
    X0 = H.WX.copy(); t = H.M[H.WF] == 'M01'
    one = N.inner_ap(LRDirEB(C=(1e-5, 1e-3)), 'M01', 'M02', 3, 1)
    from bsb.methods_linear import clear_cache, eb_ratio
    H.WX[t] = np.random.default_rng(0).normal(size=(t.sum(), H.WX.shape[1])); clear_cache()
    two = N.inner_ap(LRDirEB(C=(1e-5, 1e-3)), 'M01', 'M02', 3, 1); H.WX[:] = X0; clear_cache()
    check('B8 replacing the target data by noise does not change the selection score', np.allclose(one, two))
    sep = [N.inner_ap(LRDirEB(C=c), 'M01', 'M02', 3, 1)[0, 0] for c in (1e-5, 1e-3)]
    check('B9 scoring several C values together equals scoring them one by one', np.allclose(one[0], sep, atol=1e-4))
    S = H.make_shots(3, 0); a = DeepWin('dann', epochs=4, snap=(2, 4)); a.fit_fold('M03', S, 3); b = DeepWin('dann', epochs=2); b.fit_fold('M03', S, 3)
    rr = H.ROWS[0]; check('B10 a snapshot after 2 epochs equals a model trained for 2 epochs', np.allclose(a.score(rr, {})[:, 0], b.score(rr, {}), atol=1e-5))
    g = 'OP07'; src = np.where((H.OP == g) & (H.M != 'M02') & (H.y == 0))[0]; sh = S[('M02', g)]
    P = {q: EBVar(q).prepare('M02', g, src, sh, 3) for q in ('eb', 'var_only', 'mean_only', 'recvar', 'recvar_shots')}; m0, s0 = stats(sh)
    check('B11 variance-only: shot mean with the EB scale', np.array_equal(P['var_only']['mu'], m0) and np.array_equal(P['var_only']['sd'], P['eb']['sd']))
    check('B12 mean-only: EB mean with the shot scale', np.array_equal(P['mean_only']['mu'], P['eb']['mu']) and np.array_equal(P['mean_only']['sd'], s0))
    check('B13 adding between-recording variance never lowers the scale', (P['recvar']['sd'] >= P['eb']['sd'] - 1e-6).all() and (P['recvar_shots']['sd'] >= s0 - 1e-6).all())
    j = np.where(H.y == 0)[0][:200]; e = [X.trim_spec(q, 'w:both:delta', 0) for q in j]
    check('B14 raw and window trims use the same cut', all(X.trim_spec(q, 'w:rand:delta', 1) == X.trim_spec(q, 'r:rand:delta', 1) for q in j))
    check('B15 the drawn fractions come from the 70 anomalous recordings', all(np.isclose(X.DELTA[H.y == 1], rho).any() for _, rho in e) and (H.y == 1).sum() == 70)
    y0 = H.y.copy(); from bsb import cfg
    ty = y0.copy(); rng = np.random.default_rng(0)
    for m in H.MACH:
        q = np.where(H.M == m)[0]; ty[q] = rng.permutation(y0[q])
    cfg.TRAIN_Y = cfg.FULL_Y = ty; cfg.TAG = 'check'; from bsb.methods_linear import EBNormOnly
    p = X.evaluate(EBNormOnly(), 'p', ks=(3,), seeds=1, verbose=False); cfg.TRAIN_Y = cfg.FULL_Y = None; cfg.TAG = ''; clear_cache()
    check('B16 whole-method permutation: true labels are restored, target anomaly counts unchanged', np.array_equal(H.y, y0) and [x['n_anom'] for x in p] == [34, 27, 9])
    a = [X.trim_rows(q, 'w:drop:0.85', 0) for q in j] + [X.trim_rows(q, 'w:drop:delta', 0) for q in j]
    check('B17 windows removed at random stay in temporal order', all((np.diff(q) > 0).all() for q in a))
    check('B18 every trim mode uses the same retained fraction for a recording', all(len({X.trim_spec(q, f'{s}:{o}:delta', 2)[1] for s, o in
          (('w', 'rand'), ('r', 'rand'), ('w', 'both'), ('r', 'both'), ('w', 'drop'))}) == 1 for q in j))
    n = [abs(len(X.trim_rows(q, 'w:drop:delta', 0)) - len(X.trim_rows(q, 'w:rand:delta', 0))) for q in j]
    check('B19 random removal and trimming keep the same number of windows', max(n) == 0, f'max difference {max(n)}')
    d = DeepWin('dann', epochs=1); u, v = X.evaluate(d, 'd', ks=(0,), seeds=2, control=False, verbose=False)[::3]
    q = np.intersect1d(u['idx'], v['idx']); g = lambda r: r['score'][np.isin(r['idx'], q)]
    check('B20 neural models get a new initialisation for every seed, also at k = 0', not np.allclose(g(u), g(v)))
    u, v = X.evaluate(d, 'd', ks=(0,), seeds=2, control=False, verbose=False, vary_init=False)[::3]; q = np.intersect1d(u['idx'], v['idx'])
    check('B21 the submitted settings keep initialisation seed 0', np.array_equal(g(u), g(v)))
    e = DeepWin('dann', epochs=2, log=True); e.fit_fold('M03', S, 3); b.fit_fold('M03', S, 3)
    check('B22 recording the training curve does not change the training', np.allclose(e.score(rr, {}), b.score(rr, {})) and
          all(0 <= h['domain_acc_target'] <= 1 for h in e.runs[0]))
    L_ = N.lr_global(); w = pd.DataFrame([{o: p for o, p in x.items() if np.ndim(p) == 0} for x in X.evaluate(L_, 'L', ks=(0, 3, 5), seeds=1, control=False, verbose=False)])
    check('B23 LR-global with selection: same setting and AP for every k', len({(o[0], str(c)) for o, c in L_.chosen.items()}) == 3 and
          (np.ptp(w.pivot_table(index='machine', columns='k', values='ap'), 1) < 1e-9).all())
    z = N._mem; key = [o for o in z if o.startswith('Ours-B')][0]; z[key]['setting'] = {'C': 123.0}; N._store(f); z.clear(); N.FRESH = True
    c = N.ours_b(); m, k = key.split('|m=')[1].split('|k='); c.select(m, int(k)); N.FRESH = False
    check('B24 --redo does not use stored selections', c.chosen[(m, int(k))]['C'] != 123.0)
    import importlib; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); ST = importlib.import_module('60_r1_statistics')
    os.makedirs(paths.TABLE_DIR, exist_ok=True); here = os.path.join(os.path.dirname(paths.__file__), '..', 'results')
    t = ST.auroc_per_operation(H._npz_records(os.path.join(here, 'scores', 'fusion.npz')), name='check_table_S7')
    O = importlib.import_module('31_export_tables'); keep_, O.paths.SCORE_DIR = O.paths.SCORE_DIR, os.path.join(here, 'scores')
    v = O.per_op_auroc(''); O.paths.SCORE_DIR = keep_
    check('B25 AUROC per operation: same calculation as Table S7 of the submitted version', np.nanmax(np.abs(t[v.columns].values.astype(float) - v.values.astype(float))) < 6e-4)
    from bsb.features import window_features
    from bsb.data import load_signal
    ed = FEATURE_SETS['main']['edges']; x = load_signal(H.d.f[0]); z = [x[:c] for c in (len(x), int(.85 * len(x)))]
    p, q = [window_features(o, len(o), len(o), _bands(len(o), ed, False))[0] for o in z]; c = 2 * np.log(len(z[1]) / len(z[0]))
    check('B26 whole-segment energy falls by 2 ln(0.85) when 15% is cut, and not after division by length^2', abs(np.median(q - p) - c) < .15, f'median {np.median(q - p):.3f}, expected {c:.3f}')
    check('B27 the code fingerprint starts with a letter', paths.code_version()[0] == 'v' and len(paths.code_version()) == 11, paths.code_version())
    print('\nall checks passed' if not bad else f'\n{len(bad)} check(s) FAILED: {bad}'); sys.exit(len(bad) > 0)
