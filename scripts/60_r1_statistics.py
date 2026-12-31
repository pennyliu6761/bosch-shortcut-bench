"""Revision R1 statistics (docs/PROTOCOL_R1.md, Sections 5 and 6). Reads <work>/results_r1/raw and scores, writes
<work>/results_r1/tables/*.csv. No detector is trained. Missing inputs are listed and skipped.

    uv run python scripts/60_r1_statistics.py [--quick] [--n-boot 2000]

Bootstrap: within each target machine, normal and anomalous test recordings are resampled separately (one draw of recordings
for all seeds, k and methods), and the seeds are resampled. A seed fixes the shots and, for the neural models, also the
initialisation, so the intervals include both sources of variation. The three machines are fixed, so every interval describes
these three machines and says nothing about other machines.
"""
import os, sys
_QUICK = '--quick' in sys.argv
os.environ['BSB_RESULTS'] = 'results_r1_quick' if _QUICK else 'results_r1'
import _common, argparse, importlib, json
import numpy as np, pandas as pd
from bsb import paths, cfg, harness as H, nested as N

R, T = paths.RAW_DIR, paths.TABLE_DIR
PAIRS = [('Ours-C', 'DANN'), ('Ours-C', 'Ours-B'), ('Ours-C', 'CORAL + LR'), ('Ours-B', 'Ours-A'), ('Ours-B', 'CORAL + LR'),
         ('Ours-B', 'DANN'), ('DANN', 'CORAL + LR'), ('Ours-B', 'LR, global norm'),      # the eight pairs of the submitted version
         ('Ours-B', 'EB norm only'), ('Ours-C', 'EB norm only')]                          # added in R1
EB = 'EB per-feature t (Ours-B)'
MATCHED = 'r:rand:delta'            # primary shortening for the AP comparison: raw signal, lengths of the anomalies
DEFAULT = 'w:rand:0.85 (submitted draw)'      # the trim of the submitted version


def raw(name):
    f = os.path.join(R, name + '.csv')
    if not os.path.exists(f):
        print('   missing:', name + '.csv'); return None
    return pd.read_csv(f, dtype={'scope': str} if name == 'permutation' else None)


def out(df, name):
    df.to_csv(os.path.join(T, name + '.csv'), index=False); print(f'\n--- {name}\n', df.round(3).to_string(index=False, max_rows=40))


def scores(name):
    f = os.path.join(paths.SCORE_DIR, name + '.npz')
    return H._npz_records(f) if os.path.exists(f) else []


# ------------------------------------------------------------------ weighted metrics, one value per row of W
def w_ap(y, s, W):
    o = np.argsort(-s, kind='stable'); W = W[:, o].astype(float); yy = y[o]
    tp = np.cumsum(W * yy, 1); al = np.cumsum(W, 1)
    return (W * yy * tp / np.maximum(al, 1e-12)).sum(1) / tp[:, -1]


def w_tc(s, t, W):
    G = (t[:, None] > s[None]) + 0.5 * (t[:, None] == s[None]); W = W.astype(float)
    return ((W @ G) * W).sum(1) / W.sum(1) ** 2


class Boot:
    def __init__(s, n, seeds, seed=0):
        rng = np.random.default_rng(seed); s.n = n; s.w = {}
        for m in H.MACH:
            W = np.zeros((n + 1, len(H.y))); W[0] = 1                         # row 0 = the observed data
            for lab in (0, 1):
                i = np.where((H.M == m) & (H.y == lab))[0]; W[1:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=n)
            s.w[m] = W
        c = rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=n) if seeds > 1 else np.ones((n, 1))
        s.c = np.vstack([np.ones(seeds), c]) / seeds                          # weights of the shot seeds

    def metric(s, rec, what):
        """(n + 1) x seeds -> weighted seed mean for the records of one (method, k, machine)."""
        V = np.zeros((s.n + 1, len(rec)))
        for j, r in enumerate(sorted(rec, key=lambda r: r['seed'])):
            i = r['idx']; W = s.w[r['machine']][:, i]
            if what == 'ap':
                V[:, j] = w_ap(H.y[i], r['score'], W)
            else:
                t = r[what]; ok = ~np.isnan(t); V[:, j] = w_tc(r['score'][ok], t[ok], W[:, ok])
        return (V * s.c).sum(1), V[0]


def ci(v): return dict(ci_low=np.percentile(v[1:], 2.5), ci_high=np.percentile(v[1:], 97.5))


def group(recs):
    g = {}
    for r in recs:
        g.setdefault((r['method'], r['k'], r['machine']), []).append(r)
    return g


# ------------------------------------------------------------------ tables
def means(df, name):
    s = df.groupby(['method', 'k', 'seed'])[[c for c in ('auroc', 'ap', 'trim', 'auroc_var', 'ap_var', 'ap_d90') if c in df]].mean().groupby(['method', 'k'])
    a = s.mean().add_suffix('_mean').join(s.std().add_suffix('_sd')).reset_index(); out(a, name); return a


def effects(recs, pairs, ks, B, name):
    """Mean AP difference per target machine (primary evidence) and over the three machines."""
    g = group(recs); cache = {}; rows = []
    def ap(meth, m):
        if (meth, m) not in cache:
            v = [B.metric(g[(meth, k, m)], 'ap') for k in ks]
            cache[(meth, m)] = np.mean([a for a, _ in v], 0), np.array([b for _, b in v])
        return cache[(meth, m)]
    have = {r['method'] for r in recs}
    for a, b in pairs:
        if a not in have or b not in have:
            continue
        D = []
        for m in H.MACH:
            (va, sa), (vb, sb) = ap(a, m), ap(b, m); d = va - vb; D.append(d); per = (sa - sb).mean(0)
            rows.append(dict(first=a, second=b, target=m, mean_diff=d[0], **ci(d), seed_min=per.min(), seed_max=per.max(),
                             runs_first_better=int((sa > sb).sum()), runs=sa.size))
        d = np.mean(D, 0); rows.append(dict(first=a, second=b, target='mean of the 3 machines', mean_diff=d[0], **ci(d)))
    if rows:
        out(pd.DataFrame(rows), name)
    return pd.DataFrame(rows)


def swap_null(rec, what, n, rng):
    """TC when each recording's trimmed and untrimmed score are exchanged at random (no systematic effect of trimming)."""
    from scipy.stats import rankdata
    V = []
    for r in rec:
        t = r[what]; ok = ~np.isnan(t); t = t[ok]; s = r['score'][ok]; k = len(s); rk = rankdata(np.r_[s, t])
        f = rng.integers(0, 2, (n, k)); V.append((np.where(f, rk[:k], rk[k:]).sum(1) - k * (k + 1) / 2) / k ** 2)
    return np.mean(V, 0)


def tc_table(recs, whats, ks, B, name, primary=()):
    """ks: list of k values or of tuples; a tuple is averaged. primary = (trim, k entry) pairs of the primary reading (protocol,
    Section 5); every other row is a sensitivity analysis."""
    g = group(recs); rng = np.random.default_rng(1); rows = []; m0 = H.MACH[0]
    for meth in dict.fromkeys(r['method'] for r in recs):
        for kk in ks:
            entry = kk; kk = kk if isinstance(kk, tuple) else (kk,)
            if any((meth, k, m0) not in g for k in kk):
                continue
            have = g[(meth, kk[0], m0)][0]; val = lambda w: np.mean([B.metric(g[(meth, k, m)], w)[0] for k in kk for m in H.MACH], 0)
            for w in whats:
                if w not in have or np.isnan(have[w]).all():
                    continue
                v = val(w); c = ci(v); z = np.mean([swap_null(g[(meth, k, m)], w, B.n, rng) for k in kk for m in H.MACH], 0)
                verdict = 'pass' if c['ci_high'] <= 0.5 else 'length-dependent' if c['ci_low'] > 0.5 else 'undecided by TC, see AP comparison'
                extra = {}
                drop = 'arr_ex:w:drop:' + ('delta' if w.endswith('delta') else '0.85')      # same share of windows, random positions
                if drop in have and ':drop:' not in w and (w == 'arr_tscore' or w.endswith(('delta', '0.85'))):
                    u = v - val(drop); extra = dict(tc_minus_window_count_reference=u[0], diff_low=ci(u)['ci_low'], diff_high=ci(u)['ci_high'])
                    extra['beyond_window_count'] = 'yes' if extra['diff_low'] > 0 else 'no'
                rows.append(dict(method=meth, k=', '.join(map(str, kk)), trim=DEFAULT if w == 'arr_tscore' else w[7:],
                                 role='primary' if (w, entry) in primary else 'reference' if ':drop:' in w else 'sensitivity', tc=v[0], **c,
                                 null_low=np.percentile(z, 2.5), null_high=np.percentile(z, 97.5), reading=verdict, **extra))
    if rows:
        out(pd.DataFrame(rows), name)


def length_matched(recs, ks, B, name):
    """AP after the normal test recordings are shortened like the anomalous ones, minus AP with the original recordings.
    An interval below 0 means that the length difference contributes to the reported AP. Primary trim: r:rand:delta."""
    g = group(recs); rows = []
    for meth in dict.fromkeys(r['method'] for r in recs):
        for k in ks:
            if (meth, k, H.MACH[0]) not in g:
                continue
            for w in (q for q in g[(meth, k, H.MACH[0])][0] if q.startswith('arr_ex:') and q.endswith(':delta') and ':drop:' not in q):
                D = []
                for m in H.MACH:
                    new = [{**r, 'score': np.where(H.y[r['idx']] == 1, r['score'], r[w])} for r in g[(meth, k, m)]]
                    if any(np.isnan(r['score']).any() for r in new):
                        raise ValueError(f'{meth} {w}: missing trimmed score')
                    a, b = B.metric(new, 'ap')[0], B.metric(g[(meth, k, m)], 'ap')[0]; D.append(a - b)
                    rows.append(dict(method=meth, k=k, shortened_normals=w[7:], role='primary' if w[7:] == MATCHED else 'sensitivity', target=m, ap=b[0], ap_matched=a[0], difference=a[0] - b[0], **ci(a - b)))
                d = np.mean(D, 0); part = rows[-3:]
                rows.append(dict(method=meth, k=k, shortened_normals=w[7:], role='primary' if w[7:] == MATCHED else 'sensitivity', target='mean of the 3 machines', ap=np.mean([p['ap'] for p in part]),
                                 ap_matched=np.mean([p['ap_matched'] for p in part]), difference=d[0], **ci(d)))
                rows[-1]['reading'] = 'length contributes to AP' if rows[-1]['ci_high'] < 0 else 'length lowers AP' if rows[-1]['ci_low'] > 0 else 'no sign of a contribution'
    if rows:
        out(pd.DataFrame(rows), name)


def test_set_effect(main):
    """LR-global uses no shots and one selection per fold: any change with k on the k-dependent test set is a test-set effect."""
    q = main[main.method == 'LR, global norm'].groupby('k')[['ap', 'ap_var', 'n_test', 'n_test_var']].mean().reset_index()
    if len(q):
        q['fixed_test_constant_for_k_up_to_5'] = bool(np.ptp(q[q.k <= 5].ap) < 1e-9); out(q, 'test_set_effect_lr_global')


def operating_points(recs):
    """Alarm rule z > tau: counts summed over the three machines, metrics averaged over seeds (as in the submitted version)."""
    from bsb import oppoint as O
    df = pd.concat([pd.DataFrame(dict(method=r['method'], k=r['k'], seed=r['seed'], machine=r['machine'], idx=r['idx'], score=r['score'],
                                      y=H.y[r['idx']])) for r in recs], ignore_index=True)
    out(O.metrics_table(df, (1.5, 2.0, 3.0)).reset_index(), 'operating_points')


def auroc_per_operation(recs, k=3, name='auroc_per_operation'):
    """As in the submitted version (31_export_tables.py): the recordings of the three machines are pooled within an operation,
    one AUROC per operation and seed, then the mean over seeds. 'anomalies' = pooled number of anomalous recordings."""
    from sklearn.metrics import roc_auc_score
    g = {}; rows = []
    for r in recs:
        if r['k'] == k:
            g.setdefault((r['method'], r['seed']), []).append(r)
    for (me, sd), R_ in g.items():
        i = np.concatenate([r['idx'] for r in R_]); sc = np.concatenate([r['score'] for r in R_])
        for op in H.OPS:
            q = H.OP[i] == op; y = H.y[i][q]
            if 0 < y.sum() < len(y):
                rows.append(dict(method=me, seed=sd, operation=op, anomalies=int(y.sum()), auroc=roc_auc_score(y, sc[q])))
    if rows:
        o = pd.DataFrame(rows); t = o.groupby(['operation', 'method']).auroc.mean().unstack()
        t.insert(0, 'anomalies', o.groupby('operation').anomalies.first().astype(float)); t.loc['Mean'] = t.mean(); t.loc['Mean', 'anomalies'] = np.nan
        out(t.reset_index(), name)
        return t


def init_spread():
    d = raw('init_seeds')
    if d is None:
        return
    a = d.groupby(['method', 'init_seed']).ap.mean().rename('ap').reset_index().assign(target='mean of the 3 machines')
    b = d[['method', 'init_seed', 'ap']].assign(target=d.machine); q = pd.concat([b, a]).groupby(['method', 'target']).ap
    out(q.agg(initialisations='size', mean='mean', sd='std', min='min', max='max').assign(se_of_five=lambda x: x.sd / 5 ** 0.5).reset_index(), 'initialisation_spread')


def leak_calibration(recs, ks, name):
    """What a TC value means in AP. A length cue lam * (1 - delta) is added to the z-scores of a method (delta = relative
    duration; a trimmed recording has 0.85 delta). AP gained by the added cue when TC reaches a given value."""
    from sklearn.metrics import average_precision_score
    from bsb.fixedtest import DELTA
    g = {}; rows = []
    for r in recs:
        if r['k'] in ks and not np.isnan(r['arr_tscore']).all():
            g.setdefault(r['method'], []).append(r)
    for me, R_ in g.items():
        o = []
        for lam in (0, .5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 12, 20, 40):
            t, p = [], []
            for r in R_:
                i = r['idx']; y = H.y[i]; q = y == 0; s = r['score'] + lam * (1 - DELTA[i]); u = r['arr_tscore'] + lam * (1 - .85 * DELTA[i])
                t.append(H._auc_ctrl(s[q], u[q])); p.append(average_precision_score(y, s))
            o.append((np.mean(t), np.mean(p)))
        o = np.array(o)
        if o[0, 0] < 0.5:
            rows.append(dict(method=me, tc=o[0, 0], ap=o[0, 1], **{f'ap_gain_at_tc_{c}': np.interp(c, o[:, 0], o[:, 1]) - o[0, 1] for c in (.5, .525, .55, .6)}))
    if rows:
        out(pd.DataFrame(rows), name)


def permutation():
    p = raw('permutation')
    if p is None:
        return
    s = p.groupby(['scope', 'method', 'k', 'perm'])[['auroc', 'ap']].mean().reset_index(); true = s[s.scope == 'true'].set_index(['method', 'k'])
    rows = []
    for (sc, me, k), g in s[s.scope != 'true'].groupby(['scope', 'method', 'k']):
        for c in ('auroc', 'ap'):
            t = true.loc[(me, k), c] if (me, k) in true.index else np.nan
            rows.append(dict(scope=sc, method=me, k=k, metric=c, permutations=len(g), mean=g[c].mean(), sd=g[c].std(), min=g[c].min(), max=g[c].max(),
                             true_labels=t, permutations_at_or_above_true=int((g[c] >= t).sum())))
    out(pd.DataFrame(rows), 'permutation_summary')
    f = os.path.join(R, 'permutation_weights.npz')
    if os.path.exists(f):
        z = np.load(f); cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b); rows = []
        for kind in ('selected', 'same_C'):
            for m in H.MACH:
                w = {q.split('|')[2]: z[q] for q in z.files if q.startswith(kind + '|') and q.endswith(m)}; t = w.pop('-1', None)
                if t is None or not w:
                    continue
                c = [cos(t, v) for v in w.values()]; v = list(w.values()); pp = [cos(v[i], v[j]) for i in range(len(v)) for j in range(i)]
                rows.append(dict(C=kind, target=m, cos_true_vs_permuted=np.mean(c), cos_min=min(c), cos_max=max(c),
                                 cos_between_permutations=np.mean(pp) if pp else np.nan, share_positive_weights_true=(t > 0).mean(),
                                 share_positive_weights_permuted=np.mean([(x > 0).mean() for x in v])))
        out(pd.DataFrame(rows), 'permutation_weight_similarity')


def selections():
    f = os.path.join(R, N.CACHE_FILE)
    if not os.path.exists(f):
        return
    rows = []
    for key, v in json.load(open(f, encoding='utf-8')).items():
        q = key.split('|')
        if 'perm-' in q[5] or f'code={paths.code_version()}' not in q:
            continue
        rows.append(dict(family=q[0], features=q[1], view=q[2], window=q[3], label_operations=q[4], target=q[-2][2:], k=int(q[-1][2:]),
                         **v['setting'], inner_ap=v['ap'], grid_edge='; '.join(f'{a} {b}' for a, b in v['grid_edge'].items())))
    out(pd.DataFrame(rows), 'selected_hyperparameters')


def dann_curves():
    c = raw('dann_curves')
    if c is None:
        return
    inner = c[c.inner_target != '(final model)']; v = inner.groupby(['target', 'epoch']).inner_ap.mean().unstack('epoch'); rows = []
    out(c.groupby(['target', 'inner_target', 'epoch']).mean(numeric_only=True).drop(columns='draw').reset_index(), 'dann_curves_mean')
    fin = c[c.inner_target == '(final model)'].groupby(['target', 'epoch']).mean(numeric_only=True)
    for m, r in v.iterrows():
        last = fin.loc[(m, r.index[-1])]
        rows.append(dict(target=m, best_epoch=int(r.idxmax()), best_ap=r.max(), last_epoch=int(r.index[-1]), last_ap=r.iloc[-1], final_domain_acc_balanced=last.domain_acc_balanced,
                         final_domain_acc_target=last.domain_acc_target, domain_chance=last.domain_chance,
                         **{f'gap_to_best_epoch_{e}': r.max() - r[e] for e in (6, 12, 24) if e in r.index}))
    out(pd.DataFrame(rows), 'dann_convergence')


def confirmations(B, pre):
    rows = []
    for name in ('main', 'conf1', 'conf2'):
        d = raw(name)
        if d is None:
            continue
        q = d.groupby(['method', 'k']).ap.mean().unstack('k')
        for crit, a, b, ks in (('C1', 'Ours-C', 'DANN', (1, 3, 5)), ('C2', 'Ours-B', 'Ours-A', (1, 3))):
            ks = [k for k in ks if k in q.columns]
            if a in q.index and b in q.index:
                rows.append(dict(run=name, criterion=crit, comparison=f'{a} > {b}', **{f'diff_k{k}': q.loc[a, k] - q.loc[b, k] for k in ks},
                                 holds=bool(all(q.loc[a, k] > q.loc[b, k] for k in ks))))
        if name != 'main':
            means(d, name + '_means'); s = scores(name); effects(s, PAIRS, pre, B, name + '_effects_per_machine')
            tc_table(s, ['arr_tscore', 'arr_ex:w:drop:0.85'], [tuple(pre)] + sorted(set(d.k)), B, name + '_trimming_control', primary=[('arr_tscore', tuple(pre))])
            length_matched(s, sorted(set(d.k)), B, name + '_ap_length_matched')
    if rows:
        out(pd.DataFrame(rows), 'criteria_C1_C2_revised_settings')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--quick', action='store_true'); p.add_argument('--n-boot', type=int, default=2000); a = p.parse_args()
    main = raw('main')
    if main is None:
        sys.exit('results_r1/raw/main.csv not found: run step X0 first')
    if a.quick:
        a.n_boot = min(a.n_boot, 200)
    B = Boot(a.n_boot, main.seed.nunique()); pre = [k for k in (1, 3, 5) if k in set(main.k)]
    dur = raw('duration'); means(main if dur is None else pd.concat([main, dur]), 'main_means')
    pm = main.groupby(['method', 'machine', 'k']).ap.mean().unstack('k').reset_index(); out(pm, 'main_ap_per_machine')
    recs = scores('main')
    effects(recs, PAIRS, pre, B, 'effects_per_machine')
    for k in sorted(set(main.k)):
        effects([r for r in recs if r['k'] == k], PAIRS, [k], B, f'effects_per_machine_k{k}')
    tc_table(recs, ['arr_tscore', 'arr_ex:w:drop:0.85'], [tuple(pre)] + sorted(set(main.k)), B, 'trimming_control', primary=[('arr_tscore', tuple(pre))])
    test_set_effect(main); operating_points(recs); auroc_per_operation(recs); init_spread()
    leak_calibration(recs, pre, 'trimming_control_calibration')
    e = raw('eb_ablation')
    if e is not None:
        means(e, 'eb_ablation_means'); s = scores('eb_ablation')
        effects(s, [(EB, m) for m in dict.fromkeys(e.method) if m != EB], pre, B, 'eb_ablation_effects')
        for k in pre + ([10] if 10 in set(e.k) else []):
            effects([r for r in s if r['k'] == k], [(EB, m) for m in dict.fromkeys(e.method) if m != EB], [k], B, f'eb_ablation_effects_k{k}')
    for n in ('fusion', 'c_sweep', 'representation', 'submitted_settings', 'submitted_settings_new_init', 'submitted_inner_selection', 'bands_original', 'bands_above75hz', 'bands_24', 'window_4096', 'trim'):
        d = raw(n)
        if d is not None:
            means(d, n + '_means')
    t = raw('trim')
    if t is not None:
        s = scores('trim'); length_matched(s, sorted(set(t.k)), B, 'ap_length_matched_effects'); tc_table(s, ['arr_tscore'] + sorted({k for r in s for k in r if k.startswith('arr_ex:')}), sorted(set(t.k)), B, 'trimming_control_sensitivity')
        c = [x for x in t.columns if x.startswith('ap_') and ':' in x]
        out(t.groupby('method')[['ap', 'ap_d90', 'n_anom_d90'] + c].mean().reset_index(), 'ap_against_trimmed_normals')
    l = raw('length_aware')
    if l is not None:
        means(l, 'length_aware_means'); s = scores('length_aware'); length_matched(s, [0], B, 'length_aware_ap_matched')
        tc_table(s, ['arr_tscore'] + sorted({k for r in s for k in r if k.startswith('arr_ex:')}), [0], B, 'length_aware_trimming_control', primary=[('arr_ex:r:rand:0.85', 0)])
    s = scores('representation')
    if s:
        tc_table(s, ['arr_tscore', 'arr_ex:w:drop:0.85'], [0, 3], B, 'representation_trimming_control', primary=[('arr_tscore', 0), ('arr_tscore', 3)])
        length_matched(s, [0, 3], B, 'representation_ap_length_matched')
    permutation(); selections(); dann_curves(); confirmations(B, pre)
    # descriptive only: blocks that share a target machine are not independent (Section 5)
    S = importlib.import_module('30_statistics')
    P = main[main.k.isin(pre)].pivot_table(index=['k', 'seed', 'machine'], columns='method', values='ap')
    if len(P) >= 6:
        st, pv, ranks, cd = S.friedman(P); out(ranks.rename('average_rank').reset_index(), 'descriptive_ranks')
        out(S.pairwise(P, PAIRS).drop(columns=['ci_low', 'ci_high']), 'descriptive_wilcoxon')
