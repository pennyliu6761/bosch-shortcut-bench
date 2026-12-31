"""Tables of the revised manuscript. Reads <work>/results_r1 (after scripts 50 and 60) and writes one Markdown file per table to
<work>/results_r1/paper_tables/, plus numbers.md with the values quoted in the text. No model is trained.

    uv run python scripts/70_r1_paper_tables.py
"""
import os, sys
os.environ['BSB_RESULTS'] = 'results_r1'
import _common, importlib
from decimal import Decimal, ROUND_HALF_UP
import numpy as np, pandas as pd
from bsb import paths, harness as H

S = importlib.import_module('60_r1_statistics'); S.out = lambda df, name: None     # reuse the calculations, do not rewrite tables
T, R = paths.TABLE_DIR, paths.RAW_DIR
OUT = os.path.join(paths.WORK, 'results_r1', 'paper_tables'); os.makedirs(OUT, exist_ok=True)
MEAN = 'mean of the 3 machines'
NAME = {'Window Z-distance': 'Z-distance', 'Window PCA reconstruction': 'PCA reconstruction', 'Window kNN bank': 'kNN bank', 'DTW templates': 'DTW',
        'EB norm only': 'EB-norm (no labels)', 'LR, global norm': 'LR-global', 'CORAL + LR': 'CORAL + LR', 'MLP + domain norm': 'MLP-norm',
        'DANN (submitted setting)': 'DANN (submitted setting)', 'Ours-C (DANN: submitted setting)': 'Ours-C (DANN: submitted setting)',
        'Duration only': 'Duration only', 'EB per-feature t (Ours-B)': 'EB, per-feature ratio (Ours-B)', 'EB scalar t': 'EB, one ratio for all features',
        'EB t=1': 'EB, ratio = 1', 'EB mean only': 'EB, mean only', 'EB variance only': 'EB, variance only',
        'EB + between-recording variance': 'EB, corrected shot variance', 'Shots + between-recording variance, no shrinkage': 'Shots only, corrected shot variance',
        'Pooled only (w=0)': 'Pooled source (w = 0)', 'Fixed w=0.25': 'Fixed w = 0.25', 'Fixed w=0.5': 'Fixed w = 0.50', 'Fixed w=0.75': 'Fixed w = 0.75',
        'Shots only (w=1, = Ours-A)': 'Shots only (Ours-A)', 'Ours-B + DANN, lambda=0.5': 'Ours-B + 0.5 × DANN', 'Ours-B + DANN, lambda=2': 'Ours-B + 2 × DANN',
        'Ours-A + DANN': 'Ours-A + DANN', 'CORAL + DANN': 'CORAL + LR and DANN', 'Ours-B + CORAL': 'Ours-B + CORAL + LR', 'EB norm only + DANN': 'EB-norm (no labels) + DANN',
        'Whole-segment spectrum, total energy': 'Spectrum of the whole segment, total energy',
        'Whole-segment spectrum, energy / length^2': 'Spectrum of the whole segment, energy / length²',
        'Window statistics of a recording': 'Window statistics per recording', 'Position-aligned windows': 'Position-aligned windows'}
ORDER = ['Duration only', 'Window Z-distance', 'Window PCA reconstruction', 'Window kNN bank', 'DTW templates', 'EB norm only', 'LR, global norm', 'CORAL + LR',
         'MLP + domain norm', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C']
nm = lambda m: ' | '.join(NAME.get(p, p) for p in m.split(' | ')).replace(' | ', ', ')


def f(x, d=3, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '–'
    q = Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP); q = abs(q) if q == 0 else q
    return ('+' if sign and q > 0 else '') + str(q).replace('-', '−')


iv = lambda a, b, d=3: f'[{f(a, d)}, {f(b, d)}]'
tab = lambda n: pd.read_csv(os.path.join(T, n + '.csv'))
raw = lambda n: pd.read_csv(os.path.join(R, n + '.csv'))
ms = lambda r, c: f(r[c + '_mean']) if np.isnan(r[c + '_sd']) else f'{f(r[c + "_mean"])} ± {f(r[c + "_sd"])}'


def md(name, title, df, note=''):
    h = '| ' + ' | '.join(df.columns) + ' |\n|' + '---|' * len(df.columns) + '\n'
    body = ''.join('| ' + ' | '.join(str(v) for v in r) + ' |\n' for r in df.values)
    open(os.path.join(OUT, name + '.md'), 'w', encoding='utf-8').write(f'**{title}**\n\n{h}{body}' + (f'\nNote. {note}\n' if note else '')); print('  ', name)


def order(ms_):
    return [m for m in ORDER if m in ms_] + [m for m in ms_ if m not in ORDER]


def by_k(name, col='ap', ks=None, methods=None):
    d = tab(name + '_means'); ks = ks or sorted(d.k.unique()); rows = []
    for m in methods or order(list(dict.fromkeys(d.method))):
        q = d[d.method == m].set_index('k'); rows.append([nm(m)] + [ms(q.loc[k], col) if k in q.index else '–' for k in ks])
    return pd.DataFrame(rows, columns=['Method'] + [f'k = {k}' for k in ks])


def eff_rows(e, scope=MEAN):
    e = e[e.target == scope]
    return pd.DataFrame([[f'{nm(a)} − {nm(b)}', f(d, sign=True), iv(l, h)] for a, b, d, l, h in e[['first', 'second', 'mean_diff', 'ci_low', 'ci_high']].values],
                        columns=['Comparison', 'ΔAP', '95% interval'])


def tc_ap(tc, ap, k):
    """Primary TC and the primary AP comparison of a step, one row per method."""
    tc = tc[tc.role == 'primary']; ap = ap[(ap.role == 'primary') & (ap.target == MEAN)]; out = {}
    for m in dict.fromkeys(tc.method):
        a = tc[tc.method == m]; a = a[a.k.astype(str) == str(k)] if len(a) > 1 else a; b = ap[(ap.method == m) & (ap.k == k)]
        out[m] = (a.iloc[0], b.iloc[0] if len(b) else None)
    return out


def main():
    N = []; say = lambda k, v, src: N.append((k, v, src))
    # ---- main text
    L = tc_ap(tab('length_aware_trimming_control'), tab('length_aware_ap_matched'), 0); lm = tab('length_aware_means').set_index('method')
    A = tc_ap(tab('trimming_control'), tab('ap_length_matched_effects'), 3)
    row = lambda m, a, b, au: [nm(m), au, f(a.tc), iv(a.ci_low, a.ci_high), f(b.ap), f(b.difference, sign=True), iv(b.ci_low, b.ci_high)]
    cols = ['Method', 'AUROC', 'TC', '95% interval', 'AP', 'ΔAP, matched length', '95% interval ']
    md('T03_representations', 'Representations with one vector per recording (k = 0)', pd.DataFrame([row(m, a, b, f(lm.loc[m].auroc_mean)) for m, (a, b) in L.items()], columns=cols),
       'TC from raw-signal trims (random start, 85% kept). ΔAP: normal test recordings shortened to the lengths of anomalous ones, minus unchanged.')
    mm = tab('main_means'); m3 = mm[mm.k == 3].set_index('method')
    d90 = tab('trim_means').set_index('method').ap_d90_mean
    md('T_length_control', 'Trimming control and AP after length matching', pd.DataFrame([row(m, *A[m], f(m3.loc[m].auroc_mean)) + [f(d90[m])] for m in order(list(A))], columns=cols + ['AP, δ ≥ 0.9']),
       'TC averaged over k = 1, 3, 5; AUROC, AP and ΔAP at k = 3. Last column: AP with only the 12 anomalies of relative duration of at least 0.9.')
    w = tab('eb_weights')
    md('T04_eb_weights', 'Variance ratio t̂ and EB weight w per target machine', pd.DataFrame([[r.target, f(r.median_t, 2), f'{f(r.t_q25, 2)}–{f(r.t_q75, 2)}'] + [f(r[f'median_w_k{k}'], 2) for k in (1, 3, 5, 10)] for _, r in w.iterrows()],
       columns=['Target', 'Median t̂', 'IQR of t̂', 'w, k = 1', 'w, k = 3', 'w, k = 5', 'w, k = 10']), 'Medians over the 138 features. Each w is computed from unrounded t̂.')
    q = by_k('main', ks=[0, 1, 3, 5, 10]); md('T07_main_ap', 'Average precision of all methods', q, 'Mean over three target machines ± SD over five seeds. k = 10 is exploratory and has a smaller test set.')
    md('S_main_auroc', 'AUROC of all methods', by_k('main', 'auroc', [0, 1, 3, 5, 10]))
    e = tab('effects_per_machine'); rows = []
    for (a, b), g in e.groupby(['first', 'second'], sort=False):
        g = g.set_index('target'); rows.append([f'{nm(a)} − {nm(b)}'] + [f'{f(g.loc[t].mean_diff, sign=True)} {iv(g.loc[t].ci_low, g.loc[t].ci_high)}' for t in (*H.MACH, MEAN)])
    md('T08_effects', 'AP differences per target machine', pd.DataFrame(rows, columns=['Comparison', *H.MACH, 'Mean']), 'Averaged over k = 1, 3, 5 and five seeds, with 95% bootstrap intervals for these three machines.')
    q = {k: tab(f'effects_per_machine_k{k}').query('target == @MEAN').set_index(['first', 'second']) for k in (0, 1, 3, 5, 10)}
    md('S_effects_k', 'AP differences for each k, mean of three machines', pd.DataFrame([[f'{nm(a)} − {nm(b)}'] + [f'{f(q[k].loc[(a, b)].mean_diff, sign=True)} {iv(q[k].loc[(a, b)].ci_low, q[k].loc[(a, b)].ci_high)}' for k in q] for a, b in q[0].index], columns=['Comparison'] + [f'k = {k}' for k in q]))
    # shrinkage against no shrinkage: exploratory, calculated from the stored scores
    B = S.Boot(2000, 5); rec = S.scores('eb_ablation'); no = 'Shots only (w=1, = Ours-A)'; ab = tab('eb_ablation_means'); al = [m for m in dict.fromkeys(ab.method) if m != no]; E = {}
    for k in (1, 3):
        E[k] = S.effects([r for r in rec if r['k'] == k], [(m, no) for m in al], [k], B, '').query('target == @MEAN').set_index('first')
    t10 = by_k('eb_ablation', methods=al + [no])
    for k in (1, 3):
        t10[f'Δ, k = {k}'] = [f(E[k].loc[m].mean_diff, sign=True) + ' ' + iv(E[k].loc[m].ci_low, E[k].loc[m].ci_high) if m in E[k].index else '–' for m in al + [no]]
    md('S_shrinkage_rules', 'AP of the rules for the target statistics', t10, 'Δ = difference from the shot statistics alone, with 95% bootstrap interval (exploratory).')
    for m in al:
        say(f'{nm(m)} minus shots only, k = 1', f'{f(E[1].loc[m].mean_diff, sign=True)} {iv(E[1].loc[m].ci_low, E[1].loc[m].ci_high)}', 'eb_ablation scores (exploratory)')
    pk = tab('eb_ablation_effects_k1'); md('S_shrinkage_vs_EB_k1', 'Ours-B against the other rules, k = 1', eff_rows(pk))
    # fixed C
    rec = S.scores('c_sweep'); Cs = sorted({r['method'].split('C=')[1] for r in rec}, key=float); cm = tab('c_sweep_means').set_index(['method', 'k']); rows = []
    x = S.effects([r for r in rec if r['k'] == 1], [(f'Ours-B C={c}', f'Ours-A C={c}') for c in Cs], [1], B, '').query('target == @MEAN').set_index('first')
    for c in Cs:
        r = x.loc[f'Ours-B C={c}']; rows.append([f'{float(c):.0e}'.replace('e-0', ' × 10^−') + '^'] + [f(cm.loc[(f'{m} C={c}', k)].ap_mean) for k in (0, 1, 3) for m in ('Ours-A', 'Ours-B') if not (k == 0 and m == 'Ours-B')] + [f(r.mean_diff, sign=True) + ' ' + iv(r.ci_low, r.ci_high)])
    md('S_fixed_C', 'AP for fixed C', pd.DataFrame(rows, columns=['C', 'A and B, k = 0', 'A, k = 1', 'B, k = 1', 'A, k = 3', 'B, k = 3', 'B − A, k = 1']))
    say('fixed C, k = 1: values of C with an interval of B − A above 0', f'{int((x.ci_low > 0).sum())} of {len(x)}; differences {f(x.mean_diff.min())} to {f(x.mean_diff.max())}', 'c_sweep scores (exploratory)')
    # confirmations
    rows = []; c12 = {n: raw(n) for n in ('main', 'conf1', 'conf2')}; lab = {'main': 'Main run', 'conf1': 'Confirmation 1', 'conf2': 'Confirmation 2'}
    for n in c12:
        g = (tab(n + '_means') if n != 'main' else mm).set_index(['method', 'k'])
        for m in [m for m in ORDER if (m, 3) in g.index and m in set(c12['conf1'].method)]:
            rows.append([lab[n], nm(m)] + [ms(g.loc[(m, k)], 'ap') for k in (0, 1, 3, 5)])
    md('T13_confirmations', 'AP in the main run and in Confirmations 1 and 2, revised settings', pd.DataFrame(rows, columns=['Run', 'Method', 'k = 0', 'k = 1', 'k = 3', 'k = 5']))
    rows = []
    for n in c12:
        for crit, a, b in (('C1', 'Ours-C', 'DANN'), ('C2', 'Ours-B', 'Ours-A')):
            r = S.scores(n); z = [S.effects([q for q in r if q['k'] == k], [(a, b)], [k], B, '').query('target == @MEAN').iloc[0] for k in (1, 3, 5)]
            rows.append([crit, lab[n], f'{a} − {b}'] + [f(q.mean_diff, sign=True) + ' ' + iv(q.ci_low, q.ci_high) for q in z])
    md('T14_criteria', 'Differences behind criteria C1 and C2, revised settings', pd.DataFrame(rows, columns=['Criterion', 'Run', 'Difference', 'k = 1', 'k = 3', 'k = 5']))
    p = tab('permutation_summary'); sc = {'classifier': 'Classifier', 'full': 'Whole method'}
    md('T_permutation', 'Permuted source labels, 20 permutations', pd.DataFrame([[sc[r.scope], nm(r.method), int(r.k), 'AUROC' if r.metric == 'auroc' else 'AP', f'{f(r["mean"])} ± {f(r.sd)}', f'{f(r["min"])}–{f(r["max"])}', f(r.true_labels), int(r.permutations_at_or_above_true)] for _, r in p.iterrows()],
       columns=['Permuted labels in', 'Method', 'k', 'Metric', 'Permuted, mean ± SD', 'Range', 'True labels', 'Permutations ≥ true']))
    # ---- supplement
    b = tab('frequency_bands'); md('S_bands', 'Band edges and FFT bins', pd.DataFrame([[int(r.band), f(r.low_hz, 2), f(r.high_hz, 2), int(r.fft_bins)] for _, r in b.iterrows()], columns=['Band', 'Low (Hz)', 'High (Hz)', 'FFT bins']))
    names = [('bands_original', '48 bands, not merged'), ('main', '46 merged bands (main)'), ('bands_above75hz', 'Bands above 75 Hz'), ('bands_24', '24 bands'), ('window_4096', '4,096-sample windows')]; rows = []
    for n, l in names:
        g = tab(n + '_means').set_index(['method', 'k'])
        for m in ('EB norm only', 'CORAL + LR', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C'):
            if (m, 3) in g.index: rows.append([l, nm(m)] + [ms(g.loc[(m, k)], 'ap') for k in (0, 1, 3, 5)])
    md('S_representation_parameters', 'AP under other bands and window lengths', pd.DataFrame(rows, columns=['Features', 'Method', 'k = 0', 'k = 1', 'k = 3', 'k = 5']))
    t = tab('trimming_control_sensitivity'); t = t.assign(cell=[f(a) for a in t.tc]).pivot(index='trim', columns='method', values='cell')
    TRIMS = ['w:rand:0.95', 'w:rand:0.85', 'w:rand:0.75', 'w:end:0.85', 'w:start:0.85', 'w:end:0.70', 'w:rand:delta', 'w:both:delta', 'r:rand:0.85', 'r:rand:delta', 'r:both:delta', 'w:drop:0.85', 'w:drop:delta']
    full = {'r': 'Raw signal', 'w': 'Windows'}; mode = {'rand': 'random start', 'both': 'both ends', 'end': 'end', 'start': 'start', 'drop': 'random windows removed'}
    trim = lambda s: 'Windows, random start, 0.85 (primary draw)' if 'submitted' in s else '{}, {}, {}'.format(full[s.split(':')[0]], mode[s.split(':')[1]], s.split(':')[2].replace('delta', 'δ of anomalies'))
    c = order(list(t.columns)); md('S_trims', 'TC under all trims, k = 3', pd.DataFrame([[nm(m)] + [t.loc[i, m] for i in TRIMS] for m in c], columns=['Method'] + [trim(i) for i in TRIMS]))
    a = tab('ap_length_matched_effects'); a = a[a.target == MEAN]; V = ['r:rand:delta', 'r:both:delta', 'w:rand:delta', 'w:both:delta']; q = a.set_index(['method', 'shortened_normals'])
    md('S_length_matched', 'Change of AP after shortening the normal recordings, k = 3', pd.DataFrame([[nm(m)] + [f'{f(q.loc[(m, v)].difference, sign=True)} {iv(q.loc[(m, v)].ci_low, q.loc[(m, v)].ci_high)}' for v in V] for m in order(list(dict.fromkeys(a.method)))], columns=['Method'] + [trim(v) for v in V]))
    c = tab('trimming_control_calibration'); md('S_calibration', 'AP gained by an artificial length cue when TC reaches a given value', pd.DataFrame([[nm(r.method), f(r.tc), f(r.ap)] + [f(r[f'ap_gain_at_tc_{v}'], sign=True) for v in (0.5, 0.525, 0.55, 0.6)] for _, r in c.iterrows()], columns=['Method', 'TC', 'AP', 'TC = 0.50', '0.525', '0.55', '0.60']))
    q = tab('representation_means').set_index(['method', 'k']); w = tab('representation_trimming_control'); w = w[w.role == 'primary'].set_index(['method', 'k']); u = list(dict.fromkeys(i[0] for i in q.index))
    md('S_representation', 'AP and TC for window range and pooling', pd.DataFrame([[*nm(m).replace('CORAL + LR, ', 'CORAL + LR|').replace('Ours-B, ', 'Ours-B|').replace('EB-norm (no labels), ', 'EB-norm|').split('|'), ms(q.loc[(m, 0)], 'ap'), ms(q.loc[(m, 3)], 'ap'), f(w.loc[(m, 0)].tc), f(w.loc[(m, 3)].tc)] for m in u], columns=['Method', 'Windows and pooling', 'AP, k = 0', 'AP, k = 3', 'TC, k = 0', 'TC, k = 3']))
    md('S_fusion', 'AP of fusion variants', by_k('fusion'))
    i = {n: tab(n + '_means').set_index(['method', 'k']) for n in ('submitted_settings', 'submitted_settings_new_init', 'submitted_inner_selection', 'main')}; rows = []
    for m in ('LR, global norm', 'CORAL + LR', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C'):
        for n, l in (('submitted_settings', 'Earlier settings, 48 bands'), ('submitted_settings_new_init', 'Earlier settings, 48 bands, new initialization per seed'), ('submitted_inner_selection', 'Common C grid, earlier selection of C'), ('main', 'Settings of this study')):
            if (m, 3) in i[n].index: rows.append([nm(m), l] + [ms(i[n].loc[(m, k)], 'ap') for k in (0, 1, 3, 5, 10)])
    md('S_submitted_vs_revised', 'AP under two sets of settings, fixed test set', pd.DataFrame(rows, columns=['Method', 'Settings', 'k = 0', 'k = 1', 'k = 3', 'k = 5', 'k = 10']))
    t = tab('test_set_effect_lr_global'); md('S_test_set', 'LR-global on the fixed and on the k-dependent test set', pd.DataFrame([[int(r.k), f(r.ap), f(r.ap_var)] for _, r in t.iterrows()], columns=['k', 'AP, fixed test set', 'AP, k-dependent test set']))
    h = tab('selected_hyperparameters'); h = h[(h.view == 'merged') & (h.features == 'main') & (h.window == '0.15-0.85-3') & (h.label_operations == 'all') & h.family.isin(['LR-global', 'CORAL', 'DANN', 'MLP', 'Ours-A', 'Ours-B'])]
    sci = lambda v: f'{v:.0e}'.replace('e-0', ' × 10^−').replace('e-', ' × 10^−') + '^'; edge = {'a high (natural limit)': 'α, upper (natural limit)', 'a low': 'α, lower', 'C low': 'C, lower', 'C high': 'C, upper', 'epochs low': 'epochs, lower', 'epochs high': 'epochs, upper', 'lam high': 'λ, upper', 'lam low': 'λ, lower'}
    g = lambda v, s: '' if pd.isna(v) else f'{s} = ' + (sci(v) if s == 'C' else f'{v:g}'); md('S_selected', 'Selected hyper-parameters', pd.DataFrame([[r.family, r.target, int(r.k), ', '.join(z for z in (g(r.C, 'C'), g(r.a, 'α'), g(r.lam, 'λ'), g(r.epochs, 'epochs')) if z), f(r.inner_ap), '–' if pd.isna(r.grid_edge) else '; '.join(edge[x.strip()] for x in r.grid_edge.split(';'))] for _, r in h.iterrows()], columns=['Method', 'Target', 'k', 'Setting', 'Inner AP', 'At grid edge']))
    t = tab('initialisation_spread'); md('S_initialization', 'Spread of AP over ten initializations, k = 3', pd.DataFrame([[nm(r.method), r.target, f(r['mean']), f(r.sd), f'{f(r["min"])}–{f(r["max"])}'] for _, r in t.iterrows()], columns=['Method', 'Target', 'Mean', 'SD', 'Range']))
    t = tab('dann_convergence'); md('S_dann_convergence', 'DANN over 30 epochs', pd.DataFrame([[r.target, int(r.best_epoch), f(r.best_ap)] + [f(r.best_ap - r[f'gap_to_best_epoch_{k}']) for k in (6, 12, 24)] + [f(r.last_ap), f(r.final_domain_acc_balanced, 2)] for _, r in t.iterrows()], columns=['Target', 'Best epoch', 'Inner AP, best', 'Epoch 6', 'Epoch 12', 'Epoch 24', 'Epoch 30', 'Domain accuracy, epoch 30']), 'Chance level of the domain accuracy: 0.33.')
    t = tab('mechanism'); md('S_mechanism', 'Accuracy of the target statistics', pd.DataFrame([[int(r.k), r.estimator, f(r.mean_sq_std_error), f(r.log_sd_ratio), f(r.mean_z2_heldout, 2)] for _, r in t.iterrows()], columns=['k', 'Estimator', 'Mean error', 'Log ratio', 'Mean z²']))
    t = tab('auroc_per_operation'); c = ['CORAL + LR', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C']; md('S_per_operation', 'AUROC per operation, k = 3', pd.DataFrame([[r.operation, '–' if pd.isna(r.anomalies) else int(r.anomalies)] + [f(r[m]) for m in c] for _, r in t.iterrows()], columns=['Operation', 'Anomalies'] + c))
    t = tab('operating_points'); t = t[(t.k == 3)]; t = t.assign(o=t.method.map(ORDER.index)).sort_values(['tau', 'o']); md('S_operating_point', 'Alarm rule z > τ, k = 3', pd.DataFrame([[nm(r.method), f(r[tau], 1)] + [f(r[c]) for c in ('precision', 'recall', 'specificity', 'f1')] for tau in ['tau'] for _, r in t.iterrows()], columns=['Method', 'τ', 'Precision', 'Recall', 'Specificity', 'F1']))
    t = raw('runtime').groupby('method').mean(numeric_only=True); md('S_runtime', 'Run time per target machine, k = 3', pd.DataFrame([[nm(m), f(r.selection_s, 1), f(r.training_s, 1), f(r.features_ms_per_recording, 1), f(r.scoring_ms_per_recording, 1)] for m, r in t.iterrows()], columns=['Method', 'Selection (s)', 'Training (s)', 'Features (ms per recording)', 'Scoring (ms per recording)']))
    t = tab('permutation_weight_similarity'); md('S_weight_similarity', 'Cosine similarity of the weight vectors of Ours-B', pd.DataFrame([[{'selected': 'selected per permutation', 'same_C': 'as with true labels'}[r.C], r.target, f(r.cos_true_vs_permuted), iv(r.cos_min, r.cos_max), f(r.cos_between_permutations)] for _, r in t.iterrows()], columns=['C', 'Target', 'True vs permuted, mean', 'Range', 'Between permutations']))
    # ---- numbers quoted in the text
    M = mm.set_index(['method', 'k'])
    for m in ('Duration only', 'Ours-A', 'Ours-B', 'Ours-C', 'CORAL + LR', 'LR, global norm', 'DANN'):
        say(f'{nm(m)}: AP at k = 0, 1, 3, 5', ', '.join(f(M.loc[(m, k)].ap_mean) for k in (0, 1, 3, 5)), 'main_means')
        say(f'{nm(m)}: AUROC at k = 0, 1, 3, 5', ', '.join(f(M.loc[(m, k)].auroc_mean) for k in (0, 1, 3, 5)), 'main_means')
        if m != 'Duration only': say(f'{nm(m)}: AP averaged over k = 1, 3, 5', f(np.mean([M.loc[(m, k)].ap_mean for k in (1, 3, 5)])), 'main_means')
    v = mm[(mm.k <= 5) & (mm.method != 'Duration only')]; say('Highest AP of a vibration-based method, k = 0 to 5', f(v.ap_mean.max()) + ' (' + nm(v.loc[v.ap_mean.idxmax()].method) + f', k = {int(v.loc[v.ap_mean.idxmax()].k)})', 'main_means')
    t = tab('trimming_control_sensitivity'); t = t[~t.trim.str.contains('drop')]
    say('Trims per method', t.groupby('method').size().iloc[0], 'trimming_control_sensitivity'); say('Methods that pass every trim', int((t.assign(p=t.reading == 'pass').groupby('method').p.all()).sum()), 'trimming_control_sensitivity')
    t = tab('trimming_control'); t = t[t.role == 'primary'].set_index('method'); o = t.drop(index='DTW templates'); say('Primary TC without DTW', f'{f(o.tc.min())} to {f(o.tc.max())}, highest upper limit {f(o.ci_high.max())}', 'trimming_control')
    open(os.path.join(OUT, 'numbers.md'), 'w', encoding='utf-8').write('| Quantity | Value | Source |\n|---|---|---|\n' + ''.join(f'| {a} | {b} | {c} |\n' for a, b, c in N)); print('   numbers')


if __name__ == '__main__':
    main(); print('tables ->', OUT)
