"""Column-width figures for the IEEE Access version (two-column layout, one column = 88 mm = 3.46 in).

Every figure is drawn at its final printed size, so 8-pt text in the script is 8-pt text in the journal.
Design rules: one message per figure, at most four or five series, short method names, no text smaller than 7 pt.

Inputs : results/raw/*.csv, results/tables/*.csv, results/scores/main.npz (all written by run_all.py),
         and, for Fig. 3 only, the raw .h5 files (BSB_DATA_ROOT).
Outputs: work/figures_ieee/liu<n>.png (300 dpi) and liu<n>.pdf (vector), n = figure number in the manuscript.

Run:  python scripts/42_figures_ieee.py            (after run_all.py; about one minute)
"""
import _common, os, argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bsb import paths

R, T = paths.RAW_DIR, paths.TABLE_DIR
OUT = os.path.join(paths.WORK, 'figures_ieee'); os.makedirs(OUT, exist_ok=True)
W = 3.46   # one column of IEEE Access (inches)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'],
                     'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'savefig.dpi': 300, 'pdf.fonttype': 42, 'legend.frameon': False, 'axes.titlelocation': 'left',
                     'axes.titleweight': 'bold'})

SHORT = {'Window Z-distance': 'Z-distance', 'Window PCA reconstruction': 'PCA recon.', 'Window kNN bank': 'kNN bank',
         'DTW templates': 'DTW', 'LR, global norm': 'LR-global', 'CORAL + LR': 'CORAL + LR', 'MLP + domain norm': 'MLP-norm',
         'DANN': 'DANN', 'Ours-A': 'Ours-A', 'Ours-B': 'Ours-B', 'Ours-C': 'Ours-C',
         'Ours-B + DANN, lambda=1 (Ours-C)': 'Ours-C'}
PAL = {'Ours-C': '#0072B2', 'Ours-B': '#56B4E9', 'Ours-A': '#999999', 'DANN': '#D55E00', 'CORAL + LR': '#009E73',
       'kNN bank': '#555555', 'DTW': '#B8860B', 'Duration only': '#000000'}
ORDER = ['Window Z-distance', 'Window PCA reconstruction', 'Window kNN bank', 'DTW templates', 'LR, global norm',
         'CORAL + LR', 'MLP + domain norm', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C']


def rd(name, folder=R):
    f = os.path.join(folder, name); return pd.read_csv(f) if os.path.exists(f) else None


def save(fig, n):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'liu{n}.{ext}'), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig); print('   liu%s' % n)


# ------------------------------------------------------------------ Fig. 3 raw signals (needs raw data)
def fig3():
    from bsb.data import load_index, load_signal, FS
    try:
        d, y, OP, M = load_index()
    except FileNotFoundError:
        return
    d = d.assign(y=y); m0 = 'M01'; g0 = d[(d.m == m0) & (d.y == 1)].op.value_counts().index[0]
    cell = d[(d.m == m0) & (d.op == g0)]; med = cell[cell.y == 0].n.median()
    nrm = cell[cell.y == 0].iloc[(cell[cell.y == 0].n - med).abs().argsort().iloc[0]]
    an_ = cell[cell.y == 1]; ano = an_.iloc[((an_.n / med) - 0.84).abs().argsort().iloc[0]]
    try:
        xs = [load_signal(nrm.f), load_signal(ano.f)]
    except (FileNotFoundError, OSError):
        print('   liu3 skipped: raw data not found (set BSB_DATA_ROOT)'); return
    a = 2  # Z axis only: the clearest axis; the other axes look alike
    tmax = max(len(x) for x in xs) / FS
    fig, axs = plt.subplots(2, 1, figsize=(W, 2.5), sharex=True, sharey=True)
    for ax, x, rec, lab, col in [(axs[0], xs[0], nrm, 'Normal', '#4D4D4D'), (axs[1], xs[1], ano, 'Anomalous', '#D55E00')]:
        t = np.arange(len(x)) / FS
        ax.axvspan(0.15 * t[-1], 0.85 * t[-1], color='#0072B2', alpha=0.10, lw=0)
        ax.plot(t[::4], x[::4, a], lw=0.3, color=col, rasterized=True)
        ax.axvline(t[-1], color='k', lw=0.8, ls=':')
        ax.set_title(f'({"ab"[ax is axs[1]]}) {lab}: {rec.n / FS:.1f} s, δ = {rec.n / med:.2f}')
        ax.set_ylabel('Z acceleration')
    axs[1].set_xlabel('Time (s)'); axs[0].set_xlim(0, tmax * 1.02)
    fig.tight_layout(h_pad=0.6); save(fig, 3)


# ------------------------------------------------------------------ Fig. 4 duration cue
def fig4():
    d = rd('analysis_relative_duration_per_recording.csv', T)
    if d is None: return
    fig, axs = plt.subplots(2, 1, figsize=(W, 3.6), gridspec_kw=dict(height_ratios=[1, 1.25]))
    ax = axs[0]; bins = np.linspace(0.45, 1.15, 36)
    ax.hist(d[d.y == 0].delta, bins=bins, color='#999999', label=f'Normal (n = {int((d.y == 0).sum())})', density=True)
    ax.hist(d[d.y == 1].delta, bins=bins, color='#D55E00', alpha=0.85, label=f'Anomalous (n = {int((d.y == 1).sum())})', density=True)
    ax.axvline(1, color='k', lw=0.6, ls=':'); ax.set_xlabel('Relative duration δ'); ax.set_ylabel('Density')
    ax.set_title('(a) All recordings'); ax.legend(loc='upper left')
    ax = axs[1]; ops = sorted(d.op.unique()); lab = [o.replace('OP', '') for o in ops]
    data = [d[(d.op == o) & (d.y == 0)].delta for o in ops]
    ax.boxplot(data, positions=np.arange(len(ops)), widths=0.55, showfliers=False, medianprops=dict(color='k', lw=0.8),
               boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for i, o in enumerate(ops):
        v = d[(d.op == o) & (d.y == 1)].delta; ax.scatter(np.full(len(v), i), v, s=9, color='#D55E00', zorder=3, lw=0)
    ax.axhline(1, color='k', lw=0.6, ls=':'); ax.set_xticks(range(len(ops))); ax.set_xticklabels(lab)
    ax.set_xlabel('Operation (OP00–OP14)'); ax.set_ylabel('Relative duration δ')
    ax.set_title('(b) Per operation: normal (box), anomalies (dots)')
    fig.tight_layout(h_pad=0.8); save(fig, 4)


# ------------------------------------------------------------------ Fig. 6 AP vs k
def fig6():
    m = rd('main.csv')
    if m is None: return
    g = m.groupby(['method', 'k', 'seed']).ap.mean().reset_index()
    mu = g.groupby(['method', 'k']).ap.mean().unstack(); sd = g.groupby(['method', 'k']).ap.std().unstack().fillna(0)
    ks = list(mu.columns); fig, ax = plt.subplots(figsize=(W, 2.5))
    for meth in ['Window kNN bank', 'CORAL + LR', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C']:
        s = SHORT[meth]; lw = 2.0 if s == 'Ours-C' else 1.1
        ax.errorbar(ks, mu.loc[meth], yerr=sd.loc[meth], marker='o', ms=3, lw=lw, capsize=2, color=PAL[s], label=s)
    du = rd('duration_baseline.csv')
    if du is not None:
        ax.plot(ks, du.groupby('k').ap.mean().reindex(ks), ls='--', color='k', lw=1, label='Duration only')
    ax.set_xticks(ks); ax.set_xlabel('Target normal recordings per operation, k'); ax.set_ylabel('Average precision (AP)')
    if 10 in ks:
        ax.axvspan(7.5, 10.6, color='#999999', alpha=0.10, lw=0); ax.text(10.4, 0.03, 'exploratory', ha='right', fontsize=7, color='#555555')
    ax.set_ylim(0, 0.85); ax.grid(axis='y', lw=0.3)
    ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.45, -0.2), columnspacing=0.8, handlelength=1.6)
    save(fig, 6)


# ------------------------------------------------------------------ Fig. 7 ranks + pairwise tests
def fig7():
    r = rd('stats_ranks.csv', T); f = rd('stats_friedman.csv', T); pw = rd('stats_pairwise.csv', T)
    if r is None or f is None or pw is None: return
    r = r.set_index(r.columns[0]).iloc[:, 0].sort_values(); cd = float(f.nemenyi_cd_alpha05.iloc[0])
    best = r.iloc[0]; lim = best + cd
    fig, axs = plt.subplots(2, 1, figsize=(W, 4.4), gridspec_kw=dict(height_ratios=[1.2, 1]))
    ax = axs[0]; y = np.arange(len(r))[::-1]
    ax.axvspan(best, lim, color='#0072B2', alpha=0.12, lw=0); ax.axvline(lim, color='#0072B2', lw=0.8, ls='--')
    for yy, (m, v) in zip(y, r.items()):
        inside = v < lim
        ax.plot(v, yy, 'o', ms=5, color='#0072B2' if inside else '#999999', zorder=3)
        ax.text(v + 0.3, yy, f'{v:.2f}', va='center', fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels([SHORT.get(m, m) for m in r.index]); ax.set_xlim(1, 11.6)
    ax.set_xlabel('Average rank over 45 blocks (1 = best)'); ax.grid(axis='x', lw=0.3)
    ax.set_title(f'(a) Ranks; shaded = not separated from Ours-C (CD = {cd:.2f})')
    ax = axs[1]; pw = pw.iloc[::-1].reset_index(drop=True)
    for i, row in pw.iterrows():
        sig = row.p_holm < 0.05; col = '#0072B2' if sig else '#999999'
        ax.hlines(i, row.ci_low, row.ci_high, color=col, lw=1.5)
        ax.plot(row.mean_diff, i, 'o', ms=5, color=col if sig else 'white', mec=col, mew=1.0, zorder=3)
    ax.axvline(0, color='k', lw=0.7)
    ax.set_yticks(range(len(pw)))
    ax.set_yticklabels([f'{SHORT.get(a, a)} − {SHORT.get(b, b)}' for a, b in zip(pw['first'], pw['second'])])
    ax.set_xlabel('Paired AP difference with 95% CI'); ax.grid(axis='x', lw=0.3)
    ax.set_title('(b) Pre-specified comparisons (filled: Holm p < 0.05)')
    fig.tight_layout(h_pad=1.0); save(fig, 7)


# ------------------------------------------------------------------ Fig. 8 per-machine heatmap
def fig8():
    m = rd('main.csv')
    if m is None: return
    t = m[m.k.isin((1, 3, 5))].groupby(['method', 'machine']).ap.mean().unstack(); t = t.reindex([o for o in ORDER if o in t.index])
    fig, ax = plt.subplots(figsize=(W, 3.0)); im = ax.imshow(t.values, cmap='Blues', vmin=0, vmax=0.85, aspect='auto')
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]; ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7.5, color='w' if v > 0.5 else 'k')
    ax.set_xticks(range(t.shape[1])); ax.set_xticklabels([f'Target {c}' for c in t.columns])
    ax.set_yticks(range(t.shape[0])); ax.set_yticklabels([SHORT[i] for i in t.index]); ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label('AP (mean of k = 1, 3, 5)'); cb.outline.set_linewidth(0.4)
    for s in ax.spines.values(): s.set_visible(False)
    save(fig, 8)


# ------------------------------------------------------------------ Fig. 9 trimming control dose response
def fig9():
    t = rd('trim_sensitivity.csv')
    if t is None: return
    cols = [('trim_rand0.95', '0.95\nrand.'), ('trim', '0.85\nrand.'), ('trim_rand0.75', '0.75\nrand.'),
            ('trim_end0.85', '0.85\nend'), ('trim_start0.85', '0.85\nstart'), ('trim_end0.7', '0.70\nend')]
    cols = [c for c in cols if c[0] in t]; g = t.groupby('method')[[c[0] for c in cols]].mean(); x = np.arange(len(cols))
    learned = g.drop(index=[i for i in g.index if i == 'DTW templates'])
    fig, ax = plt.subplots(figsize=(W, 2.3))
    ax.axhspan(0.40, 0.55, color='#009E73', alpha=0.10, lw=0); ax.axhline(0.5, color='k', lw=0.5, ls=':')
    ax.fill_between(x, learned.min(), learned.max(), color='#0072B2', alpha=0.35, lw=0, label=f'Learned methods (range of {len(learned)})')
    if 'DTW templates' in g.index:
        ax.plot(x, g.loc['DTW templates'], marker='o', ms=3.5, lw=1.6, color=PAL['DTW'], label='DTW baseline')
    ax.text(x[0] - 0.1, 0.41, 'acceptance interval 0.40–0.55', fontsize=7, color='#007A55', va='bottom')
    ax.set_xticks(x); ax.set_xticklabels([c[1] for c in cols]); ax.set_xlabel('Retained fraction ρ and cut location')
    ax.set_ylabel('Trimming-control AUROC'); ax.set_ylim(0.38, 0.82); ax.legend(loc='upper left')
    save(fig, 9)


# ------------------------------------------------------------------ Fig. 10 precision-recall curves
def fig10():
    from bsb import oppoint as O
    df, _ = O.load_scores('')
    if df is None: return
    k = 3; meths = [m for m in ['Ours-C', 'DANN', 'Ours-B', 'CORAL + LR'] if m in set(df.method)]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    for m in meths:
        p, r, ap, base = O.pr_curve(df, m, k)
        ax.plot(r, p, lw=1.8 if m == 'Ours-C' else 1.1, color=PAL[m], label=f'{m} (AP {ap:.2f})', drawstyle='steps-post')
    ax.axhline(base, color='k', lw=0.6, ls=':'); ax.text(0.01, base + 0.02, f'Random ({base:.3f})', ha='left', fontsize=7)
    # operating point z > 2 of Ours-C
    mt = O.metrics_table(df, (O.TAU,), ['Ours-C']).reset_index(); mt = mt[(mt.k == k) & (mt.method == 'Ours-C')].iloc[0]
    rec, prec = mt.recall, mt.precision
    ax.plot(rec, prec, marker='*', ms=9, color=PAL['Ours-C'], mec='k', mew=0.5, ls='none', label='Ours-C at z > 2')
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(loc='upper right'); ax.grid(lw=0.3)
    save(fig, 10)


# ------------------------------------------------------------------ Fig. 11 shrinkage rules
def fig11():
    e = rd('eb_ablation.csv')
    if e is None: return
    order = [('Shots only (w=1, = Ours-A)', 'Shots only (Ours-A)'), ('EB mean only', 'EB, mean only'),
             ('Fixed w=0.75', 'Fixed w = 0.75'), ('Fixed w=0.5', 'Fixed w = 0.50'), ('Fixed w=0.25', 'Fixed w = 0.25'),
             ('Pooled only (w=0)', 'Pooled source (w = 0)'), ('EB t=1', 'EB, t = 1'), ('EB scalar t', 'EB, scalar t'),
             ('EB per-feature t (Ours-B)', 'EB, per-feature t (Ours-B)')]
    order = [o for o in order if o[0] in set(e.method)]
    t = e.groupby(['method', 'k']).ap.mean().unstack().reindex([o[0] for o in order])
    fig, ax = plt.subplots(figsize=(W, 2.7)); y = np.arange(len(t))[::-1]
    for k, mk, col in ((1, 'o', '#D55E00'), (5, 's', '#0072B2')):
        if k in t.columns: ax.plot(t[k], y, mk, ms=4.5, color=col, label=f'k = {k}', ls='none')
    for yy, (a, b) in zip(y, zip(t.get(1, t.iloc[:, 0]), t.get(5, t.iloc[:, -1]))):
        ax.plot([a, b], [yy, yy], color='#BBBBBB', lw=0.8, zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([o[1] for o in order]); ax.set_xlabel('AP'); ax.set_xlim(0.05, 0.65)
    ax.grid(axis='x', lw=0.3); ax.legend(ncol=2, loc='lower center', bbox_to_anchor=(0.4, 1.0))
    save(fig, 11)


# ------------------------------------------------------------------ Fig. 12 mechanism
def fig12():
    m = rd('analysis_mechanism.csv', T)
    if m is None: return
    est = [('Shots only', '#999999'), ('Pooled source', '#009E73'), ('EB', '#0072B2')]; ks = sorted(m.k.unique()); w = 0.26
    fig, axs = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
    for j, (e, c) in enumerate(est):
        s = m[m.estimator == e].set_index('k')
        axs[0].bar(np.arange(len(ks)) + (j - 1) * w, s.log_sd_ratio.reindex(ks), w, color=c, label=e)
        axs[1].bar(np.arange(len(ks)) + (j - 1) * w, s.mean_z2_heldout.reindex(ks), w, color=c, label=e)
    axs[0].axhline(0, color='k', lw=0.6); axs[1].axhline(1, color='k', lw=0.6, ls='--')
    axs[0].set_ylabel('log(estimated / true SD)'); axs[1].set_ylabel('Mean z² of held-out normals')
    axs[0].set_title('(a) Scale estimate (0 = unbiased)'); axs[1].set_title('(b) Calibration (1 = ideal)')
    axs[1].set_xticks(range(len(ks))); axs[1].set_xticklabels([f'k = {k}' for k in ks])
    axs[1].legend(ncol=3, loc='upper right')
    fig.tight_layout(h_pad=0.8); save(fig, 12)


# ------------------------------------------------------------------ Fig. 13 fusion per machine
def fig13():
    f = rd('fusion.csv')
    if f is None: return
    t = f[f.k.isin((1, 3, 5))].groupby(['method', 'machine']).ap.mean().unstack()
    order = ['CORAL + LR', 'DANN', 'Ours-B', 'Ours-B + DANN, lambda=1 (Ours-C)']; t = t.reindex([o for o in order if o in t.index])
    fig, ax = plt.subplots(figsize=(W, 2.3)); w = 0.8 / len(t); x = np.arange(t.shape[1])
    for j, meth in enumerate(t.index):
        s = SHORT.get(meth, meth); ax.bar(x + (j - (len(t) - 1) / 2) * w, t.loc[meth], w, color=PAL[s], label=s)
    ax.set_xticks(x); ax.set_xticklabels([f'Target {c}' for c in t.columns]); ax.set_ylabel('AP (mean of k = 1, 3, 5)')
    ax.set_ylim(0, 0.9); ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.13), columnspacing=0.8); ax.grid(axis='y', lw=0.3)
    save(fig, 13)


# ------------------------------------------------------------------ Fig. 14 confirmations
def fig14():
    runs = [('Main run', rd('main.csv')), ('Conf. 1\n(unseen ops)', rd('conf1.csv')), ('Conf. 2\n(alt. features)', rd('conf2.csv'))]
    runs = [(n, r) for n, r in runs if r is not None and 3 in set(r.k)]
    if len(runs) < 2: return
    meths = ['CORAL + LR', 'DANN', 'Ours-B', 'Ours-C']
    fig, ax = plt.subplots(figsize=(W, 2.3)); w = 0.8 / len(meths); x = np.arange(len(runs))
    for j, m in enumerate(meths):
        v = [r[(r.method == m) & (r.k == 3)].ap.mean() for _, r in runs]
        ax.bar(x + (j - (len(meths) - 1) / 2) * w, v, w, color=PAL[m], label=m)
    ax.set_xticks(x); ax.set_xticklabels([n for n, _ in runs]); ax.set_ylabel('AP at k = 3'); ax.set_ylim(0, 0.8)
    ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.13), columnspacing=0.8); ax.grid(axis='y', lw=0.3)
    save(fig, 14)


if __name__ == '__main__':
    argparse.ArgumentParser().parse_args()
    for fn in (fig3, fig4, fig6, fig7, fig8, fig9, fig10, fig11, fig12, fig13, fig14):
        fn()
    print('figures ->', OUT)
