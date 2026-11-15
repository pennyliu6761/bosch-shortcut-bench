"""Data figures for the paper (300-dpi PNG + vector PDF) in work/figures/. File names follow the figure numbers of
the Applied Sciences manuscript; S = Supplementary Materials. Schematic Figures 1, 2 and 5 are drawn by 41_flowcharts.py.
Each figure is drawn only if its input files exist, so this can be run after any subset of the experiments.

 fig03_raw_signals          normal vs anomalous raw vibration, same machine and operation (Figure 3, Section 3.2.1; needs raw data)
 fig04_duration_cue         relative duration of normal vs anomalous recordings          (Figure 4, Section 3.2.2, Table 4)
 fig06_ap_vs_k              main AP vs k with the duration-only reference                (Figure 6, Table 11)
 fig07_cd_diagram           average ranks (Nemenyi zone) + paired AP differences          (Figure 7, Section 4.1.2)
 fig08_per_machine_heatmap  AP per method and target machine                             (Figure 8, Table 14)
 fig09_trim_dose_response   trimming-control AUROC vs trim severity                      (Figure 9, Table 15)
 fig10_pr_confusion         precision-recall curves and confusion matrices at tau = 2    (Figure 10, Table 17)
 fig11_eb_ablation          AP of the shrinkage rules                                    (Figure 11, Table 18)
 fig12_mechanism            scale bias and z-score calibration of target statistics      (Figure 12, Table 20)
 fig13_fusion_per_machine   fusion variants per target machine                           (Figure 13, Table 21)
 fig14_confirmations        AP at k = 3 in the main run and both confirmations           (Figure 14, Tables 22-25)
 figS1_c_sensitivity        AP vs C for Ours-A and Ours-B                                (Fig. S2, Table S5 of the IEEE Access supplement)
 figS2_per_operation        AUROC per operation                                          (Fig. S4, Table S7)
 figS3_eb_weights           distribution of the estimated EB weight per fold             (Fig. S1, Table IV)
 figS4_representation       AP vs trimming control for the representation ablation       (Fig. S3, Table S6)
"""
import _common, os, argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bsb import paths

R, T, F = paths.RAW_DIR, paths.TABLE_DIR, paths.FIG_DIR
COL1, COL2 = 3.5, 7.16    # one-column / full-width figure (inches); MDPI full text width is about 6.7 in
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
                     'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.bbox': 'tight', 'savefig.dpi': 300, 'pdf.fonttype': 42})
# Okabe-Ito colour-blind safe palette; one colour per method throughout
PAL = {'Ours-C': '#0072B2', 'Ours-B': '#56B4E9', 'Ours-A': '#999999', 'DANN': '#D55E00', 'CORAL + LR': '#009E73',
       'MLP + domain norm': '#CC79A7', 'LR, global norm': '#E69F00', 'Window kNN bank': '#555555',
       'Window PCA reconstruction': '#BBBBBB', 'Window Z-distance': '#DDDDDD', 'DTW templates': '#B8860B',
       'Duration only': '#000000'}
ORDER = ['Window Z-distance', 'Window PCA reconstruction', 'Window kNN bank', 'DTW templates', 'LR, global norm',
         'CORAL + LR', 'MLP + domain norm', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C']


def rd(name, folder=R):
    f = os.path.join(folder, name); return pd.read_csv(f) if os.path.exists(f) else None


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(F, f'{name}.{ext}'))
    plt.close(fig); print('  ', name)


def fig01(sfx):
    m = rd(f'main{sfx}.csv')
    if m is None: return
    g = m.groupby(['method', 'k', 'seed']).ap.mean().reset_index()
    mu = g.groupby(['method', 'k']).ap.mean().unstack(); sd = g.groupby(['method', 'k']).ap.std().unstack().fillna(0)
    fig, ax = plt.subplots(figsize=(COL1, 2.6)); ks = list(mu.columns)
    for meth in ['Window kNN bank', 'CORAL + LR', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C']:
        if meth not in mu.index: continue
        lw = 2.0 if meth == 'Ours-C' else 1.1
        ax.errorbar(ks, mu.loc[meth], yerr=sd.loc[meth], marker='o', ms=3, lw=lw, capsize=2, color=PAL[meth], label=meth)
    d = rd(f'duration_baseline{sfx}.csv')
    if d is not None:
        dm = d.groupby('k').ap.mean().reindex(ks)
        ax.plot(ks, dm, ls='--', color='k', lw=1, label='Duration only (shortcut)')
    ax.set_xticks(ks); ax.set_xlabel('target normal recordings per operation, k'); ax.set_ylabel('average precision')
    if 10 in ks:
        ax.axvspan(7.5, 10.6, color='#999999', alpha=0.08, lw=0); ax.text(10.5, 0.02, 'exploratory', ha='right', fontsize=6, color='#666666')
    ax.set_ylim(0, 0.85); ax.legend(ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.22), fontsize=6.5); ax.grid(axis='y', lw=0.3)
    save(fig, 'fig06_ap_vs_k')


def fig02():
    d = rd('analysis_relative_duration_per_recording.csv', T)
    if d is None: return
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.4), gridspec_kw=dict(width_ratios=[1, 2]))
    ax = axs[0]; rng = np.random.default_rng(0)
    for j, (lab, c) in enumerate([(0, '#999999'), (1, '#D55E00')]):
        v = d[d.y == lab].delta
        ax.scatter(j + rng.uniform(-0.18, 0.18, len(v)), v, s=4 if lab == 0 else 9, color=c, alpha=0.35 if lab == 0 else 0.9, lw=0)
    ax.axhline(1, color='k', lw=0.5, ls=':'); ax.set_xticks([0, 1]); ax.set_xticklabels(['normal', 'anomalous'])
    ax.set_ylabel('relative duration δ'); ax.set_title('(a) all recordings')
    ax = axs[1]; ops = sorted(d.op.unique())
    data = [d[(d.op == o) & (d.y == 0)].delta for o in ops]
    ax.boxplot(data, positions=np.arange(len(ops)), widths=0.5, showfliers=False, medianprops=dict(color='k', lw=0.8),
               boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for i, o in enumerate(ops):
        a = d[(d.op == o) & (d.y == 1)].delta; ax.scatter(np.full(len(a), i), a, s=10, color='#D55E00', zorder=3, lw=0)
    ax.axhline(1, color='k', lw=0.5, ls=':'); ax.set_xticks(range(len(ops))); ax.set_xticklabels(ops, rotation=60)
    ax.set_title('(b) per operation: normal recordings (box) and anomalies (dots)'); fig.tight_layout()
    save(fig, 'fig04_duration_cue')


def fig03(sfx):
    t = rd(f'trim_sensitivity{sfx}.csv')
    if t is None: return
    cols = [('trim_rand0.95', '0.95\nrandom'), ('trim', '0.85\nrandom'), ('trim_rand0.75', '0.75\nrandom'),
            ('trim_end0.85', '0.85\ncut end'), ('trim_start0.85', '0.85\ncut start'), ('trim_end0.7', '0.70\ncut end')]
    cols = [c for c in cols if c[0] in t]; g = t.groupby('method')[[c[0] for c in cols]].mean()
    fig, ax = plt.subplots(figsize=(COL1, 2.4)); x = np.arange(len(cols))
    ax.axhspan(0.40, 0.55, color='#009E73', alpha=0.08, lw=0); ax.axhline(0.5, color='k', lw=0.4, ls=':')
    for meth in g.index:
        ax.plot(x, g.loc[meth], marker='o', ms=3, lw=1.6 if meth == 'DTW templates' else 1, color=PAL.get(meth, 'k'), label=meth)
    ax.set_xticks(x); ax.set_xticklabels([c[1] for c in cols]); ax.set_xlabel('retained fraction ρ and trim location')
    ax.set_ylabel('trimming-control AUROC'); ax.text(x[-1], 0.405, 'acceptance 0.40–0.55', ha='right', va='bottom', fontsize=6, color='#009E73')
    ax.legend(frameon=False, fontsize=6, ncol=2, loc='upper left'); save(fig, 'fig09_trim_dose_response')


def fig04(sfx):
    m = rd(f'main{sfx}.csv')
    if m is None: return
    t = m[m.k.isin((1, 3, 5))].groupby(['method', 'machine']).ap.mean().unstack(); t = t.reindex([o for o in ORDER if o in t.index])
    fig, ax = plt.subplots(figsize=(COL1, 3.0)); im = ax.imshow(t.values, cmap='Blues', vmin=0, vmax=0.85, aspect='auto')
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]; ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6.5, color='w' if v > 0.5 else 'k')
    ax.set_xticks(range(t.shape[1])); ax.set_xticklabels([f'target {c}' for c in t.columns]); ax.set_yticks(range(t.shape[0])); ax.set_yticklabels(t.index)
    fig.colorbar(im, ax=ax, fraction=0.04, label='AP (k = 1, 3, 5)'); ax.spines[:].set_visible(False)
    save(fig, 'fig08_per_machine_heatmap')


def fig05(sfx):
    """Figure 7: (a) average Friedman ranks with the Nemenyi zone of Ours-C; (b) paired AP differences (Wilcoxon + Holm)."""
    r = rd(f'stats_ranks{sfx}.csv', T); f = rd(f'stats_friedman{sfx}.csv', T); pw = rd(f'stats_pairwise{sfx}.csv', T)
    if r is None or f is None: return
    r = r.set_index(r.columns[0]).iloc[:, 0].sort_values(); cd = float(f.nemenyi_cd_alpha05.iloc[0])
    best = r.iloc[0]; lim = best + cd
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.9), gridspec_kw={'width_ratios': [1.05, 1], 'wspace': 0.75})
    ax = axs[0]; y = np.arange(len(r))[::-1]
    ax.axvspan(best, lim, color='#0072B2', alpha=0.10, lw=0)
    ax.axvline(lim, color='#0072B2', lw=0.8, ls='--')
    ax.text(lim + 0.15, y[-1] - 0.35, f'Ours-C rank + CD\n= {lim:.2f}', color='#0072B2', fontsize=6.3, va='bottom')
    for yy, (m, v) in zip(y, r.items()):
        inside = v < lim
        ax.hlines(yy, 1, v, color='#CCCCCC', lw=0.6)
        ax.plot(v, yy, 'o', ms=5.5, color='#0072B2' if m == r.index[0] else ('#56B4E9' if inside else '#999999'),
                mec='k', mew=0.4, zorder=3)
        ax.text(v + 0.25, yy, f'{v:.2f}', va='center', fontsize=6.5, bbox=dict(fc='white', ec='none', pad=0.3), zorder=4)
    ax.set_yticks(y); ax.set_yticklabels(r.index, fontsize=6.8); ax.set_xlim(1, 11.3); ax.set_ylim(-0.7, len(r) - 0.3)
    ax.set_xlabel('Average rank over 45 blocks (1 = best)'); ax.grid(axis='x', lw=0.3)
    ax.set_title(f'(a) Friedman ranks; shaded = within CD ({cd:.2f}) of Ours-C', fontsize=7.5, loc='left')
    ax = axs[1]
    if pw is not None:
        pw = pw.iloc[::-1].reset_index(drop=True); yy = np.arange(len(pw))
        for i, row in pw.iterrows():
            sig = row.p_holm < 0.05; col = '#0072B2' if sig else '#999999'
            ax.hlines(i, row.ci_low, row.ci_high, color=col, lw=1.4)
            ax.plot(row.mean_diff, i, 'o' if sig else 'o', ms=5, color=col if sig else 'white', mec=col, mew=1.0, zorder=3)
            ptxt = 'p < 0.001' if row.p_holm < 0.001 else f'p = {row.p_holm:.3f}'
            ax.text(0.262, i, f'{int(row.wins)}/{int(row.blocks)}   {ptxt}', va='center', fontsize=6.2)
        ax.axvline(0, color='k', lw=0.7)
        ax.set_yticks(yy); ax.set_yticklabels([f'{a} vs {b}' for a, b in zip(pw['first'], pw['second'])], fontsize=6.8)
        ax.set_xlim(-0.09, 0.25); ax.set_xlabel('Paired AP difference (first − second), 95% CI')
        ax.text(0.262, len(pw) - 0.35, 'wins   Holm p', fontsize=6.2, fontweight='bold')
        ax.set_title('(b) Pre-specified pairwise tests', fontsize=7.5, loc='left'); ax.grid(axis='x', lw=0.3)
    save(fig, 'fig07_cd_diagram')


def fig06(sfx):
    e = rd(f'eb_ablation{sfx}.csv')
    if e is None: return
    order = ['Shots only (w=1, = Ours-A)', 'EB mean only', 'Fixed w=0.75', 'Fixed w=0.5', 'Fixed w=0.25', 'Pooled only (w=0)',
             'EB t=1', 'EB scalar t', 'EB per-feature t (Ours-B)']
    t = e.groupby(['method', 'k']).ap.mean().unstack().reindex([o for o in order if o in set(e.method)])
    fig, ax = plt.subplots(figsize=(COL2, 2.3)); w = 0.8 / t.shape[1]; x = np.arange(len(t))
    for j, k in enumerate(t.columns):
        ax.bar(x + (j - (t.shape[1] - 1) / 2) * w, t[k], w, color='#0072B2', alpha=0.3 + 0.7 * j / max(t.shape[1] - 1, 1), label=f'k = {k}')
    ax.set_xticks(x); ax.set_xticklabels([s.replace(' (', '\n(').replace('EB ', 'EB\n').replace('Fixed ', 'Fixed\n').replace('(w=1, = Ours-A)', '(= Ours-A)') for s in t.index], fontsize=6.5); ax.set_ylabel('AP')
    ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.12)); ax.grid(axis='y', lw=0.3); save(fig, 'fig11_eb_ablation')


def fig07(sfx):
    c = rd(f'c_sweep{sfx}.csv')
    if c is None: return
    g = c.groupby(['base', 'k', 'C']).ap.mean()
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.2), sharey=True)
    for ax, k in zip(axs, [kk for kk in (1, 3) if kk in set(c.k)]):
        for b, col in (('Ours-A', PAL['Ours-A']), ('Ours-B', PAL['Ours-B'])):
            s = g.loc[(b, k)]; ax.plot(s.index, s.values, marker='o', ms=3, color=col, label=b)
        s0 = g.loc[('Ours-B', 0)] if ('Ours-B', 0) in g.index.droplevel(2) else None
        if s0 is not None:
            ax.plot(s0.index, s0.values, ls=':', color='k', lw=0.8, label='k = 0 (A = B)')
        ax.set_xscale('log'); ax.set_xlabel('C (inverse regularisation)'); ax.set_title(f'k = {k}'); ax.grid(lw=0.3)
    axs[0].set_ylabel('AP'); axs[0].legend(frameon=False); save(fig, 'figS1_c_sensitivity')


def fig08(sfx):
    m = rd(f'analysis_mechanism{sfx}.csv', T)
    if m is None: return
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.2)); est = ['Shots only', 'Pooled source', 'EB']
    cols = {'Shots only': '#999999', 'Pooled source': '#009E73', 'EB': '#0072B2'}; ks = sorted(m.k.unique()); w = 0.25
    for j, e in enumerate(est):
        s = m[m.estimator == e].set_index('k')
        axs[0].bar(np.arange(len(ks)) + (j - 1) * w, s.log_sd_ratio.reindex(ks), w, color=cols[e], label=e)
        axs[1].bar(np.arange(len(ks)) + (j - 1) * w, s.mean_z2_heldout.reindex(ks), w, color=cols[e], label=e)
    axs[0].axhline(0, color='k', lw=0.6); axs[1].axhline(1, color='k', lw=0.6, ls='--')
    axs[0].set_ylabel('log(σ̂ / σ), 0 = unbiased'); axs[1].set_ylabel('E[z²] on held-out normals, 1 = ideal')
    for ax in axs:
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([f'k = {k}' for k in ks])
    axs[0].set_title('(a) scale estimate'); axs[1].set_title('(b) z-score calibration'); axs[1].legend(frameon=False)
    fig.tight_layout(); save(fig, 'fig12_mechanism')


def fig09(sfx):
    f = rd(f'fusion{sfx}.csv')
    if f is None: return
    t = f[f.k.isin((1, 3, 5))].groupby(['method', 'machine']).ap.mean().unstack()
    order = ['CORAL + LR', 'DANN', 'Ours-B', 'CORAL + DANN', 'Ours-A + DANN', 'Ours-B + CORAL', 'Ours-B + DANN, lambda=1 (Ours-C)']
    t = t.reindex([o for o in order if o in t.index])
    fig, ax = plt.subplots(figsize=(COL2, 2.3)); w = 0.8 / len(t); x = np.arange(t.shape[1])
    for j, meth in enumerate(t.index):
        c = PAL['Ours-C'] if 'Ours-C' in meth else PAL.get(meth, None)
        hatch = None
        if c is None:
            c = 'white'; hatch = {'CORAL + DANN': '///', 'Ours-A + DANN': '...', 'Ours-B + CORAL': 'xxx'}.get(meth, '')
        ax.bar(x + (j - (len(t) - 1) / 2) * w, t.loc[meth], w, color=c, hatch=hatch, edgecolor='#444444', lw=0.4, label=meth.replace(', lambda=1 (Ours-C)', ' (Ours-C)'))
    ax.set_xticks(x); ax.set_xticklabels([f'target {c}' for c in t.columns]); ax.set_ylabel('AP (k = 1, 3, 5)')
    ax.legend(frameon=False, ncol=4, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, 1.22)); ax.grid(axis='y', lw=0.3)
    save(fig, 'fig13_fusion_per_machine')


def fig10(sfx):
    runs = [('Main', rd(f'main{sfx}.csv')), ('Conf. 1: unseen ops', rd(f'conf1{sfx}.csv')), ('Conf. 2: alt. features', rd(f'conf2{sfx}.csv'))]
    runs = [(n, r) for n, r in runs if r is not None and 3 in set(r.k)]
    if len(runs) < 2: return
    meths = ['Window kNN bank', 'CORAL + LR', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C']
    fig, ax = plt.subplots(figsize=(COL2, 2.3)); w = 0.8 / len(meths); x = np.arange(len(runs))
    for j, m in enumerate(meths):
        v = [r[(r.method == m) & (r.k == 3)].ap.mean() for _, r in runs]
        ax.bar(x + (j - (len(meths) - 1) / 2) * w, v, w, color=PAL[m], label=m)
    ax.set_xticks(x); ax.set_xticklabels([n for n, _ in runs]); ax.set_ylabel('AP at k = 3')
    ax.legend(frameon=False, ncol=6, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, 1.15)); ax.grid(axis='y', lw=0.3)
    save(fig, 'fig14_confirmations')


def fig11(sfx):
    t = rd(f'TS2_per_operation_AUROC{sfx}.csv', T)
    if t is None: return
    t = t.set_index(t.columns[0]); t = t[t.index != 'Mean']
    want = ['CORAL + LR', 'DANN', 'Ours-B', 'Ours-B + DANN, lambda=1 (Ours-C)']; meths = [c for c in want if c in t.columns] or [c for c in t.columns if c != 'anomalies']
    fig, ax = plt.subplots(figsize=(COL1, 3.2)); im = ax.imshow(t[meths].values, cmap='RdYlBu', vmin=0, vmax=1, aspect='auto')
    for i in range(len(t)):
        for j in range(len(meths)):
            ax.text(j, i, f'{t[meths].values[i, j]:.2f}', ha='center', va='center', fontsize=6)
    ax.set_yticks(range(len(t))); ax.set_yticklabels([f'{o} (n={int(a)})' for o, a in zip(t.index, t.anomalies)])
    ax.set_xticks(range(len(meths))); ax.set_xticklabels([m.replace('Ours-B + DANN, lambda=1 (Ours-C)', 'Ours-C') for m in meths], rotation=30, ha='right')
    fig.colorbar(im, ax=ax, fraction=0.05, label='AUROC (k = 3)'); ax.spines[:].set_visible(False)
    save(fig, 'figS2_per_operation')


def fig12():
    t = rd('analysis_eb_t_per_feature.csv', T)
    if t is None: return
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.0), sharey=True); bins = np.linspace(0, 1, 21)
    for ax, k in zip(axs, (1, 3, 5)):
        for m, c in zip(t.columns, ('#0072B2', '#D55E00', '#009E73')):
            w = k * t[m] / (k * t[m] + 1); ax.hist(w, bins=bins, histtype='step', color=c, lw=1.2, label=f'target {m}')
        ax.set_title(f'k = {k}'); ax.set_xlabel('EB weight w per feature')
    axs[0].set_ylabel('features'); axs[0].legend(frameon=False, fontsize=6); save(fig, 'figS3_eb_weights')


def fig13(sfx):
    r = rd(f'representation{sfx}.csv')
    if r is None: return
    g = r[r.k == 3].groupby(['config', 'base'])[['ap', 'trim']].mean().reset_index()
    order = ['All (0-100%), max', 'All (0-100%), top-3', '5-95%, top-3', '15-85%, max', '15-85%, top-3 (default)',
             '15-85%, top-5', '15-85%, mean', '25-75%, top-3']
    order = [o for o in order if o in set(g.config)]
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.4), sharey=True)
    for ax, b in zip(axs, ('Ours-B', 'CORAL + LR')):
        s_ = g[g.base == b].set_index('config').reindex(order); yy = np.arange(len(order))
        ax.barh(yy, s_.ap, color=PAL[b], height=0.6)
        for k_, (ap, tc) in enumerate(zip(s_.ap, s_.trim)):
            ok = 0.40 <= tc <= 0.55
            ax.text(ap + 0.005, k_, f'TC {tc:.3f}', va='center', fontsize=6, color='k' if ok else '#D55E00')
        ax.set_yticks(yy); ax.set_yticklabels(order); ax.invert_yaxis(); ax.set_xlim(0, 0.72)
        ax.set_xlabel('AP (k = 3)'); ax.set_title(b)
    fig.text(0.99, 0.01, 'TC in orange = outside the 0.40-0.55 acceptance interval', ha='right', fontsize=6, color='#D55E00')
    fig.tight_layout(); save(fig, 'figS4_representation')


def fig03_raw():
    """Normal vs anomalous recording of the same machine and operation (needs the raw .h5 files)."""
    from bsb.data import load_index, load_signal, FS
    try:
        d, y, OP, M = load_index()
    except FileNotFoundError:
        return
    d = d.assign(y=y)
    # operation with the most anomalies on M01, the machine with most anomalies
    m0 = 'M01'; g0 = d[(d.m == m0) & (d.y == 1)].op.value_counts().index[0]
    cell = d[(d.m == m0) & (d.op == g0)]; med = cell[cell.y == 0].n.median()
    nrm = cell[cell.y == 0].iloc[(cell[cell.y == 0].n - med).abs().argsort().iloc[0]]
    an_ = cell[cell.y == 1]; ano = an_.iloc[((an_.n / med) - 0.84).abs().argsort().iloc[0]]
    try:
        xs = [load_signal(nrm.f), load_signal(ano.f)]
    except (FileNotFoundError, OSError):
        print('   fig03_raw_signals skipped: raw data not found (set BSB_DATA_ROOT)'); return
    tmax = max(len(x) for x in xs) / FS
    fig, axs = plt.subplots(3, 2, figsize=(COL2, 3.6), sharex=True, sharey='row')
    for c, (x, rec, lab, col) in enumerate([(xs[0], nrm, 'normal', '#4D4D4D'), (xs[1], ano, 'anomalous', '#D55E00')]):
        t = np.arange(len(x)) / FS; step = 4
        for a in range(3):
            ax = axs[a, c]
            ax.axvspan(0.15 * t[-1], 0.85 * t[-1], color='#0072B2', alpha=0.07, lw=0)
            ax.plot(t[::step], x[::step, a], lw=0.25, color=col, rasterized=True)
            ax.axvline(t[-1], color='k', lw=0.6, ls=':')
            if c == 0:
                ax.set_ylabel(f'{"XYZ"[a]} axis', fontsize=7)
        axs[0, c].set_title(f'({"ab"[c]}) {lab}: {m0}, {g0}, {rec.n / FS:.1f} s ($\\delta$ = {rec.n / med:.2f})', fontsize=7.5)
        axs[2, c].set_xlabel('time (s)')
    axs[0, 0].set_xlim(0, tmax * 1.02)
    fig.text(0.5, -0.02, 'shaded: central 15-85% of each recording (the only part the detectors see); dotted: end of recording',
             ha='center', fontsize=6.5, color='#444444')
    fig.tight_layout(); save(fig, 'fig03_raw_signals')


def fig09_pr(sfx):
    """(a) PR curves at k = 3, pooled over target machines and seeds; (b, c) confusion matrices at tau = 2."""
    from bsb import oppoint as O
    df, src = O.load_scores(sfx)
    if df is None: return
    k = 3; meths = [m for m in ['Ours-C', 'DANN', 'Ours-B', 'CORAL + LR'] if m in set(df.method)]
    fig = plt.figure(figsize=(COL2, 2.5)); gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1], wspace=0.45)
    ax = fig.add_subplot(gs[0])
    for m in meths:
        p, r, ap, base = O.pr_curve(df, m, k)
        ax.plot(r, p, lw=1.8 if m == 'Ours-C' else 1.0, color=PAL.get(m, 'k'), label=f'{m} (AP {ap:.2f})', drawstyle='steps-post')
    ax.axhline(base, color='k', lw=0.6, ls=':'); ax.text(0.02, base + 0.015, f'random ({base:.3f})', ha='left', fontsize=6)
    ax.set_xlabel('recall'); ax.set_ylabel('precision'); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title(f'(a) precision-recall, k = {k}', loc='left'); ax.legend(frameon=False, fontsize=6, loc='upper right')
    cm = O.confusion(df[df.method.isin(meths)])
    for j, m in enumerate([mm for mm in ['Ours-C', 'DANN'] if mm in meths]):
        ax = fig.add_subplot(gs[j + 1]); c = cm.loc[(m, k)]
        mat = np.array([[c.tn, c.fp], [c.fn, c.tp]]); rown = mat / mat.sum(1, keepdims=True)
        ax.imshow(rown, cmap='Blues', vmin=0, vmax=1)
        for (i, jj), v in np.ndenumerate(mat):
            ax.text(jj, i, f'{v:.1f}\n({rown[i, jj]:.1%})', ha='center', va='center', fontsize=6.5,
                    color='white' if rown[i, jj] > 0.6 else 'black')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['normal', 'anomaly']); ax.set_yticks([0, 1]); ax.set_yticklabels(['normal', 'anomaly'])
        ax.set_xlabel(f'predicted (z > {O.TAU:g})'); ax.set_ylabel('true') if j == 0 else None
        ax.set_title(f'({"bc"[j]}) {m}, k = {k}', loc='left')
        for sp in ax.spines.values(): sp.set_visible(False)
        save(fig, 'fig10_pr_confusion')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--suffix', default=''); s = p.parse_args().suffix
    # function names follow the original order; output file names follow the manuscript numbering (see docstring)
    for fn in (fig03_raw, fig02, lambda: fig01(s), lambda: fig05(s), lambda: fig04(s), lambda: fig09_pr(s), lambda: fig03(s),
               lambda: fig06(s), lambda: fig08(s), lambda: fig09(s), lambda: fig10(s),
               lambda: fig07(s), lambda: fig11(s), fig12, lambda: fig13(s)):
        fn()
    print('figures ->', F)
