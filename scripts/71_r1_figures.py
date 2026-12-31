"""Result figures of the revised manuscript, one-column width (3.46 in). Reads <work>/results_r1 only; no model is trained.
Outputs <work>/results_r1/figures/liu<n>.png (300 dpi) and .pdf; n = figure number of the revised manuscript
(S1, S2 = supplementary figures).

    uv run python scripts/71_r1_figures.py

Figs. 1, 2 and 5 (schematics) come from 43_flowcharts_ieee.py, Figs. 3 and 4 (raw data) from 42_figures_ieee.py.
"""
import os
os.environ['BSB_RESULTS'] = 'results_r1'
import _common, importlib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from bsb import paths, harness as H

F = importlib.import_module('42_figures_ieee')           # style, short names and colours of the submitted figures
R, T, W, PAL = paths.RAW_DIR, paths.TABLE_DIR, F.W, dict(F.PAL)
SHORT = {**F.SHORT, 'EB norm only': 'EB-norm (no labels)', 'Duration only': 'Duration only'}
PAL.update({'LR-global': '#CC79A7', 'EB-norm (no labels)': '#7A5195'})
OUT = os.path.join(paths.WORK, 'results_r1', 'figures'); os.makedirs(OUT, exist_ok=True)
ORDER = ['Window Z-distance', 'Window PCA reconstruction', 'Window kNN bank', 'DTW templates', 'EB norm only', 'LR, global norm', 'CORAL + LR',
         'MLP + domain norm', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C']
MEAN = 'mean of the 3 machines'
tab = lambda n: pd.read_csv(os.path.join(T, n + '.csv')); raw = lambda n: pd.read_csv(os.path.join(R, n + '.csv'))
MK = {'M01': ('o', '#0072B2'), 'M02': ('s', '#D55E00'), 'M03': ('^', '#009E73')}


def save(fig, n):
    fig.savefig(os.path.join(OUT, f'liu{n}.png'), bbox_inches='tight', pad_inches=0.02, metadata={'Software': None})
    fig.savefig(os.path.join(OUT, f'liu{n}.pdf'), bbox_inches='tight', pad_inches=0.02, metadata={'Creator': None, 'Producer': None})
    plt.close(fig); print('   liu%s' % n)


def fig6():
    m = tab('main_means').set_index(['method', 'k']); ks = [0, 1, 3, 5, 10]; x = np.array([0, 1, 2, 3, 4.4]); fig, ax = plt.subplots(figsize=(W, 2.75))
    for j, me in enumerate(['EB norm only', 'LR, global norm', 'CORAL + LR', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C']):
        s = SHORT[me]; v = m.loc[me].reindex(ks); o = (j - 3) * 0.045
        ax.errorbar(x[:4] + o, v.ap_mean[:4], yerr=v.ap_sd[:4], marker='o', ms=3, lw=1.2, elinewidth=0.6, capsize=1.5, color=PAL[s], label=s)
        ax.errorbar(x[4:] + o, v.ap_mean[4:], yerr=v.ap_sd[4:], marker='o', ms=3, elinewidth=0.6, capsize=1.5, color=PAL[s])
    v = m.loc['Duration only'].reindex(ks); ax.plot(x[:4], v.ap_mean[:4], 'k--', lw=1, label='Duration only'); ax.plot(x[4], v.ap_mean[10], 'k_', ms=9)
    ax.axvspan(3.8, 4.8, color='#999999', alpha=0.12, lw=0); ax.text(4.3, 0.30, 'exploratory,\nsmaller\ntest set', ha='center', va='center', fontsize=7, color='#444444')
    ax.set_xticks(x); ax.set_xticklabels(ks); ax.set_xlim(-0.3, 4.8); ax.set_ylim(0, 0.85); ax.grid(axis='y', lw=0.3)
    ax.set_xlabel('Target normal recordings per operation, k'); ax.set_ylabel('Average precision (AP)')
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.46, -0.19), columnspacing=0.8, handlelength=1.6); save(fig, 6)


def forest(ax, e, pairs):
    """Per-machine differences (markers) and the mean of the machines with its interval (black)."""
    for i, (a, b) in enumerate(pairs[::-1]):
        g = e[(e['first'] == a) & (e.second == b)].set_index('target'); r = g.loc[MEAN]
        ax.axhspan(i - 0.5, i + 0.5, color='#999999', alpha=0.08 if i % 2 else 0, lw=0)
        for j, (mm, (mk, c)) in enumerate(MK.items()):
            y = i + 0.30 - 0.15 * j; q = g.loc[mm]; ax.hlines(y, q.ci_low, q.ci_high, color=c, lw=0.8); ax.plot(q.mean_diff, y, mk, ms=3.2, color=c, label=mm if i == 0 else None)
        ax.hlines(i - 0.28, r.ci_low, r.ci_high, color='k', lw=1.8); ax.plot(r.mean_diff, i - 0.28, 'D', ms=4, color='k', label='Mean' if i == 0 else None)
    ax.axvline(0, color='k', lw=0.7); ax.set_ylim(-0.6, len(pairs) - 0.4); ax.set_yticks(range(len(pairs))); ax.grid(axis='x', lw=0.3)


def fig7():
    e = tab('effects_per_machine'); pairs = list(dict.fromkeys(map(tuple, e[['first', 'second']].values))); pairs = [p for p in pairs if p != ('Ours-C', 'EB norm only')]
    fig, ax = plt.subplots(figsize=(W, 4.4)); forest(ax, e, pairs)
    ax.set_yticklabels([f'{SHORT[a]} −\n{SHORT[b]}' for a, b in pairs[::-1]], fontsize=7); ax.set_xlabel('AP difference (mean of k = 1, 3, 5)')
    ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.35, 1.0), columnspacing=1.0, handletextpad=0.3); save(fig, 7)


def fig8():
    m = raw('main'); t = m[m.k.isin((1, 3, 5))].groupby(['method', 'machine']).ap.mean().unstack().reindex(ORDER)
    fig, ax = plt.subplots(figsize=(W, 3.0)); y = np.arange(len(t))[::-1]
    for yy, (_, r) in zip(y, t.iterrows()): ax.hlines(yy, r.min(), r.max(), color='#BBBBBB', lw=1)
    for mm, (mk, c) in MK.items(): ax.plot(t[mm], y, mk, ms=4.5, color=c, label=f'Target {mm}', ls='none')
    ax.plot(t.mean(1), y, '|', ms=9, mew=1.6, color='k', label='Mean', ls='none')
    ax.set_yticks(y); ax.set_yticklabels([SHORT[i] for i in t.index]); ax.set_xlabel('AP (mean of k = 1, 3, 5)'); ax.set_xlim(0, 0.85); ax.grid(axis='x', lw=0.3)
    ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.32, 1.0), columnspacing=0.8, handletextpad=0.1); save(fig, 8)


def fig9():
    t = tab('trimming_control_sensitivity').set_index(['method', 'trim'])
    cols = [('w:rand:0.95', '0.95\nrand.'), ('w:rand:0.85', '0.85\nrand.'), ('w:rand:0.75', '0.75\nrand.'), ('w:end:0.85', '0.85\nend'), ('w:start:0.85', '0.85\nstart'), ('w:end:0.70', '0.70\nend'), ('r:rand:delta', 'δ\nrand.'), ('r:both:delta', 'δ\nboth')]
    keys = [c[0] if (ORDER[0], c[0]) in t.index else c[0].replace('0.70', '0.7') for c in cols]; x = np.arange(len(cols)); fig, ax = plt.subplots(figsize=(W, 2.5))
    learned = [m for m in ORDER if m != 'DTW templates']; lo = [min(t.loc[(m, k)].ci_low for m in learned) for k in keys]; hi = [max(t.loc[(m, k)].ci_high for m in learned) for k in keys]
    ax.vlines(x, lo, hi, color='#0072B2', lw=7, alpha=0.45, label='11 other methods (range of all 95% intervals)')
    d = t.loc['DTW templates'].reindex(keys); ax.errorbar(x, d.tc, yerr=[d.tc - d.ci_low, d.ci_high - d.tc], fmt='o', ms=3.5, capsize=2, lw=1, color=PAL['DTW'], label='DTW (95% interval)')
    ax.axhline(0.5, color='k', lw=0.8, ls='--'); ax.text(len(x) - 0.45, 0.505, 'no effect of trimming', ha='right', va='bottom', fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([c[1] for c in cols]); ax.set_xlabel('Retained fraction and position of the cut'); ax.set_ylabel('Trimming control (TC)'); ax.set_ylim(0.38, 0.92); ax.set_xlim(-0.5, len(x) - 0.4)
    ax.legend(loc='upper left'); save(fig, 9)


def figS2():
    from bsb import oppoint as O
    S = importlib.import_module('60_r1_statistics'); recs = [r for r in S.scores('main') if r['k'] == 3]
    df = pd.concat([pd.DataFrame(dict(method=r['method'], k=3, seed=r['seed'], machine=r['machine'], idx=r['idx'], score=r['score'], y=H.y[r['idx']])) for r in recs], ignore_index=True)
    mt = O.metrics_table(df, (O.TAU,)).reset_index().set_index('method'); fig, ax = plt.subplots(figsize=(W, 2.7))
    for m in ('CORAL + LR', 'Ours-B', 'Ours-C', 'DANN'):
        p, r, ap, base = O.pr_curve(df, m, 3); ax.plot(r, p, lw=1.2, color=PAL[m], label=m, drawstyle='steps-post'); ax.plot(mt.loc[m].recall, mt.loc[m].precision, '*', ms=9, color=PAL[m], mec='k', mew=0.5)
    ax.plot([], [], '*', ms=8, color='w', mec='k', label='Alarm rule z > 2'); ax.axhline(base, color='k', lw=0.6, ls=':'); ax.text(0.02, base - 0.008, 'random', ha='left', va='top', fontsize=7)
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.grid(lw=0.3); ax.legend(loc='upper right'); save(fig, 'S2')


def fig10():
    t = tab('eb_ablation_means').pivot(index='method', columns='k', values='ap_mean'); s = tab('eb_ablation_means').pivot(index='method', columns='k', values='ap_sd')
    o = [('Shots only (w=1, = Ours-A)', 'Shots only (Ours-A)'), ('Shots + between-recording variance, no shrinkage', 'Shots, corrected variance'), ('EB mean only', 'EB, mean only'), ('EB variance only', 'EB, variance only'),
         ('EB per-feature t (Ours-B)', 'EB, per-feature ratio (Ours-B)'), ('EB + between-recording variance', 'EB, corrected variance'), ('EB scalar t', 'EB, one ratio'), ('EB t=1', 'EB, ratio = 1'),
         ('Fixed w=0.75', 'Fixed w = 0.75'), ('Fixed w=0.5', 'Fixed w = 0.50'), ('Fixed w=0.25', 'Fixed w = 0.25'), ('Pooled only (w=0)', 'Pooled source (w = 0)')]
    fig, ax = plt.subplots(figsize=(W, 3.1)); y = np.arange(len(o))[::-1]
    for d, k, mk, c in ((0.14, 1, 'o', '#D55E00'), (-0.14, 5, 's', '#0072B2')):
        i = [a for a, _ in o]; ax.errorbar(t.loc[i, k], y + d, xerr=s.loc[i, k], fmt=mk, ms=4, elinewidth=0.6, capsize=1.5, color=c, label=f'k = {k}')
    ax.set_yticks(y); ax.set_yticklabels([b for _, b in o]); ax.set_xlabel('AP (mean ± SD over seeds)'); ax.grid(axis='x', lw=0.3); ax.legend(ncol=2, loc='lower center', bbox_to_anchor=(0.35, 1.0)); save(fig, 10)


def fig11():
    m = tab('mechanism'); ks = sorted(m.k.unique()); w = 0.26; fig, axs = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
    for j, (e, c) in enumerate((('Shots only', '#999999'), ('Pooled source', '#009E73'), ('EB', '#0072B2'))):
        s = m[m.estimator == e].set_index('k').reindex(ks); axs[0].bar(np.arange(len(ks)) + (j - 1) * w, s.log_sd_ratio, w, color=c, label=e); axs[1].bar(np.arange(len(ks)) + (j - 1) * w, s.mean_z2_heldout, w, color=c)
    axs[0].axhline(0, color='k', lw=0.6); axs[1].axhline(1, color='k', lw=0.6, ls='--'); axs[1].text(3.5, 1.03, 'ideal', ha='left', va='bottom', fontsize=7)
    axs[0].set_ylabel('log(estimated / true SD)'); axs[1].set_ylabel('Mean z² of held-out normals'); axs[0].set_title('(a) Scale estimate'); axs[1].set_title('(b) Calibration')
    axs[1].set_xlim(-0.55, 3.9); axs[1].set_xticks(range(len(ks))); axs[1].set_xticklabels([f'k = {k}' for k in ks]); axs[0].legend(ncol=1, loc='lower right'); fig.tight_layout(h_pad=0.8); save(fig, 11)


def fig12():
    fig, ax = plt.subplots(figsize=(W, 2.5)); M = ['CORAL + LR', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C']; w = 0.8 / len(M)
    for i, n in enumerate(('main_means', 'conf1_means', 'conf2_means')):
        t = tab(n).set_index(['method', 'k'])
        for j, m in enumerate(M):
            r = t.loc[(m, 3)]; ax.bar(i + (j - 2) * w, r.ap_mean, w, yerr=r.ap_sd, color=PAL[m], error_kw=dict(lw=0.6, capsize=1.5), label=m if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(['Main run', 'Confirmation 1\n(unseen operations)', 'Confirmation 2\n(other features)']); ax.set_ylabel('AP at k = 3'); ax.set_ylim(0, 0.8); ax.grid(axis='y', lw=0.3)
    ax.legend(ncol=5, loc='lower center', bbox_to_anchor=(0.46, 1.0), columnspacing=0.7, handlelength=1.0, handletextpad=0.3); save(fig, 12)


def figS1():
    d = tab('dann_curves_mean'); fin = d.inner_target == '(final model)'        # (a) mean of the two inner targets, (b) final model with three domains
    part = {'inner_ap': d[~fin].groupby(['target', 'epoch']).inner_ap.mean().reset_index(), 'domain_acc_balanced': d[fin]}
    fig, axs = plt.subplots(2, 1, figsize=(W, 3.4), sharex=True)
    for mm, (mk, c) in MK.items():
        for ax, col in zip(axs, part):
            q = part[col][part[col].target == mm]; ax.plot(q.epoch, q[col], lw=1.2, marker=mk, ms=2.5, color=c, label=f'Target {mm}')
    axs[1].axhline(1 / 3, color='k', lw=0.6, ls='--'); axs[1].text(30.4, 1 / 3 - 0.012, 'chance', ha='right', va='top', fontsize=7); axs[1].set_ylim(0.2, 0.7)
    axs[0].set_ylabel('Inner AP'); axs[1].set_ylabel('Machine classification\naccuracy'); axs[1].set_xlabel('Epoch'); axs[0].set_title('(a) Selection criterion'); axs[1].set_title('(b) Machine discriminator')
    for ax in axs: ax.grid(axis='y', lw=0.3)
    axs[0].set_ylim(0, 0.6); axs[0].legend(ncol=3, loc='lower center', columnspacing=0.9, handlelength=1.5); fig.tight_layout(h_pad=0.8); save(fig, 'S1')


if __name__ == '__main__':
    for fn in (fig6, fig7, fig8, fig9, fig10, fig11, fig12, figS1, figS2):
        fn()
    print('figures ->', OUT)
