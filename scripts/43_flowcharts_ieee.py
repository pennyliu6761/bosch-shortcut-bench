"""Column-width schematic figures for the IEEE Access version: Fig. 1 (framework), Fig. 2 (protocol), Fig. 5 (method).
Drawn at final size (one column = 3.46 in); text is 7.5-8 pt. Output: work/results_r1/figures/liu1, liu2, liu5 (.png + .pdf).
Run:  python scripts/43_flowcharts_ieee.py   (needs only matplotlib; no data)
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

try:
    import _common  # noqa: F401
    from bsb import paths
    OUT = os.path.join(paths.WORK, 'results_r1', 'figures')
except Exception:
    OUT = 'figures_ieee'
os.makedirs(OUT, exist_ok=True)
W = 3.46
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'],
                     'font.size': 8, 'mathtext.fontset': 'stixsans', 'savefig.dpi': 300, 'pdf.fonttype': 42})
BLUE, LBLUE, GREY, ORANGE, GREEN = '#0072B2', '#DCEAF5', '#EEEEEE', '#D55E00', '#009E73'


def box(ax, x, y, w, h, title, sub=None, fc=LBLUE, ec=BLUE, tsize=8.5, ssize=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.025', fc=fc, ec=ec, lw=0.8))
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha='center', va='center', fontsize=tsize, fontweight='bold')
        ax.text(x + w / 2, y + h * 0.30, sub, ha='center', va='center', fontsize=ssize, color='#333333')
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=tsize, fontweight='bold')


def arrow(ax, x0, y0, x1, y1, style='-|>', ls='-', color='#444444', lw=0.9, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8, lw=lw, color=color,
                                 linestyle=ls, connectionstyle=f'arc3,rad={rad}'))


def canvas(h):
    fig = plt.figure(figsize=(W, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    return fig, ax


def save(fig, n):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'liu{n}.{ext}'), bbox_inches='tight', pad_inches=0.03)
    plt.close(fig); print('   liu%s' % n)


def fig1():
    """Research framework: five stages, top to bottom."""
    fig, ax = canvas(3.75)
    stages = [('1  Shortcut audit', 'Duration alone separates anomalies (AUROC 0.985)'),
              ('2  Length-controlled representation', 'Fixed windows, central 15–85%, top-3 pooling'),
              ('3  Few-shot protocol', 'Leave one machine out; k shots; fixed test set'),
              ('4  Detectors', 'Nine baselines, Ours-A, B, C; one tuning rule'),
              ('5  Evaluation', 'AP, length control, effect sizes, repeated runs')]
    h, gap, x, w = 0.128, 0.041, 0.03, 0.80; top = 0.98
    ys = [top - h - i * (h + gap) for i in range(len(stages))]
    for (t, s), y in zip(stages, ys):
        box(ax, x, y, w, h, t, s, fc=GREY if t.startswith('1') else LBLUE, ec='#666666' if t.startswith('1') else BLUE)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        arrow(ax, x + w / 2, y0 - 0.004, x + w / 2, y1 + h + 0.004)
    # feedback: the trimming control derived from stage 1 is applied to every detector in stage 5
    xr = x + w + 0.035
    ax.plot([x + w, xr, xr], [ys[0] + h / 2, ys[0] + h / 2, ys[4] + h / 2], color=ORANGE, lw=1.0, ls='--')
    arrow(ax, xr, ys[4] + h / 2, x + w + 0.004, ys[4] + h / 2, color=ORANGE, ls='--')
    ax.text(xr + 0.02, (ys[0] + ys[4]) / 2 + h / 2, 'Length\ncontrol:\ntrimming,\nthen AP at\nmatched\nlengths', rotation=0, ha='left',
            va='center', fontsize=7.5, color=ORANGE)
    # outcome (Section XI-D)
    yo = ys[4] - gap - 0.108
    box(ax, x, yo, w, 0.108, 'Recommendations for a new machine', 'Control length; start source-only; shrink statistics', fc='#E3F1EA', ec=GREEN)
    arrow(ax, x + w / 2, ys[4] - 0.004, x + w / 2, yo + 0.108 + 0.004)
    save(fig, 1)


def fig2():
    """Leave-one-machine-out protocol with k target shots."""
    fig, ax = canvas(2.15)
    cols = ['M01', 'M02', 'M03']; x0, cw, rh = 0.20, 0.25, 0.15; ytop = 0.80
    for j, c in enumerate(cols):
        ax.text(x0 + j * cw + cw / 2, ytop + 0.07, c, ha='center', va='center', fontsize=8, fontweight='bold')
    for i in range(3):
        y = ytop - (i + 1) * (rh + 0.03)
        ax.text(x0 - 0.02, y + rh / 2, f'Fold {i + 1}\n(target {cols[i]})', ha='right', va='center', fontsize=7.5)
        for j in range(3):
            xx = x0 + j * cw + 0.008; ww = cw - 0.016
            if i == j:
                ax.add_patch(Rectangle((xx, y), ww * 0.36, rh, fc=LBLUE, ec=BLUE, lw=0.8))
                ax.text(xx + ww * 0.18, y + rh / 2, 'shot\npool', ha='center', va='center', fontsize=7.5)
                ax.add_patch(Rectangle((xx + ww * 0.36, y), ww * 0.64, rh, fc='white', ec=ORANGE, lw=0.8, hatch='////'))
                ax.text(xx + ww * 0.68, y + rh / 2, 'test', ha='center', va='center', fontsize=7.5,
                        bbox=dict(fc='white', ec='none', pad=0.5))
            else:
                ax.add_patch(Rectangle((xx, y), ww, rh, fc=GREY, ec='#888888', lw=0.6))
                ax.text(xx + ww / 2, y + rh / 2, 'source', ha='center', va='center', fontsize=7.5)
    ax.text(0.5, 0.08, 'Shot pool: five normal recordings per operation, never tested. The first k\n'
            '(0, 1, 3, 5) are used, so the test set is the same for every k. Five random draws.',
            ha='center', va='center', fontsize=7.2, color='#333333')
    save(fig, 2)


def fig5():
    """Architecture of Ours-B and Ours-C."""
    fig, ax = canvas(3.6)
    x, w, h = 0.01, 0.60, 0.115
    steps = [('Window features', '138 log band energies per window', LBLUE, BLUE),
             ('Domain normalization', r'$\tilde{\phi} = (\phi - \mu)\,/\,\sigma$', '#E3F1EA', GREEN),
             ('Logistic window scorer', 'Trained on labeled source windows', LBLUE, BLUE),
             ('Top-3 pooling + robust z', r'Recording score $z_{\rm B}$ (Ours-B)', LBLUE, BLUE)]
    ys = [0.85, 0.66, 0.47, 0.28]
    for (t, s, fc, ec), y in zip(steps, ys):
        box(ax, x, y, w, h, t, s, fc=fc, ec=ec)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        arrow(ax, x + w / 2, y0 - 0.003, x + w / 2, y1 + h + 0.003)
    # EB side note
    bx, bw = 0.655, 0.335
    box(ax, bx, 0.60, bw, 0.25, '', fc='white', ec=GREEN)
    ax.text(bx + bw / 2, 0.812, 'Shrinkage', ha='center', va='center', fontsize=8, fontweight='bold')
    ax.text(bx + bw / 2, 0.698, r'$\hat{\mu} = w\mu_{\rm shot} + (1-w)\mu_{\rm src}$' + '\n' + r'$\hat{\sigma}^2 = w\sigma^2_{\rm shot} + (1-w)\sigma^2_{\rm src}$' + '\n' + 'Ours-A: $w = 1$' + '\n' + r'Ours-B: $w = kt\,/\,(kt+1)$',
            ha='center', va='center', fontsize=7, color='#333333')
    arrow(ax, bx - 0.003, 0.715, x + w + 0.003, 0.715, color=GREEN)
    # DANN branch and fusion
    box(ax, bx, 0.28, bw, h, 'DANN', r'Robust z: $z_{\rm DANN}$', fc='#FBE5D6', ec=ORANGE, tsize=8, ssize=7.2)
    box(ax, 0.20, 0.05, 0.62, 0.11, r'Ours-C: $\mathbf{z_{B} + z_{DANN}}$', 'Equal weights; sum standardized again, (8)', fc='#D0E4F2', ec=BLUE)
    arrow(ax, x + w / 2, ys[3] - 0.003, 0.40, 0.163)
    arrow(ax, bx + bw / 2, 0.277, 0.70, 0.163, color=ORANGE)
    save(fig, 5)


if __name__ == '__main__':
    fig1(); fig2(); fig5(); print('flowcharts ->', OUT)
