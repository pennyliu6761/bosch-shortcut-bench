"""Schematic figures (no data needed): research framework, LOMO x k-shot protocol, and method architecture.

 fig01_framework      overall research framework                     (Figure 1, Section 3)
 fig02_protocol       leave-one-machine-out folds and k-shot sampling (Figure 2, Section 3.1.1)
 fig05_method         architecture of Ours-B and Ours-C               (Figure 5, Section 3.3)

Drawn with matplotlib only (no Graphviz needed). Output: work/figures/<name>.png (300 dpi), .pdf and .svg.
The SVG can be opened and edited in Inkscape, Illustrator, PowerPoint, or draw.io (File > Import).
"""
import _common, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from bsb import paths

F = paths.FIG_DIR
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'mathtext.fontset': 'dejavusans', 'font.size': 7.5, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})

# soft fills with darker edges; colour-blind safe hues (Okabe-Ito based)
C = {'data':   ('#EEF1F5', '#5B6B7F'),
     'warn':   ('#FDEBDD', '#D55E00'),
     'repr':   ('#E3F0FA', '#0072B2'),
     'prot':   ('#E3F4EC', '#009E73'),
     'base':   ('#F2F2F2', '#808080'),
     'ours':   ('#DCEBF8', '#0072B2'),
     'oursC':  ('#C5DDF2', '#004C80'),
     'dann':   ('#FBE3D4', '#D55E00'),
     'eval':   ('#F1E8F4', '#8E5BA0'),
     'note':   ('#FFFFFF', '#AAAAAA')}


def box(ax, x, y, w, h, title, body='', kind='data', fs=7.2, tfs=None, lw=0.9, ls='-', align='center'):
    """Rounded box with lower-left corner (x, y). Returns dict with anchor points."""
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.06', fc=fc, ec=ec, lw=lw, ls=ls))
    tfs = tfs or fs + 0.4
    if body:
        ax.text(x + w / 2, y + h - 0.07, title, ha='center', va='top', fontsize=tfs, fontweight='bold', color='#1A1A1A')
        ax.text(x + w / 2, y + (h - 0.07 - 0.17) / 2, body, ha='center', va='center', fontsize=fs, color='#262626',
                linespacing=1.25 if '$' not in body or body.count('\n') < 1 else 1.4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=tfs, fontweight='bold', color='#1A1A1A',
                linespacing=1.25)
    return dict(l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y + h), b=(x + w / 2, y), x=x, y=y, w=w, h=h)


def arrow(ax, p, q, color='#404040', lw=0.9, ls='-', rad=0.0, ms=8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))


def elbow(ax, pts, color='#404040', lw=0.9, ls='-'):
    """Poly-line through pts with an arrow head on the last segment."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle='butt')
    ax.plot([xs[-2], xs[-1]], [ys[-2], ys[-1]], color=color, lw=lw, ls=ls)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis('off')
    return fig, ax


def save(fig, name):
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(os.path.join(F, f'{name}.{ext}'), dpi=300, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig); print('  ', name)


def band(ax, y, h, label, sec, W, color):
    ax.add_patch(Rectangle((0.05, y), W - 0.1, h, fc=color, ec='none', alpha=0.35, zorder=-5))
    ax.text(0.14, y + h - 0.07, label, ha='left', va='top', fontsize=8, fontweight='bold', color='#1A1A1A')
    ax.text(W - 0.14, y + h - 0.07, sec, ha='right', va='top', fontsize=6.8, style='italic', color='#555555')


# ----------------------------------------------------------------------------------------------------------------------
def fig_framework():
    W, H = 7.2, 7.15
    fig, ax = canvas(W, H)
    bh = 1.1; gap = 0.3; top = H - 0.04; XL, XR = 0.66, 6.86
    ys = [top - (i + 1) * bh - i * gap for i in range(5)]
    names = [('Stage 1', 'Data and\nshortcut audit', '#D9DFE7', '#5B6B7F'),
             ('Stage 2', 'Length-controlled\nrepresentation', '#CFE3F3', '#0072B2'),
             ('Stage 3', 'Few-shot cross-\nmachine protocol', '#D2EDE0', '#009E73'),
             ('Stage 4', 'Detectors', '#DCE6F2', '#004C80'),
             ('Stage 5', 'Evaluation and\nconfirmation', '#E8DDEE', '#8E5BA0')]
    for (lab, sub, col, ec), y in zip(names, ys):
        ax.add_patch(Rectangle((0.05, y), W - 0.1, bh, fc=col, ec='none', alpha=0.35, zorder=-5))
        ax.add_patch(Rectangle((0.05, y), 0.5, bh, fc=ec, ec='none', alpha=0.9, zorder=-4))
        ax.text(0.2, y + bh / 2, lab, rotation=90, ha='center', va='center', fontsize=7.6, fontweight='bold', color='white')
        ax.text(0.41, y + bh / 2, sub, rotation=90, ha='center', va='center', fontsize=5.9, color='white', linespacing=1.1)
    bh2 = 0.86; g = 0.2; bw = (XR - XL - 2 * g) / 3; xs3 = [XL + i * (bw + g) for i in range(3)]
    yb = lambda i: ys[i] + (bh - bh2) / 2
    b1 = [box(ax, xs3[0], yb(0), bw, bh2, 'Bosch CNC dataset',
              '3 machines (M01-M03), 15 operations\n1,702 recordings, 70 anomalous\n2 kHz, tri-axial acceleration', 'data'),
          box(ax, xs3[1], yb(0), bw, bh2, 'Shortcut audit',
              'relative duration $\\delta(r)$\nno anomaly has $\\delta \\geq 1$\nduration-only AUROC = 0.985', 'warn'),
          box(ax, xs3[2], yb(0), bw, bh2, 'Design constraint',
              'recording length must not\nreach the detector;\nevery method is tested for it', 'warn')]
    b2 = [box(ax, xs3[0], yb(1), bw, bh2, 'Central windows',
              'non-overlapping, L = 2,048 samples;\nonly windows at 15-85%\nof each recording', 'repr'),
          box(ax, xs3[1], yb(1), bw, bh2, 'Log band energies',
              '48 log-spaced bands (4-1,000 Hz)\n$\\times$ 3 axes = 144 features\nper window', 'repr'),
          box(ax, xs3[2], yb(1), bw, bh2, 'Score normalization',
              'top-3 pooling of window scores;\nrobust z-score against source\nnormal recordings, per operation', 'repr')]
    b3 = [box(ax, xs3[0], yb(2), bw, bh2, 'Leave-one-machine-out',
              'one target machine held out,\ntwo source machines labelled;\n3 folds', 'prot'),
          box(ax, xs3[1], yb(2), bw, bh2, 'k target normal shots',
              'per operation; k $\\in$ {0, 1, 3, 5}\npre-registered, k = 10 exploratory;\n5 shot-sampling seeds', 'prot'),
          box(ax, xs3[2], yb(2), bw, bh2, 'Strict target blinding',
              'no target anomaly label for\ntraining, model selection,\nor normalization', 'prot')]
    y4 = yb(3)
    bb = box(ax, xs3[0], y4, bw, bh2, 'Eight baselines',
             'Z-distance, PCA, kNN, DTW,\nLR (global norm), CORAL + LR,\nMLP, DANN', 'base')
    go = 0.17; xo0 = xs3[1]; wo = (XR - xo0 - 2 * go) / 3; xo = [xo0 + i * (wo + go) for i in range(3)]
    oA = box(ax, xo[0], y4, wo, bh2, 'Ours-A', 'domain\nnormalization +\nwindow LR', 'ours')
    oB = box(ax, xo[1], y4, wo, bh2, 'Ours-B', '+ empirical-Bayes\nshrinkage of\ntarget statistics', 'ours')
    oC = box(ax, xo[2], y4, wo, bh2, 'Ours-C', '+ late fusion\nwith DANN\n($\\lambda$ = 1)', 'oursC')
    arrow(ax, oA['r'], oB['l']); arrow(ax, oB['r'], oC['l'])
    g5 = 0.17; w5 = (XR - XL - 3 * g5) / 4; x5 = [XL + i * (w5 + g5) for i in range(4)]
    b5 = [box(ax, x5[0], yb(4), w5, bh2, 'Detection metrics', 'AP (primary), AUROC;\nper fold, then\naveraged', 'eval'),
          box(ax, x5[1], yb(4), w5, bh2, 'Statistics', 'Friedman + Nemenyi;\nWilcoxon + Holm;\nbootstrap 95% CI', 'eval'),
          box(ax, x5[2], yb(4), w5, bh2, 'Robustness', 'ablations E4-E9;\npre-registered\nconfirmations C1-C4', 'eval'),
          box(ax, x5[3], yb(4), w5, bh2, 'Trimming control', 'TC = AUROC of trimmed\nvs. untrimmed normals;\naccept 0.40-0.55', 'warn')]
    for row in (b1, b2, b3):
        arrow(ax, row[0]['r'], row[1]['l']); arrow(ax, row[1]['r'], row[2]['l'])
    mid = lambda i: ys[i] - gap / 2          # centre of the gap below band i
    def down(a, b, i):
        elbow(ax, [a['b'], (a['b'][0], mid(i)), (b['t'][0], mid(i)), b['t']])
    down(b1[2], b2[0], 0); down(b2[2], b3[0], 1)
    ax.plot([b3[1]['b'][0]] * 2, [b3[1]['b'][1], mid(2)], color='#404040', lw=0.9)
    ax.plot([bb['t'][0], oC['t'][0]], [mid(2)] * 2, color='#404040', lw=0.9)
    for t in (bb, oA, oB, oC):
        arrow(ax, (t['t'][0], mid(2)), t['t'])
    for s_ in (bb, oA, oB, oC):
        ax.plot([s_['b'][0]] * 2, [s_['b'][1], mid(3)], color='#404040', lw=0.9)
    ax.plot([min(bb['b'][0], b5[0]['t'][0]), max(oC['b'][0], b5[3]['t'][0])], [mid(3)] * 2, color='#404040', lw=0.9)
    for t in b5:
        arrow(ax, (t['t'][0], mid(3)), t['t'])
    xr = W - 0.2
    elbow(ax, [b1[2]['r'], (xr, b1[2]['r'][1]), (xr, b5[3]['r'][1]), b5[3]['r']], color='#D55E00', ls=(0, (3, 2)))
    ax.text(xr + 0.03, (b1[2]['r'][1] + b5[3]['r'][1]) / 2, 'checked for every method', rotation=270, ha='left',
            va='center', fontsize=6.5, color='#D55E00', style='italic')
    save(fig, 'fig01_framework')


# ----------------------------------------------------------------------------------------------------------------------
def fig_protocol():
    W, H = 7.2, 5.0
    fig, ax = canvas(W, H)
    y = H - 0.05
    ax.text(0.1, y, '(a) Leave-one-machine-out folds', fontsize=8.5, fontweight='bold', va='top')
    fw = 2.2; fx = [0.15, 0.15 + fw + 0.2, 0.15 + 2 * (fw + 0.2)]; y -= 0.3
    src_fc, src_ec = '#E6E6E6', '#808080'
    for f, x in enumerate(fx):
        ax.text(x + 0.38 + (fw - 0.4) / 2, y, f'Fold {f + 1}: target = M0{f + 1}', ha='center', va='top', fontsize=7.4,
                fontweight='bold')
        for i in range(3):
            yy = y - 0.46 - i * 0.33; m = f'M0{i + 1}'
            ax.text(x + 0.02, yy + 0.12, m, ha='left', va='center', fontsize=7)
            bx, bw_ = x + 0.38, fw - 0.4
            if i != f:
                ax.add_patch(Rectangle((bx, yy), bw_, 0.24, fc=src_fc, ec=src_ec, lw=0.7))
                ax.text(bx + bw_ / 2, yy + 0.12, 'source', ha='center', va='center', fontsize=6.6)
            else:
                ks = 0.42
                ax.add_patch(Rectangle((bx, yy), ks, 0.24, fc=C['ours'][0], ec=C['ours'][1], lw=0.9))
                ax.text(bx + ks / 2, yy + 0.12, 'k shots', ha='center', va='center', fontsize=6.2)
                ax.add_patch(Rectangle((bx + ks, yy), bw_ - ks, 0.24, fc='white', ec='#333333', lw=0.9, hatch='////'))
                ax.text(bx + ks + (bw_ - ks) / 2, yy + 0.12, 'test', ha='center', va='center', fontsize=6.6,
                        bbox=dict(fc='white', ec='none', pad=0.8))
    y -= 0.46 + 2 * 0.33 + 0.2
    items = [(src_fc, src_ec, None, 'source recordings: normal and anomalous; labels used for training'),
             (C['ours'][0], C['ours'][1], None, 'k normal target recordings per operation; used only for normal statistics or unlabelled adaptation'),
             ('white', '#333333', '////', 'target test recordings: all remaining ones; anomaly labels used only to compute AP, AUROC')]
    for j, (fc, ec, ht, t) in enumerate(items):
        yy = y - j * 0.19
        ax.add_patch(Rectangle((0.3, yy - 0.065), 0.24, 0.13, fc=fc, ec=ec, lw=0.7, hatch=ht))
        ax.text(0.62, yy, t, va='center', fontsize=6.8)
    y -= 0.19 * 2 + 0.28
    ax.text(0.1, y, '(b) Shot sampling inside one target cell (machine m*, operation g)', fontsize=8.5, fontweight='bold', va='top')
    n = 22; anom = {5, 14}; shots = {2, 9, 17}; s_ = 0.19; st = 0.245; sx = 0.3; sy = y - 0.62
    for i in range(n):
        x = sx + i * st
        if i in anom:
            fc, ec = '#F6C9B0', '#D55E00'
        elif i in shots:
            fc, ec = C['ours'][0], C['ours'][1]
        else:
            fc, ec = 'white', '#555555'
        ax.add_patch(Rectangle((x, sy), s_, s_, fc=fc, ec=ec, lw=1.4 if i in shots else 0.7))
        if i in anom:
            ax.text(x + s_ / 2, sy + s_ + 0.04, 'anomaly', ha='center', va='bottom', fontsize=6, color='#D55E00')
        if i in shots:
            arrow(ax, (x + s_ / 2, sy - 0.2), (x + s_ / 2, sy - 0.02), color=C['ours'][1], ms=6)
    ax.text(sx + n * st + 0.02, sy + s_ / 2, 'all recordings\nof (m*, g)', va='center', fontsize=6.6, color='#444444')
    ax.text(sx, sy - 0.24, 'k = 3 shots drawn at random from the normal recordings (seed s $\\in$ {0, ..., 4}) '
            'and removed from the test set', va='top', fontsize=6.8, color=C['ours'][1])
    ax.text(sx, sy - 0.43, 'Normal recordings per cell: 13-54 (median 38). Every cell keeps $\\geq$ 8 normal test recordings '
            'at k = 5;\nat k = 10 one cell (M03, OP03) keeps only 3, which is why k = 10 is treated as exploratory.',
            va='top', fontsize=6.8, color='#333333', linespacing=1.3)
    y = sy - 0.88
    ax.text(0.1, y, '(c) Repetitions and statistical blocks', fontsize=8.5, fontweight='bold', va='top')
    bh = 0.68; by = y - 0.45 - bh; g = 0.3; bw_ = (W - 0.45 - 3 * g) / 4; xs = [0.3 + i * (bw_ + g) for i in range(4)]
    c1 = box(ax, xs[0], by, bw_, bh, 'k = 0', '1 run $\\times$ 3 targets\n(no sampling)', 'prot', fs=6.6)
    c2 = box(ax, xs[1], by, bw_, bh, 'k $\\in$ {1, 3, 5}', '5 seeds $\\times$ 3 targets $\\times$ 3 k\n= 45 blocks\n(pre-registered)', 'prot', fs=6.6)
    c3 = box(ax, xs[2], by, bw_, bh, 'k = 10', '5 seeds $\\times$ 3 targets\n= 15 blocks\n(exploratory)', 'prot', fs=6.6, ls='--')
    c4 = box(ax, xs[3], by, bw_, bh, 'Statistical tests', 'Friedman + Nemenyi;\nWilcoxon + Holm;\nbootstrap 95% CI', 'eval', fs=6.6)
    elbow(ax, [c2['t'], (c2['t'][0], by + bh + 0.15), (c4['t'][0], by + bh + 0.15), c4['t']])
    ax.text((c2['t'][0] + c4['t'][0]) / 2, by + bh + 0.18, 'main tests', ha='center', va='bottom', fontsize=6.2, style='italic', color='#555555')
    arrow(ax, c3['r'], c4['l'], ls=(0, (2, 2)))
    ax.text((c3['r'][0] + c4['l'][0]) / 2, c3['r'][1] - 0.05, 'sep.', ha='center', va='top', fontsize=5.8, style='italic', color='#555555')
    save(fig, 'fig02_protocol')


# ----------------------------------------------------------------------------------------------------------------------
def fig_method():
    W = 7.2; lh = 0.95; lg = 0.24; nL = 5; H = nL * lh + (nL - 1) * lg + 0.1
    fig, ax = canvas(W, H)
    lanes = [('Source', 'training', '#E6E6E6', '#7A7A7A'),
             ('EB weight', '(source only)', '#E3F0FA', '#0072B2'),
             ('Target', 'statistics', '#E3F4EC', '#009E73'),
             ('Scoring', 'test recording r', '#F1E8F4', '#8E5BA0'),
             ('DANN', 'branch', '#FBE3D4', '#D55E00')]
    Ly = [H - 0.05 - (i + 1) * lh - i * lg for i in range(nL)]
    XL, XR, FX = 0.66, 5.98, 6.2
    for (t1, t2, col, ec), y in zip(lanes, Ly):
        ax.add_patch(Rectangle((0.05, y), FX - 0.1, lh, fc=col, ec='none', alpha=0.45, zorder=-5))
        ax.add_patch(Rectangle((0.05, y), 0.5, lh, fc=ec, ec='none', alpha=0.9, zorder=-4))
        ax.text(0.22, y + lh / 2, t1, rotation=90, ha='center', va='center', fontsize=7.4, fontweight='bold', color='white')
        ax.text(0.42, y + lh / 2, t2, rotation=90, ha='center', va='center', fontsize=5.8, color='white')
    bh = 0.64; fs = 6.4; tfs = 6.9
    yb = lambda i: Ly[i] + (lh - bh) / 2
    gap = lambda i, f: Ly[i] - lg * f          # a level inside the gap below lane i (f in 0..1)
    g = 0.17; cw = 1.0; wl = XR - XL - 3 * cw - 3 * g
    X = [XL, XL + cw + g, XL + 2 * (cw + g), XL + 3 * (cw + g)]; WW = [cw, cw, cw, wl]
    def row(i, specs):
        return [box(ax, X[j], yb(i), WW[j], bh, t, b_, k, fs=fs, tfs=tfs) for j, (t, b_, k) in enumerate(specs)]
    s0 = row(0, [('Normal windows', 'per (m, g),\ncentral 15-85%', 'base'),
                 ('Domain stats', '$\\mu_{m,g},\\ \\sigma_{m,g}$\nper feature', 'base'),
                 ('Normalize', '$z_j = (\\phi_j - \\mu_{m,g})\\, /\\, \\sigma_{m,g}$', 'base'),
                 ('Window logistic regression', 'class-balanced, L2-regularized;\nC chosen on source machines only', 'base')])
    e0 = row(1, [('Recording means', '$\\bar{\\phi}_r$ per (m, g),\nm $\\in$ S', 'repr'),
                 ('Variance parts', '$\\hat{\\sigma}^2_{w,g},\\ \\hat{\\sigma}^2_{b,g}$\n(within / between\nmachines)', 'repr'),
                 ('Variance ratio', '$\\hat{t} = \\mathrm{med}_g\\ \\hat{\\sigma}^2_{b,g} / \\hat{\\sigma}^2_{w,g}$', 'repr'),
                 ('Shrinkage weight', '$w = k\\hat{t}\\ /\\ (k\\hat{t} + 1)$,  per feature\n(w = 0 at k = 0;  w $\\rightarrow$ 1 as k grows)', 'ours')])
    t0 = row(2, [('k shots $\\mathcal{K}_g$', 'normal target\nrecordings', 'prot'),
                 ('Shot stats', '$\\mu_{\\mathcal{K}},\\ \\sigma^2_{\\mathcal{K}}$\n(noisy for small k)', 'prot'),
                 ('Pooled source', '$\\mu_0,\\ \\sigma^2_0$\n(mean over m $\\in$ S)', 'base'),
                 ('Shrunk target statistics', '$\\hat{\\mu} = w \\odot \\mu_{\\mathcal{K}} + (1 - w) \\odot \\mu_0$\n'
                  '$\\hat{\\sigma}^2 = w \\odot \\sigma^2_{\\mathcal{K}} + (1 - w) \\odot \\sigma^2_0$', 'ours')])
    for r_ in (s0, e0):
        for a_, b_ in zip(r_[:-1], r_[1:]):
            arrow(ax, a_['r'], b_['l'])
    arrow(ax, t0[0]['r'], t0[1]['l']); arrow(ax, t0[2]['r'], t0[3]['l'])
    yb2 = Ly[2] + 0.07          # bus under lane-2 boxes: shot statistics -> shrinkage
    elbow(ax, [t0[1]['b'], (t0[1]['b'][0], yb2), (t0[3]['x'] + 0.3, yb2), (t0[3]['x'] + 0.3, t0[3]['y'])])
    arrow(ax, e0[3]['b'], t0[3]['t'])
    ax.text(e0[3]['b'][0] + 0.05, (e0[3]['b'][1] + t0[3]['t'][1]) / 2, '$w$', fontsize=7.5, va='center')
    # lane 3: scoring
    g3 = 0.14; c3 = (XR - XL - 4 * g3) / 5; X3 = [XL + j * (c3 + g3) for j in range(5)]
    r_ = [box(ax, X3[0], yb(3), c3, bh, 'Central windows', '$\\phi_j$ from the\n15-85% part of r', 'eval', fs=fs - 0.2, tfs=tfs - 0.2),
          box(ax, X3[1], yb(3), c3, bh, 'Normalize', '$z_j = (\\phi_j - \\hat{\\mu})\\, /\\, \\hat{\\sigma}$', 'eval', fs=fs - 0.2, tfs=tfs - 0.2),
          box(ax, X3[2], yb(3), c3, bh, 'Window score', '$s_j = \\beta^{\\top} z_j + b$', 'eval', fs=fs - 0.2, tfs=tfs - 0.2),
          box(ax, X3[3], yb(3), c3, bh, 'Top-3 pooling', '$S(r)$ = mean of the\n3 largest $s_j$', 'eval', fs=fs - 0.2, tfs=tfs - 0.2),
          box(ax, X3[4], yb(3), c3, bh, 'Robust z-score', '$z_B(r)$: S(r) vs. med\nand IQR of $\\mathcal{R}_g$', 'ours', fs=fs - 0.2, tfs=tfs - 0.2)]
    for a_, b_ in zip(r_[:-1], r_[1:]):
        arrow(ax, a_['r'], b_['l'])
    # shrunk statistics -> normalize (upper level of gap 2-3); LR weights -> window score (lower level)
    yu, yl = gap(2, 0.33), gap(2, 0.72)
    elbow(ax, [t0[3]['b'], (t0[3]['b'][0], yu), (r_[1]['t'][0], yu), r_[1]['t']])
    ax.text(t0[3]['b'][0] + 0.05, yu + 0.02, '$\\hat{\\mu},\\ \\hat{\\sigma}$', fontsize=7, va='bottom')
    xv = (XR + FX) / 2 + 0.02
    elbow(ax, [s0[3]['r'], (xv, s0[3]['r'][1]), (xv, yl), (r_[2]['t'][0], yl), r_[2]['t']], color='#606060')
    ax.text(xv + 0.04, (s0[3]['r'][1] + e0[3]['r'][1]) / 2, '$\\beta,\\ b$', fontsize=7, va='center')
    # lane 4: DANN  (D <- F -> H -> z_DANN)
    g4 = 0.26; c4 = (XR - XL - 3 * g4) / 4; X4 = [XL + j * (c4 + g4) for j in range(4)]
    d = [box(ax, X4[0], yb(4), c4, bh, 'Discriminator D', 'source machines vs.\ntarget-shot windows', 'dann', fs=fs, tfs=tfs - 0.3),
         box(ax, X4[1], yb(4), c4, bh, 'Feature extractor F', 'MLP on\nwindow features', 'dann', fs=fs, tfs=tfs),
         box(ax, X4[2], yb(4), c4, bh, 'Anomaly head H', 'trained with\nsource labels', 'dann', fs=fs, tfs=tfs),
         box(ax, X4[3], yb(4), c4, bh, '$z_{\\mathrm{DANN}}(r)$', 'top-3 pooling,\nrobust z-score', 'dann', fs=fs, tfs=tfs)]
    arrow(ax, d[1]['l'], d[0]['r'], ls=(0, (2, 2)))
    ax.text((d[0]['r'][0] + d[1]['l'][0]) / 2, d[0]['r'][1] + 0.03, 'GRL', ha='center', va='bottom', fontsize=5.8, color='#8a3a00')
    arrow(ax, d[1]['r'], d[2]['l']); arrow(ax, d[2]['r'], d[3]['l'])
    # fusion column
    fy0 = yb(4); fy1 = yb(3) + bh
    fu = box(ax, FX, fy0, W - 0.08 - FX, fy1 - fy0, 'Ours-C:\nlate fusion',
             '$z_C = z_B + \\lambda\\, z_{\\mathrm{DANN}}$\n\n$\\lambda$ = 1, fixed\nin advance\n\noutput: anomaly\nscore of r', 'oursC', fs=fs)
    arrow(ax, r_[4]['r'], (FX, r_[4]['r'][1])); arrow(ax, d[3]['r'], (FX, d[3]['r'][1]))
    save(fig, 'fig05_method')

if __name__ == '__main__':
    os.makedirs(F, exist_ok=True)
    print('schematic figures ->', F)
    fig_framework(); fig_protocol(); fig_method()
