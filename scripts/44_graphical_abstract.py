"""Graphical abstract for the IEEE Access submission (660 x 295 px JPG < 45 KB, plus a 400-dpi PNG).

The numbers are those reported in the paper (Tables V-VII and XII); no data are needed.
Outputs: work/figures_ieee/gagraphic.jpg and graphical_abstract_hires.png
Run:  python scripts/44_graphical_abstract.py
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

BLUE, LBLUE, GREY, ORANGE, GREEN, DARK = '#0072B2', '#DCEAF5', '#F2F2F2', '#D55E00', '#009E73', '#222222'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 8, 'axes.linewidth': 0.6})

fig = plt.figure(figsize=(6.6, 2.95))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_axis_off(); bg.set_xlim(0, 6.6); bg.set_ylim(0, 2.95)


def panel(x, w, num, title, color):
    bg.add_patch(FancyBboxPatch((x, 0.10), w, 2.55, boxstyle='round,pad=0,rounding_size=0.06', fc='white', ec=color, lw=1.0))
    bg.add_patch(FancyBboxPatch((x, 2.38), w, 0.27, boxstyle='round,pad=0,rounding_size=0.06', fc=color, ec=color, lw=1.0))
    bg.add_patch(Rectangle((x, 2.38), w, 0.10, fc=color, ec='none'))
    bg.text(x + 0.10, 2.515, f'{num}  {title}', color='white', fontsize=8.6, fontweight='bold', va='center')


def box(x, y, w, h, txt, fc, ec, fs=7.2, bold=False):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.04', fc=fc, ec=ec, lw=0.8))
    bg.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=DARK, fontweight='bold' if bold else 'normal', linespacing=1.15)


def arrow(x0, y0, x1, y1, color='#555555'):
    bg.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=8, lw=0.9, color=color))


# title strip
bg.text(3.3, 2.82, 'Few-shot cross-machine anomaly detection on CNC vibration data (Bosch, 3 machines, 15 operations)',
        ha='center', va='center', fontsize=8.4, fontweight='bold', color=DARK)

# ---------- panel 1: shortcut ----------
x1, w1 = 0.08, 2.02
panel(x1, w1, '1', 'A hidden shortcut', ORANGE)
bg.text(x1 + 0.12, 2.17, 'Anomalous recordings are shorter', fontsize=7.4, color=DARK)
bg.add_patch(Rectangle((x1 + 0.12, 1.90), 1.20, 0.13, fc=LBLUE, ec=BLUE, lw=0.7))
bg.text(x1 + 1.37, 1.965, 'normal', fontsize=6.8, va='center', color=BLUE)
bg.add_patch(Rectangle((x1 + 0.12, 1.68), 1.20 * 0.84, 0.13, fc='#FBE5D6', ec=ORANGE, lw=0.7))
bg.text(x1 + 0.12 + 1.20 * 0.84 + 0.05, 1.745, 'anomaly (0.84×)', fontsize=6.8, va='center', color=ORANGE)
box(x1 + 0.12, 1.20, w1 - 0.24, 0.36, 'Length alone: AUROC 0.985\nAP 0.71–0.79, above every method', '#FBE5D6', ORANGE, 7.0)
bg.text(x1 + 0.12, 0.98, 'Trimming control (TC 0.5 = no length cue)', fontsize=6.9, color=DARK)
box(x1 + 0.10, 0.30, 0.86, 0.56, 'Global features\n(AUROC 0.97)\nand DTW\nTC 0.66–0.92: fail', GREY, '#999999', 6.7)
box(x1 + 1.02, 0.30, 0.90, 0.56, 'Central 15–85%\nwindows\n(adopted)\nTC 0.46–0.48: pass', '#E3F4EE', GREEN, 6.7)

# ---------- panel 2: method ----------
x2, w2 = 2.22, 2.08
panel(x2, w2, '2', 'Shrink, then score', BLUE)
box(x2 + 0.12, 1.86, 0.88, 0.40, 'Source machines\npooled statistics', LBLUE, BLUE, 6.9)
box(x2 + 1.08, 1.86, 0.88, 0.40, 'Target machine\nk normal shots', LBLUE, BLUE, 6.9)
arrow(x2 + 0.56, 1.855, x2 + 0.86, 1.62); arrow(x2 + 1.52, 1.855, x2 + 1.22, 1.62)
box(x2 + 0.22, 1.10, 1.64, 0.50, 'Empirical-Bayes shrinkage\nw · shots + (1 − w) · source\nw = kt / (kt + 1), t from source only', 'white', GREEN, 6.8)
arrow(x2 + 1.04, 1.095, x2 + 1.04, 0.95)
box(x2 + 0.12, 0.30, 0.88, 0.62, 'Standardize\nwindows; linear\nscorer (Ours-B)', LBLUE, BLUE, 6.8)
box(x2 + 1.08, 0.30, 0.88, 0.62, 'Late fusion\nwith DANN\n(Ours-C)', '#FBE5D6', ORANGE, 6.8)
arrow(x2 + 1.003, 0.61, x2 + 1.077, 0.61)

# ---------- panel 3: results ----------
x3, w3 = 4.42, 2.10
panel(x3, w3, '3', 'Results (mean AP, LOMO)', GREEN)
ax = fig.add_axes([(x3 + 0.38) / 6.6, 0.98 / 2.95, (w3 - 0.52) / 6.6, 1.27 / 2.95])
k = [0, 1, 3, 5]
series = [('Ours-C', [0.474, 0.616, 0.641, 0.666], BLUE, 'o', '-'),
          ('Ours-B (EB)', [0.552, 0.526, 0.551, 0.593], GREEN, 's', '-'),
          ('DANN', [0.427, 0.549, 0.588, 0.571], ORANGE, '^', '-'),
          ('Ours-A (shots only)', [0.509, 0.312, 0.470, 0.557], '#777777', 'v', '--')]
for name, v, c, m, ls in series:
    ax.plot(k, v, ls=ls, marker=m, ms=3.2, lw=1.2, color=c, label=name)
ax.set_xticks(k); ax.set_xlim(-0.3, 5.3); ax.set_ylim(0.28, 0.70)
ax.set_xlabel('target shots k', fontsize=7, labelpad=1); ax.set_ylabel('AP', fontsize=7, labelpad=1)
ax.tick_params(labelsize=6.5, length=2, pad=1)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.grid(axis='y', color='#E6E6E6', lw=0.5)
ax.annotate('one-shot collapse', xy=(1, 0.312), xytext=(1.6, 0.31), fontsize=6.3, color='#555555',
            arrowprops=dict(arrowstyle='-', color='#888888', lw=0.6), va='bottom')
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, fontsize=6.4, frameon=False, ncol=2, loc='lower center', bbox_to_anchor=((x3 + w3 / 2) / 6.6, 0.16 / 2.95), handlelength=1.6, columnspacing=0.8, labelspacing=0.3)

try:
    import _common  # noqa: F401
    from bsb import paths
    OUT = os.path.join(paths.WORK, 'figures_ieee')
except Exception:
    OUT = 'figures_ieee'
os.makedirs(OUT, exist_ok=True)
hires = os.path.join(OUT, 'graphical_abstract_hires.png')
fig.savefig(hires, dpi=400)
from PIL import Image
im = Image.open(hires).convert('RGB').resize((660, 295), Image.LANCZOS)
jpg = os.path.join(OUT, 'gagraphic.jpg')
for quality in (92, 88, 85, 82, 78, 75, 70):
    im.save(jpg, quality=quality, optimize=True)
    if os.path.getsize(jpg) < 45000:
        break
print('graphical abstract ->', jpg, os.path.getsize(jpg), 'bytes')
