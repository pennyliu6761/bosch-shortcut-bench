"""Graphical abstract for IEEE Access: gagraphic.jpg (660 x 295 px, < 45 KB) and a 1980 x 885 px copy.

Designed for 660 px: the smallest text is 11.6 pt on a 6.6-in canvas (16 px, the IEEE minimum).
All AP values of panel 3 are read from results_r1/tables/main_means.csv.
Run:  python scripts/44_graphical_abstract.py
"""
import os
os.environ['BSB_RESULTS'] = 'results_r1'
import _common
import numpy as np
import pandas as pd
from bsb import paths
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

# text colours have a contrast of at least 4.5:1 on white
BLUE, ORANGE, GREEN, GREY, DARK = '#0072B2', '#B84E00', '#007A59', '#6B6B6B', '#222222'
T = 11.6
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': T})
FW, FH = 6.6, 2.95
fig = plt.figure(figsize=(FW, FH))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_axis_off(); bg.set_xlim(0, FW); bg.set_ylim(0, FH)


def panel(x, w, title, color):
    bg.add_patch(FancyBboxPatch((x, 0.06), w, FH - 0.12, boxstyle='round,pad=0,rounding_size=0.06', fc='white', ec=color, lw=1.2))
    bg.add_patch(FancyBboxPatch((x, FH - 0.42), w, 0.36, boxstyle='round,pad=0,rounding_size=0.06', fc=color, ec=color, lw=1.2))
    bg.add_patch(Rectangle((x, FH - 0.42), w, 0.12, fc=color, ec='none'))
    bg.text(x + w / 2, FH - 0.245, title, color='white', fontsize=12.5, fontweight='bold', ha='center', va='center')


def wave(x, y, w, color, seed):
    """Schematic vibration trace."""
    n = int(w * 90); r = np.random.default_rng(seed)
    v = r.normal(0, 1, n) * (0.55 + 0.45 * np.sin(np.linspace(0, 9 * w, n)) ** 2)
    bg.plot(np.linspace(x, x + w, n), y + 0.075 * v, color=color, lw=0.8, solid_joinstyle='round')


# 1: the shortcut (schematic; the ratio 0.84 is the median relative duration of anomalies)
x, w = 0.05, 1.95
panel(x, w, 'Length shortcut', ORANGE)
bg.text(x + 0.12, 2.31, 'Normal', color=BLUE, va='center')
wave(x + 0.12, 2.01, 1.71, BLUE, 1)
bg.text(x + 0.12, 1.67, 'Anomaly', color=ORANGE, va='center')
wave(x + 0.12, 1.37, 1.71 * 0.84, ORANGE, 2)
bg.text(x + w / 2, 0.86, 'Length alone:', ha='center', va='center', color=DARK)
bg.text(x + w / 2, 0.47, 'AUROC 0.985', fontsize=16, fontweight='bold', ha='center', va='center', color=ORANGE)

# 2: the length control (Table III, total band energy)
x, w = 2.12, 1.95
panel(x, w, 'Length control', BLUE)
base, scale = 0.86, 1.62
for cx, v, c, lab in ((x + 0.51, 0.717, GREY, 'original'), (x + 1.44, 0.084, ORANGE, 'matched')):
    bg.add_patch(Rectangle((cx - 0.25, base), 0.50, v * scale, fc=c, ec='none'))
    bg.text(cx, base + v * scale + 0.13, f'{v:.2f}', fontsize=16, fontweight='bold', ha='center', va='center', color=c)
    bg.text(cx, base - 0.15, lab, ha='center', va='center', color=DARK)
bg.plot([x + 0.15, x + w - 0.15], [base, base], color=DARK, lw=0.8)
bg.add_patch(FancyArrowPatch((x + 0.84, 1.75), (x + 1.36, 1.28), arrowstyle='-|>', mutation_scale=14, lw=1.6, color=DARK))
bg.text(x + w / 2, 0.36, 'AP, energy classifier', ha='center', va='center', color=DARK)

# 3: few-shot adaptation
x, w = 4.19, 2.36
panel(x, w, 'Few target recordings', GREEN)
ax = fig.add_axes([(x + 0.52) / FW, 0.54 / FH, (w - 0.62) / FW, 1.90 / FH])
K = [0, 1, 3, 5]
AP = pd.read_csv(os.path.join(paths.TABLE_DIR, 'main_means.csv')).pivot(index='method', columns='k', values='ap_mean')
for key, c, m, dx in (('CORAL + LR', GREEN, 's', 0), ('Ours-B', BLUE, 'D', 0), ('Ours-A', GREY, 'v', 0)):
    ax.plot(K, AP.loc[key, K].tolist(), color=c, marker=m, lw=2.0, ms=5.5)
ax.set_xlim(-0.25, 5.25); ax.set_ylim(0.20, 0.72); ax.set_xticks(K); ax.set_yticks([0.3, 0.4, 0.5, 0.6])
ax.tick_params(labelsize=T, length=2, pad=2)
ax.set_xlabel('recordings k', fontsize=T, labelpad=0); ax.set_ylabel('AP', fontsize=T, labelpad=1)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.text(5.25, 0.675, 'Alignment', color=GREEN, fontweight='bold', ha='right', va='center')
ax.text(5.25, 0.335, 'Shrinkage', color=BLUE, fontweight='bold', ha='right', va='center')
ax.text(5.25, 0.255, 'Shots only', color=GREY, fontweight='bold', ha='right', va='center')

OUT = os.path.join(paths.WORK, 'results_r1', 'figures'); os.makedirs(OUT, exist_ok=True)
hires = os.path.join(OUT, 'graphical_abstract_hires.png')
fig.savefig(hires, dpi=600)
im = Image.open(hires).convert('RGB')
im.resize((1980, 885), Image.LANCZOS).save(os.path.join(OUT, 'gagraphic_1980x885.jpg'), quality=95, subsampling=0, dpi=(300, 300))
small = im.resize((660, 295), Image.LANCZOS); jpg = os.path.join(OUT, 'gagraphic.jpg')
for q in range(96, 60, -2):
    small.save(jpg, quality=q, subsampling=0, optimize=True, dpi=(300, 300))
    if os.path.getsize(jpg) < 45000:
        break
print('graphical abstract ->', jpg, small.size, os.path.getsize(jpg), 'bytes, quality', q)
