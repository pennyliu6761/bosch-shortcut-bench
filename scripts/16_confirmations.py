"""E10-E12 - pre-registered confirmations (Section 4.3).
  1: unseen machine + unseen anomaly operations       -> results/raw/conf1.csv
  2: alternative features (needs 'alt' features)      -> results/raw/conf2.csv
  3: permuted source labels (2 seeds, k in {0, 3})    -> results/raw/conf3.csv
"""
import _common
import numpy as np
from _common import parser, settings
from bsb import harness as H, cfg

G = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)


def factories(dev):
    from bsb.methods_linear import WKNN, LRDir, LRDirEB, Fuse
    from bsb.methods_deep import CORALLR, DeepWin
    return [('Window kNN bank', lambda: WKNN()), ('CORAL + LR', lambda: CORALLR(C=1e-3)),
            ('Ours-A', lambda: LRDir(C=None, grid=G)), ('Ours-B', lambda: LRDirEB(C=None, grid=G)),
            ('DANN', lambda: DeepWin('dann', device=dev)),
            ('Ours-C', lambda: Fuse(LRDirEB(C=None, grid=G), DeepWin('dann', device=dev)))]


if __name__ == '__main__':
    p = parser(__doc__); p.add_argument('--which', nargs='+', type=int, default=[1, 2, 3]); a = p.parse_args()
    ks, seeds, sfx = settings(a, ks=(0, 1, 3, 5))  # pre-registered k values
    SAVE_conf1 = H.Saver('conf1' + sfx, a.append)
    SAVE_conf2 = H.Saver('conf2' + sfx, a.append)
    SAVE_conf3 = H.Saver('conf3' + sfx, a.append)
    if 1 in a.which:
        H.setup('main'); from bsb.crossop import evaluate_crossop, GROUPS
        print('operation groups:', [list(g) for g in GROUPS], flush=True)
        res = []
        for name, f in factories(a.device):
            res += evaluate_crossop(f, name, ks=ks, seeds=seeds); SAVE_conf1(res)
    if 2 in a.which:
        H.setup('alt'); res = []
        for name, f in factories(a.device):
            res += H.evaluate(f(), name, ks=ks, seeds=seeds); SAVE_conf2(res)
        H.setup('main')
    if 3 in a.which:
        H.setup('main')
        ty = H.y.copy(); rng = np.random.default_rng(7)
        for m in H.MACH:                       # permute labels within each machine (keeps anomaly counts)
            idx = np.where(H.M == m)[0]; ty[idx] = rng.permutation(H.y[idx])
        cfg.TRAIN_Y = ty; res = []
        f = dict(factories(a.device))
        for name in ('CORAL + LR', 'Ours-B', 'DANN'):
            res += H.evaluate(f[name](), name, ks=(0, 3), seeds=1 if a.quick else 2); SAVE_conf3(res)
        cfg.TRAIN_Y = None
