"""E3 - main comparison of 11 methods (Tables 11-14, Figures 6-9). Writes results/raw/main.csv and the per-recording
scores results/scores/main.npz (used for the operating-point analysis, Table 15 and Figure 9).

Runtime on a 2-core CPU: about 1.5-2 h in total, most of it DTW (use --skip-dtw to leave it out).
"""
import _common
from _common import parser, settings, Timer
from bsb import harness as H

if __name__ == '__main__':
    p = parser(__doc__); p.add_argument('--skip-dtw', action='store_true')
    p.add_argument('--only', nargs='*', help='run only these method names')
    a = p.parse_args(); ks, seeds, sfx = settings(a)
    SAVE_main = H.Saver('main' + sfx, a.append)
    H.setup('main')
    from bsb.methods_linear import WZ, WPCA, WKNN, LRDir, LRDirEB, Fuse
    from bsb.methods_deep import CORALLR, DeepWin
    METHODS = [
        ('Window Z-distance', lambda: WZ()),
        ('Window PCA reconstruction', lambda: WPCA()),
        ('Window kNN bank', lambda: WKNN()),
        ('LR, global norm', lambda: LRDir(C=None, norm=False)),
        ('CORAL + LR', lambda: CORALLR(C=1e-3)),
        ('MLP + domain norm', lambda: DeepWin('mlp_dn', device=a.device)),
        ('DANN', lambda: DeepWin('dann', device=a.device)),
        ('Ours-A', lambda: LRDir(C=None, grid=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2))),
        ('Ours-B', lambda: LRDirEB(C=None, grid=(1e-5, 3e-5, 1e-4, 3e-4, 1e-3))),
        ('Ours-C', lambda: Fuse(LRDirEB(C=1e-5), DeepWin('dann', device=a.device))),
    ]
    if not a.skip_dtw:
        from bsb.methods_dtw import DTWTemplate
        METHODS.insert(3, ('DTW templates', lambda: DTWTemplate()))
    res = []
    for name, make in METHODS:
        if a.only and name not in a.only:
            continue
        with Timer(name):
            m = make(); res += H.evaluate(m, name, ks=ks, seeds=seeds, keep=True)   # keep: per-recording scores for Table 15 / Figure 9
            if getattr(m, 'chosen', None):
                print('   nested C per target machine:', m.chosen)
        SAVE_main(res)
    print('done ->', SAVE_main(res))
