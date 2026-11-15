"""E4 - trimming-control sensitivity at k = 3 (Table 15). Writes results/raw/trim_sensitivity.csv.
Adds five controls to the default one (random start, rho = 0.85): rho 0.75 / 0.95 random, cut end / cut start at 0.85,
cut end at 0.70. Also records wall-clock time per method (Section 4.1.6)."""
import _common, time
from _common import parser, settings
from bsb import harness as H

EXTRA = (('rand', 0.75), ('rand', 0.95), ('end', 0.85), ('start', 0.85), ('end', 0.70))

if __name__ == '__main__':
    p = parser(__doc__); p.add_argument('--skip-dtw', action='store_true'); a = p.parse_args()
    _, seeds, sfx = settings(a)
    SAVE_trim_sensitivity = H.Saver('trim_sensitivity' + sfx, a.append)
    H.setup('main')
    from bsb.methods_linear import WKNN, LRDir, LRDirEB, Fuse
    from bsb.methods_deep import CORALLR, DeepWin
    M = [('Window kNN bank', lambda: WKNN()), ('CORAL + LR', lambda: CORALLR(C=1e-3)), ('Ours-A', lambda: LRDir(C=1e-5)),
         ('Ours-B', lambda: LRDirEB(C=1e-5)), ('DANN', lambda: DeepWin('dann', device=a.device)),
         ('Ours-C', lambda: Fuse(LRDirEB(C=1e-5), DeepWin('dann', device=a.device)))]
    if not a.skip_dtw:
        from bsb.methods_dtw import DTWTemplate
        M.append(('DTW templates', lambda: DTWTemplate()))
    res = []
    for name, make in M:
        t0 = time.time(); r = H.evaluate(make(), name, ks=(3,), seeds=seeds, extra=EXTRA)
        for x in r:
            x['seconds'] = time.time() - t0
        res += r; SAVE_trim_sensitivity(res)
