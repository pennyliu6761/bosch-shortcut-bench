"""E9 - fusion controls (Table 21) and per-recording scores for the per-operation analysis (Table S2).
Writes results/raw/fusion.csv and results/scores/fusion.npz."""
import _common
from _common import parser, settings
from bsb import harness as H

if __name__ == '__main__':
    a = parser(__doc__).parse_args(); ks, seeds, sfx = settings(a, ks=(1, 3, 5, 10))
    SAVE_fusion = H.Saver('fusion' + sfx, a.append)
    H.setup('main')
    from bsb.methods_linear import LRDir, LRDirEB, Fuse
    from bsb.methods_deep import CORALLR, DeepWin
    dann = lambda: DeepWin('dann', device=a.device)
    V = [('Ours-B + DANN, lambda=1 (Ours-C)', lambda: Fuse(LRDirEB(C=1e-5), dann())),
         ('Ours-B + DANN, lambda=0.5', lambda: Fuse(LRDirEB(C=1e-5), dann(), 0.5)),
         ('Ours-B + DANN, lambda=2', lambda: Fuse(LRDirEB(C=1e-5), dann(), 2.0)),
         ('Ours-A + DANN', lambda: Fuse(LRDir(C=1e-5), dann())),
         ('CORAL + DANN', lambda: Fuse(CORALLR(C=1e-3), dann())),
         ('Ours-B + CORAL', lambda: Fuse(LRDirEB(C=1e-5), CORALLR(C=1e-3))),
         ('CORAL + LR', lambda: CORALLR(C=1e-3)), ('DANN', dann), ('Ours-B', lambda: LRDirEB(C=1e-5))]
    res = []
    for name, make in V:
        res += H.evaluate(make(), name, ks=ks, seeds=seeds, control=False, keep=True); SAVE_fusion(res)
