"""E5 - which part of the shrinkage matters (Table 18), plus the exploratory CORAL-EB run (Section 4.2.1 of the
first draft). Writes results/raw/eb_ablation.csv and results/raw/coral_eb.csv."""
import _common
from _common import parser, settings
from bsb import harness as H

if __name__ == '__main__':
    a = parser(__doc__).parse_args(); ks, seeds, sfx = settings(a, ks=(1, 3, 5, 10))
    SAVE_eb_ablation = H.Saver('eb_ablation' + sfx, a.append)
    SAVE_coral_eb = H.Saver('coral_eb' + sfx, a.append)
    H.setup('main')
    from bsb.methods_linear import EBVar
    from bsb.methods_deep import CORALLR_EB
    V = [('EB per-feature t (Ours-B)', EBVar('eb')), ('EB scalar t', EBVar('scalar')), ('EB t=1', EBVar('t1')),
         ('EB mean only', EBVar('mean_only')), ('Pooled only (w=0)', EBVar('pooled')),
         ('Fixed w=0.25', EBVar('fixed', 0.25)), ('Fixed w=0.5', EBVar('fixed', 0.5)), ('Fixed w=0.75', EBVar('fixed', 0.75)),
         ('Shots only (w=1, = Ours-A)', EBVar('fixed', 1.0))]
    res = []
    for name, m in V:
        res += H.evaluate(m, name, ks=ks, seeds=seeds, control=False); SAVE_eb_ablation(res)
    r2 = H.evaluate(CORALLR_EB(C=1e-3), 'CORAL-EB + LR (exploratory)', ks=ks, seeds=seeds)
    SAVE_coral_eb(r2)
