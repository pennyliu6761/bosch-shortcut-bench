"""E6 - sensitivity to the logistic regularisation C (Table S1) and nested C choices per fold.
Writes results/raw/c_sweep.csv and results/tables/nested_C.csv."""
import _common, os
import pandas as pd
from _common import parser, settings
from bsb import harness as H, paths

if __name__ == '__main__':
    a = parser(__doc__).parse_args(); ks, seeds, sfx = settings(a, ks=(0, 1, 3))
    SAVE_c_sweep = H.Saver('c_sweep' + sfx, a.append)
    H.setup('main')
    from bsb.methods_linear import LRDir, LRDirEB
    res = []
    for C in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        for name, cls in (('Ours-A', LRDir), ('Ours-B', LRDirEB)):
            r = H.evaluate(cls(C=C), f'{name} C={C:g}', ks=ks, seeds=seeds, control=False)
            for x in r:
                x['C'] = C; x['base'] = name
            res += r; SAVE_c_sweep(res)
    # nested selection per target machine for the grids used in the paper (and an extended grid)
    rows = []
    for label, cls, grid in [('Ours-A, main grid', LRDir, (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)),
                             ('Ours-B, main grid', LRDirEB, (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)),
                             ('Ours-B, extended grid', LRDirEB, (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3))]:
        m_ = cls(C=None, grid=grid)
        for m in H.MACH:
            rows.append(dict(setting=label, target=m, chosen_C=m_.choose_C(m), grid_min=min(grid), grid_max=max(grid)))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(paths.TABLE_DIR, 'nested_C' + sfx + '.csv'), index=False)
