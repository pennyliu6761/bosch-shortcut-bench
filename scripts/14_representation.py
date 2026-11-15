"""E7 - central-window range and pooling (Table 19). Writes results/raw/representation.csv."""
import _common
from _common import parser, settings
from bsb import harness as H

CONFIGS = [  # (label, clo, chi, q)   q <= 0 means mean pooling
    ('All (0-100%), max', 0.0, 1.0, 1), ('All (0-100%), top-3', 0.0, 1.0, 3), ('5-95%, top-3', 0.05, 0.95, 3),
    ('15-85%, max', 0.15, 0.85, 1), ('15-85%, top-3 (default)', 0.15, 0.85, 3), ('15-85%, top-5', 0.15, 0.85, 5),
    ('15-85%, mean', 0.15, 0.85, 0), ('25-75%, top-3', 0.25, 0.75, 3)]

if __name__ == '__main__':
    p = parser(__doc__); p.add_argument('--with-knn', action='store_true', help='also run the (slow) kNN bank')
    a = p.parse_args(); ks, seeds, sfx = settings(a, ks=(0, 3))
    SAVE_representation = H.Saver('representation' + sfx, a.append)
    res = []
    for label, clo, chi, q in CONFIGS:
        H.setup('main', clo, chi, q)
        from bsb.methods_linear import LRDirEB, WKNN
        from bsb.methods_deep import CORALLR
        M = [('Ours-B', LRDirEB(C=1e-5)), ('CORAL + LR', CORALLR(C=1e-3))] + ([('Window kNN bank', WKNN())] if a.with_knn else [])
        for name, m in M:
            r = H.evaluate(m, f'{name} | {label}', ks=ks, seeds=seeds)
            for x in r:
                x['base'] = name; x['config'] = label
            res += r; SAVE_representation(res)
    H.setup('main')
