"""Step 0: create the recording index (work/bosch_index.csv).

    git clone https://github.com/boschresearch/CNC_Machining.git
    python scripts/00_build_index.py            # set BSB_DATA_ROOT if the clone is elsewhere

The ORDER of recordings in the index determines the random shot sets, so the paper's numbers are reproduced only
with the reference order shipped in resources/bosch_index_reference.csv. By default this script copies that file
after checking that every recording exists and has the expected length. Use --rebuild to index from scratch
(valid results, but shot sets and therefore the exact numbers will differ).
"""
import _common, os, argparse, shutil
import pandas as pd, h5py
from bsb import data, paths

REF = os.path.join(os.path.dirname(__file__), '..', 'resources', 'bosch_index_reference.csv')

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--rebuild', action='store_true'); a = p.parse_args()
    if a.rebuild:
        d = data.build_index()
    else:
        d = pd.read_csv(REF); bad = []
        for r in d.itertuples():
            fp = os.path.join(paths.DATA_ROOT, r.f)
            if not os.path.exists(fp):
                bad.append((r.f, 'missing')); continue
            with h5py.File(fp, 'r') as h:
                if h['vibration_data'].shape[0] != r.n:
                    bad.append((r.f, 'length differs'))
        if bad:
            print(f'{len(bad)} problems, e.g. {bad[:5]}\nCheck BSB_DATA_ROOT ({paths.DATA_ROOT}) or use --rebuild.'); raise SystemExit(1)
        shutil.copy(REF, paths.INDEX_CSV)
    print(f'{len(d)} recordings, {(d.label == "bad").sum()} anomalies -> {paths.INDEX_CSV}')
    print(d.groupby('m').label.value_counts().unstack())
