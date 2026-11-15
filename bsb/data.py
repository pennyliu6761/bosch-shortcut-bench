"""Dataset index for the Bosch CNC machining dataset (https://github.com/boschresearch/CNC_Machining).

Expected layout:  <DATA_ROOT>/data/<machine>/<operation>/<good|bad>/<machine>_<period>_<operation>_<nnn>.h5
Each .h5 file holds key 'vibration_data' with shape (T, 3) sampled at 2 kHz.
"""
import os, glob, re
import numpy as np, pandas as pd, h5py
from . import paths

FS = 2000  # sampling rate (Hz)


def build_index(data_root=None, out_csv=None):
    """Walk the dataset folders and write an index CSV with columns m, op, label, tf, n, f."""
    data_root = data_root or paths.DATA_ROOT
    out_csv = out_csv or paths.INDEX_CSV
    rows = []
    for p in sorted(glob.glob(os.path.join(data_root, 'data', '*', '*', '*', '*.h5'))):
        rel = os.path.relpath(p, data_root).replace(os.sep, '/')
        _, m, op, label, fname = rel.split('/')
        mt = re.match(r'(M\d+)_([A-Za-z]{3}_\d{4})_(OP\d+)_\d+\.h5', fname)
        tf = mt.group(2) if mt else ''
        with h5py.File(p, 'r') as h:
            n = h['vibration_data'].shape[0]
        rows.append(dict(m=m, op=op, label=label, tf=tf, n=n, f=rel))
    d = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    d.to_csv(out_csv, index=False)
    return d


def load_index(index_csv=None):
    """Return (d, y, OP, M): the index DataFrame, labels (1 = anomaly), operation and machine arrays."""
    f = index_csv or paths.INDEX_CSV
    if index_csv is None and not os.path.exists(f):
        # no index built yet (step 00 needs the raw data): fall back to the reference index shipped in resources/
        f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'resources', 'bosch_index_reference.csv')
    d = pd.read_csv(f)
    y = (d.label == 'bad').values.astype(int)
    return d, y, d.op.values, d.m.values


def load_signal(rel_path, data_root=None):
    with h5py.File(os.path.join(data_root or paths.DATA_ROOT, rel_path), 'r') as h:
        return h['vibration_data'][:].astype(np.float32)
