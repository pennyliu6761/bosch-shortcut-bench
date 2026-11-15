"""Window features (Section 3.1.2 of the paper).

main : non-overlapping 2048-sample windows (1.024 s), Hann window, 48 log-spaced bands 4-1000 Hz per axis -> 144 features
alt  : 512-sample windows taken every 2048 samples, 40 linear bands 0-1000 Hz per axis -> 120 features (Confirmation 2)

For every recording we store all windows plus their relative position in [0, 1]; the harness later keeps only
central windows, so the trimming control can re-use the same arrays.
"""
import os
import numpy as np
from . import paths
from .data import load_index, load_signal, FS

FEATURE_SETS = {
    'main': dict(win=2048, hop=2048, edges=np.logspace(np.log10(4), np.log10(1000), 49), last_inclusive=False),
    'alt':  dict(win=512, hop=2048, edges=np.linspace(0, 1000, 41), last_inclusive=True),
}


def _bands(win, edges, last_inclusive):
    fr = np.fft.rfftfreq(win, 1 / FS)
    B = [(fr >= lo) & (fr < hi) for lo, hi in zip(edges[:-1], edges[1:])]
    if last_inclusive:
        B[-1] = (fr >= edges[-2]) & (fr <= edges[-1])
    return B


def window_features(x, win, hop, bands):
    """x: (T, 3) signal -> (n_windows, 3 * n_bands) log band energies."""
    starts = np.arange(0, len(x) - win + 1, hop)
    X = np.stack([x[s:s + win] for s in starts])            # (nw, win, 3)
    X = X - X.mean(1, keepdims=True)
    P = np.abs(np.fft.rfft(X * np.hanning(win)[None, :, None], axis=1)) ** 2
    E = np.stack([P[:, b, :].sum(1) for b in bands], 1)      # (nw, n_bands, 3)
    return np.log(E + 1e-6).transpose(0, 2, 1).reshape(len(starts), -1)


def extract(name='main', verbose=True):
    cfg = FEATURE_SETS[name]
    bands = _bands(cfg['win'], cfg['edges'], cfg['last_inclusive'])
    d, _, _, _ = load_index()
    feats, fid, pos = [], [], []
    for i, p in enumerate(d.f):
        F = window_features(load_signal(p), cfg['win'], cfg['hop'], bands)
        feats.append(F); fid += [i] * len(F); pos += list(np.arange(len(F)) / max(len(F) - 1, 1))
        if verbose and i % 200 == 0:
            print(f'  {name}: {i}/{len(d)} recordings', flush=True)
    X = np.vstack(feats).astype(np.float32)
    np.save(os.path.join(paths.FEAT_DIR, f'{name}_X.npy'), X)
    np.save(os.path.join(paths.FEAT_DIR, f'{name}_fid.npy'), np.array(fid))
    np.save(os.path.join(paths.FEAT_DIR, f'{name}_pos.npy'), np.array(pos, np.float32))
    return X.shape


def band_centres(name='main'):
    e = FEATURE_SETS[name]['edges']
    return np.sqrt(e[:-1] * e[1:]) if name == 'main' else (e[:-1] + e[1:]) / 2
