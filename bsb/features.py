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
    # revision R1, sensitivity only: window length of the dataset paper [6]; half the number of bands
    'w4096': dict(win=4096, hop=4096, edges=np.logspace(np.log10(4), np.log10(1000), 49), last_inclusive=False),
    'b24':   dict(win=2048, hop=2048, edges=np.logspace(np.log10(4), np.log10(1000), 25), last_inclusive=False),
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


def extract_trimmed(label, seed, name='main'):
    """Revision R1: features of every normal recording after its raw signal is trimmed and windowed again from the new
    start. Start and length come from fixedtest.trim_spec, so the window-subset version of the same trim is comparable."""
    from .fixedtest import trim_spec
    c = FEATURE_SETS[name]; bands = _bands(c['win'], c['edges'], c['last_inclusive']); d, y, _, _ = load_index()
    feats, fid, pos = [], [], []
    for i in np.where(y == 0)[0]:
        x = load_signal(d.f[i]); a, rho = trim_spec(i, label, seed); s0 = int(round(a * len(x))); n = int(round(rho * len(x)))
        F = window_features(x[s0:s0 + n], c['win'], c['hop'], bands)
        feats.append(F.astype(np.float32)); fid += [i] * len(F); pos += list(np.arange(len(F)) / max(len(F) - 1, 1))
    f = os.path.join(paths.FEAT_DIR, f'{name}_{label.replace(":", "-")}_s{seed}.npz')
    np.savez(f, code=paths.code_version(('features', 'fixedtest')), X=np.vstack(feats), fid=np.array(fid), pos=np.array(pos, np.float32))
    return f


def extract_segment(labels, seeds):
    """Revision R1, step X5: the band energies of the main features, computed once over the whole central 70% of a recording
    instead of over windows of fixed length. Two feature sets with one row per recording, each also after every raw-signal trim:
    'segment'     : total energy, as computed for the windows. It is a sum over the samples, so it grows with the square of the
                    segment length, whatever the spectrum looks like. (The main windows all have the same length.)
    'segment_norm': the same energy divided by the squared segment length."""
    from .fixedtest import trim_spec
    edges = FEATURE_SETS['main']['edges']; d, y, _, _ = load_index()
    def vec(x):
        s = x[int(round(.15 * len(x))):int(round(.85 * len(x)))]; return np.r_[window_features(s, len(s), len(s), _bands(len(s), edges, False))[0], 2 * np.log(len(s) / 2048)]
    full = []; cut = {(e, sd): [] for e in labels for sd in seeds}; fid = np.where(y == 0)[0]
    for i, p in enumerate(d.f):
        x = load_signal(p); full.append(vec(x))
        if y[i] == 0:
            for (e, sd), out in cut.items():
                a, rho = trim_spec(i, e, sd); s0 = int(round(a * len(x))); out.append(vec(x[s0:s0 + int(round(rho * len(x)))]))
    n = len(full)
    for name in ('segment', 'segment_norm'):
        f = lambda s: os.path.join(paths.FEAT_DIR, f'{name}_{s}')
        view = lambda v: (np.array(v)[:, :-1] - (np.array(v)[:, -1:] if name == 'segment_norm' else 0)).astype(np.float32)
        np.save(f('X.npy'), view(full)); np.save(f('fid.npy'), np.arange(n)); np.save(f('pos.npy'), np.full(n, .5, np.float32))
        for (e, sd), v in cut.items():
            np.savez(f(f'{e.replace(":", "-")}_s{sd}.npz'), X=view(v), fid=fid, pos=np.full(len(fid), .5, np.float32))


def column_view(name, view):
    """Revision R1: column indices of a feature view.
    'merged': bands that contain no FFT bin are merged with the neighbouring band. The energy of a merged band equals the
              energy of its non-empty member, so this is the same as leaving the empty bands out.
    'ge75'  : only bands that reach above 75 Hz, the lower end of the relevant range given in the dataset paper [6]."""
    cfg_ = FEATURE_SETS[name]; e = cfg_['edges']; nb = len(e) - 1
    n = np.array([b.sum() for b in _bands(cfg_['win'], e, cfg_['last_inclusive'])])
    keep = {'merged': n > 0, 'ge75': (n > 0) & (e[1:] > 75)}[view]
    return np.concatenate([a * nb + np.where(keep)[0] for a in range(3)])


def band_table(name='main'):
    """Revision R1: edges (Hz) and number of FFT bins of every band (supplementary table)."""
    import pandas as pd
    c = FEATURE_SETS[name]; e = c['edges']; B = _bands(c['win'], e, c['last_inclusive'])
    return pd.DataFrame(dict(band=np.arange(len(B)) + 1, low_hz=e[:-1], high_hz=e[1:], fft_bins=[int(b.sum()) for b in B],
                             merged_view=[bool(b.sum()) for b in B], ge75_view=[bool(b.sum()) and hi > 75 for b, hi in zip(B, e[1:])]))


def band_centres(name='main'):
    e = FEATURE_SETS[name]['edges']
    return np.sqrt(e[:-1] * e[1:]) if name == 'main' else (e[:-1] + e[1:]) / 2
