"""Evaluation harness (Sections III and VII of the paper).

Leave-one-machine-out, k normal shots per operation on the target machine, trim-invariant input (central windows
only), recording score = mean of the top-Q window scores, per-operation robust normalisation with SOURCE-normal
reference scores, and the trimming control for every method.

Call setup() once before creating methods. Methods read the module globals through `H.<name>` at call time, so
setup() can be called again (e.g. for the representation ablation) without re-importing anything.

Method interface
    fit_fold(m, S, k)                -> None      train for target machine m with shot sets S
    prepare(m, g, src, shots, k)     -> ctx       per (target machine, operation) context
    score(rows, ctx)                 -> window scores (1-D array) for the given window rows
    ref(ctx)                         -> reference recording scores of source normal recordings
"""
import os, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from . import paths
from .data import load_index
from . import cfg

warnings.filterwarnings('ignore')

d, y, OP, M = load_index()
MACH = np.unique(M)
OPS = np.unique(OP)

# globals filled by setup()
WX = WF = WP = None
FEAT = None
CLO, CHI, Q = 0.15, 0.85, 3
_ALL = ROWS = None

# ---- revision R1 (defaults reproduce the submitted version) ----
INIT_SEED = None  # initialisation seed of the neural models; None = the seed given to the model (0 in the submitted version)
EXCL = ()       # machines hidden while hyper-parameters are selected (nested validation); () = none
COLS = None     # feature view: None = all columns, 'merged' = without FFT-empty bands, 'ge75' = only bands above 75 Hz
RAWTRIM = {}    # (trim label, seed) -> {recording: window rows} for recordings trimmed before windowing


def src_mask(m):
    """Boolean mask of the source recordings for target m (hidden machines are left out)."""
    k = M != m
    for e in EXCL:
        k = k & (M != e)
    return k


def sources(m):
    return [mm for mm in MACH if mm != m and mm not in EXCL]


def setup(feat='main', clo=0.15, chi=0.85, q=3, cols=None):
    """feat: feature set name; clo/chi: central range of relative positions kept; q: top-q pooling (q <= 0 -> mean);
    cols: feature view (revision R1, see COLS)."""
    global WX, WF, WP, FEAT, CLO, CHI, Q, _ALL, ROWS, COLS
    if feat != FEAT or cols != COLS or RAWTRIM:
        RAWTRIM.clear()
        WX = np.load(os.path.join(paths.FEAT_DIR, f'{feat}_X.npy'))
        WF = np.load(os.path.join(paths.FEAT_DIR, f'{feat}_fid.npy'))
        WP = np.load(os.path.join(paths.FEAT_DIR, f'{feat}_pos.npy'))
        if cols is not None:
            from .features import column_view
            WX = np.ascontiguousarray(WX[:, column_view(feat, cols)])
        FEAT = feat; COLS = cols
        order = np.argsort(WF, kind='stable'); bounds = np.searchsorted(WF[order], np.arange(len(d) + 1))
        _ALL = {i: order[bounds[i]:bounds[i + 1]] for i in range(len(d))}
    CLO, CHI, Q = clo, chi, q
    ROWS = {i: central(_ALL[i]) for i in range(len(d))}
    from . import methods_linear
    methods_linear.clear_cache()


def central(r, lo=None, hi=None):
    lo = CLO if lo is None else lo; hi = CHI if hi is None else hi
    p = (WP[r] - WP[r].min()) / max(WP[r].max() - WP[r].min(), 1e-9)
    return r[(p >= lo) & (p <= hi)]


def rows(files):
    return np.concatenate([ROWS[i] for i in files]) if len(files) else np.array([], int)


def pool(v):
    if np.ndim(v) == 2:     # revision R1: one column per hyper-parameter setting
        return v.mean(0) if Q <= 0 else np.sort(v, axis=0)[-Q:].mean(0)
    return np.mean(v) if Q <= 0 else np.sort(v)[-Q:].mean()


def trimmed_rows(i, mode='rand', rho=0.85, rng=None):
    """Window rows of recording i after keeping a contiguous fraction rho (Section 3.1.5).
    mode: 'rand' (random start), 'end' (cut the end), 'start' (cut the start), 'both' (cut both ends equally; R1)."""
    r = _ALL[i]
    a = rng.uniform(0, 1 - rho) if mode == 'rand' else {'end': 0.0, 'start': 1 - rho, 'both': (1 - rho) / 2}[mode]
    return central(r[(WP[r] >= a) & (WP[r] <= a + rho)])


def make_shots(k, seed):
    rng = np.random.default_rng(seed); S = {}
    for m in MACH:
        for g in OPS:
            tn = np.where((OP == g) & (M == m) & (y == 0))[0].copy(); rng.shuffle(tn); S[(m, g)] = tn[:k]
    return S


def _auc_ctrl(a, b):
    """AUROC of b (trimmed) against a (untrimmed): > 0.5 means trimming makes recordings look anomalous."""
    return roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])


def evaluate(method, name, ks=(0, 1, 3, 5), seeds=5, control=True, extra=(), keep=False, verbose=True):
    """Run the LOMO protocol. Returns a list of dict rows (method, k, seed, machine, auroc, ap, trim, ...).
    extra: additional trimming controls, e.g. (('rand', 0.75), ('end', 0.85)); keep: also return per-recording scores."""
    res = []
    for k in ks:
        if verbose and k >= 5:
            low = [(m, g) for m in MACH for g in OPS
                   if 0 < len(np.where((OP == g) & (M == m) & (y == 0))[0]) - k < 5]
            if low:
                print(f'   note: with k = {k}, {len(low)} (machine, operation) cell(s) keep fewer than 5 normal test recordings: {low}', flush=True)
        for sd in (range(seeds) if k > 0 else [0]):
            S = make_shots(k, sd)
            rng = np.random.default_rng(1000 + sd); rx = np.random.default_rng(5000 + sd)
            for m in MACH:
                method.fit_fold(m, S, k)
                s = np.full(len(d), np.nan); st = np.full(len(d), np.nan)
                ex = {e: np.full(len(d), np.nan) for e in extra}
                for g in OPS:
                    src = np.where((OP == g) & (M != m) & (y == 0))[0]; shots = S[(m, g)]
                    I = np.setdiff1d(np.where((OP == g) & (M == m))[0], shots)
                    if len(I) == 0 or len(src) < 5:
                        continue
                    ctx = method.prepare(m, g, src, shots, k)
                    ref = np.asarray(method.ref(ctx)); med = np.median(ref)
                    iqr = np.subtract(*np.percentile(ref, [75, 25])) + 1e-9
                    for i in I:
                        s[i] = (pool(method.score(ROWS[i], ctx)) - med) / iqr
                    if control:
                        for i in I[y[I] == 0]:
                            st[i] = (pool(method.score(trimmed_rows(i, 'rand', 0.85, rng), ctx)) - med) / iqr
                    for e in extra:
                        for i in I[y[I] == 0]:
                            rr = trimmed_rows(i, e[0], e[1], rx)
                            if len(rr):
                                ex[e][i] = (pool(method.score(rr, ctx)) - med) / iqr
                te = ~np.isnan(s); n = te & (y == 0)
                row = dict(method=name, k=k, seed=sd, machine=m,
                           auroc=roc_auc_score(y[te], s[te]), ap=average_precision_score(y[te], s[te]),
                           trim=_auc_ctrl(s[n], st[n]) if control else np.nan,
                           feat=FEAT, clo=CLO, chi=CHI, q=Q)
                for e in extra:
                    nn = n & ~np.isnan(ex[e]); row[f'trim_{e[0]}{e[1]}'] = _auc_ctrl(s[nn], ex[e][nn])
                if keep:
                    row['idx'] = np.where(te)[0]; row['score'] = s[te]
                res.append(row)
        if verbose:
            r = pd.DataFrame([x for x in res if x['k'] == k]).groupby('seed')[['auroc', 'ap', 'trim']].mean()
            sd_ = r.ap.std() if len(r) > 1 else 0
            print(f'{name:36s} k={k}: AUROC {r.auroc.mean():.3f}  AP {r.ap.mean():.3f}±{sd_:.3f}  trim {r.trim.mean():.3f}', flush=True)
    return res


def _npz_records(path):
    if not os.path.exists(path):
        return []
    z = np.load(path); n = len([k for k in z.files if k.startswith('key_')]); out = []
    for j in range(n):
        meth, k, seed, mach = str(z[f'key_{j}']).rsplit('|', 3)
        out.append(dict(method=meth, k=int(k), seed=int(seed), machine=mach, idx=z[f'idx_{j}'], score=z[f'score_{j}']))
        for a in z.files:                       # revision R1: further arrays, stored as arr_<name>_<j>
            if a.startswith('arr_') and a.rsplit('_', 1)[1] == str(j):
                out[-1][a.rsplit('_', 1)[0]] = z[a]
    return out


class Saver:
    """Writes results/raw/<exp>.csv (and results/scores/<exp>.npz when per-recording scores are kept).
    append=True keeps earlier rows of the file, replacing only the (method, k) pairs that are run again,
    e.g. to add k = 10 to existing results."""
    def __init__(self, exp_name, append=False):
        self.csv = os.path.join(paths.RAW_DIR, f'{exp_name}.csv'); self.npz = os.path.join(paths.SCORE_DIR, f'{exp_name}.npz')
        self.prev = pd.read_csv(self.csv) if append and os.path.exists(self.csv) else None
        self.prev_scores = _npz_records(self.npz) if append else []

    def __call__(self, res):
        df = pd.DataFrame([{k: v for k, v in r.items() if k not in ('idx', 'score') and not k.startswith('arr_')} for r in res])
        done = set(zip(df.method, df.k)) if len(df) else set()
        if self.prev is not None:
            keep = [(m, k) not in done for m, k in zip(self.prev.method, self.prev.k)]
            df = pd.concat([self.prev[keep], df], ignore_index=True)
        df.to_csv(self.csv, index=False)
        kept = [r for r in self.prev_scores if (r['method'], r['k']) not in done] + [r for r in res if 'idx' in r]
        if any('idx' in r for r in res):
            arrs = {}
            for j, r in enumerate(kept):
                arrs[f'idx_{j}'] = r['idx']; arrs[f'score_{j}'] = r['score']
                arrs.update({f'{a}_{j}': v for a, v in r.items() if a.startswith('arr_')})
                arrs[f'key_{j}'] = np.array(f"{r['method']}|{r['k']}|{r['seed']}|{r['machine']}")
            np.savez_compressed(self.npz, **arrs)
        return self.csv


def save(res, exp_name, append=False):
    """One-shot save (see Saver)."""
    return Saver(exp_name, append)(res)
