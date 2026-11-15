"""DTW template baseline in the spirit of E-DTWA (Kloska et al., ESWA 2023), without the expert loop.
Per operation: windows reduced to 8 PCA dimensions, 3 DBA templates by DTW k-means, score = minimum
length-normalised DTW distance to the templates, cross-fitted reference scores. This is our re-implementation."""
import numpy as np
from sklearn.decomposition import PCA
from tslearn.clustering import TimeSeriesKMeans
from tslearn.metrics import cdist_dtw
from tslearn.utils import to_time_series_dataset
from . import harness as H


class DTWTemplate:
    def __init__(s, ncl=3, dim=8): s.ncl = ncl; s.dim = dim
    def fit_fold(s, m, S, k): pass
    def _seq(s, r, c): return c['p'].transform((H.WX[r] - c['mu']) / c['sd'])

    def _fit(s, files, c):
        seqs = [s._seq(H.ROWS[i], c) for i in files]
        km = TimeSeriesKMeans(n_clusters=min(s.ncl, len(files)), metric='dtw', max_iter=5, random_state=0).fit(to_time_series_dataset(seqs))
        return [cc[~np.isnan(cc[:, 0])] for cc in km.cluster_centers_]

    def _d(s, seq, T): return min(cdist_dtw([seq], [t])[0, 0] / (len(seq) + len(t)) for t in T)

    def prepare(s, m, g, src, shots, k):
        B = H.WX[H.rows(np.r_[src, shots])]; mu = B.mean(0); sd = B.std(0) + 1e-6
        c = dict(mu=mu, sd=sd); c['p'] = PCA(n_components=s.dim).fit((B - mu) / sd); c['T'] = s._fit(np.r_[src, shots], c)
        perm = np.random.default_rng(0).permutation(src); A, Bf = perm[:len(perm) // 2], perm[len(perm) // 2:]; ref = []
        for P_, Q_ in [(A, Bf), (Bf, A)]:
            T = s._fit(np.r_[P_, shots], c); ref += [s._d(s._seq(H.ROWS[i], c), T) for i in Q_]
        c['refs'] = ref; return c

    def score(s, r, c): return np.array([s._d(s._seq(r, c), c['T'])])
    def ref(s, c): return c['refs']
