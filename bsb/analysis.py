"""Analyses that do not train detectors:
- duration shortcut (Tables 3-5)
- EB weights per fold and the worked example (Table 8 and Section 3.4)
- mechanism analysis of target statistics (Table 20)."""
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from . import harness as H, paths
from .methods_linear import eb_ratio, stats, src_machines
from .data import FS
from .features import band_centres


# ---------------------------------------------------------------- duration shortcut
def relative_duration():
    d = H.d.copy(); d['y'] = H.y
    med = d[d.y == 0].groupby(['m', 'op']).n.median()
    d['delta'] = [r.n / med.get((r.m, r.op), np.nan) for r in d.itertuples()]
    return d


def shortcut_tables():
    d = relative_duration()
    t_mach = d.groupby('m').agg(recordings=('y', 'size'), anomalies=('y', 'sum')).reset_index()
    t_mach['anomaly_rate'] = t_mach.anomalies / t_mach.recordings
    t_mach['auroc_neg_delta'] = [roc_auc_score(g.y, -g.delta) for _, g in d.groupby('m')]
    rows = []
    for op, g in d.groupby('op'):
        a = g[g.y == 1]
        rows.append(dict(op=op, recordings=len(g), anomalies=len(a),
                         machines_with_anomalies=', '.join(sorted(a.m.unique())),
                         normal_duration_s=round(g[g.y == 0].n.median() / FS, 1),
                         median_delta_anomalies=round(a.delta.median(), 3) if len(a) else np.nan,
                         auroc_neg_delta=round(roc_auc_score(g.y, -g.delta), 3) if len(a) else np.nan))
    t_op = pd.DataFrame(rows)
    summary = dict(
        auroc_relative_duration=roc_auc_score(d.y, -d.delta),
        auroc_raw_duration=roc_auc_score(d.y, -d.n),
        median_delta_anomalies=d[d.y == 1].delta.median(),
        anomaly_delta_p05=d[d.y == 1].delta.quantile(.05), anomaly_delta_p95=d[d.y == 1].delta.quantile(.95),
        normal_delta_p05=d[d.y == 0].delta.quantile(.05), normal_delta_p95=d[d.y == 0].delta.quantile(.95),
        anomalies_with_delta_ge_1=int((d[d.y == 1].delta >= 1).sum()))
    return t_mach, t_op, pd.DataFrame([summary]), d


def duration_baseline(ks=(0, 1, 3, 5, 10), seeds=5):
    """A 'detector' that uses only recording length, evaluated with the LOMO protocol (Table 5)."""
    d, y, OP, M = H.d, H.y, H.OP, H.M; n = d.n.values.astype(float); out = []
    for k in ks:
        for sd in (range(seeds) if k else [0]):
            S = H.make_shots(k, sd)
            for m in H.MACH:
                s = np.full(len(d), np.nan)
                for g in H.OPS:
                    sh = S[(m, g)]; src = np.where((OP == g) & (M != m) & (y == 0))[0]
                    I = np.setdiff1d(np.where((OP == g) & (M == m))[0], sh)
                    if len(I) == 0 or len(src) < 5:
                        continue
                    ref = np.median(n[sh]) if k > 0 else np.median(n[src]); s[I] = -n[I] / ref
                te = ~np.isnan(s)
                out.append(dict(method='Duration only', k=k, seed=sd, machine=m,
                                auroc=roc_auc_score(y[te], s[te]), ap=average_precision_score(y[te], s[te])))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- EB weights and worked example
def eb_weight_table():
    rows = []
    for m in H.MACH:
        t = eb_ratio(m); r = dict(target=m, median_t=np.median(t), t_q25=np.percentile(t, 25), t_q75=np.percentile(t, 75))
        for k in (1, 3, 5):
            r[f'median_w_k{k}'] = np.median(k * t / (k * t + 1))
        rows.append(r)
    return pd.DataFrame(rows)


def eb_t_values():
    return pd.DataFrame({m: eb_ratio(m) for m in H.MACH})


def worked_example(m='M02', g='OP07', k=1, seed=0, phi=15.0):
    y, OP, M = H.y, H.OP, H.M
    t = eb_ratio(m); S = H.make_shots(k, seed); sh = S[(m, g)]
    src = np.where((OP == g) & (M != m) & (y == 0))[0]; sm = src_machines(src)
    st = [stats(src[M[src] == mm]) for mm in sm]; mu0 = np.mean([a for a, _ in st], 0); sd0 = np.mean([b for _, b in st], 0)
    mus, sds = stats(sh); mua, sda = stats(np.where((OP == g) & (M == m) & (y == 0))[0])
    j = int(np.argsort(np.abs(t - np.median(t)))[0]); nb = len(band_centres('main')); jf = j
    if H.COLS is not None:          # revision R1: map the column of a feature view back to its band
        from .features import column_view
        jf = int(column_view('main', H.COLS)[j])
    w = k * t[j] / (k * t[j] + 1); mu_eb = w * mus[j] + (1 - w) * mu0[j]; sd_eb = np.sqrt(w * sds[j] ** 2 + (1 - w) * sd0[j] ** 2)
    return pd.DataFrame([dict(target=m, operation=g, k=k, seed=seed, feature=j, axis='xyz'[jf // nb], band=jf % nb,
                              band_centre_hz=band_centres('main')[jf % nb], t_hat=t[j], w=w,
                              mu_pool=mu0[j], sd_pool=sd0[j], mu_shot=mus[j], sd_shot=sds[j], mu_eb=mu_eb, sd_eb=sd_eb,
                              mu_all_normals=mua[j], sd_all_normals=sda[j], phi=phi,
                              z_shot=(phi - mus[j]) / sds[j], z_eb=(phi - mu_eb) / sd_eb, z_all=(phi - mua[j]) / sda[j])])


# ---------------------------------------------------------------- mechanism (Table 20)
def mechanism(ks=(1, 3, 5, 10), seeds=5, pool=0):
    """pool > 0 (revision R1): compare with the normal recordings outside the shot pool, as in fixedtest."""
    y, OP, M = H.y, H.OP, H.M; rows = []
    for k in ks:
        acc = {e: dict(err=[], lsd=[], z2=[]) for e in ('Shots only', 'Pooled source', 'EB')}
        for sd in range(seeds):
            S = H.make_shots(k, sd); P = H.make_shots(max(k, pool), sd)
            for m in H.MACH:
                t = eb_ratio(m); w = k * t / (k * t + 1)
                for g in H.OPS:
                    sh = S[(m, g)]; tn = np.setdiff1d(np.where((OP == g) & (M == m) & (y == 0))[0], P[(m, g)])
                    src = np.where((OP == g) & (M != m) & (y == 0))[0]
                    if len(sh) == 0 or len(tn) < 5 or len(src) < 5:
                        continue
                    sm = src_machines(src); st = [stats(src[M[src] == mm]) for mm in sm]
                    mu0 = np.mean([a for a, _ in st], 0); sd0 = np.mean([b for _, b in st], 0)
                    mus, sds = stats(sh); mut, sdt = stats(tn); Xn = H.WX[H.rows(tn)]
                    for e, (mu, s_) in {'Shots only': (mus, sds), 'Pooled source': (mu0, sd0),
                                        'EB': (w * mus + (1 - w) * mu0, np.sqrt(w * sds ** 2 + (1 - w) * sd0 ** 2))}.items():
                        acc[e]['err'].append(np.mean(((mu - mut) / sdt) ** 2))
                        acc[e]['lsd'].append(np.median(np.log(s_ / sdt)))
                        acc[e]['z2'].append(np.mean(((Xn - mu) / s_) ** 2))
        for e, a in acc.items():
            rows.append(dict(k=k, estimator=e, mean_sq_std_error=np.mean(a['err']), log_sd_ratio=np.mean(a['lsd']),
                             mean_z2_heldout=np.median(a['z2'])))
    return pd.DataFrame(rows)
