"""Export the paper tables from the raw results: one CSV per table in results/tables/ (T<n> = Table n of the
Applied Sciences manuscript, TS<n> = Table Sn of the Supplementary Materials) and one Excel workbook
(results/tables/paper_tables.xlsx, one sheet per table, analysis and statistics sheets included).
Missing raw files are skipped, so this can be run after any subset of the experiments."""
import _common, os, glob, argparse
import numpy as np, pandas as pd
from bsb import paths
from bsb.data import load_index
from _common import KS_PRESPECIFIED

R, T = paths.RAW_DIR, paths.TABLE_DIR
ORDER = ['Window Z-distance', 'Window PCA reconstruction', 'Window kNN bank', 'DTW templates', 'LR, global norm',
         'CORAL + LR', 'MLP + domain norm', 'DANN', 'Ours-A', 'Ours-B', 'Ours-C']


def load(name, sfx):
    f = os.path.join(R, f'{name}{sfx}.csv'); return pd.read_csv(f) if os.path.exists(f) else None


def mean_sd(df, val, by='method', order=None):
    """Mean over machines per seed, then mean and SD over seeds -> 'mean ± sd' strings (k = 0 has one run)."""
    g = df.groupby([by, 'k', 'seed'])[val].mean().reset_index()
    m = g.groupby([by, 'k'])[val].mean().unstack(); s = g.groupby([by, 'k'])[val].std().unstack()
    out = m.copy().astype(object)
    for c in m.columns:
        out[c] = [f'{mm:.3f}' if (pd.isna(ss) or c == 0) else f'{mm:.3f} ± {ss:.3f}' for mm, ss in zip(m[c], s[c])]
    out.columns = [f'k={c}' for c in out.columns]
    if order:
        out = out.reindex([o for o in order if o in out.index] + [i for i in out.index if i not in order])
    return out, m


def per_op_auroc(sfx):
    f = os.path.join(paths.SCORE_DIR, f'fusion{sfx}.npz')
    if not os.path.exists(f):
        return None
    from sklearn.metrics import roc_auc_score
    _, y, OP, _ = load_index(); z = np.load(f); n = len([k for k in z.files if k.startswith('key_')]); recs = {}
    for j in range(n):
        meth, k, seed, mach = str(z[f'key_{j}']).split('|')
        if k != '3':
            continue
        recs.setdefault((meth, seed), []).append((z[f'idx_{j}'], z[f'score_{j}']))
    rows = []
    for (meth, seed), parts in recs.items():
        idx = np.concatenate([p[0] for p in parts]); sc = np.concatenate([p[1] for p in parts])
        for g in np.unique(OP):
            msk = OP[idx] == g
            if y[idx][msk].sum() == 0:
                continue
            rows.append(dict(method=meth, seed=seed, op=g, anomalies=int(y[idx][msk].sum()), auroc=roc_auc_score(y[idx][msk], sc[msk])))
    o = pd.DataFrame(rows); t = o.groupby(['op', 'method']).auroc.mean().unstack().round(3)
    t.insert(0, 'anomalies', o.groupby('op').anomalies.first()); t.loc['Mean'] = t.mean(numeric_only=True).round(3)
    t.loc['Mean', 'anomalies'] = np.nan
    return t


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--suffix', default=''); sfx = p.parse_args().suffix
    sheets = {}
    main = load('main', sfx)
    if main is not None:
        ap_t, _ = mean_sd(main, 'ap', order=ORDER)
        ap_t['TC (trim control)'] = main.groupby('method').trim.mean().round(3)
        dur = load('duration_baseline', sfx)
        if dur is not None:
            dm = dur.groupby('k').ap.mean()
            ap_t = ap_t.astype(object)   # the reference row mixes numbers and text
            ap_t.loc['Reference: duration only'] = [f'{dm.get(int(c[2:]), np.nan):.3f}' if c.startswith('k=') else 'shortcut' for c in ap_t.columns]
        sheets['T11_AP_main'] = ap_t
        au_t, _ = mean_sd(main, 'auroc', order=ORDER); sheets['T12_AUROC_main'] = au_t
        pm = main[main.k.isin(KS_PRESPECIFIED)].groupby(['method', 'machine']).ap.mean().unstack().round(3)
        pm.columns = [f'{c} (k=1,3,5)' for c in pm.columns]
        if 10 in set(main.k):
            p10 = main[main.k == 10].groupby(['method', 'machine']).ap.mean().unstack().round(3)
            pm = pm.join(p10.rename(columns=lambda c: f'{c} (k=10)'))
        sheets['T14_AP_per_machine'] = pm.reindex([o for o in ORDER if o in pm.index])
        sheets['main_raw_means'] = main.groupby(['method', 'k'])[['auroc', 'ap', 'trim']].mean().round(4)
    ts = load('trim_sensitivity', sfx)
    if ts is not None:
        cols = ['trim_rand0.95', 'trim', 'trim_rand0.75', 'trim_end0.85', 'trim_start0.85', 'trim_end0.7']
        t = ts.groupby('method')[[c for c in cols if c in ts] + ['ap', 'seconds']].mean().round(3)
        t.columns = [{'trim': 'rho=0.85 random (default)', 'trim_rand0.95': 'rho=0.95 random', 'trim_rand0.75': 'rho=0.75 random',
                      'trim_end0.85': 'rho=0.85 cut end', 'trim_start0.85': 'rho=0.85 cut start', 'trim_end0.7': 'rho=0.70 cut end',
                      'ap': 'AP (k=3)', 'seconds': 'runtime (s)'}.get(c, c) for c in t.columns]
        sheets['T15_trim_sensitivity'] = t
    eb = load('eb_ablation', sfx)
    if eb is not None:
        t = eb.groupby(['method', 'k']).ap.mean().unstack().round(3); t.columns = [f'k={c}' for c in t.columns]
        sheets['T18_EB_ablation'] = t
    cs = load('c_sweep', sfx)
    if cs is not None:
        t = cs.groupby(['C', 'base', 'k']).ap.mean().unstack(['base', 'k']).round(3)
        t.columns = [f'{b}, k={k}' for b, k in t.columns]; sheets['TS1_C_sweep'] = t
    nc = os.path.join(T, f'nested_C{sfx}.csv')
    if os.path.exists(nc):
        sheets['TS1b_nested_C'] = pd.read_csv(nc)
    rep = load('representation', sfx)
    if rep is not None:
        a_ = rep.groupby(['config', 'base', 'k']).ap.mean().unstack(['base', 'k']).round(3)
        a_.columns = [f'{b} AP k={k}' for b, k in a_.columns]
        tc = rep[rep.k == 3].groupby(['config', 'base']).trim.mean().unstack().round(3); tc.columns = [f'{c} TC (k=3)' for c in tc.columns]
        sheets['T19_representation'] = a_.join(tc)
    fu = load('fusion', sfx)
    if fu is not None:
        t1 = fu.groupby(['method', 'k']).ap.mean().unstack().round(3); t1.columns = [f'k={c}' for c in t1.columns]
        t2 = fu[fu.k.isin(KS_PRESPECIFIED)].groupby(['method', 'machine']).ap.mean().unstack().round(3)
        t2.columns = [f'{c} (k=1,3,5)' for c in t2.columns]
        sheets['T21_fusion'] = t1.join(t2)
    po = per_op_auroc(sfx)
    if po is not None:
        sheets['TS2_per_operation_AUROC'] = po
    for i, (name, title) in enumerate([('conf1', 'T22_conf1_unseen_ops'), ('conf2', 'T23_conf2_alt_features')]):
        c = load(name, sfx)
        if c is not None:
            t, _ = mean_sd(c, 'ap', order=ORDER); t['TC'] = c.groupby('method').trim.mean().round(3)
            t['AUROC (k>=1)'] = c[c.k > 0].groupby('method').auroc.mean().round(3); sheets[title] = t
    c3 = load('conf3', sfx)
    if c3 is not None:
        t = c3.groupby(['method', 'k']).auroc.mean().unstack().round(3); t.columns = [f'AUROC k={c}' for c in t.columns]
        sheets['T24_conf3_permuted_labels'] = t
    from bsb import oppoint as O
    sc, src = O.load_scores(sfx)
    if sc is not None:     # Table 17: operating point at fixed robust-z thresholds (no target labels used to set them)
        meths = [m for m in ORDER if m in set(sc.method)]
        op = O.metrics_table(sc, taus=(1.5, 2.0, 3.0), methods=meths).round(3)
        op['scores from'] = src; sheets['T17_TS3_operating_point'] = op
    ce = load('coral_eb', sfx)
    if ce is not None:
        sheets['exploratory_CORAL_EB'] = ce.groupby('k')[['auroc', 'ap', 'trim']].mean().round(3)
    for f in sorted(glob.glob(os.path.join(T, 'analysis_*.csv')) + glob.glob(os.path.join(T, 'stats_*.csv'))):
        base = os.path.basename(f)[:-4]
        if base.endswith('per_recording') or base.endswith('per_feature'):
            continue                                  # large; kept as CSV only
        sheets[base[:31]] = pd.read_csv(f)
    for name, df in sheets.items():
        if not name.startswith(('analysis_', 'stats_')):
            df.to_csv(os.path.join(T, f'{name}{sfx}.csv'))
    xl = os.path.join(T, f'paper_tables{sfx}.xlsx')
    with pd.ExcelWriter(xl, engine='openpyxl') as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31])
            ws = w.sheets[name[:31]]
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(48, max(10, max(len(str(c.value or '')) for c in col) + 2))
    print(f'{len(sheets)} tables -> {xl}')
    for name in sheets:
        print('  ', name)
