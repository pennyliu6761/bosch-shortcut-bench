"""Statistical analysis (Section 4.1.2, Tables 13 and 16).
- Friedman test over blocks (target machine x seed x k >= 1), average ranks, Nemenyi critical difference
- pre-specified pairwise Wilcoxon signed-rank tests with Holm correction and 95% bootstrap CIs
- the same pairwise analysis for the EB ablation (each variant against Ours-B)
Writes results/tables/stats_*.csv."""
import _common, os, argparse
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata, studentized_range
from bsb import paths
from _common import KS_PRESPECIFIED

PAIRS = [('Ours-C', 'DANN'), ('Ours-C', 'Ours-B'), ('Ours-C', 'CORAL + LR'), ('Ours-B', 'Ours-A'),
         ('Ours-B', 'CORAL + LR'), ('Ours-B', 'DANN'), ('DANN', 'CORAL + LR'), ('Ours-B', 'LR, global norm')]


def holm(p):
    p = np.asarray(p); order = np.argsort(p); adj = np.empty(len(p)); run = 0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj


def pairwise(P, pairs, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for a, b in pairs:
        if a not in P or b not in P:
            continue
        dlt = (P[a] - P[b]).values
        bs = [rng.choice(dlt, len(dlt)).mean() for _ in range(n_boot)]
        rows.append(dict(first=a, second=b, mean_diff=dlt.mean(), ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5),
                         wins=int((dlt > 0).sum()), blocks=len(dlt), p=wilcoxon(dlt).pvalue))
    T = pd.DataFrame(rows)
    if len(T):
        T['p_holm'] = holm(T.p)
    return T


def friedman(P):
    stat, p = friedmanchisquare(*[P[c] for c in P.columns])
    ranks = P.apply(lambda r: pd.Series(rankdata(-r.values), index=P.columns), axis=1).mean().sort_values()
    k, n = P.shape[1], P.shape[0]
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
    return stat, p, ranks, cd


if __name__ == '__main__':
    ap_ = argparse.ArgumentParser(); ap_.add_argument('--suffix', default='', help="e.g. '_quick'"); a = ap_.parse_args()
    R, T = paths.RAW_DIR, paths.TABLE_DIR
    main = pd.read_csv(os.path.join(R, f'main{a.suffix}.csv'))
    # pre-specified analysis: blocks = target machine x seed x k in {1, 3, 5}; k = 10 is analysed separately
    pre = [k for k in KS_PRESPECIFIED if k in set(main.k)] or sorted(k for k in set(main.k) if k > 0)
    P = main[main.k.isin(pre)].pivot_table(index=['k', 'seed', 'machine'], columns='method', values='ap')
    stat, p, ranks, cd = friedman(P)
    pd.DataFrame([dict(test='Friedman', chi2=stat, p=p, methods=P.shape[1], blocks=P.shape[0], nemenyi_cd_alpha05=cd)]).to_csv(
        os.path.join(T, f'stats_friedman{a.suffix}.csv'), index=False)
    ranks.rename('average_rank').to_csv(os.path.join(T, f'stats_ranks{a.suffix}.csv'))
    pw = pairwise(P, PAIRS); pw.to_csv(os.path.join(T, f'stats_pairwise{a.suffix}.csv'), index=False)
    print(f'Friedman chi2={stat:.1f} p={p:.2e}  Nemenyi CD={cd:.2f}\n', ranks.round(2), '\n', pw.round(4))
    for kx in sorted(k for k in set(main.k) if k > 0 and k not in KS_PRESPECIFIED):   # exploratory k (e.g. 10)
        Px = main[main.k == kx].pivot_table(index=['seed', 'machine'], columns='method', values='ap')
        if len(Px) >= 6:
            px = pairwise(Px, PAIRS); px.to_csv(os.path.join(T, f'stats_pairwise_k{kx}{a.suffix}.csv'), index=False)
            print(f'k = {kx} (exploratory, {len(Px)} blocks)\n', px.round(4))
    f = os.path.join(R, f'eb_ablation{a.suffix}.csv')
    if os.path.exists(f):
        e = pd.read_csv(f); e = e[e.k.isin(KS_PRESPECIFIED)] if e.k.isin(KS_PRESPECIFIED).any() else e
        Pe = e.pivot_table(index=['k', 'seed', 'machine'], columns='method', values='ap')
        ref = 'EB per-feature t (Ours-B)'
        pe = pairwise(Pe, [(ref, c) for c in Pe.columns if c != ref]); pe.to_csv(os.path.join(T, f'stats_eb_ablation{a.suffix}.csv'), index=False)
        print(pe.round(4))
