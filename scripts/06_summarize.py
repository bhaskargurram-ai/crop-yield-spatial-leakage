"""Summarise E1 predictions: metrics per dataset x model x config x rep, decomposition, inflation,
county-cluster bootstrap CIs, distance-binned errors, ranking stability."""
import sys, glob, numpy as np, pandas as pd, os
sys.path.insert(0, './scripts')
from bench_lib import metrics, decomposed
import importlib.util
spec = importlib.util.spec_from_file_location('rb', './scripts/03_run_benchmark.py'); rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
from scipy.stats import kendalltau

O = './results'
rows, dist_rows, boot_rows = [], [], []
cache = {}
for fn in sorted(glob.glob(f'{O}/E1_*.parquet')):
    base = os.path.basename(fn)[3:-8].replace('_reps12', '')
    for m in ['county_mean_trend', 'spatial_knn', 'ridge', 'lgbm', 'rf', 'mlp']:
        if base.endswith('_' + m): ds, model = base[:-len(m) - 1], m
    if ds not in cache: cache[ds] = rb.load(ds)[0]
    df = cache[ds]
    P = pd.read_parquet(fn)
    P['y'] = df.yield_bu.values[P.row]; P['fips'] = df.fips.values[P.row]; P['year'] = df.year.values[P.row]
    P['p'] = P.pred.astype(float)
    for (cfg, rep), g in P.groupby(['config', 'rep']):
        rows.append(dict(dataset=ds, model=model, config=cfg, rep=rep, **metrics(g.y, g.p), **decomposed(g[['fips', 'year', 'y', 'p']]),
                         nn_km_median=float(g.nn_km.median()), n_train_mean=float(g.n_train.mean())))
    # distance-binned error, pooled across all configs (rep 0)
    g0 = P[(P.rep == 0) & (~P.config.isin(['loyo', 'forward', 'spacetime200']))]  # spatial designs only: test year is in training
    bins = [-1, 1, 25, 50, 100, 150, 200, 300, 500, 5000]
    g0 = g0.assign(dbin=pd.cut(g0.nn_km, bins))
    for b, g in g0.groupby('dbin', observed=True):
        if len(g) > 200:
            dist_rows.append(dict(dataset=ds, model=model, dbin=str(b), d_mid=float(g.nn_km.median()), **metrics(g.y, g.p)))
    # county-cluster bootstrap of RMSE inflation: random vs {county, block200, loyo, spacetime200, state}
    rng = np.random.default_rng(0)
    r0 = P[(P.config == 'random') & (P.rep == 0)].set_index('row')
    for alt in ['county', 'block200', 'block400', 'state', 'loyo', 'spacetime200', 'forward']:
        a0 = P[(P.config == alt) & (P.rep == 0)].set_index('row')
        common = r0.index.intersection(a0.index)
        if len(common) < 100: continue
        e_r = (r0.loc[common, 'p'] - r0.loc[common, 'y']).values ** 2
        e_a = (a0.loc[common, 'p'] - a0.loc[common, 'y']).values ** 2
        cf = r0.loc[common, 'fips'].values
        uc, inv = np.unique(cf, return_inverse=True)
        sr = np.bincount(inv, e_r); sa = np.bincount(inv, e_a); nn = np.bincount(inv)
        diffs = []
        for b in range(1000):
            w = np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc))
            diffs.append(np.sqrt((w * sa).sum() / (w * nn).sum()) / np.sqrt((w * sr).sum() / (w * nn).sum()))
        point = np.sqrt(sa.sum() / nn.sum()) / np.sqrt(sr.sum() / nn.sum())
        boot_rows.append(dict(dataset=ds, model=model, alt=alt, rmse_ratio=point, lo=np.percentile(diffs, 2.5),
                              hi=np.percentile(diffs, 97.5), n=len(common)))
    print(ds, model, flush=True)

R = pd.DataFrame(rows); R.to_csv(f'{O}/E1_metrics_long.csv', index=False)
S = R.groupby(['dataset', 'model', 'config']).agg(r2=('r2', 'mean'), r2_sd=('r2', 'std'), rmse=('rmse', 'mean'),
        mae=('mae', 'mean'), bias=('bias', 'mean'), r2_within=('r2_within', 'mean'), r2_between=('r2_between', 'mean'),
        var_share_between=('var_share_between', 'mean'), nn_km=('nn_km_median', 'mean'), n=('n', 'mean'), reps=('rep', 'nunique')).reset_index()
S.to_csv(f'{O}/E1_metrics.csv', index=False)
pd.DataFrame(dist_rows).to_csv(f'{O}/E1_distance_bins.csv', index=False)
pd.DataFrame(boot_rows).to_csv(f'{O}/E1_bootstrap_ratios.csv', index=False)
# ranking stability across configs (learned models only)
rk = []
for ds, g in S[S.model.isin(['ridge', 'lgbm', 'rf', 'mlp', 'spatial_knn', 'county_mean_trend'])].groupby('dataset'):
    piv = g.pivot(index='model', columns='config', values='rmse')
    for c in piv.columns:
        if c == 'random': continue
        t = kendalltau(piv['random'], piv[c]).statistic
        rk.append(dict(dataset=ds, config=c, tau_vs_random=t, best_random=piv['random'].idxmin(), best_here=piv[c].idxmin()))
pd.DataFrame(rk).to_csv(f'{O}/E1_rank_stability.csv', index=False)
print(S.pivot_table(index=['dataset', 'model'], columns='config', values='r2').round(2).to_string())
