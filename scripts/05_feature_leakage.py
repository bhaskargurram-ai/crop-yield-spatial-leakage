"""E3: feature- and preprocessing-induced leakage, crossed with split design (LightGBM).
usage: python 05_feature_leakage.py <dataset>
"""
import sys, json, numpy as np, pandas as pd, os
sys.path.insert(0, './scripts')
from bench_lib import splits, make_model, metrics, decomposed
import importlib.util
spec = importlib.util.spec_from_file_location('rb', './scripts/03_run_benchmark.py'); rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)

ds = sys.argv[1]; NJ = int(sys.argv[2]) if len(sys.argv) > 2 else 1
df, feats = rb.load(ds)
crop = ds.split('_', 1)[1]
nass = pd.read_csv('./tables/nass_long.csv', dtype={'fips': str})
nass = nass[nass.crop == crop][['fips', 'year', 'yield_bu']]
lag = nass.assign(year=nass.year + 1).rename(columns={'yield_bu': 'lag1'})
df = df.merge(lag, on=['fips', 'year'], how='left').reset_index(drop=True)
y = df.yield_bu.values

CONF = [('random', {}, 0), ('county', {}, 0), ('block', dict(size_km=200), 0),
        ('forward', dict(start=2015), 0), ('spacetime', dict(size_km=200), 0)]

def county_te(tr, te, use_all):
    src = np.arange(len(df)) if use_all else tr
    m = pd.Series(y[src]).groupby(df.fips.values[src]).mean()
    g = y[src].mean()
    return df.fips.map(m).fillna(g).values  # vector for all rows

def fs_topk(idx, k=15):
    X = df[feats].values; c = np.array([abs(np.corrcoef(X[idx, j], y[idx])[0, 1]) for j in range(X.shape[1])])
    return [feats[j] for j in np.argsort(-np.nan_to_num(c))[:k]]

VARIANTS = ['base', 'coords', 'te_all', 'te_fold', 'lag1', 'fs_all', 'fs_fold']
out = []
for sch, kw, rep in CONF:
    for fold, tr, te in splits(df, sch, seed=rep, **kw):
        if len(te) == 0: continue
        for v in VARIANTS:
            cols = list(feats); X = df[cols].copy()
            if v == 'coords': X['lon'] = df.lon; X['lat'] = df.lat
            if v == 'te_all': X['cte'] = county_te(tr, te, True)
            if v == 'te_fold': X['cte'] = county_te(tr, te, False)
            if v == 'lag1': X['lag1'] = df.lag1
            if v == 'fs_all': X = df[fs_topk(np.arange(len(df)))]
            if v == 'fs_fold': X = df[fs_topk(tr)]
            m = make_model('lgbm', rep, NJ); m.fit(X.values[tr], y[tr]); p = m.predict(X.values[te])
            out.append(pd.DataFrame(dict(row=te, scheme=sch, rep=rep, fold=str(fold), variant=v, pred=p)))
    print(ds, sch, rep, flush=True)
res = pd.concat(out); res.to_parquet(f'./results/E3_{ds}.parquet')
summ = []
for (sch, rep, v), g in res.groupby(['scheme', 'rep', 'variant']):
    d = pd.DataFrame(dict(fips=df.fips.values[g.row], year=df.year.values[g.row], y=y[g.row], p=g.pred.values))
    summ.append(dict(scheme=sch, rep=rep, variant=v, **metrics(d.y, d.p), **decomposed(d)))
pd.DataFrame(summ).to_csv(f'./results/E3_{ds}_summary.csv', index=False)
print(pd.DataFrame(summ).groupby(['scheme', 'variant']).r2.mean().unstack().round(3))
