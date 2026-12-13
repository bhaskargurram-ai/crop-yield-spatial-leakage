"""E1: identical data/features/models evaluated under many CV schemes. Stores out-of-fold predictions.
usage: python 03_run_benchmark.py <dataset> [models comma] [n_jobs]
datasets: CB_corn CB_soybeans US_corn US_soybeans US_winter_wheat
"""
import sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, './scripts')
from bench_lib import splits, fit_predict, nn_dist_km

T = './tables'; O = './results'
import os; os.makedirs(O, exist_ok=True)

def load(ds):
    src, crop = ds.split('_', 1)
    if src == 'CB':
        df = pd.read_parquet(f'{T}/CB.parquet'); df = df[df.crop == crop]
        f = json.load(open(f'{T}/CB_features.json')); feats = f['weather'] + f['soil'] + ['year']
    else:
        df = pd.read_parquet(f'{T}/US_{crop}.parquet')
        feats = [c for c in df.columns if c.split('_')[0] in ('tmax', 'tmin', 'prcp', 'gwet', 'vpd', 'gdd', 'edd')] + ['year']
    df = df.dropna(subset=feats + ['yield_bu']).reset_index(drop=True)
    return df, feats

CONFIGS = (
    [('random', dict(), r) for r in range(3)] +
    [('county', dict(), r) for r in range(3)] +
    [(f'block{s}', dict(size_km=s), r) for s in (100, 200, 400) for r in range(3)] +
    [(f'block200_buf{b}', dict(size_km=200, buffer_km=b), 0) for b in (50, 100, 200)] +
    [('state', dict(), 0), ('loyo', dict(), 0), ('forward', dict(start=2015), 0)] +
    [('spacetime200', dict(size_km=200), r) for r in range(3)]
)

def scheme_of(name):
    for s in ('spacetime', 'block', 'random', 'county', 'state', 'loyo', 'forward'):
        if name.startswith(s): return s

if __name__ == '__main__':
    ds = sys.argv[1]
    models = sys.argv[2].split(',') if len(sys.argv) > 2 else ['county_mean_trend', 'spatial_knn', 'ridge', 'lgbm', 'rf', 'mlp']
    nj = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    df, feats = load(ds)
    print(ds, df.shape, len(feats), flush=True)
    for model in models:
        fn = f'{O}/E1_{ds}_{model}.parquet'
        if os.path.exists(fn):
            continue
        out = []; t0 = time.time()
        for cname, kw, rep in CONFIGS:
            if model in ('rf', 'mlp') and rep > 0: continue
            for fold, tr, te in splits(df, scheme_of(cname), seed=rep, **kw):
                if len(te) == 0 or len(tr) == 0: continue
                p = fit_predict(model, df, tr, te, feats, seed=rep, n_jobs=nj)
                out.append(pd.DataFrame(dict(row=te, config=cname, rep=rep, fold=str(fold), pred=p.astype(np.float32),
                                             nn_km=nn_dist_km(df, tr, te).astype(np.float32), n_train=len(tr))))
        pd.concat(out).to_parquet(fn)
        print(ds, model, 'done', round(time.time() - t0), 's', flush=True)
