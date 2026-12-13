"""E5: is the drop under buffered / space-time designs caused by smaller training sets?
Random 5-fold CV with the training fold randomly subsampled to the mean training size of each
reduced-size design (same test records as random CV). LightGBM and the spatial interpolator."""
import sys, importlib.util, numpy as np, pandas as pd
sys.path.insert(0, './scripts')
spec = importlib.util.spec_from_file_location('rb', './scripts/03_run_benchmark.py'); rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
from bench_lib import splits, fit_predict, metrics
O = './results'
rows = []
for ds in ['CB_corn', 'CB_soybeans', 'US_corn', 'US_soybeans', 'US_winter_wheat']:
    df, feats = rb.load(ds); y = df.yield_bu.values
    e = pd.read_parquet(f'{O}/E1_{ds}_lgbm.parquet')
    ntr = e.groupby('config').n_train.mean()
    targets = {c: ntr[c] / ntr['random'] for c in ['block200_buf50', 'block200_buf100', 'block200_buf200', 'spacetime200']}
    for tgt, frac in [('random_full', 1.0)] + [(f'random_size_{c}', f) for c, f in targets.items()]:
        for model in ['lgbm', 'spatial_knn']:
            pred = np.full(len(df), np.nan)
            rng = np.random.default_rng(0)
            for fold, tr, te in splits(df, 'random', seed=0):
                trs = rng.choice(tr, size=int(round(frac * len(tr))), replace=False) if frac < 1 else tr
                pred[te] = fit_predict(model, df, trs, te, feats, seed=0, n_jobs=4)
            m = metrics(y, pred)
            rows.append(dict(dataset=ds, design=tgt, frac=frac, model=model, **m))
            print(ds, tgt, model, round(frac, 3), {k: round(v, 3) for k, v in m.items()}, flush=True)
pd.DataFrame(rows).to_csv(f'{O}/E5_size_matched.csv', index=False)
