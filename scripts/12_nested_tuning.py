"""E6: does nested hyper-parameter tuning close the gap between random CV and structured designs?
LightGBM tuned by inner 3-fold CV that mirrors the outer design (random->random, block200->block200,
forward->forward on the last 3 training years). Grid of 4 settings. Outer predictions on identical records."""
import sys, importlib.util, itertools, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, './scripts')
spec = importlib.util.spec_from_file_location('rb', './scripts/03_run_benchmark.py'); rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
from bench_lib import splits, metrics
O = './results'
GRID = [dict(num_leaves=nl, min_child_samples=mc, n_estimators=ne) for nl, mc, ne in itertools.product([15, 63], [20, 100], [600])]

def model(p):
    return lgb.LGBMRegressor(learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                             n_jobs=4, random_state=0, verbose=-1, **p)

def inner_splits(sub, scheme):
    if scheme == 'random':
        return list(splits(sub, 'random', seed=1, k=3))
    if scheme == 'block':
        return list(splits(sub, 'block', seed=1, k=3, size_km=200))
    if scheme == 'forward':
        return list(splits(sub, 'forward', seed=0, start=int(sub.year.max()) - 2))

rows, chosen = [], []
ds_list = sys.argv[1].split(',') if len(sys.argv) > 1 else ['CB_corn', 'US_corn']
for ds in ds_list:
    df, feats = rb.load(ds); X = df[feats].values.astype(np.float32); y = df.yield_bu.values
    for outer, kw in [('random', {}), ('block', dict(size_km=200)), ('forward', dict(start=2015))]:
        pred = np.full(len(df), np.nan); pred_fixed = np.full(len(df), np.nan)
        for fold, tr, te in splits(df, outer, seed=0, **kw):
            sub = df.iloc[tr].reset_index(drop=True)
            inn = inner_splits(sub, outer)
            scores = []
            for p in GRID:
                se = 0.0; n = 0
                for _, itr, ite in inn:
                    m = model(p).fit(X[tr][itr], y[tr][itr]); r = m.predict(X[tr][ite]) - y[tr][ite]
                    se += (r ** 2).sum(); n += len(r)
                scores.append(np.sqrt(se / n))
            best = GRID[int(np.argmin(scores))]
            chosen.append(dict(dataset=ds, design=outer, fold=str(fold), **best, inner_rmse=min(scores)))
            pred[te] = model(best).fit(X[tr], y[tr]).predict(X[te])
            print(ds, outer, fold, best, round(min(scores), 2), flush=True)
        mask = ~np.isnan(pred)
        m = metrics(y[mask], pred[mask])
        rows.append(dict(dataset=ds, design=outer, tuning='nested', **m))
        print('RESULT', ds, outer, {k: round(v, 3) for k, v in m.items()}, flush=True)
        pd.DataFrame(rows).to_csv(f'{O}/E6_nested_tuning.csv', index=False)
        pd.DataFrame(chosen).to_csv(f'{O}/E6_chosen_params.csv', index=False)
