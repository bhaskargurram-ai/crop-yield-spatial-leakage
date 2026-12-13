"""E4: Area of applicability (Meyer & Pebesma 2021 dissimilarity index) and cross-region transfer.
(A) US corn/soy: train on 13 Corn Belt states, predict all other states; DI vs error.
(B) CB corn: block-200 km CV; DI of held-out rows vs absolute error.
"""
import sys, numpy as np, pandas as pd, json
sys.path.insert(0, './scripts')
from bench_lib import make_model, metrics, splits, decomposed
from sklearn.neighbors import NearestNeighbors
import importlib.util
spec = importlib.util.spec_from_file_location('rb', './scripts/03_run_benchmark.py'); rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
O = './results'
CB_STATES = {'17', '18', '19', '20', '21', '26', '27', '29', '31', '38', '39', '46', '55'}

def di_setup(X, tr, imp, folds):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    w = imp / imp.sum()
    Z = (X - mu) / sd * w
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(tr), 5000), rng.integers(0, len(tr), 5000)
    dbar = np.linalg.norm(Z[tr][a] - Z[tr][b], axis=1).mean()
    # training DI: nearest training point in another CV fold
    dtr = np.full(len(tr), np.inf)
    for f in np.unique(folds):
        m = folds == f
        nn = NearestNeighbors(n_neighbors=1).fit(Z[tr][~m])
        dtr[m] = nn.kneighbors(Z[tr][m])[0][:, 0]
    di_tr = dtr / dbar
    q1, q3 = np.percentile(di_tr, [25, 75]); thr = q3 + 1.5 * (q3 - q1)
    nn = NearestNeighbors(n_neighbors=1).fit(Z[tr])
    return lambda idx: nn.kneighbors(Z[idx])[0][:, 0] / dbar, thr

out = []
for ds in ['US_corn', 'US_soybeans']:
    df, feats = rb.load(ds)
    st = df.fips.str[:2]
    tr = np.where(st.isin(CB_STATES))[0]; te = np.where(~st.isin(CB_STATES))[0]
    X = df[feats].values.astype(float); y = df.yield_bu.values
    m = make_model('lgbm', 0, 1).fit(X[tr], y[tr]); p = m.predict(X[te])
    imp = m.booster_.feature_importance('gain')
    # spatial-block folds within the training region for the DI threshold
    sub = df.iloc[tr].reset_index(drop=True)
    folds = np.zeros(len(tr), int)
    for f, a, b in splits(sub, 'block', seed=0, size_km=200): folds[b] = f
    di_fn, thr = di_setup(X, tr, imp, folds)
    di = di_fn(te)
    # in-region reference: block-CV performance inside the Corn Belt
    pin = np.zeros(len(tr))
    for f, a, b in splits(sub, 'block', seed=0, size_km=200):
        mm = make_model('lgbm', 0, 1).fit(X[tr][a], y[tr][a]); pin[b] = mm.predict(X[tr][b])
    res = pd.DataFrame(dict(fips=df.fips.values[te], state=st.values[te], year=df.year.values[te], y=y[te], p=p, di=di,
                            inside=di <= thr, lon=df.lon.values[te], lat=df.lat.values[te]))
    res.to_csv(f'{O}/E4_transfer_{ds}.csv', index=False)
    out.append(dict(dataset=ds, part='CB block200 CV (reference)', **metrics(y[tr], pin)))
    out.append(dict(dataset=ds, part='transfer: all other states', **metrics(res.y, res.p), frac_inside=res.inside.mean()))
    for k, g in res.groupby('inside'):
        out.append(dict(dataset=ds, part=f'transfer: {"inside" if k else "outside"} AOA', **metrics(g.y, g.p)))
    print(ds, thr, res.inside.mean(), flush=True)

# (B) CB corn within-region block CV: DI vs error
df, feats = rb.load('CB_corn'); X = df[feats].values.astype(float); y = df.yield_bu.values
rows = []
for f, a, b in splits(df, 'block', seed=0, size_km=200):
    m = make_model('lgbm', 0, 1).fit(X[a], y[a]); p = m.predict(X[b])
    sub = df.iloc[a].reset_index(drop=True); folds = np.zeros(len(a), int)
    for ff, aa, bb in splits(sub, 'block', seed=1, size_km=200): folds[bb] = ff
    di_fn, thr = di_setup(X, a, m.booster_.feature_importance('gain'), folds)
    rows.append(pd.DataFrame(dict(row=b, y=y[b], p=p, di=di_fn(b), thr=thr)))
B = pd.concat(rows); B.to_csv(f'{O}/E4_CB_corn_block_di.csv', index=False)
B['inside'] = B.di <= B.thr
for k, g in B.groupby('inside'):
    out.append(dict(dataset='CB_corn', part=f'block200 CV {"inside" if k else "outside"} AOA', **metrics(g.y, g.p), frac=len(g) / len(B)))
pd.DataFrame(out).to_csv(f'{O}/E4_summary.csv', index=False)
print(pd.DataFrame(out).round(3).to_string())
