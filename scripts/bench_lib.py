"""Shared library: models, CV split generators, metrics for the spatial-leakage re-benchmark."""
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import BallTree
import lightgbm as lgb

R_EARTH = 6371.0

# ----------------------------------------------------------------- models
class CountyMeanTrend:
    """'Memoriser' baseline: county's training mean + pooled linear year trend.
    Falls back to the global mean for counties never seen in training."""
    needs_ids = True
    def fit(self, X, y, ids, years):
        yr = years - 2000
        self.b = np.polyfit(yr, y, 1)[0]
        resid = y - self.b * yr
        self.cm = pd.Series(resid).groupby(ids).mean().to_dict()
        self.g = resid.mean()
        return self
    def predict(self, X, ids, years):
        return np.array([self.cm.get(i, self.g) for i in ids]) + self.b * (years - 2000)

class SpatialKNN:
    """'Spatial interpolator' baseline with zero agronomic input: mean yield of the k nearest
    training counties in the same year (falls back to all years if the year is absent)."""
    needs_coords = True
    def __init__(self, k=5): self.k = k
    def fit(self, coords, y, years):
        self.trees = {}
        for yr in np.unique(years):
            m = years == yr
            self.trees[yr] = (BallTree(np.radians(coords[m][:, ::-1]), metric='haversine'), y[m])
        self.all = (BallTree(np.radians(coords[:, ::-1]), metric='haversine'), y)
        return self
    def predict(self, coords, years):
        out = np.empty(len(years))
        for yr in np.unique(years):
            m = years == yr
            tree, yy = self.trees.get(yr, self.all)
            k = min(self.k, len(yy))
            _, idx = tree.query(np.radians(coords[m][:, ::-1]), k=k)
            out[m] = yy[idx].mean(1)
        return out

def make_model(name, seed=0, n_jobs=4):
    if name == 'ridge':
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    if name == 'rf':
        return RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features=0.33,
                                     max_samples=0.4, n_jobs=n_jobs, random_state=seed)
    if name == 'lgbm':
        return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.7, min_child_samples=20,
                                 n_jobs=n_jobs, random_state=seed, verbose=-1)
    if name == 'mlp':
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                             learning_rate_init=1e-3, max_iter=200, early_stopping=True,
                             n_iter_no_change=15, random_state=seed))
    if name == 'county_mean_trend':
        return CountyMeanTrend()
    if name == 'spatial_knn':
        return SpatialKNN(5)
    raise ValueError(name)

def fit_predict(name, df, tr, te, feats, seed=0, n_jobs=4):
    y = df['yield_bu'].values
    if name == 'county_mean_trend':
        m = CountyMeanTrend().fit(None, y[tr], df.fips.values[tr], df.year.values[tr])
        return m.predict(None, df.fips.values[te], df.year.values[te])
    if name == 'spatial_knn':
        c = df[['lon', 'lat']].values
        m = SpatialKNN(5).fit(c[tr], y[tr], df.year.values[tr])
        return m.predict(c[te], df.year.values[te])
    X = df[feats].values.astype(np.float32)
    m = make_model(name, seed, n_jobs)
    m.fit(X[tr], y[tr])
    return m.predict(X[te])

# ----------------------------------------------------------------- geometry
def proj_km(lon, lat, lat0=40.0):
    x = R_EARTH * np.radians(lon) * np.cos(np.radians(lat0))
    yv = R_EARTH * np.radians(lat)
    return x, yv

def block_ids(df, size_km, offset_seed=0):
    rng = np.random.default_rng(offset_seed)
    ox, oy = rng.uniform(0, size_km, 2)
    x, yv = proj_km(df.lon.values, df.lat.values)
    bx = np.floor((x + ox) / size_km).astype(int)
    by = np.floor((yv + oy) / size_km).astype(int)
    return pd.Series(bx * 100000 + by, index=df.index)

def assign_groups_to_folds(groups, k, seed):
    """Randomly assign groups to k folds, balancing row counts greedily."""
    rng = np.random.default_rng(seed)
    g, cnt = np.unique(groups, return_counts=True)
    order = rng.permutation(len(g))
    # larger groups first after shuffle for balance
    order = order[np.argsort(-cnt[order], kind='stable')]
    load = np.zeros(k); fold_of = {}
    for i in order:
        f = int(np.argmin(load + rng.uniform(0, 1e-6, k)))
        fold_of[g[i]] = f; load[f] += cnt[i]
    return np.array([fold_of[x] for x in groups])

def buffer_mask(df, tr, te, r_km):
    """Remove from training any county whose centroid is within r_km of any test county."""
    if r_km <= 0:
        return tr
    cte = df.loc[te, ['lat', 'lon']].drop_duplicates().values
    ctr = df.loc[tr, ['lat', 'lon']].values
    tree = BallTree(np.radians(cte), metric='haversine')
    d, _ = tree.query(np.radians(ctr), k=1)
    keep = d[:, 0] * R_EARTH > r_km
    return tr[keep]

def nn_dist_km(df, tr, te):
    """Distance from each test row's county to the nearest *training county* (km)."""
    ctr = df.loc[tr, ['lat', 'lon']].drop_duplicates().values
    tree = BallTree(np.radians(ctr), metric='haversine')
    d, _ = tree.query(np.radians(df.loc[te, ['lat', 'lon']].values), k=1)
    return d[:, 0] * R_EARTH

# ----------------------------------------------------------------- split generators
def splits(df, scheme, seed=0, k=5, **kw):
    """Yield (name, train_idx, test_idx) as positional index arrays."""
    n = len(df); idx = np.arange(n)
    if scheme == 'random':
        f = np.random.default_rng(seed).integers(0, k, n)
        f = np.random.default_rng(seed).permutation(np.arange(n) % k)
        for i in range(k): yield i, idx[f != i], idx[f == i]
    elif scheme == 'county':
        f = assign_groups_to_folds(df.fips.values, k, seed)
        for i in range(k): yield i, idx[f != i], idx[f == i]
    elif scheme == 'loyo':
        for yr in sorted(df.year.unique()): yield yr, idx[df.year.values != yr], idx[df.year.values == yr]
    elif scheme == 'forward':
        for yr in range(kw.get('start', 2015), int(df.year.max()) + 1):
            yield yr, idx[df.year.values < yr], idx[df.year.values == yr]
    elif scheme == 'block':
        b = block_ids(df, kw['size_km'], seed).values
        f = assign_groups_to_folds(b, k, seed)
        r = kw.get('buffer_km', 0)
        for i in range(k):
            tr, te = idx[f != i], idx[f == i]
            yield i, buffer_mask(df, tr, te, r), te
    elif scheme == 'state':
        for s in sorted(df.fips.str[:2].unique()):
            m = df.fips.str[:2].values == s
            yield s, idx[~m], idx[m]
    elif scheme == 'spacetime':
        # hold out a spatial block fold AND a year fold simultaneously; train excludes both
        b = block_ids(df, kw['size_km'], seed).values
        fs = assign_groups_to_folds(b, k, seed)
        yrs = np.array(sorted(df.year.unique()))
        fy_map = dict(zip(yrs, np.random.default_rng(seed + 7).permutation(np.arange(len(yrs)) % k)))
        fy = np.array([fy_map[y] for y in df.year.values])
        for i in range(k):
            te = idx[(fs == i) & (fy == i)]
            tr = idx[(fs != i) & (fy != i)]
            yield i, tr, te
    else:
        raise ValueError(scheme)

# ----------------------------------------------------------------- metrics
def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ss = ((y - y.mean()) ** 2).sum()
    return dict(r2=1 - ((y - p) ** 2).sum() / ss, rmse=float(np.sqrt(((y - p) ** 2).mean())),
                mae=float(np.abs(y - p).mean()), bias=float((p - y).mean()), n=len(y))

def decomposed(df_pred):
    """Between-county (spatial) and within-county (temporal-anomaly) skill from pooled predictions.
    df_pred: columns fips, year, y, p. Counties with >=3 predicted years are used for the within part."""
    d = df_pred.copy()
    cnt = d.groupby('fips').y.transform('size')
    d = d[cnt >= 3]
    cm_y = d.groupby('fips').y.transform('mean'); cm_p = d.groupby('fips').p.transform('mean')
    ya, pa = d.y - cm_y, d.p - cm_p
    within = 1 - ((ya - pa) ** 2).sum() / (ya ** 2).sum()
    g = d.groupby('fips')[['y', 'p']].mean()
    between = 1 - ((g.y - g.p) ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum()
    # share of total variance that is between-county
    share_between = ((cm_y - d.y.mean()) ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum()
    return dict(r2_within=float(within), r2_between=float(between), var_share_between=float(share_between),
                n_dec=len(d))
