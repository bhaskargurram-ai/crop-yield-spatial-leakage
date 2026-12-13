"""Build analysis-ready county-year tables.

Dataset CB  (Corn Belt, 13 states): corn + soybean yields (USDA NASS), Daymet monthly weather and
             SSURGO 0-30 cm soil from the JTRIII/corn-yield-thesis processed table (corn rows), soybean
             yields joined from the NASS county rollups.
Dataset US  (CONUS): corn, soybean, winter wheat yields (USDA NASS rollups) with NASA POWER MERRA-2
             daily weather aggregated to monthly means/sums plus degree days. No soil.
"""
import json, glob, numpy as np, pandas as pd

D = './data/raw'
OUT = './tables'
import os; os.makedirs(OUT, exist_ok=True)

# ---------------- NASS rollups -> long table ----------------
def nass_long():
    rows = []
    for fn in glob.glob(f'{D}/nass/rollup_*.json'):
        st, crop = fn.split('_')[-2], fn.split('_')[-1][:-5]
        r = json.load(open(fn))
        for cc, v in r['counties'].items():
            if cc in ('998', '999', '000'):
                continue
            if crop == 'wheat':
                ser = [s for s in v['series'] if s['statistic'] == 'YIELD' and s['class'] == 'WINTER'
                       and s['prodn_practice'] == 'ALL PRODUCTION PRACTICES' and s['unit'] == 'BU / ACRE']
                cname = 'winter_wheat'
            else:
                ser = [s for s in v['series'] if s.get('canonical') and s['statistic'] == 'YIELD']
                cname = crop
            if not ser:
                continue
            for y, val in ser[0]['values'].items():
                if val is not None:
                    rows.append((st + cc, int(y), cname, float(val)))
    return pd.DataFrame(rows, columns=['fips', 'year', 'crop', 'yield_bu'])

import os
if glob.glob(f'{D}/nass/rollup_*.json'):
    nass = nass_long()
    nass = nass[(nass.yield_bu > 0)]
    nass.to_csv(f'{OUT}/nass_long.csv', index=False)
else:  # released repository ships the extracted NASS long table (public-domain USDA data)
    nass = pd.read_csv(f'{OUT}/nass_long.csv', dtype={'fips': str})
print('NASS rows', len(nass), nass.groupby('crop').size().to_dict())

cent = pd.read_csv(f'{D}/power/county_centroids.csv', dtype={'fips': str})

# ---------------- Dataset CB ----------------
cb = pd.read_csv(f'{D}/jtr/cb.csv', dtype={'fips': str})
months = ['04', '05', '06', '07', '08', '09']
wvars = ['prcp_total_mm', 'tmax_mean_c', 'tmin_mean_c', 'vp_mean_pa', 'radiation_total_mj_m2']
wcols = [f'{v}_m{m}' for v in wvars for m in months]
soil = ['sand_pct_0_30cm', 'silt_pct_0_30cm', 'clay_pct_0_30cm', 'organic_matter_pct_0_30cm', 'ph_0_30cm',
        'bulk_density_g_cm3_0_30cm', 'ksat_um_s_0_30cm', 'available_water_storage_cm_0_100cm', 'slope_pct']
base = cb[['fips', 'state_alpha', 'year'] + wcols + soil].copy()
base = base.merge(cent[['fips', 'lon', 'lat']], on='fips', how='left')
corn = base.merge(cb[['fips', 'year', 'Value']].rename(columns={'Value': 'yield_bu'}), on=['fips', 'year'])
corn = corn[corn.yield_bu > 0]
corn['crop'] = 'corn'
soy = base.merge(nass[nass.crop == 'soybeans'][['fips', 'year', 'yield_bu']], on=['fips', 'year'])
soy['crop'] = 'soybeans'
CB = pd.concat([corn, soy], ignore_index=True)
CB = CB[(CB.year >= 2000) & (CB.year <= 2024)].dropna(subset=wcols + soil + ['lon'])
CB.to_parquet(f'{OUT}/CB.parquet')
print('CB', CB.groupby('crop').agg(n=('fips', 'size'), counties=('fips', 'nunique')).to_dict())
json.dump({'weather': wcols, 'soil': soil}, open(f'{OUT}/CB_features.json', 'w'))

# ---------------- Dataset US (POWER) ----------------
dates = pd.to_datetime(np.load(f'{D}/power/dates.npy'))
V = {v: np.load(f'{D}/power/daily_{v}.npy') for v in ['T2M_MAX', 'T2M_MIN', 'PRECTOTCORR', 'GWETROOT', 'T2MDEW']}

def dd_sine(tmax, tmin, base):
    """Single-sine degree days above `base` (deg C) per day; vectorised."""
    tmax = np.maximum(tmax, tmin + 1e-6)
    m, a = (tmax + tmin) / 2, (tmax - tmin) / 2
    out = np.where(tmin >= base, m - base, 0.0)
    part = (tmin < base) & (tmax > base)
    th = np.arcsin(np.clip((base - m) / a, -1, 1))
    val = ((m - base) * (np.pi / 2 - th) + a * np.cos(th)) / np.pi
    return np.where(part, val, out)

def es(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))

tmax, tmin = V['T2M_MAX'], V['T2M_MIN']
gdd = dd_sine(tmax, tmin, 10) - dd_sine(tmax, tmin, 30)   # 10-30 C growing degree days
edd = dd_sine(tmax, tmin, 29)                            # extreme degree days > 29 C
vpd = np.maximum(es(tmax) - es(V['T2MDEW']), 0)          # daytime VPD proxy (kPa)
daily = {'tmax': tmax, 'tmin': tmin, 'prcp': V['PRECTOTCORR'], 'gwet': V['GWETROOT'], 'vpd': vpd,
         'gdd': gdd, 'edd': edd}
agg = {'tmax': 'mean', 'tmin': 'mean', 'prcp': 'sum', 'gwet': 'mean', 'vpd': 'mean', 'gdd': 'sum', 'edd': 'sum'}
ym = dates.year * 100 + dates.month
uym = np.unique(ym)
monthly = {}
for k, arr in daily.items():
    M = np.zeros((arr.shape[0], len(uym)), np.float32)
    for j, u in enumerate(uym):
        sl = arr[:, ym == u]
        M[:, j] = sl.mean(1) if agg[k] == 'mean' else sl.sum(1)
    monthly[k] = M
uy, um = uym // 100, uym % 100

def season_feats(crop):
    # corn/soy: Apr-Sep of harvest year; winter wheat: Oct (y-1) .. Jun (y)
    if crop == 'winter_wheat':
        spec = [(-1, 10), (-1, 11), (-1, 12), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6)]
    else:
        spec = [(0, m) for m in range(4, 10)]
    recs = []
    for y in range(2001, 2025):
        cols = {}
        for k in monthly:
            for (dy, mo) in spec:
                j = np.where((uy == y + dy) & (um == mo))[0][0]
                cols[f'{k}_{"p" if dy else ""}m{mo:02d}'] = monthly[k][:, j]
            js = [np.where((uy == y + dy) & (um == mo))[0][0] for (dy, mo) in spec]
            if k in ('gdd', 'edd', 'prcp'):
                cols[f'{k}_season'] = monthly[k][:, js].sum(1)
        df = pd.DataFrame(cols)
        df['cell'] = np.arange(len(df))
        df['year'] = y
        recs.append(df)
    return pd.concat(recs, ignore_index=True)

US = []
for crop in ['corn', 'soybeans', 'winter_wheat']:
    w = season_feats(crop)
    y = nass[(nass.crop == crop) & nass.year.between(2001, 2024)].merge(cent[['fips', 'lon', 'lat', 'cell']], on='fips')
    t = y.merge(w, on=['cell', 'year'])
    US.append(t)
    print(crop, len(t), t.fips.nunique())
    t.to_parquet(f'{OUT}/US_{crop}.parquet')
print('done')
