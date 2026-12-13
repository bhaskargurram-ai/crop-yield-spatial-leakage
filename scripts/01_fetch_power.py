"""Extract NASA POWER (MERRA-2) daily weather at the grid cell containing each CONUS county centroid.
Source: s3://nasa-power/merra2/temporal/power_merra2_daily_temporal_lst.zarr (anonymous, us-west-2).
Output: ./data/raw/power/cells.csv (cell -> lat/lon), ./data/raw/power/daily_<VAR>.npy [cell, day], dates.npy
"""
import json, numpy as np, pandas as pd, xarray as xr, s3fs, time, sys, os
from collections import defaultdict

OUT = './data/raw/power'
VARS = ['T2M_MAX', 'T2M_MIN', 'PRECTOTCORR', 'GWETROOT', 'T2MDEW']
T0, T1 = '2000-01-01', '2024-12-31'

geo = json.load(open('./data/raw/geo/counties.json'))
rows = []
for f in geo['features']:
    st = f['id'][:2]
    if st in ('02', '15', '72'):
        continue
    g = f['geometry']
    polys = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
    # area-weighted centroid of outer rings (planar approx in lon/lat)
    A = Cx = Cy = 0.0
    for p in polys:
        ring = np.asarray(p[0])
        x, y = ring[:, 0], ring[:, 1]
        cr = x[:-1] * y[1:] - x[1:] * y[:-1]
        a = cr.sum() / 2
        if a == 0:
            continue
        A += a
        Cx += ((x[:-1] + x[1:]) * cr).sum() / 6
        Cy += ((y[:-1] + y[1:]) * cr).sum() / 6
    rows.append((f['id'], Cx / A, Cy / A))
cty = pd.DataFrame(rows, columns=['fips', 'lon', 'lat'])
cty['ilat'] = np.round((cty.lat + 90) / 0.5).astype(int)
cty['ilon'] = np.round((cty.lon + 180) / 0.625).astype(int)
cells = cty[['ilat', 'ilon']].drop_duplicates().reset_index(drop=True)
cells['cell'] = np.arange(len(cells))
cty = cty.merge(cells, on=['ilat', 'ilon'])
cty.to_csv(f'{OUT}/county_centroids.csv', index=False)
cells['lat'] = -90 + 0.5 * cells.ilat
cells['lon'] = -180 + 0.625 * cells.ilon
cells.to_csv(f'{OUT}/cells.csv', index=False)
print('counties', len(cty), 'cells', len(cells), flush=True)

fs = s3fs.S3FileSystem(anon=True, client_kwargs={'region_name': 'us-west-2'})
ds = xr.open_zarr(s3fs.S3Map('nasa-power/merra2/temporal/power_merra2_daily_temporal_lst.zarr', s3=fs), consolidated=True)
ds = ds.sel(time=slice(T0, T1))
dates = pd.to_datetime(ds.time.values)
np.save(f'{OUT}/dates.npy', dates.values)
tiles = defaultdict(list)
for r in cells.itertuples():
    tiles[(r.ilat // 15, r.ilon // 15)].append(r)
print('tiles', len(tiles), 'days', len(dates), flush=True)
for v in VARS:
    fn = f'{OUT}/daily_{v}.npy'
    if os.path.exists(fn):
        continue
    arr = np.full((len(cells), len(dates)), np.nan, dtype=np.float32)
    t = time.time()
    for k, (tk, rs) in enumerate(tiles.items()):
        la0, lo0 = tk[0] * 15, tk[1] * 15
        for attempt in range(5):
            try:
                block = ds[v].isel(lat=slice(la0, la0 + 15), lon=slice(lo0, lo0 + 15)).values  # time, 15, 15
                break
            except Exception as e:
                print('retry', v, tk, e, flush=True); time.sleep(5)
        for r in rs:
            arr[r.cell] = block[:, r.ilat - la0, r.ilon - lo0]
        if k % 5 == 0:
            print(v, k, len(tiles), round(time.time() - t), flush=True)
    np.save(fn, arr)
    print('saved', v, np.isnan(arr).mean(), flush=True)
print('done')
