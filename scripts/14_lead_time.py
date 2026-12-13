"""E7: forecast lead time. LightGBM with weather truncated at a forecast date, under four designs.
lead 'none' = no weather at all (soil + year only for Corn Belt; year only for CONUS)."""
import sys, re, importlib.util, numpy as np, pandas as pd
sys.path.insert(0, './scripts')
spec = importlib.util.spec_from_file_location('rb', './scripts/03_run_benchmark.py'); rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
from bench_lib import splits, fit_predict, metrics, decomposed
O = './results'
NJ = int(sys.argv[2]) if len(sys.argv) > 2 else 2
LEADS = {'none (soil + trend only)': 0, '1 Jun': 5, '1 Jul': 6, '1 Aug': 7, 'end of season': 9}
rows = []
for ds in sys.argv[1].split(','):
    df, feats = rb.load(ds); y = df.yield_bu.values
    for lead, last in LEADS.items():
        fl = []
        for f in feats:
            m = re.search(r'_m(\d\d)$', f)
            if m:
                if int(m.group(1)) <= last: fl.append(f)
            elif f.endswith('_season'):
                if last == 9: fl.append(f)
            else:
                fl.append(f)
        for design, kw in [('random', {}), ('block200', dict(size_km=200)), ('forward', dict(start=2015)), ('spacetime200', dict(size_km=200))]:
            pred = np.full(len(df), np.nan)
            sch = rb.scheme_of(design)
            for fold, tr, te in splits(df, sch, seed=0, **kw):
                if len(te) == 0: continue
                pred[te] = fit_predict('lgbm', df, tr, te, fl, seed=0, n_jobs=NJ)
            mk = ~np.isnan(pred)
            g = pd.DataFrame(dict(fips=df.fips.values[mk], year=df.year.values[mk], y=y[mk], p=pred[mk]))
            r = dict(dataset=ds, lead=lead, n_feats=len(fl), design=design, **metrics(y[mk], pred[mk]), **decomposed(g))
            rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            pd.DataFrame(rows).to_csv(f'{O}/E7_lead_time_' + sys.argv[1].replace(',', '_') + '.csv', index=False)
