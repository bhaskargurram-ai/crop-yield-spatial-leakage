"""Seeds 1 and 2 for random forest and MLP on every design that has repeated seeds in E1
(random, county, block100/200/400, space-time), so that all learned models have three seeds there."""
import sys, os, time, importlib.util, numpy as np, pandas as pd
sys.path.insert(0, './scripts')
spec = importlib.util.spec_from_file_location('rb', './scripts/03_run_benchmark.py'); rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
from bench_lib import splits, fit_predict, nn_dist_km
ds, model = sys.argv[1], sys.argv[2]
fn = f'{rb.O}/E1_{ds}_{model}_reps12.parquet'
if os.path.exists(fn): sys.exit()
df, feats = rb.load(ds); out = []; t0 = time.time()
for cname, kw, rep in rb.CONFIGS:
    if rep == 0: continue
    for fold, tr, te in splits(df, rb.scheme_of(cname), seed=rep, **kw):
        if len(te) == 0 or len(tr) == 0: continue
        p = fit_predict(model, df, tr, te, feats, seed=rep, n_jobs=1)
        out.append(pd.DataFrame(dict(row=te, config=cname, rep=rep, fold=str(fold), pred=p.astype(np.float32),
                                     nn_km=nn_dist_km(df, tr, te).astype(np.float32), n_train=len(tr))))
pd.concat(out).to_parquet(fn)
print(ds, model, 'done', round(time.time() - t0), 's', flush=True)
