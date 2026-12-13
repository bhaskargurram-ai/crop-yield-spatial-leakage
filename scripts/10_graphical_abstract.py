"""Graphical abstract drawn from the study's own data and results (matplotlib, reproducible).
Layout follows the PaperVizAgent planner/critic sketch; every number is read from results files."""
import importlib.util, sys, numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location('f8', './scripts/08_figures.py'); f8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f8)
plt, PAL, INK, INK2 = f8.plt, f8.PAL, f8.INK, f8.INK2
from matplotlib.patches import FancyBboxPatch
S = pd.read_csv(f'{f8.O}/E1_metrics.csv')
df, _ = f8.rb.load('CB_corn'); full = df.reset_index(drop=True)

fig = plt.figure(figsize=(13.3, 5.3))
# ---- left: four split maps (real CB folds)
panels = [('random', {}, 'Random 5-fold CV'), ('block', dict(size_km=200, buffer_km=100), 'Spatial blocks + buffer'),
          ('forward', dict(start=2015), 'Year-ahead (forward)'), ('spacetime', dict(size_km=200), 'Space-time')]
pos = [(0.01, 0.50), (0.19, 0.50), (0.01, 0.06), (0.19, 0.06)]
for (sch, kw, title), (x, y) in zip(panels, pos):
    ax = fig.add_axes([x, y, 0.17, 0.36])
    gen = f8.splits(full, sch, seed=0, **kw)
    fold, tr, te = next(iter(gen))
    role = np.full(len(full), 'excluded', dtype=object); role[tr] = 'train'; role[te] = 'test'
    yy = int(pd.Series(full.year.values[te]).mode()[0]) if sch in ('forward', 'spacetime') else 2012
    m = full.year.values == yy
    r = pd.DataFrame(dict(lon=full.lon[m], lat=full.lat[m], role=role[m]))
    for lab, col, z in [('excluded', '#d0d0d0', 1), ('train', PAL[0], 2), ('test', PAL[1], 3)]:
        q = r[r.role == lab]; ax.scatter(q.lon, q.lat, s=3, c=col, lw=0, zorder=z)
    ax.set_title(title, fontsize=10.5, color=INK); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.set_aspect(1.3)
    for s in ax.spines.values(): s.set_visible(False)
    if sch in ('forward', 'spacetime'):
        ax.text(0.5, -0.06, f'test year {yy}; later years never in training' if sch == 'forward' else f'new region and new year ({yy})', transform=ax.transAxes, ha='center', fontsize=8, color=INK2)
fig.text(0.19, 0.95, 'One county-year table (Corn Belt corn), split four ways', ha='center', fontsize=11.5, weight='bold', color=INK)
h = [plt.Line2D([], [], marker='o', ls='', color=c, ms=6) for c in (PAL[0], PAL[1], '#d0d0d0')]
fig.legend(h, ['train', 'test', 'withheld'], loc='lower center', ncol=3, bbox_to_anchor=(0.19, -0.02), fontsize=9)

# ---- middle: LightGBM R2 across designs, five datasets; interpolator under random CV
ax = fig.add_axes([0.43, 0.14, 0.27, 0.72])
cfgs = ['random', 'block200', 'forward', 'spacetime200']; xl = ['Random\nCV', 'Spatial\nblocks 200 km', 'Year-\nahead', 'Space-\ntime']
dsl = {'CB_corn': 'CB corn', 'CB_soybeans': 'CB soybean', 'US_corn': 'US corn', 'US_soybeans': 'US soybean', 'US_winter_wheat': 'US wheat'}
ends = []
for i, ds in enumerate(dsl):
    v = [S[(S.dataset == ds) & (S.model == 'lgbm') & (S.config == c)].r2.iloc[0] for c in cfgs]
    ax.plot(range(4), v, marker='o', color=PAL[0], alpha=0.35 + 0.13 * i, lw=2, ms=5)
    ends.append((v[-1], dsl[ds]))
ends.sort(); ys = []
for y, _ in ends:
    ys.append(max(y, ys[-1] + 0.028) if ys else y)
for (y, lab), yl in zip(ends, ys):
    ax.text(3.1, yl, f'{lab} {y:.2f}', fontsize=8, va='center', color=INK2)
knn = [S[(S.dataset == ds) & (S.model == 'spatial_knn') & (S.config == 'random')].r2.iloc[0] for ds in dsl]
ax.scatter([-0.12] * 5, knn, marker='v', s=40, color=PAL[1], zorder=5, label='weather-blind 5-nearest-county\ninterpolator (random CV)')
lg = [S[(S.dataset == ds) & (S.model == 'lgbm') & (S.config == c)].r2 for ds in dsl for c in ['random']]
ax.set_xticks(range(4)); ax.set_xticklabels(xl, fontsize=9.5); ax.set_xlim(-0.35, 3.7); ax.set_ylim(0.2, 0.95)
ax.set_ylabel('LightGBM $R^2$ (out-of-fold)', fontsize=10)
ax.legend(loc='lower left', fontsize=8.5)
ax.set_title('Same data, same model: skill depends on the split', fontsize=11.5, weight='bold', color=INK, pad=10)

# ---- right: checklist
ax = fig.add_axes([0.76, 0.06, 0.23, 0.86]); ax.axis('off')
ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0.0,rounding_size=0.04', fc='#f2fbf8', ec=PAL[2], lw=1.5, transform=ax.transAxes))
ax.text(0.5, 0.92, 'FVC-Yield checklist', ha='center', fontsize=13, weight='bold', color=INK, transform=ax.transAxes)
ax.text(0.5, 0.86, '(5 of 12 items)', ha='center', fontsize=9, color=INK2, transform=ax.transAxes)
items = ['Match the split to the\ndeployment question', 'Report distance to the\nnearest training county', 'Add interpolator and\ncounty-memoriser baselines',
         'Report within-county\n(anomaly) skill', 'Map the area of\napplicability']
for k, t in enumerate(items):
    yy = 0.74 - k * 0.15
    ax.text(0.08, yy, '✓', fontsize=16, color=PAL[5], va='center', transform=ax.transAxes, weight='bold')
    ax.text(0.2, yy, t, fontsize=10.5, va='center', color=INK, transform=ax.transAxes)
f8.save(fig, 'graphical_abstract')
print('ok')
