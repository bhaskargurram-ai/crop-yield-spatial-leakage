"""All manuscript figures. Style follows the PaperVizAgent NeurIPS-2025 plot style guide (white background,
dashed light grid behind data, sans-serif, markers on lines, perceptually uniform sequential maps, values
written in heatmap cells) and a CVD-validated categorical palette."""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, './scripts')
import importlib.util
spec = importlib.util.spec_from_file_location('rb', './scripts/03_run_benchmark.py'); rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
from bench_lib import splits

O = './results'; F = './figures'
PAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#d9d9d9'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linestyle': '--', 'grid.linewidth': 0.6,
                     'axes.axisbelow': True, 'legend.frameon': False, 'savefig.dpi': 300, 'figure.dpi': 120})
MODEL_LBL = {'county_mean_trend': 'County memoriser', 'spatial_knn': 'Spatial interpolator (5-NN)', 'ridge': 'Ridge',
             'rf': 'Random forest', 'lgbm': 'LightGBM', 'mlp': 'MLP'}
MODEL_COL = {'lgbm': PAL[0], 'rf': PAL[2], 'mlp': PAL[6], 'ridge': PAL[3], 'spatial_knn': PAL[1], 'county_mean_trend': PAL[4]}
MODEL_MK = {'lgbm': 'o', 'rf': 's', 'mlp': 'D', 'ridge': '^', 'spatial_knn': 'v', 'county_mean_trend': 'P'}
CFG_ORDER = ['random', 'county', 'block100', 'block200', 'block400', 'block200_buf50', 'block200_buf100', 'block200_buf200',
             'state', 'loyo', 'forward', 'spacetime200']
CFG_LBL = {'random': 'Random', 'county': 'County', 'block100': 'Block 100 km', 'block200': 'Block 200 km', 'block400': 'Block 400 km',
           'block200_buf50': 'Block 200 + 50 km buffer', 'block200_buf100': 'Block 200 + 100 km buffer',
           'block200_buf200': 'Block 200 + 200 km buffer', 'state': 'Leave-state-out', 'loyo': 'Leave-one-year-out',
           'forward': 'Forward (2015-24)', 'spacetime200': 'Space-time'}
SHORT = {'random': 'Random', 'county': 'County', 'block100': 'Block 100', 'block200': 'Block 200', 'block400': 'Block 400', 'block200_buf50': 'Block 200 + buf 50', 'block200_buf100': 'Block 200 + buf 100', 'block200_buf200': 'Block 200 + buf 200', 'state': 'Leave-state', 'loyo': 'Leave-year', 'forward': 'Forward', 'spacetime200': 'Space-time'}
DS_LBL = {'CB_corn': 'Corn Belt corn\n(Daymet+SSURGO)', 'CB_soybeans': 'Corn Belt soybean\n(Daymet+SSURGO)',
          'US_corn': 'US corn\n(MERRA-2)', 'US_soybeans': 'US soybean\n(MERRA-2)', 'US_winter_wheat': 'US winter wheat\n(MERRA-2)'}
SEQ = LinearSegmentedColormap.from_list('seqblue', ['#f3f8fe', '#9cc6f3', '#257de0', '#0b3f7a'])
DIV = LinearSegmentedColormap.from_list('div', ['#b3401a', '#f47230', '#f2f2f2', '#257de0', '#0b3f7a'])

def save(fig, name):
    fig.savefig(f'{F}/{name}.pdf', bbox_inches='tight'); fig.savefig(f'{F}/{name}.png', bbox_inches='tight', dpi=200)
    plt.close(fig)

def fig_design():
    df, _ = rb.load('CB_corn')
    yr = 2012
    d = df[df.year == yr].reset_index(drop=True)
    full = df.reset_index(drop=True)
    panels = [('random', {}, 'Random 5-fold'), ('county', {}, 'County 5-fold'), ('block', dict(size_km=200), 'Block 200 km'),
              ('block', dict(size_km=200, buffer_km=100), 'Block 200 km + 100 km buffer'), ('state', {}, 'Leave-state-out (Iowa)'),
              ('spacetime', dict(size_km=200), 'Space-time')]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.1))
    for ax, (sch, kw, title) in zip(axs.flat, panels):
        gen = splits(full, sch, seed=0, **kw)
        for fold, tr, te in gen:
            if sch == 'state' and fold != '19': continue
            break
        role = np.full(len(full), 'excluded', dtype=object); role[tr] = 'train'; role[te] = 'test'
        yy = yr
        if sch == 'spacetime':  # show a year that belongs to the held-out year-fold
            yy = int(pd.Series(full.year.values[te]).mode()[0])
            ax.text(0.02, 0.02, f'{yy}: whole year withheld\nfrom training', transform=ax.transAxes, fontsize=6.5, color=INK2)
        m = full.year.values == yy
        r = pd.DataFrame(dict(lon=full.lon[m], lat=full.lat[m], role=role[m]))
        for lab, col, z in [('excluded', '#d0d0d0', 1), ('train', PAL[0], 2), ('test', PAL[1], 3)]:
            q = r[r.role == lab]
            ax.scatter(q.lon, q.lat, s=4, c=col, lw=0, zorder=z, label=lab)
        ax.set_title(title, fontsize=8.5, color=INK); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_aspect(1.3)
    h = [plt.Line2D([], [], marker='o', ls='', color=c, ms=5) for c in (PAL[0], PAL[1], '#d0d0d0')]
    fig.legend(h, ['training counties', 'test counties', 'withheld from training (buffer zone or held-out year)'], loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Same 23,907 county-years, six ways to split them (one fold shown; Corn Belt, 2012 for single-year panels)', fontsize=9, color=INK, y=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98)); save(fig, 'fig1_split_designs')


# ------------------------------------------------------------------ results figures
def _S():
    return pd.read_csv(f'{O}/E1_metrics.csv')

def fig_main():
    """Heatmap: R2 of LightGBM (and RF, MLP, ridge) by dataset x split design."""
    S = _S()
    models = [m for m in ['lgbm', 'rf', 'mlp', 'ridge'] if m in S.model.unique()]
    dss = [d for d in DS_LBL if d in S.dataset.unique()]
    fig, axs = plt.subplots(1, len(models), figsize=(7.4, 3.6), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, m in zip(axs, models):
        piv = S[S.model == m].pivot(index='config', columns='dataset', values='r2').reindex(index=CFG_ORDER, columns=dss)
        im = ax.imshow(piv.values, cmap=SEQ, vmin=0, vmax=0.9, aspect='auto')
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6.2, color='white' if v > 0.55 else INK)
        ax.set_xticks(range(len(dss))); ax.set_xticklabels([DS_LBL[d].split('\n')[0].replace('Corn Belt', 'CB') for d in dss], rotation=45, ha='right', fontsize=7)
        ax.set_yticks(range(len(CFG_ORDER))); ax.set_yticklabels([CFG_LBL[c] for c in CFG_ORDER], fontsize=7)
        ax.set_title(MODEL_LBL[m], fontsize=8.5, color=INK); ax.grid(False)
        for s in ax.spines.values(): s.set_visible(False)
        ax.axhline(0.5, color='white', lw=2); ax.axhline(7.5, color='white', lw=2); ax.axhline(8.5, color='white', lw=2); ax.axhline(10.5, color='white', lw=2)
    cb = fig.colorbar(im, ax=axs, shrink=0.7, pad=0.01); cb.set_label('$R^2$ (pooled, out-of-fold)'); cb.outline.set_visible(False)
    save(fig, 'fig3_r2_heatmap')

def fig_lines():
    """R2 vs split design per dataset, all models incl. diagnostic baselines (dot-line plot)."""
    S = _S()
    dss = [d for d in DS_LBL if d in S.dataset.unique()]
    cfgs = ['random', 'county', 'block100', 'block200', 'block400', 'block200_buf100', 'block200_buf200', 'state', 'loyo', 'forward', 'spacetime200']
    fig, axs = plt.subplots(1, len(dss), figsize=(7.4, 3.0), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, dss):
        for m in ['county_mean_trend', 'spatial_knn', 'ridge', 'mlp', 'rf', 'lgbm']:
            g = S[(S.dataset == ds) & (S.model == m)].set_index('config').reindex(cfgs)
            if g.r2.isna().all(): continue
            base = m in ('county_mean_trend', 'spatial_knn')
            ax.plot(range(len(cfgs)), g.r2.values, marker=MODEL_MK[m], ms=3.2, lw=1.2, ls='--' if base else '-',
                    color=MODEL_COL[m], label=MODEL_LBL[m], zorder=3)
        ax.set_xticks(range(len(cfgs))); ax.set_xticklabels([SHORT[c] for c in cfgs], rotation=90, fontsize=6)
        ax.set_title(DS_LBL[ds], fontsize=7.5, color=INK); ax.set_ylim(-0.2, 1.0); ax.axhline(0, color=INK2, lw=0.6)
    axs[0].set_ylabel('$R^2$ (out-of-fold)')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=6, bbox_to_anchor=(0.5, 1.08), fontsize=7)
    fig.tight_layout(); save(fig, 'fig4_baselines')

def fig_decomp():
    S = _S()
    dss = [d for d in DS_LBL if d in S.dataset.unique()]
    cfgs = ['random', 'county', 'block200', 'state', 'loyo', 'forward', 'spacetime200']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
    for ax, comp, ttl in zip(axs, ['r2_between', 'r2_within'], ['Between-county skill $R^2_{between}$', 'Within-county anomaly skill $R^2_{within}$']):
        w = 0.8 / len(dss)
        for k, ds in enumerate(dss):
            g = S[(S.dataset == ds) & (S.model == 'lgbm')].set_index('config').reindex(cfgs)
            ax.bar(np.arange(len(cfgs)) + (k - (len(dss) - 1) / 2) * w, g[comp].values, width=w * 0.92, color=PAL[k], label=DS_LBL[ds].replace('\n', ' '), zorder=3)
        ax.set_xticks(range(len(cfgs))); ax.set_xticklabels([CFG_LBL[c] for c in cfgs], rotation=35, ha='right', fontsize=7)
        ax.set_title(ttl, fontsize=8.5, color=INK); ax.axhline(0, color=INK2, lw=0.6); ax.set_ylim(-0.6, 1.0)
    axs[0].set_ylabel('$R^2$ (LightGBM)')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.07), fontsize=6.5)
    fig.tight_layout(); save(fig, 'fig5_decomposition')

def fig_distance():
    D = pd.read_csv(f'{O}/E1_distance_bins.csv')
    dss = [d for d in DS_LBL if d in D.dataset.unique()]
    fig, axs = plt.subplots(1, len(dss), figsize=(7.4, 2.5), sharey=False)
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, dss):
        for m in ['spatial_knn', 'ridge', 'rf', 'lgbm', 'mlp']:
            g = D[(D.dataset == ds) & (D.model == m)].sort_values('d_mid')
            if len(g) == 0: continue
            ax.plot(np.maximum(g.d_mid, 1), g.rmse, marker=MODEL_MK[m], ms=3, lw=1.2, color=MODEL_COL[m], ls='--' if m == 'spatial_knn' else '-', label=MODEL_LBL[m])
        ax.set_xscale('symlog', linthresh=10); ax.set_xlim(-1, 1500); ax.set_xticks([0, 10, 100, 1000]); ax.set_xticklabels(['0', '10', '100', '1000']); ax.set_title(DS_LBL[ds], fontsize=7.5, color=INK)
    axs[0].set_ylabel('RMSE (bu ac$^{-1}$)')
    fig.supxlabel('distance from test county to nearest training county (km; 0 = same county in training)', fontsize=7.5, y=0.02)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.1), fontsize=7)
    fig.tight_layout(); save(fig, 'fig6_distance')

def fig_featleak():
    dss = [d for d in ['CB_corn', 'US_corn'] if __import__('os').path.exists(f'{O}/E3_{d}_summary.csv')]
    V = ['coords', 'te_all', 'te_fold', 'lag1', 'fs_all', 'fs_fold']
    VL = {'coords': '+ lon/lat', 'te_all': '+ county mean (all data)', 'te_fold': '+ county mean (train folds)', 'lag1': '+ previous-year yield',
          'fs_all': 'top-15 selected on all data', 'fs_fold': 'top-15 selected in folds'}
    SCH = ['random', 'county', 'block', 'forward', 'spacetime']
    SL = {'random': 'Random', 'county': 'County', 'block': 'Block 200 km', 'forward': 'Forward', 'spacetime': 'Space-time'}
    fig, axs = plt.subplots(1, len(dss), figsize=(7.4, 2.8), squeeze=False, gridspec_kw=dict(wspace=0.05))
    for ax, ds in zip(axs[0], dss):
        E = pd.read_csv(f'{O}/E3_{ds}_summary.csv').groupby(['scheme', 'variant']).rmse.mean().unstack()
        rel = (E[V].values / E[['base']].values - 1) * 100
        rel = pd.DataFrame(rel, index=E.index, columns=V).reindex(SCH)
        im = ax.imshow(rel.values.T, cmap=DIV.reversed(), vmin=-40, vmax=40, aspect='auto')
        for i in range(rel.shape[0]):
            for j in range(rel.shape[1]):
                v = rel.values[i, j]; ax.text(i, j, f'{v:+.0f}%', ha='center', va='center', fontsize=6.5, color='white' if abs(v) > 25 else INK)
        ax.set_xticks(range(len(SCH))); ax.set_xticklabels([SL[s] for s in SCH], rotation=30, ha='right', fontsize=7)
        ax.set_yticks(range(len(V))); ax.set_yticklabels([VL[v] for v in V] if ds == dss[0] else [], fontsize=7); ax.grid(False)
        ax.set_title(DS_LBL[ds].replace('\n', ' '), fontsize=8, color=INK)
        for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=axs[0].tolist(), shrink=0.8, pad=0.02); cb.set_label('RMSE change vs base predictors (%)\n(blue = lower error)', fontsize=7); cb.outline.set_visible(False)
    save(fig, 'fig7_feature_leakage')

def fig_audit():
    s = pd.read_csv('./lit/audit_sample100_manual.csv'); e = s[s.eligible]
    ft = pd.read_csv('./lit/fulltext_coded.csv')
    def wilson(k, n, z=1.96):
        p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return p, c - h, c + h
    cats_a = [('not stated', 'Not stated in abstract'), ('random/holdout', 'Random / ungrouped'), ('temporal', 'Year held out'),
              ('spatial/group', 'Location held out'), ('random + spatial', 'Random + location')]
    cats_b = [('A', 'Random / ungrouped'), ('B', 'Year held out'), ('C', 'Location held out'), ('D', 'Year and location'), ('E', 'Not determinable')]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw=dict(width_ratios=[1, 1]))
    for ax, data, col, cats, ttl in [(axs[0], e.manual_validation, None, cats_a, f'(a) Abstracts of a random sample (n = {len(e)} eligible)'),
                                     (axs[1], ft.fulltext_code, None, cats_b, f'(b) Full text of abstract-silent studies (n = {len(ft)})')]:
        n = len(data)
        for i, (k, lab) in enumerate(cats):
            cnt = int((data == k).sum()); p, lo, hi = wilson(cnt, n)
            ax.barh(i, p * 100, color=PAL[0] if k not in ('not stated', 'E') else '#b8b8b8', height=0.6, zorder=3)
            ax.errorbar(p * 100, i, xerr=[[p * 100 - lo * 100], [hi * 100 - p * 100]], color=INK, capsize=2, lw=0.8, zorder=4)
            ax.text(hi * 100 + 2, i, f'{cnt}/{n}', va='center', fontsize=7, color=INK)
        ax.set_yticks(range(len(cats))); ax.set_yticklabels([c[1] for c in cats], fontsize=7.5); ax.invert_yaxis()
        ax.set_xlim(0, 105); ax.set_xlabel('% of studies (95% Wilson CI)', fontsize=7.5); ax.set_title(ttl, fontsize=8, color=INK, loc='left')
    fig.tight_layout(); save(fig, 'fig2_audit')


def fig_aoa():
    T = pd.read_csv(f'{O}/E4_transfer_US_corn.csv', dtype={'fips': str})
    Sm = pd.read_csv(f'{O}/E4_summary.csv')
    df, _ = rb.load('US_corn')
    cb = df[df.fips.str[:2].isin(['17', '18', '19', '20', '21', '26', '27', '29', '31', '38', '39', '46', '55'])].drop_duplicates('fips')
    c = T.groupby('fips').agg(lon=('lon', 'first'), lat=('lat', 'first'), inside=('inside', 'mean'), err=('y', 'size'))
    e = T.assign(ae=(T.p - T.y).abs()).groupby('fips').ae.mean()
    c['mae'] = e
    fig = plt.figure(figsize=(7.2, 2.8))
    ax = fig.add_axes([0.0, 0.05, 0.56, 0.85])
    ax.scatter(cb.lon, cb.lat, s=3, c='#c9c9c9', lw=0, label='training region (13 Corn Belt states)')
    sc = ax.scatter(c.lon, c.lat, s=5, c=c.inside, cmap=LinearSegmentedColormap.from_list('io', [PAL[1], '#f2f2f2', PAL[0]]), vmin=0, vmax=1, lw=0)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.set_aspect(1.25)
    for s in ax.spines.values(): s.set_visible(False)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.0, orientation='horizontal', fraction=0.05); cbar.set_label('share of county-years inside AOA', fontsize=7); cbar.outline.set_visible(False)
    ax.legend(loc='lower left', fontsize=6.5, markerscale=3); ax.set_title('(a) Corn Belt LightGBM applied to the rest of the US (corn)', fontsize=8, color=INK, loc='left')
    ax2 = fig.add_axes([0.66, 0.2, 0.33, 0.65])
    rows = [('US_corn', 'CB block200 CV (reference)', 'Corn Belt\nblock CV'), ('US_corn', 'transfer: inside AOA', 'Other states\ninside AOA'),
            ('US_corn', 'transfer: outside AOA', 'Other states\noutside AOA')]
    for k, ds in enumerate(['US_corn', 'US_soybeans']):
        vals = [Sm[(Sm.dataset == ds) & (Sm.part == r[1])].r2.values[0] for r in rows]
        ax2.bar(np.arange(3) + (k - 0.5) * 0.38, vals, width=0.36, color=PAL[k], label=ds.replace('US_', '').replace('soybeans', 'soybean'), zorder=3)
        for i, v in enumerate(vals): ax2.text(i + (k - 0.5) * 0.38, v + (0.03 if v >= 0 else -0.09), f'{v:.2f}', ha='center', fontsize=6.5, color=INK)
    ax2.axhline(0, color=INK2, lw=0.7); ax2.set_xticks(range(3)); ax2.set_xticklabels([r[2] for r in rows], fontsize=7)
    ax2.set_ylabel('$R^2$'); ax2.set_ylim(-0.6, 0.9); ax2.legend(fontsize=7, loc='upper right'); ax2.set_title('(b) Accuracy by applicability', fontsize=8, color=INK, loc='left')
    save(fig, 'fig8_aoa_transfer')

if __name__ == '__main__':
    which = sys.argv[1:] or ['design']
    for w in which:
        globals()[f'fig_{w}']()
        print('made', w)
