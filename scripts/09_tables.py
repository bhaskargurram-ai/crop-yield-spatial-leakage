"""Generate LaTeX tables from results."""
import pandas as pd, numpy as np
O = './results'; P = './latex_tables'
DS = ['CB_corn', 'CB_soybeans', 'US_corn', 'US_soybeans', 'US_winter_wheat']
DSL = {'CB_corn': 'CB corn', 'CB_soybeans': 'CB soybean', 'US_corn': 'US corn', 'US_soybeans': 'US soybean', 'US_winter_wheat': 'US w. wheat'}
ALT = [('county', 'County 5-fold'), ('block200', 'Block 200 km'), ('block400', 'Block 400 km'), ('state', 'Leave-state-out'),
       ('loyo', 'Leave-one-year-out'), ('forward', 'Forward 2015--24'), ('spacetime200', 'Space--time')]
B = pd.read_csv(f'{O}/E1_bootstrap_ratios.csv'); B = B[B.model == 'lgbm']
L = ['\\begin{tabular}{@{}l' + 'c' * len(DS) + '@{}}', '\\toprule', 'Design & ' + ' & '.join(DSL[d] for d in DS) + ' \\\\', '\\midrule']
for a, lab in ALT:
    cells = []
    for d in DS:
        r = B[(B.dataset == d) & (B.alt == a)]
        cells.append(f'{r.rmse_ratio.iloc[0]:.2f} ({r.lo.iloc[0]:.2f}--{r.hi.iloc[0]:.2f})' if len(r) else '--')
    L.append(lab + ' & ' + ' & '.join(cells) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{P}/tab_ratios.tex', 'w').write('\\footnotesize\n' + '\n'.join(L) + '\n')

S = pd.read_csv(f'{O}/E1_metrics.csv')
CFG = ['random', 'county', 'block100', 'block200', 'block400', 'block200_buf50', 'block200_buf100', 'block200_buf200', 'state', 'loyo', 'forward', 'spacetime200']
CL = {'random': 'Random', 'county': 'County', 'block100': 'Block 100', 'block200': 'Block 200', 'block400': 'Block 400', 'block200_buf50': 'Block 200+buf 50',
      'block200_buf100': 'Block 200+buf 100', 'block200_buf200': 'Block 200+buf 200', 'state': 'Leave-state', 'loyo': 'LOYO', 'forward': 'Forward', 'spacetime200': 'Space--time'}
ML = {'county_mean_trend': 'Memoriser', 'spatial_knn': 'Interpolator', 'ridge': 'Ridge', 'rf': 'RF', 'lgbm': 'LightGBM', 'mlp': 'MLP'}
out = []
for d in DS:
    g = S[S.dataset == d]
    out.append('\\begin{table}[p]\\centering\\scriptsize\\caption{' + DSL[d] + ': out-of-fold metrics by design and model ($R^2$ / RMSE in bu\\,ac$^{-1}$; for LightGBM also $R^2_{\\text{within}}$, $R^2_{\\text{between}}$ and median distance to nearest training county). Seeded designs: mean over seeds.}')
    out.append('\\begin{tabular}{@{}l' + 'c' * 6 + 'ccc@{}}\\toprule')
    out.append('Design & ' + ' & '.join(ML[m] for m in ML) + ' & $R^2_{\\text{w}}$ & $R^2_{\\text{b}}$ & km \\\\\\midrule')
    for c in CFG:
        row = [CL[c]]
        for m in ML:
            r = g[(g.model == m) & (g.config == c)]
            row.append(f'{r.r2.iloc[0]:.2f} / {r.rmse.iloc[0]:.1f}' if len(r) else '--')
        r = g[(g.model == 'lgbm') & (g.config == c)].iloc[0]
        row += [f'{r.r2_within:.2f}', f'{r.r2_between:.2f}', f'{r.nn_km:.0f}']
        out.append(' & '.join(row) + ' \\\\')
    out.append('\\bottomrule\\end{tabular}\\end{table}')
open(f'{P}/tab_appendix_metrics.tex', 'w').write('\n'.join(out) + '\n')

R = pd.read_csv(f'{O}/E1_rank_stability.csv')
t = ['\\begin{table}[p]\\centering\\scriptsize\\caption{Ranking stability: Kendall $\\tau$ between the RMSE ranking of the six models under random CV and under each design, and the best model under each design.}',
     '\\begin{tabular}{@{}l' + 'c' * len(DS) + '@{}}\\toprule', 'Design & ' + ' & '.join(DSL[d] for d in DS) + ' \\\\\\midrule']
for c in CFG[1:]:
    cells = []
    for d in DS:
        r = R[(R.dataset == d) & (R.config == c)]
        cells.append(f'{r.tau_vs_random.iloc[0]:.2f} ({ML[r.best_here.iloc[0]]})' if len(r) else '--')
    t.append(CL[c] + ' & ' + ' & '.join(cells) + ' \\\\')
t.append('\\midrule Best under random & ' + ' & '.join(ML[R[R.dataset == d].best_random.iloc[0]] for d in DS) + ' \\\\')
t.append('\\bottomrule\\end{tabular}\\end{table}')
open(f'{P}/tab_appendix_rank.tex', 'w').write('\n'.join(t) + '\n')
print('ok')
