import importlib.util, pandas as pd
spec = importlib.util.spec_from_file_location('f8', './scripts/08_figures.py'); f8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f8)
plt, PAL, INK, INK2 = f8.plt, f8.PAL, f8.INK, f8.INK2
e = pd.read_csv(f'{f8.O}/E7_lead_time_all.csv')
order = ['none (soil + trend only)', '1 Jun', '1 Jul', '1 Aug', 'end of season']
xl = ['None', '1 Jun', '1 Jul', '1 Aug', 'End']
des = [('random', 'Random CV', PAL[1], 'o'), ('block200', 'Block 200 km', PAL[0], 's'), ('forward', 'Forward (next year)', PAL[6], 'D'), ('spacetime200', 'Space-time', PAL[2], '^')]
dsl = [('CB_corn', 'Corn Belt corn'), ('CB_soybeans', 'Corn Belt soybean'), ('US_corn', 'US corn'), ('US_soybeans', 'US soybean')]
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.6), sharey=True)
for ax, (ds, t) in zip(axs, dsl):
    for d, lab, c, mk in des:
        g = e[(e.dataset == ds) & (e.design == d)].set_index('lead').reindex(order)
        ax.plot(range(5), g.r2.values, marker=mk, color=c, lw=1.6, ms=4, label=lab)
    ax.set_title(t, fontsize=8.5, color=INK); ax.set_xticks(range(5)); ax.set_xticklabels(xl, fontsize=6.5, rotation=45, ha='right')
    ax.axhline(0, color=INK2, lw=0.6)
axs[0].set_ylabel('LightGBM $R^2$'); axs[0].set_ylim(-0.1, 1.0)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=7.5)
fig.supxlabel('Forecast issue date (weather used up to this date)', fontsize=8, y=0.04)
fig.tight_layout(rect=(0, 0.08, 1, 1)); f8.save(fig, 'fig9_lead_time'); print('ok')
