import numpy as np, pandas as pd, matplotlib
import os; os.makedirs('figs', exist_ok=True)
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
C = {'meas': '#3b6ea5', 'curt': '#c0392b', 'nc': '#f0b27a', 'out': '#8c8c8c', 'res': '#dddddd'}
S = pd.read_csv('data/fleet_summary.csv')
S['group'] = np.where(S.export_share > 0.1, 'export', 'zero')
S['curt_plot'] = S.curt_adj_pct.clip(lower=0).fillna(0)
S['out_plot'] = S.out_adj_pct.clip(lower=0).fillna(0)
S['nc_plot'] = (100 - S.realised_pct - S.curt_plot - S.out_plot).clip(lower=0)
S = S.sort_values(['group', 'realised_pct'], ascending=[False, True])
# Fig F1: loss decomposition across the fleet
fig, ax = plt.subplots(figsize=(6.3, 0.32 * len(S) + 0.9)); y = np.arange(len(S))[::-1]
left = np.zeros(len(S))
for col, lab, c in [('realised_pct', 'Realised', 'meas'), ('curt_plot', 'Curtailed (export limitation)', 'curt'),
                    ('nc_plot', 'Shading / other losses', 'nc'), ('out_plot', 'Outage', 'out')]:
    v = S[col].fillna(0).clip(lower=0).values
    ax.barh(y, v, left=left, color=C[c], label=lab, height=0.7)
    for yi, l, vi in zip(y, left, v):
        if vi >= 7: ax.text(l + vi / 2, yi, f'{vi:.0f}', ha='center', va='center', color='white', fontsize=7)
    left += v
lab = [f"{r.code} ({'export' if r.group=='export' else 'zero-export'})" for r in S.itertuples()]
ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=7.5); ax.set_xlabel('% of modelled potential energy'); ax.set_xlim(0, 110)
ax.set_ylim(-0.5, len(S) - 0.5); ax.vlines(100, -0.5, len(S) - 0.5, color='0.5', lw=0.6, ls=':')
ax.legend(ncol=4, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.06), frameon=False)
fig.tight_layout(); fig.savefig('figs/fleet_fig1.png', dpi=300); fig.savefig('figs/fleet_fig1.pdf'); plt.close()
# Fig F2: curtailment vs sizing
Z = S[(S.group == 'zero') & S.curt_unadj_pct.notna()]
fig, ax = plt.subplots(figsize=(4.2, 3.2))
ax.scatter(Z.pv_to_dayload, Z.curt_unadj_pct, color=C['curt'], zorder=3)
for r in Z.itertuples(): ax.annotate(r.code, (r.pv_to_dayload, r.curt_unadj_pct), xytext=(3, 3), textcoords='offset points', fontsize=7)
E = S[S.group == 'export']
ax.scatter(E.pv_to_dayload, E.curt_unadj_pct.fillna(0), color=C['meas'], marker='s', zorder=3, label='export allowed')
if len(Z) >= 3:
    b, a = np.polyfit(Z.pv_to_dayload, Z.curt_unadj_pct, 1); xs = np.linspace(Z.pv_to_dayload.min(), Z.pv_to_dayload.max(), 10)
    r2 = np.corrcoef(Z.pv_to_dayload, Z.curt_unadj_pct)[0, 1] ** 2
    ax.plot(xs, a + b * xs, color=C['curt'], lw=1, ls='--', label=f'zero export fit, R²={r2:.2f}')
ax.set_xlabel('PV potential / daytime load (energy ratio)'); ax.set_ylabel('Curtailed energy (% of potential)')
ax.legend(fontsize=7, frameon=False, loc='lower right'); ax.set_ylim(bottom=-5)
fig.tight_layout(); fig.savefig('figs/fleet_fig2.png', dpi=300); fig.savefig('figs/fleet_fig2.pdf'); plt.close()
print('ok')
