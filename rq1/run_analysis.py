from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

BASE = Path(__file__).resolve().parent
raw = BASE.parent / 'data' / 'raw'
b = pd.read_csv(raw / '02_live_births_2010_2025.csv')
b.columns = ['birth_year', 'births']
e = pd.read_csv(raw / '06_students_enrolled_2010_2026.csv')
e.columns = ['school_year', 'preprimary', 'primary', 'secondary']
e['year'] = e.school_year.str[:4].astype(int)
assert not b.birth_year.duplicated().any() and not e.year.duplicated().any()
assert int(b.births.iloc[-1]) == 2870

INK, PRE, PRI, SEC = '#364357', '#A42C50', '#126A70', '#354FA2'
STAGE = {
    'preprimary': ('Pre-primary', PRE, 'o'),
    'primary': ('Primary', PRI, 's'),
    'secondary': ('Secondary', SEC, '^'),
}
COMMA = FuncFormatter(lambda v, _p: f'{v:,.0f}')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'axes.labelcolor': INK,
    'xtick.color': INK,
    'ytick.color': INK,
    'text.color': INK,
    'axes.titlecolor': INK,
    'axes.edgecolor': '#D0D5DD',
})

rows = []
fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
for j, (stage, lag) in enumerate([('preprimary', 3), ('primary', 6), ('secondary', 12)]):
    m = e.merge(b.assign(year=b.birth_year + lag), on='year').sort_values('year')
    m.to_csv(BASE / f'matched_{stage}.csv', index=False)
    for i, mode in enumerate(['levels', 'annual_changes']):
        q = m[['year', 'births', stage]].copy()
        if i:
            q[['births', stage]] = q[['births', stage]].diff()
            q = q.dropna()
        r = q.births.corr(q[stage])
        rows.append(dict(stage=stage, lag=lag, mode=mode, n=len(q), r=r))
        ax = axes[i, j]
        ax.scatter(q.births, q[stage])
        ax.set(
            title=f'{stage}: lead {lag}; {mode}\nn={len(q)}, r={r:.3f}',
            xlabel='Recorded live births',
            ylabel='Students' if not i else 'Annual student change',
        )
        ax.grid(alpha=.2)
fig.savefig(BASE / 'integrated_cohort_alignment.png', dpi=170)
plt.close(fig)
expected = {
    ('preprimary', 'levels'): (0.825, 13),
    ('primary', 'levels'): (0.466, 10),
    ('secondary', 'levels'): (0.833, 4),
    ('preprimary', 'annual_changes'): (0.768, 12),
    ('primary', 'annual_changes'): (0.638, 9),
    ('secondary', 'annual_changes'): (0.773, 3),
}
got = {(row['stage'], row['mode']): (round(row['r'], 3), row['n']) for row in rows}
assert got == expected, got
pd.DataFrame(rows).to_csv(BASE / 'recomputed_lag_diagnostics.csv', index=False)

fig, axes = plt.subplots(1, 2, figsize=(12.51, 4.46), layout='constrained', dpi=180)
ax = axes[0]
ax.plot(b.birth_year, b.births, color=INK, marker='o', lw=1.8, ms=4.5)
ax.set_title('Recorded live births', fontweight='bold', fontsize=13)
ax.set_xlabel('Calendar year')
ax.set_ylabel('Births')
ax.set_xlim(2009.4, 2026.2)
ax.set_ylim(0, 8600)
ax.set_xticks([2010, 2013, 2016, 2019, 2022, 2025])
ax.yaxis.set_major_locator(MultipleLocator(1000))
ax.yaxis.set_major_formatter(COMMA)
ax.annotate('2,870', (2025, 2870), textcoords='offset points', xytext=(6, 4), fontsize=9, color=INK)
ax.grid(color='#E6E8EC', lw=0.6)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = axes[1]
for key, (label, color, marker) in STAGE.items():
    ax.plot(e.year, e[key], color=color, marker=marker, lw=1.8, ms=4.5, label=label)
ax.set_title('Enrolment diverged by stage', fontweight='bold', fontsize=13)
ax.set_xlabel('School year')
ax.set_ylabel('Students')
ax.set_xlim(2009.4, 2025.6)
ax.set_ylim(0, 43000)
ax.set_xticks([2010, 2013, 2016, 2019, 2022, 2025])
ax.set_xticklabels(['2010/11', '2013/14', '2016/17', '2019/20', '2022/23', '2025/26'])
ax.yaxis.set_major_locator(MultipleLocator(5000))
ax.yaxis.set_major_formatter(COMMA)
ax.legend(loc='lower center', ncol=3, frameon=True, fontsize=9)
ax.grid(color='#E6E8EC', lw=0.6)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.savefig(BASE / '01_enrolment_by_stage.png')
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(12.61, 7.16), layout='constrained', dpi=180)
for j, (stage, lag) in enumerate([('preprimary', 3), ('primary', 6), ('secondary', 12)]):
    label, color, marker = STAGE[stage]
    m = e.merge(b.assign(year=b.birth_year + lag), on='year').sort_values('year')
    panels = [(m, 'levels'), (m[['births', stage]].diff().dropna(), 'annual_changes')]
    for i, (q, mode) in enumerate(panels):
        ax = axes[i, j]
        r = q.births.corr(q[stage])
        n = len(q)
        ax.scatter(q.births, q[stage], color=color, marker=marker, s=32, zorder=3)
        ax.set_title(f'{label} · {lag} years' if i == 0 else 'Annual changes', fontweight='bold', fontsize=12)
        ax.set_xlabel('Recorded births' if i == 0 else 'Change in births')
        ax.set_ylabel('Enrolled students' if i == 0 else 'Change in students')
        ax.xaxis.set_major_formatter(COMMA)
        ax.yaxis.set_major_formatter(COMMA)
        if i:
            ax.axhline(0, color='#C5CAD3', lw=0.7, zorder=1)
            ax.axvline(0, color='#C5CAD3', lw=0.7, zorder=1)
        ax.text(
            0.04, 0.96, f'r = {r:+.3f} · n = {n}',
            transform=ax.transAxes, va='top', ha='left', fontsize=9,
            bbox=dict(boxstyle='square,pad=0.3', facecolor='white', edgecolor='#E0E4EA', linewidth=0.6),
        )
        ax.grid(axis='y', color='#E6E8EC', lw=0.6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        assert (round(r, 3), n) == expected[(stage, mode)]
fig.savefig(BASE / '02_cohort_alignment.png')
plt.close(fig)

rows = []
for lag in range(1, 6):
    m = e.merge(b.assign(year=b.birth_year + lag), on='year').query('2015 <= year <= 2025')
    rows.append(dict(lag=lag, n=len(m), first_year=m.year.min(), last_year=m.year.max(), r=m.births.corr(m.preprimary)))
pd.DataFrame(rows).to_csv(BASE / 'recomputed_common_window.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
