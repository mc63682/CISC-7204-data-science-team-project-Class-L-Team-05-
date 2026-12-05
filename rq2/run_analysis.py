from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
BASE = Path(__file__).resolve().parent
RAW = BASE.parent / 'data' / 'raw'
exp = pd.read_csv(RAW / '05_public_expenditure_2002_2024.csv')
stu = pd.read_csv(RAW / '06_students_enrolled_2010_2026.csv')
exp.columns = ['year', 'expenditure_million']
stu.columns = ['school_year', 'pre_primary', 'primary', 'secondary']
stu['year'] = stu.school_year.str[:4].astype(int)
stu['total_students'] = stu[['pre_primary','primary','secondary']].sum(axis=1)
assert not exp.year.duplicated().any() and not stu.year.duplicated().any()
assert exp.expenditure_million.gt(0).all() and stu.total_students.gt(0).all()
df = exp.merge(stu, on='year', how='inner', validate='one_to_one').sort_values('year')
assert df.year.tolist() == list(range(2010,2025))
df['expenditure_per_student_proxy'] = df.expenditure_million*1_000_000/df.total_students
for c in ['expenditure_million','total_students','expenditure_per_student_proxy']:
    df[c+'_index'] = df[c]/df[c].iloc[0]*100
    df[c+'_yoy_pct'] = df[c].pct_change()*100
df.to_csv(BASE/'rq2_analysis.csv',index=False,encoding='utf-8-sig')
# Alternative alignment: calendar Y expenditure / school year (Y-1)/Y students.
alt=exp.merge(stu.assign(year=stu.year+1),on='year',validate='one_to_one')
alt['alternative_per_student_proxy']=alt.expenditure_million*1e6/alt.total_students
alt.to_csv(BASE/'rq2_alignment_sensitivity.csv',index=False,encoding='utf-8-sig')
print(df[['year','expenditure_million','total_students','expenditure_per_student_proxy']].to_string(index=False))

plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
axes[0,0].plot(exp.year,exp.expenditure_million,marker='o',color='#176B87')
axes[0,0].set(title='A  Public non-tertiary expenditure',ylabel='Source units: million (currency unverified)',xlabel='Calendar year')
for c,label,color in [('expenditure_million','Expenditure','#176B87'),('total_students','Students','#D47725')]:
    axes[0,1].plot(df.year,df[c+'_index'],label=label,color=color,marker='o')
axes[0,1].set(title='B  Comparable trends',ylabel='Index (2010 = 100)',xlabel='Calendar / school start year'); axes[0,1].legend()
axes[1,0].plot(df.year,df.expenditure_per_student_proxy,marker='o',color='#477744',label='Start-year alignment')
axes[1,0].plot(alt.year,alt.alternative_per_student_proxy,linestyle='--',color='#888888',label='End-year alignment')
axes[1,0].set(title='C  Expenditure divided by three-stage enrolment',ylabel='Source currency units per student (proxy)',xlabel='Calendar year'); axes[1,0].legend(fontsize=9)
for c,label in [('pre_primary','Pre-primary'),('primary','Primary'),('secondary','Secondary')]:
    axes[1,1].plot(stu.year,stu[c],marker='.',label=label)
axes[1,1].set(title='D  Enrolment composition',ylabel='Students',xlabel='School start year'); axes[1,1].legend(fontsize=9)
for ax in axes.flat: ax.grid(alpha=.2)
fig.suptitle('RQ2  Macao education expenditure and enrolment',fontsize=16)
fig.savefig(BASE/'rq2_dashboard.png',dpi=180)
fig.savefig(BASE/'rq2_dashboard.pdf')
plt.show()
