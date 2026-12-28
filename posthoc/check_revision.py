"""Cross-check the review tables using archived percentages, explicit matches and average ranks."""
from pathlib import Path
import csv
from collections import defaultdict
from statistics import mean, correlation
from scipy.stats import rankdata
import pandas as pd

base = Path(__file__).resolve().parent
inputs = base.parent / 'results/kaggle_v4'
supp = (base/'S15_S17_rows.tex').read_text()
def derived(name):
    with (base/'derived'/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def row(*items):
    line = ' & '.join(map(str,items)) + r'\\'
    assert [' '.join(x.split()) for x in supp.splitlines()].count(line)==1, line
def rho(x,y):
    return correlation(rankdata(x),rankdata(y))
def same(a,b):
    assert abs(float(a)-float(b))<1e-9, (a,b)

pairs=defaultdict(dict)
with (inputs/'tables/TableS10_credit_group_error_rates.csv').open() as f:
    for r in csv.DictReader(f):
        if r['split']!='test' or r['method'] not in ('GCN','GCN-SP'): continue
        key=tuple(r[k] for k in ('cohort','rule','protocol','recipe','seed'))
        pairs[key][r['method'],r['group']]=float(r['tpr_pct'])
changes=defaultdict(list)
for key,t in pairs.items():
    if len(t)==4:
        x,y=(t[m,'0']-t[m,'1'] for m in ['GCN','GCN-SP'])
        changes[key[:2]].append((x,y))
assert sum(map(len,changes.values()))==91
for (panel,rule),xy in changes.items():
    assert not any(x>0>y for x,y in xy)
    row(f"{int(panel.split('_')[1]):,}",'Selected' if rule.startswith('val') else 'Fixed 0.5',
        len(xy),sum(x<y for x,y in xy),sum(x<0<y for x,y in xy),'$%+.2f$'%mean(y-x for x,y in xy))
u={r['method']:r for r in derived('union_example')}
for m,expected in [('GCN',[-2.66,-1.40,76.14,77.64]),('GCN-SP',[.41,-1.34,75.97,74.36])]:
    assert [round(float(u[m][k]),2) for k in ['dp','dp_common','tpr0','tpr1']]==expected
cost=derived('full_vs_mlp_eo')
assert len(cost)==36 and sum(float(r['diff'])<0 for r in cost)==35

# S16 only. Round differences in percentage points before assigning average ranks.
raw=inputs/'raw_results'
grid=pd.read_csv(raw/'runs_grid.csv').to_dict('records')
op=pd.read_csv(raw/'credit_operating_points.csv').to_dict('records')
scores={(r['dataset'],r['method'],r['seed'],r['space'],r['family'],r['k']):r['eodds'] for r in grid}
recipes=sorted({key[3:] for key in scores})
rs=defaultdict(list)
for r in derived('recipe_rank_pairs'):
    d,m,n=r['dataset'],r['method'],int(r['recipes'])
    def gains(seed):
        return [round(scores[d,'GCN',seed,*q]-scores[d,m,seed,*q],10) for q in recipes if n==27 or q[0]!='full']
    a,b=map(gains,[int(r['first']),int(r['second'])])
    assert len(a)==len(b)==n
    value=rho(a,b)
    same(value,r['rho'])
    rs[d,m,n].append(value)
assert len(rs)==12 and all(len(v)==10 for v in rs.values())
for d,m,n in rs:
    if n==27: row(d,m,*['$%+.2f$'%mean(rs[d,m,k]) for k in (27,18)])

vt=defaultdict(list)
for r in derived('validation_ranks'):
    seed,proto=int(r['seed']),r['protocol']
    if r['panel']=='grid_5000':
        h=[q for q in grid if q['seed']==seed and q['dataset']=='Credit' and q['method']==r['method'] and q['space']!='full']
    else:
        h=[q for q in op if q['seed']==seed and q['cohort']==r['panel'] and q['protocol']==proto and q['rule']=='fixed_0.5']
    assert len(h)==int(r['ranked'])
    vals=[rho([q[k] for q in h],[q['val_'+k] for q in h]) for k in ['eodds','bal_acc']]
    same(vals[0],r['eodds'])
    same(vals[1],r['ba'])
    vt[r['panel'],proto,len(h)].append(vals)
assert len(vt)==5 and sum(map(len,vt.values()))==35
for (panel,proto,n),values in vt.items():
    def stat(seq):
        return '$%.2f\\ [%.2f,%.2f]$'%(mean(seq),min(seq),max(seq))
    row(f"{int(panel.split('_')[1]):,}",proto.title(),n,len(values),*map(stat,zip(*values)))

full='full_30000'
subset='subset_5000'
for key,expected in [(full,(-1.67,3.51,0)),(subset,(-4.68,3.22,5))]:
    xy=changes[key,'fixed_0.5']
    assert (round(mean(a for a,b in xy),2),round(mean(b-a for a,b in xy),2),sum(a>0 for a,b in xy))==expected
    sub=[r for r in derived('sp_gain_intervals') if r['cohort']==key]
    assert len(sub)==6 and all(float(r['low'])<0<float(r['high']) for r in sub)
    for r in sub:
        assert (float(r['gain'])>0)==(key==subset)
        fitted=[q for q in op if q['cohort']==key and q['rule']=='fixed_0.5' and q['recipe']==r['recipe'] and q['protocol']==r['protocol']]
        bymethod={(q['method'],q['seed']):q['eodds'] for q in fitted}
        diff=[bymethod['GCN',i]-bymethod['GCN-SP',i] for i in (11,23,37,47,59)]
        from statistics import stdev
        same(mean(diff),r['gain'])
        same(stdev(diff)*2.7764451051977987/5**.5,r['half'])
    for method in ('GCN','GCN-SP'):
        sample=[q for q in op if q['cohort']==key and q['rule']=='fixed_0.5' and q['method']==method]
        co,=[r for r in derived('sp_cohort_summary') if r['cohort']==key]
        same(mean(q['dsp'] for q in sample),co['abs_dp_plain' if method=='GCN' else 'abs_dp_sp'])
    assert float(co['abs_dp_plain'])>float(co['abs_dp_sp'])
print('Verified S15–S17, 91 paired directions, 120 split-pair and 35 validation/test correlations, all 12 SP intervals, union example and 35/36 BA count.')
