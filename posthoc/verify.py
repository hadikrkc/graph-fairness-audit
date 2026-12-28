"""Independent checks for the post hoc tables. Run after audit.py."""
from collections import defaultdict
from pathlib import Path
import csv, json, statistics as st
import numpy as np
from scipy.stats import t
base = Path(__file__).resolve().parent
def rows(f):
    path = (base.parent/'results/kaggle_v4'/f[7:] if f.startswith('inputs/') else base/f)
    with path.with_suffix('.csv').open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))
def key(row):
    return tuple(row[k] for k in ['cohort','protocol','method','recipe','seed','rule'])
def check(value,ref):
    assert abs(float(ref)-value)<1e-8,(value,ref)
op={key(r):r for r in rows('inputs/raw_results/credit_operating_points') if r['feasible']=='True'}
test=defaultdict(dict)
for r in rows('inputs/tables/TableS10_credit_group_error_rates'):
    if r['split']=='test':
        assert r['group'] not in test[key(r)]
        test[key(r)][r['group']]=r
derived={key(r):r for r in rows('derived/signed_test')}
assert len(test)==552 and set(op)==set(test)==set(derived)
ref=defaultdict(list)
means=defaultdict(list)
rng=np.random.default_rng(20261225)
fixed='fixed_0.5'
for k,g in test.items():
    a,b=g['0'],g['1']
    d=derived[k]
    dt=float(a['tpr_pct'])-float(b['tpr_pct'])
    df=float(a['fpr_pct'])-float(b['fpr_pct'])
    E=max(abs(dt),abs(df))
    for name,val in [('dtpr',dt),('dfpr',df),('dfnr',-dt),('gap',E)]:
        check(val,d[name])
    check(E,op[k]['eodds'])
    check(float(op[k]['bal_acc']),d['ba'])
    if k[-1]!=fixed: continue
    means[k[:4]].append((dt,df,E))
    # Alternate seed and vectorized joint draw to check the scale of Table S12.
    n=np.array([[int(a[f]),int(b[f])] for f in ('n_positive','n_negative')])
    num=np.array([int(a[f])+int(b[f]) for f in ('tp','fp')])
    p=num/n.sum(axis=1)
    draws=rng.binomial(n,p[:,None],size=(20000,2,2))/n
    dist=np.abs(draws[:,:,1]-draws[:,:,0]).max(axis=1)*100
    ref[k[:2]].append((E,dist.mean(),dist.var(ddof=1)/len(dist)))
s12=[]
for r in rows('derived/reference_summary'):
    panel=(r['cohort'],r['protocol'])
    vals=ref[panel]
    assert len(vals)==80
    check(st.mean(v[0] for v in vals),r['observed'])
    mu=st.mean(v[1] for v in vals)
    se=(2*sum(v[2] for v in vals))**.5/80
    assert abs(mu-float(r['reference']))<5*se
    s12.append(dict(panel=panel,original=float(r['reference']),alternate=mu,approximate_mcse_difference=se))
for r in rows('derived/signed_means'):
    if r['rule']==fixed:
        vals=means[key(dict(r,seed=''))[:4]]
        assert len(vals)==5
        for name,x in zip(['dtpr','dfpr','gap'],zip(*vals)):
            check(st.mean(x),r[name])
compared=0
for k,vs in means.items():
    if k[0]=='full_30000' and k[2]=='GCN':
        for seed in ['11','23','37','47','59']:
            assert float(derived[k+(seed,fixed)]['dtpr'])<0<float(derived[k[:2]+('GCN-SP',k[3],seed,fixed)]['dtpr'])
            compared+=1
assert compared==30
cutoffs=defaultdict(list)
for k,r in op.items():
    if k[0]=='full_30000' and k[-1]!='fixed_0.5':
        cutoffs[k[:4]].append(float(r['eodds'])-float(op[k[:-1]+(fixed,)]['eodds']))
assert len(cutoffs)==32 and sum(map(len,cutoffs.values()))==151
assert sum(st.mean(a)>0 for a in cutoffs.values())==27
assert min(map(len,cutoffs.values()))==3 and max(map(len,cutoffs.values()))==5
grid=defaultdict(dict)
for r in rows('inputs/raw_results/runs_grid'):
    grid[tuple(r[f] for f in ['dataset','space','family','k','seed'])][r['method']]=float(r['eodds'])
assert len(grid)==270
s14=[]
for r in rows('derived/shuffle_summary'):
    m=r['method']
    gains=defaultdict(list)
    for k,item in sorted(grid.items(),key=lambda i:(i[0][:3],int(i[0][3]),int(i[0][4]))):
        if k[0]==r['dataset'] and (r['recipes']=='27' or k[1]!='full'):
            gains[k[:4]].append(item['GCN']-item[m])
    assert len(gains)==int(r['recipes'])
    v=st.pvariance(map(st.mean,gains.values()))
    check(v,r['variance'])
    for name,scale in [('above',.2),('above_wide',.2+1/3)]:
        assert sum(st.mean(a)>st.stdev(a)*scale**.5*t.ppf(.975,4) for a in gains.values())==int(r[name])
    # Independent random permutations via sorting random uniforms.
    matrix=np.array(list(gains.values())).T
    ranks=np.argsort(rng.random((5000,*matrix.shape)),axis=2)
    shuffled=np.take_along_axis(matrix[None,:,:],ranks,axis=2)
    count=int((np.var(shuffled.mean(axis=1),axis=1)>=v-1e-12).sum())
    alt=(count+1)/5001
    old=(int(r['exceedances'])+1)/5001
    check(old,r['tail'])
    pooled=(alt+old)/2
    assert abs(old-alt)<5*(2*pooled*(1-pooled)/5000)**.5
    s14.append(dict(dataset=r['dataset'],method=m,recipes=int(r['recipes']),original=old,alternate=alt))
assert len(s14)==12
print(json.dumps(dict(status='passed',test_points=len(test),reversals=compared,
    cutoff_pairs=151,combinations_higher=27,combinations=32,alternate_seed=20261225,
    scope='Numerical replication checks only. Five Monte Carlo standard errors is a debugging tolerance, not a population test.',
    simulation=s12,shuffle=s14),indent=2))
