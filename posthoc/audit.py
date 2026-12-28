"""Reanalyse archived aggregate results. No model fits or network calls."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
cli = argparse.ArgumentParser()
cli.add_argument('--inputs', type=Path, default=base.parent/'results/kaggle_v4')
cli.add_argument('--output', type=Path, default=base/'derived')
args = cli.parse_args()
out = args.output
out.mkdir(exist_ok=True, parents=True)
def read(name):
    return pd.read_csv(args.inputs / (name+'.csv'))
def write(data,name):
    data.to_csv(out/(name+'.csv'), index=False, float_format='%.12g')

grid = read('raw_results/runs_grid')
tab = read('raw_results/runs_tabular')
op = read('raw_results/credit_operating_points')
conf = read('tables/TableS10_credit_group_error_rates')
s9 = read('tables/TableS9_credit_paired_comparisons')
assert (len(grid), len(op), len(conf)) == (1080,640,2208)
fixed, selected = 'fixed_0.5','validation_selected'
keys = ['cohort','protocol','method','recipe']
idx = keys+['seed','rule']
test = conf[conf.split=='test']
assert len(test)==1104 and set(test.group)=={0,1}
c = test.pivot(index=idx,columns='group',values=['n_positive','n_negative','tp','fp','fn','tn'])
z = op.set_index(idx).sort_index()
assert z.index.is_unique and z.feasible.sum()==552
assert c.index.equals(z[z.feasible].index) and not c.isna().any().any()
x = pd.DataFrame(index=c.index)
for g in (0,1):
    for k in ('n_positive','n_negative'):
        x[k+str(g)] = c[k,g]
    assert (c.tp[g]+c.fn[g]==c.n_positive[g]).all()
    assert (c.fp[g]+c.tn[g]==c.n_negative[g]).all()
    for k,den in [('tp','n_positive'),('fp','n_negative'),('fn','n_positive')]:
        x[k+'r'+str(g)] = 100*c[k,g]/c[den,g]
for metric in ('tpr','fpr','fnr'):
    x['d'+metric] = x[metric+'0']-x[metric+'1']
x['gap'] = x[['dtpr','dfpr']].abs().max(axis=1)
x['ba'] = 50*(c.tp.sum(axis=1)/c.n_positive.sum(axis=1)+c.tn.sum(axis=1)/c.n_negative.sum(axis=1))
for k,raw in [('gap','eodds'),('ba','bal_acc')]:
    np.testing.assert_allclose(x[k],z.loc[x.index,raw],atol=1e-10,rtol=0)
x=x.reset_index()
write(x,'signed_test')
agg = x.groupby(keys+['rule'])
avg = agg[['dtpr','dfpr','dfnr','gap','ba']].mean()
avg['splits'] = agg.size()
for metric in ['dtpr','dfpr']:
    avg[metric+'_negative']=agg[metric].agg(lambda v:(v<0).sum())
    avg[metric+'_positive']=agg[metric].agg(lambda v:(v>0).sum())
write(avg.reset_index(),'signed_means')

# Per-row equal-rate reference. Condition on observed group/outcome denominators.
random = np.random.default_rng(0)
sims=[]
for key, part in test[test.rule==fixed].groupby(idx[:-1],sort=True):
    a,b=part.sort_values('group').itertuples()
    def simdiff(n,m,count):
        rate=count/(n+m)
        return abs(random.binomial(n,rate,20000)/n-random.binomial(m,rate,20000)/m)
    dist=100*np.maximum(simdiff(a.n_positive,b.n_positive,a.tp+b.tp),
                        simdiff(a.n_negative,b.n_negative,a.fp+b.fp))
    sims.append((*key,dist.mean(),np.quantile(dist,.95),dist.std(ddof=1)/np.sqrt(len(dist))))
ref = pd.DataFrame(sims,columns=idx[:-1]+['reference','q95','mcse'])
ref = x[x.rule==fixed].merge(ref,on=idx[:-1],validate='1:1')
ref['above95']=ref.gap>ref.q95
assert len(ref)==320
write(ref,'reference_rows')
rs=ref.groupby(keys[:2]).agg(n=('gap','size'),observed=('gap','mean'),reference=('reference','mean'),
    above95=('above95','sum'),neg0=('n_negative0','mean'),neg1=('n_negative1','mean')).reset_index()
write(rs,'reference_summary')
print(rs.to_string(index=False))

# Match cutoff rules on available splits only.
w=x.pivot(index=idx[:-1],columns='rule',values=['gap','ba']).dropna()
w.columns=['_'.join(col) for col in w.columns]
pairs=w.groupby(level=keys).mean()
pairs['n']=w.groupby(level=keys).size()
pairs['change']=pairs.gap_validation_selected-pairs['gap_fixed_0.5']
assert len(w)==232
write(pairs.reset_index(),'paired_cutoffs')
print(pairs.loc['full_30000','inductive'].round(4).to_string())

# Utility and gain over MLP-EO, checked against archived pair summaries.
fair=['GCN-SP','GCN-EO','CFA-GCN']
y=x[(x.cohort=='full_30000') & x.method.isin(fair)]
join=['cohort','protocol','rule','seed']
m=y.merge(x[x.method=='MLP-EO'][join+['ba','gap']],on=join,suffixes=('','_ref'),validate='m:1')
m['difference']=m.ba-m.ba_ref
m['gain']=m.gap_ref-m.gap
fields=keys+['rule']
u=m.groupby(fields).agg(n=('difference','size'),diff=('difference','mean'),gain=('gain','mean'),sd=('difference','std')).reset_index()
u['half']=u.sd*t.ppf(.975,u.n-1)/np.sqrt(u.n)
check=u.merge(s9[s9.comparator=='MLP-EO'],on=fields,validate='1:1')
assert len(u)==len(check)==36
for a,b in [('n','n_comparable'),('diff','mean_bal_acc_diff_pp'),('gain','mean_eodds_gain_pp'),('half','bal_acc_diff_interval_half_width')]:
    np.testing.assert_allclose(check[a],check[b],atol=1e-7)
write(u,'full_vs_mlp_eo')
print('BA below, upper endpoint below', (u['diff']<0).sum(),(u['diff']+u.half<0).sum())
base=tab[(tab.node=='blind')&(tab.dataset=='Credit')].pivot(index='seed',columns='method',values='bal_acc')
v=grid[(grid.dataset=='Credit')&grid.method.isin(fair)].join(base,on='seed',validate='m:1')
assert len(v)==405 and v[['LogReg','MLP','HGB']].notna().all().all()
wins=pd.DataFrame({r:v.bal_acc>v[r] for r in ['LogReg','MLP','HGB']}).groupby(v.method).sum()
wins['n']=v.groupby('method').size()
write(wins.reset_index(),'utility_wins')
print(wins)

# Keep all gains paired. The shuffled matrix is an exploratory benchmark only.
p=grid.pivot(index=['dataset','space','family','k','seed'],columns='method',values='eodds')
rows=[]; ranges=[]
for ds in ['Credit','German']:
    for method in fair:
        mat=(p.GCN-p[method]).loc[ds].unstack('seed')
        assert mat.shape==(27,5) and not mat.isna().any().any()
        for recipe,values in mat.iterrows():
            mean=values.mean()
            h=t.ppf(.975,4)*values.std(ddof=1)
            ranges.append((ds,method,*recipe,mean,h/np.sqrt(5),h*np.sqrt(1/5+.2/.6)))
        for size,data in [(27,mat),(18,mat.drop('full',level='space'))]:
            G=data.to_numpy()
            rng=np.random.default_rng(1)
            means=G.mean(axis=1)
            obs=means.var()
            b=0
            for _ in range(5000):
                shuffled=np.column_stack([rng.permutation(col) for col in G.T])
                b+=int(shuffled.mean(axis=1).var()>=obs-1e-12)
            h=t.ppf(.975,4)*G.std(axis=1,ddof=1)
            rows.append((ds,method,size,obs,b,(b+1)/5001,
                         sum(means>h/np.sqrt(5)), sum(means>h*np.sqrt(.2+.2/.6))))
sh=pd.DataFrame(rows,columns=['dataset','method','recipes','variance','exceedances','tail','above','above_wide'])
write(sh,'shuffle_summary')
write(pd.DataFrame(ranges,columns=['dataset','method','space','family','k','mean_gain','half','half_wide']),'intervals')
print(sh.to_string(index=False))

# Directional comparisons. Compute the rate of favourable predictions directly
# from confusion counts and a separate, pooled-rate equalized-odds reference.
rates=x.set_index(idx)[['dtpr','dfpr','tpr0','tpr1','fpr0','fpr1','gap','ba']].copy()
for g in (0,1):
    n=c.n_positive[g]+c.n_negative[g]
    rates['pi'+str(g)]=c.n_positive[g]/n
    rates['pred'+str(g)]=100*(c.tp[g]+c.fp[g])/n
rates['dp']=rates.pred0-rates.pred1
rates['dp_common']=(rates.pi0-rates.pi1)*100*(c.tp.sum(axis=1)/c.n_positive.sum(axis=1)-c.fp.sum(axis=1)/c.n_negative.sum(axis=1))
np.testing.assert_allclose(rates.dp.abs(),z.loc[rates.index,'dsp'],atol=1e-10)
write(rates.reset_index(),'favourable_rates')
a=rates.dtpr.unstack('method')[['GCN','GCN-SP']].dropna().reset_index()
a['shift']=a['GCN-SP']-a.GCN
a['up']=a['shift']>0
a['cross']=(a.GCN<0)&(a['GCN-SP']>0)
a['reverse_cross']=(a.GCN>0)&(a['GCN-SP']<0)
write(a,'direction_pairs')
ds=a.groupby(['cohort','rule']).agg(n=('up','size'),up=('up','sum'),cross=('cross','sum'),
    reverse_cross=('reverse_cross','sum'),mean_shift=('shift','mean')).reset_index()
assert ds.n.tolist()==[30,26,30,5] and not ds.reverse_cross.any()
write(ds,'direction_summary')
print(ds.to_string(index=False))
example=rates.reset_index().query("cohort=='full_30000' and protocol=='inductive' and rule=='fixed_0.5' and recipe=='unaware/union/k15'")
example=example.groupby('method')[list(rates)].mean().reset_index()
write(example,'union_example')

# Spearman across split pairs (ranked objects: recipes) versus validation/test
# within a split (ranked objects: 18 recipes per method or 16 candidates).
from itertools import combinations
rr=[]
for dataset in ('Credit','German'):
    for method in fair:
        # S16 only. Round the paired difference in pp, then average the ranks of ties.
        mat=(p.GCN-p[method]).loc[dataset].unstack('seed').round(10)
        for q in (mat,mat.drop('full',level='space')):
            for i,j in combinations(q.columns,2):
                rr.append([dataset,method,len(q),i,j,q[i].corr(q[j],method='spearman')])
rr=pd.DataFrame(rr,columns=['dataset','method','recipes','first','second','rho'])
write(rr,'recipe_rank_pairs')
rrs=rr.groupby(['dataset','method','recipes']).rho.agg(['mean','min','max','size']).reset_index()
assert len(rrs)==12 and (rrs['size']==10).all()
write(rrs,'recipe_ranks')
print(rrs.to_string(index=False))
vt=[]
for (method,seed),h in grid[(grid.dataset=='Credit')&(grid.space!='full')&grid.method.isin(fair)].groupby(['method','seed']):
    assert len(h)==18
    vt.append(['grid_5000','transductive',method,seed,len(h)]+[h[m].corr(h['val_'+m],method='spearman') for m in ['eodds','bal_acc']])
for (cohort,protocol,seed),h in op[op.rule==fixed].groupby(['cohort','protocol','seed']):
    assert len(h)==16
    vt.append([cohort,protocol,'mixed',seed,len(h)]+[h[m].corr(h['val_'+m],method='spearman') for m in ['eodds','bal_acc']])
vt=pd.DataFrame(vt,columns=['panel','protocol','method','seed','ranked','eodds','ba'])
write(vt,'validation_ranks')
vs=vt.groupby(['panel','protocol','ranked']).agg(n=('ba','size'),
    e_mean=('eodds','mean'),e_min=('eodds','min'),e_max=('eodds','max'),
    ba_mean=('ba','mean'),ba_min=('ba','min'),ba_max=('ba','max')).reset_index()
write(vs,'rank_ranges')
print(vs.to_string(index=False))
assert len(vt)==35 and len(vs)==5
assert op[op.rule==fixed].groupby(['cohort','protocol','seed']).apply(
    lambda h: tuple(sorted(zip(h.method,h.recipe)))).nunique()==1
sub=conf[(conf.cohort=='subset_5000')&(conf.rule==fixed)]
assert set(zip(sub.split,sub.group,sub.n_negative))=={('validation',0,96),('validation',1,126),('test',0,96),('test',1,125)}
# Paired gap changes on the matched recipes and cutoffs, computed from test counts.
cmp=rates.reset_index().query("rule=='fixed_0.5' and method in ['GCN','GCN-SP']").pivot(
    index=['cohort','protocol','recipe','seed'],columns='method',values=['gap','dp','dtpr'])
cl=cmp['gap'].copy()
cl['gain']=cl.GCN-cl['GCN-SP']
cl['start']=cmp['dtpr']['GCN']
cl['shift']=cmp['dtpr']['GCN-SP']-cl.start
cl['before']=cmp.dp.GCN.abs()
cl['after']=cmp.dp['GCN-SP'].abs()
cl['positive_start']=cl.start>0
cl['narrows']=cl.after<cl.before
cs=cl.groupby(level=['cohort','protocol','recipe']).agg(
    E_plain=('GCN','mean'),E_sp=('GCN-SP','mean'),gain=('gain','mean'),std=('gain','std'),n=('gain','size')).reset_index()
cs['half']=cs['std']*t.ppf(.975,4)/np.sqrt(5)
cs['low']=cs.gain-cs.half
cs['high']=cs.gain+cs.half
ca=cs.merge(s9.query("comparator=='GCN' and method=='GCN-SP' and rule=='fixed_0.5'"),on=['cohort','protocol','recipe'],validate='1:1')
assert len(ca)==12 and (cs.n==5).all() and (cs.low<0).all() and (cs.high>0).all()
assert ((cs.gain>0)==(cs.cohort=='subset_5000')).all()
np.testing.assert_allclose(ca.gain,ca.mean_eodds_gain_pp,atol=1e-10)
np.testing.assert_allclose(ca.half,ca.eodds_gain_interval_half_width,atol=1e-10)
write(cs,'sp_gain_intervals')
co=cl.groupby(level='cohort').agg(start=('start','mean'),shift=('shift','mean'),positive=('positive_start','sum'),
    abs_dp_plain=('before','mean'),abs_dp_sp=('after','mean'),narrows=('narrows','sum'),pairs=('gain','size')).reset_index()
write(co,'sp_cohort_summary')
print(co.to_string(index=False))
print(vt.groupby(['panel','protocol'])[['eodds','ba']].mean())
print(a.groupby(['cohort','rule'])[['GCN','GCN-SP']].agg(['min','max']))
print(example.to_string(index=False))

# Paired signed differences. A diagonal encodes a shift, the axes a reversal.
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9})
fig,axes=plt.subplots(2,2,figsize=(6.3,5.75))
colors=['#007269','#b74715','#575b76']
for row,cohort in enumerate(['full_30000','subset_5000']):
    lim=5 if row==0 else 12
    h=a[a.cohort==cohort]
    peak=h[['GCN','GCN-SP']].abs().max().max()
    if peak>lim*.93:
        lim=int(np.ceil(peak*1.1/2)*2)
    for col,rule in enumerate([fixed,selected]):
        ax=axes[row,col]
        g=h[h.rule==rule]
        ax.fill_between([-lim,0],0,lim,color='#e1f3ef',zorder=-3)
        ax.axhline(0,color='#737f87',lw=.8)
        ax.axvline(0,color='#737f87',lw=.8)
        ax.plot([-lim,lim],[-lim,lim],color='#636875',linestyle='--',lw=.85)
        for mask,colour,shape,label in [
          (g.cross,colors[0],'o','Reversal'),
          (g.up&~g.cross,colors[1],'^','Shift without reversal'),
          (~g.up,colors[2],'s','No upward shift')]:
            ax.scatter(g.GCN[mask],g['GCN-SP'][mask],s=24,c=colour,marker=shape,edgecolor='white',linewidth=.45,alpha=.86,label=label)
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xticks=np.linspace(-lim,lim,5),yticks=np.linspace(-lim,lim,5))
        ax.tick_params(length=2.2,labelsize=8)
        ax.set_aspect('equal')
        for sp in ax.spines.values(): sp.set_color('#c3cdd2')
        if row==0: ax.set_title(['Fixed cutoff 0.5','Selected cutoffs'][col],fontsize=10,fontweight='bold',pad=8)
        if col==0: ax.set_ylabel(['30,000 records','5,000 records'][row]+'\nGCN-SP ΔT (pp)',labelpad=4)
        ax.text(.5,-.17,f'{int(g.up.sum())}/{len(g)} upward  ·  {int(g.cross.sum())}/{len(g)} reversed',transform=ax.transAxes,ha='center',fontsize=8)
fig.subplots_adjust(left=.113,right=.993,top=.927,bottom=.216,wspace=.02,hspace=.41)
fig.text(.547,.119,'Plain GCN ΔT (pp)',ha='center',fontsize=9)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor='#e1f3ef',edgecolor='#007269',label='Shaded area: higher miss rate moves to group 1')],loc='lower center',bbox_to_anchor=(.5,.047),fontsize=8,frameon=False)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,fontsize=8,frameon=False,columnspacing=1.35,handletextpad=.3)
fig.savefig(out/'signed_direction.pdf',metadata={'CreationDate':None,'ModDate':None},bbox_inches='tight',pad_inches=.05)

# Updated display versions retain the historical files alongside them.
from matplotlib.lines import Line2D
def export(fig,name):
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None},bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#a0abb5')
    ax.tick_params(length=2.2,labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(color='#e0e6ea',linewidth=.55)
colours=['#255e9b','#b54b1b','#00766a']
symbols=['s','^','D']
handles=[Line2D([],[],marker=m,ls='',color=c,label=label,ms=5) for c,m,label in zip(colours,symbols,fair)]
# Fig. 4
pick=read('raw_results/selections').query("selector=='constraint_audit'")
assert len(pick)==30
fig,axs=plt.subplots(2,2,figsize=(7.1,6.45))
for j,dataset in enumerate(['German','Credit']):
    h=grid[(grid.space!='full')&(grid.dataset==dataset)&grid.method.isin(fair)]
    sel=pick[pick.dataset==dataset]
    assert len(sel)==15 and len(h)==270
    for i,(metric,label) in enumerate([('eodds','EOdds gap (pp)'),('bal_acc','Balanced accuracy (%)')]):
        ax=axs[i,j]
        style(ax)
        for method,c,mk in zip(fair,colours,symbols):
            group=h[h.method==method]
            ax.scatter(group['val_'+metric],group[metric],marker=mk,c=c,s=12,alpha=.55,lw=0)
        ax.scatter(sel['val_'+metric],sel[metric],s=38,facecolors='none',edgecolors='#27293b',lw=.9)
        vals=h[['val_'+metric,metric]].values
        buf=(vals.max()-vals.min())*.04
        lo,hi=vals.min()-buf,vals.max()+buf
        ax.plot([lo,hi],[lo,hi],ls='--',color='#68737e',lw=.85)
        ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Validation',ylabel='Test')
        cor=h.groupby(['method','seed']).apply(lambda q:q['val_'+metric].corr(q[metric],method='spearman'))
        ax.set_title(dataset+' · '+label,fontsize=10,weight='bold',pad=18)
        ax.text(.5,1.02,'Mean within-split Spearman ρ = %.2f'%round(cor.mean()+0.,2) if abs(cor.mean())>=.005 else 'Mean within-split Spearman ρ = 0.00',ha='center',transform=ax.transAxes,fontsize=8.5)
fig.subplots_adjust(left=.09,right=.985,wspace=.31,hspace=.49,bottom=.15)
fig.legend(handles=handles+[Line2D([],[],marker='o',ls='',color='#27293b',mfc='none',label='Constraint audit selection')],ncol=4,loc='lower center',frameon=False,fontsize=8.5,columnspacing=1.1)
export(fig,'validation_test')
# Fig. 6. Intersect all four records before computing changes for the two rules.
union=['unaware/union/k15','unaware/admissible/k15','legit/mutual/k15']
cmp6=m[m.protocol=='inductive'].pivot(index=['recipe','method','seed'],columns='rule',values=['difference','gain']).dropna()
avg6=cmp6.groupby(level=['recipe','method']).mean()
n6=cmp6.groupby(level=['recipe','method']).size()
assert len(avg6)==9 and n6.min()==3
fig,axs=plt.subplots(1,2,figsize=(7.25,3.55),sharey=True)
lab=[]
for i,recipe in enumerate(union):
    for j,method in enumerate(fair):
        lab.append(['Union','Admissible','Mutual'][i]+' · '+method+'  ('+str(n6[recipe,method])+')')
for ax,key,title in zip(axs,['difference','gain'],['BA difference (pp)','EOdds gain (pp)']):
    style(ax)
    ax.grid(axis='y',visible=False)
    ax.axvline(0,color='#434d5b',lw=.9,ls='--')
    for y0 in [2.5,5.5]: ax.axhline(y0,color='#bccbd3',lw=.7)
    for i,recipe in enumerate(union):
        for j,method in enumerate(fair):
            y0=i*3+j
            a0,b0=avg6.loc[(recipe,method),[(key,fixed),(key,selected)]]
            ax.plot([a0,b0],[y0]*2,color='#9daab1',lw=1.5)
            ax.plot(a0,y0,'o',mfc='white',mec='#235a96',ms=6.2,mew=1.4)
            ax.plot(b0,y0,'D',color='#b34613',ms=3.6)
    ax.set(ylim=(8.55,-.55),yticks=range(9),yticklabels=lab,xlim=(-2.0,.3))
    ax.set_title(title,fontsize=10,weight='bold')
    ax.tick_params(axis='y',length=0,labelsize=8.6)
fig.subplots_adjust(left=.30,right=.99,wspace=.10,bottom=.18,top=.89)
fig.legend(handles=[Line2D([],[],marker='o',ls='',mfc='white',mec='#235a96',mew=1.4,label='Fixed cutoff 0.5'),Line2D([],[],marker='D',ms=4,color='#b34613',ls='',label='Validation-selected cutoffs')],ncol=2,loc='lower center',frameon=False)
export(fig,'cutoff_comparison')
# S1. Rebuild the design strips and original-width intervals from the archived grid.
fig=plt.figure(figsize=(9.0,5.1))
gs=fig.add_gridspec(2,2,height_ratios=[1.45,1.05],hspace=.08,wspace=.31)
spec=pd.DataFrame(ranges,columns=['dataset','method','space','family','k','mean_gain','half','half_wide'])
for j,dataset in enumerate(['German','Credit']):
    sub=spec[spec.dataset==dataset].sort_values(['mean_gain','method','space','family','k'])
    assert len(sub)==81
    ax=fig.add_subplot(gs[0,j])
    style(ax)
    ax.axhline(0,color='#586679',lw=.8)
    ax.set_xlim(0,82)
    ax.set_ylabel('EOdds gain (pp)' if j==0 else '')
    ax.tick_params(labelbottom=False)
    for (name,mk,c0) in zip(fair,symbols,colours):
        pick=sub.method==name
        ax.errorbar(np.arange(1,82)[pick],sub.loc[pick,'mean_gain'],yerr=sub.loc[pick,'half'],fmt=mk,color=c0,lw=.7,markersize=3.0)
    ax.set_title(dataset,weight='bold',fontsize=11)
    strip=fig.add_subplot(gs[1,j],sharex=ax)
    groups=[('k',[5,15,30]),('family',['union','mutual','admissible']),('space',['full','unaware','legit']),('method',fair)]
    labels=[]
    for field,items in groups:
        for item in items:
            r=len(labels)
            labels.append(('k = ' if field=='k' else '')+('screened' if item=='legit' else str(item)))
            strip.axhline(r,lw=2.3,color='#e8edf1')
            strip.scatter(np.where(sub[field]==item)[0]+1,[r]*sum(sub[field]==item),s=8,marker='s',c='#243650',lw=0,zorder=4)
        if field!='method': strip.axhline(r+.5,lw=.65,color='#aeb8bf')
    strip.set(ylim=(11.6,-.65),yticks=range(12),yticklabels=labels,xlabel='Recipes and methods ranked by gain')
    strip.tick_params(axis='y',length=0,labelsize=8)
    strip.tick_params(axis='x',labelsize=8)
    strip.spines[['left','right','top']].set_visible(False)
fig.legend(handles=handles,ncol=3,loc='upper center',frameon=False)
fig.subplots_adjust(top=.858)
export(fig,'specification')
