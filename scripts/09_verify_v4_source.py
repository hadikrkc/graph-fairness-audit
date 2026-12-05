import ast, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
import nbformat
source=Path(__file__).resolve().parents[1]/'notebooks/v4/Group14_Credit_Graph_Fairness_Audit_v4.ipynb'
n=json.loads(source.read_text());nbformat.validate(nbformat.from_dict(n))
functions={}
for c in n['cells']:
 if c['cell_type']=='code':
  for node in ast.parse(''.join(c['source'])).body:
   if isinstance(node,(ast.FunctionDef,ast.ClassDef)):functions[node.name]=node
scope={'np':np,'pd':pd,'pairwise_distances':pairwise_distances,'CFG':{'utility_tol':2.0}}
for name in ['knn','threshold_frontier','validation_operating_points','group_confusion']:
 exec(compile(ast.Module(body=[functions[name]],type_ignores=[]),'<v4 functions>','exec'),scope)
rng=np.random.default_rng(42);checks=[]
for case in range(40):
 y=np.tile([0,1,0,1],10);s=np.tile([0,0,1,1],10)
 p=rng.choice([.1,.2,.4,.5,.5,.8,.9],size=len(y))
 frame=scope['threshold_frontier'](y,s,p)
 for r in frame.itertuples():
  predicted=p>=r.threshold
  tp=predicted[y==1].mean();fp=predicted[y==0].mean()
  disparity=max(abs(predicted[(s==0)&(y==label)].mean()-predicted[(s==1)&(y==label)].mean()) for label in [0,1])
  assert abs(r.bal_acc-50*(1+tp-fp))<1e-10
  assert abs(r.eodds-100*disparity)<1e-10
 candidates={('A','r'):p,('B','r'):rng.random(len(y))}
 floor,chosen=scope['validation_operating_points'](y,s,candidates)
 for k,(threshold,maxba) in chosen.items():
  f=scope['threshold_frontier'](y,s,candidates[k]);feasible=f[f.bal_acc>=floor-1e-10].copy()
  if threshold is None:assert feasible.empty
  else:
   feasible['distance_from_half']=abs(feasible.threshold-.5)
   best=feasible.sort_values(['eodds','bal_acc','distance_from_half','threshold'],ascending=[True,False,True,False]).iloc[0]
   assert threshold==best.threshold
   counts=scope['group_confusion'](y,s,candidates[k],threshold)
   assert sum(r['n'] for r in counts)==len(y)
checks.append('40 tied-score cases: exact threshold metrics, floor/tie selection and confusion supports agree with brute force')
for count in [200,10001]:
 Z=rng.normal(size=(count,4)).astype(np.float32);Z[1:12]=Z[0]
 Q=np.vstack([Z[0],Z[13],rng.normal(size=4)]).astype(np.float32)
 distances,idx=scope['knn'](Z,Q,7,False)
 expected=np.argsort(pairwise_distances(Q,Z),axis=1,kind='stable')[:,:7]
 assert np.array_equal(idx,expected)
checks.append('Small and >10,000-reference KNN branches match stable full-sort neighbors, including exact ties')
print(json.dumps({'status':'passed','notebook_schema':'valid','checks':checks,'research_training_executed':False},indent=2))
