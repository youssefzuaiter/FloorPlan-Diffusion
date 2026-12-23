import json, numpy as np, collections
from math import comb
O='outputs/v2/long80k_e9de381/'
def wil(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/2/n)/d; h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return f"{100*p:.1f} % [{100*(c-h):.1f}, {100*(c+h):.1f}]"
L=lambda p:[json.loads(l) for l in open(p+'/layouts.jsonl')]
R=L(O+'eval_080000_sampled'); P=L('outputs/v2/pilot_8f10b10/eval432_sampled'); Q=L(O+'eval_060000_sampled')
a=np.array([r['accepted'] for r in R]); b=np.array([r['accepted'] for r in P]); c=np.array([r['accepted'] for r in Q]); n=len(a)
def mc(x,y):
    u,v=int((x&~y).sum()),int((~x&y).sum()); m=u+v; return u,v,min(1,2*sum(comb(m,i) for i in range(min(u,v)+1))/2**m)
print('80k accepted',wil(a.sum(),n),'| vs pilot (only80k, only pilot, McNemar p)',mc(a,b),'| vs 60k',mc(a,c))
N=np.array([r['n_target'] for r in R])
for lo,hi in ((1,3),(4,5),(6,8),(9,11),(12,40)):
    m=(N>=lo)&(N<=hi); print(f'  {lo}-{hi} rooms n={m.sum():3d}: 80k {100*a[m].mean():.0f} %  pilot {100*b[m].mean():.0f} %')
f=collections.Counter(); only=collections.Counter()
for r in R:
    w=[k for k,x in (('rooms',not r['rooms_exact']),('scale',not .9<=r['scale']<=1.1),('gap',r['gap_m2']>.05*r['target_area']),('overlap',r['overlap_m2']>.05*r['target_area']),('straighten',r['repair_change_m2']>.1*r['target_area']),('fit',not r['fits_like_real'])) if x]
    f.update(w); only.update(w if len(w)==1 else [])
print('  rejected',int((~a).sum()),'fails:',dict(f),'only:',dict(only))
