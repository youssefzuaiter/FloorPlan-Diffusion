import json, numpy as np, torch, cv2, csv
from src.v2.dataset import load_floors, symmetry
from src.v2.data import group_of
G=64; M=.4; nT=11
def ras(polys,types):
    P=[np.array(p,float) for p in polys if len(p)>2]; T=[t for p,t in zip(polys,types) if len(p)>2]; q=np.concatenate(P); c=(q.min(0)+q.max(0))/2; im=np.zeros((G*2,G*2),np.uint8)
    for p,t in zip(P,T): cv2.fillPoly(im,[np.round(((p-c)/(M/2)+G)*16).astype(np.int32)],t+1,cv2.LINE_8,4)
    return im
def feats(ims): # any-room at 20 cm, typed at 40 cm
    x=np.stack(ims); return torch.from_numpy((x>0).reshape(len(x),-1)), torch.from_numpy(np.stack([(x[:,::2,::2]==t+1) for t in range(nT)],1).reshape(len(x),-1))
def nn(A,B):
    B=B.float().to('mps'); sb=B.sum(1); out=[]
    for i in range(0,len(A),256):
        a=A[i:i+256].float().to('mps'); I=a@B.T; out.append((I/(a.sum(1)[:,None]+sb-I)).max(1)[0].cpu())
    return torch.cat(out).numpy().reshape(8,-1).max(0)
tr=[ras([r['corners'] for r in f['rooms']],[r['group'] for r in f['rooms']]) for f in load_floors(split='train')]; TA,TT=feats(tr)
va=load_floors(split='val'); from src.v2.data import GROUPS; gi={g:i for i,g in enumerate(GROUPS)}
def score(name,plans):
    A=[];
    for k in range(8): A+= [ras([symmetry(np.array(p,float),k) if len(p)>2 else p for p in ps],ts) for ps,ts in plans]
    a,t=feats(A); x,y=nn(a,TA),nn(t,TT); print(f"{name:22s} outline: median {np.median(x):.3f} p90 {np.percentile(x,90):.3f} max {x.max():.3f} >=.9 {100*np.mean(x>=.9):.1f} % | same rooms in same place: median {np.median(y):.3f} p90 {np.percentile(y,90):.3f} max {y.max():.3f} >=.9 {100*np.mean(y>=.9):.1f} %  >=.7 {100*np.mean(y>=.7):.1f} %",flush=True); return y
score('real validation homes',[([r['corners'] for r in f['rooms']],[r['group'] for r in f['rooms']]) for f in va])
for s in ('020000','040000','060000','080000'):
    R=[json.loads(l) for l in open(f'outputs/v2/long80k_e9de381/eval_{s}_sampled/layouts.jsonl')]; y=score(f'v2 step {s}',[(r['polygons_m'],[gi[g] for g in r['groups']]) for r in R])
N=np.array([r['n_target'] for r in R]); print('80k highest matches (rooms):',[(round(float(y[i]),2),int(N[i])) for i in np.argsort(-y)[:8]])
