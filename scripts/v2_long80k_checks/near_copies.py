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
from src.v2.sample import RoomProgramSampler
trF=load_floors(split='train'); key=[f['plan']+'/'+f['floor'] for f in trF]; TTd=TT.float().to('mps'); st=TTd.sum(1)
def best(plans):
    B=np.zeros(len(plans)); W=np.zeros(len(plans),int)
    for k in range(8):
        a=feats([ras([symmetry(np.array(p,float),k) if len(p)>2 else p for p in ps],ts) for ps,ts in plans])[1].float().to('mps'); I=a@TTd.T; v,w=(I/(a.sum(1)[:,None]+st-I)).max(1); v,w=v.cpu().numpy(),w.cpu().numpy(); u=v>B; B[u]=v[u]; W[u]=w[u]
    return B,W
sm=RoomProgramSampler(trF,seed=0); donor=[sm.sample(f['area_m2'],len(f['rooms']))['donor'] for f in va]
N=np.array([len(f['rooms']) for f in va]); big=N>=5
B,W=best([([r['corners'] for r in f['rooms']],[r['group'] for r in f['rooms']]) for f in va]); print(f"real val homes, 5+ rooms (n={big.sum()}): >=.9 {(B[big]>=.9).sum()}  >=.8 {(B[big]>=.8).sum()}")
for s in ('020000','040000','060000','080000'):
    R=[json.loads(l) for l in open(f'outputs/v2/long80k_e9de381/eval_{s}_sampled/layouts.jsonl')]; B,W=best([(r['polygons_m'],[gi[g] for g in r['groups']]) for r in R])
    d=np.array([key[w]==x for w,x in zip(W,donor)]); print(f"v2 {s}, 5+ rooms: >=.9 {(B[big]>=.9).sum()}  >=.8 {(B[big]>=.8).sum()} | of those >=.8, nearest home = the one whose room list was borrowed: {(d&big&(B>=.8)).sum()} | nearest is donor overall {100*d[big].mean():.0f} %")
