import json, numpy as np, cv2
from src.v2.data import GROUPS; from src.v2.dataset import load_floors
hx=lambda h:tuple(int(h[i:i+2],16) for i in (5,3,1))
C=dict(zip(GROUPS,map(hx,['#c9c9c9','#f4c26b','#7fb3e6','#f08a6c','#f7de8b','#6fd0c5','#d9c7ee','#b59ddb','#b8a38a','#93a86b','#8d99a6'])))
rows=[json.loads(l) for l in open('outputs/v2/long80k_e9de381/eval_080000_sampled/layouts.jsonl')]
real={(f['plan'],f['floor']):f for f in load_floors(split='val')}
idx=np.random.default_rng(0).choice(len(rows),12,replace=False)   # random, not hand-picked
W,H=300,330; img=np.full((H*4+40,W*6,3),255,np.uint8)
def draw(c,r,polys,groups,title,col):
    P=[np.array(p) for p in polys if len(p)>2]; G=[g for p,g in zip(polys,groups) if len(p)>2]; allp=np.concatenate(P); lo,hi=allp.min(0),allp.max(0); s=min(260/(hi-lo).max(),40)
    for p,g in zip(P,G):
        q=np.round(((p-(lo+hi)/2)*s+[c*W+W/2,r*H+H/2+15])).astype(np.int32); cv2.fillPoly(img,[q],C[g],cv2.LINE_AA); cv2.polylines(img,[q],True,(30,30,30),2,cv2.LINE_AA)
    cv2.putText(img,title,(c*W+8,r*H+20),cv2.FONT_HERSHEY_SIMPLEX,.48,col,1,cv2.LINE_AA)
for k,i in enumerate(idx):
    r=rows[i]; f=real[(r['plan'],r['floor'])]; y,x=divmod(k,3)
    draw(2*x,y,[z['corners'] for z in f['rooms']],[GROUPS[z['group']] for z in f['rooms']],f"REAL {r['target_area']:.0f} m2, {r['n_target']} rooms",(90,90,90))
    draw(2*x+1,y,r['polygons_m'],r['groups'],f"v2 {'ACCEPTED' if r['accepted'] else 'rejected'} overlap {100*r['overlap_m2']/r['target_area']:.0f}% gap {100*r['gap_m2']/r['target_area']:.0f}%",(55,127,26) if r['accepted'] else (24,35,180))
x=10
for g in GROUPS: cv2.rectangle(img,(x,H*4+12),(x+16,H*4+28),C[g],-1); cv2.putText(img,g,(x+21,H*4+26),cv2.FONT_HERSHEY_SIMPLEX,.48,(30,30,30),1,cv2.LINE_AA); x+=145
cv2.imwrite('outputs/v2/long80k_e9de381/gallery_random12.png',img)
