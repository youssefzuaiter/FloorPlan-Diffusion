import csv, json, numpy as np
from shapely.geometry import Polygon
from src.data.svg_parser import Floor, Room, rasterize
from src.utils.topology import find_rooms
z=np.load('outputs/v2/v1_eval493/eval_arrays.npz'); idx=[r for r in csv.DictReader(open('data/processed/cubicasa5k/index.csv')) if r['split']=='val']
print('v1 order matches index:',np.allclose(z['asked_area'],[float(r['area_m2']) for r in idx],rtol=1e-3) and (z['asked_rooms']==[int(r['room_count']) for r in idx]).all())
pos={(r['plan'],r['floor']):i for i,r in enumerate(idx)}
R=[json.loads(l) for l in open('outputs/v2/long80k_e9de381/eval_080000_sampled/layouts.jsonl')]; J=np.array([pos[r['plan'],r['floor']] for r in R])
def read(polys):
    rooms=tuple(Room('x',np.array(p,float)*100) for p in polys if len(p)>2 and Polygon(p).area>.05)
    g=find_rooms(rasterize(Floor('f',rooms,(),()))); return sum(x.area_m2 for x in g),len(g)
def line(n,a,k,A,K):
    e=np.abs(a-A)/A; print(f'{n:34s} area error median {100*np.median(e):5.1f} %  within 10 % {100*np.mean(e<=.1):5.1f} %  rooms exact {100*np.mean(k==K):5.1f} %  within 1 {100*np.mean(np.abs(k-K)<=1):5.1f} %  corr rooms {np.corrcoef(k,K)[0,1]:.2f}')
A1,K1=z['asked_area'][J],z['asked_rooms'][J]; print('same homes:',len(J)); line('v1 (one draw)',z['area'][J],z['rooms'][J],A1,K1)
A2=np.array([r['target_area'] for r in R]); K2=np.array([r['n_target'] for r in R])
for n,k in (('v2 raw, before repair+scaling','raw_polygons_m'),('v2 final plan','polygons_m')):
    x=np.array([read(r[k]) for r in R]); line(n,x[:,0],x[:,1],A2,K2)
