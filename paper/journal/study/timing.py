"""Sequential warm inference, no disk reads inside timed regions."""
import sys, time, math
from pathlib import Path
import cv2,torch,numpy as np
repo=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(repo/'experiments/scale'))
from evaluate import read_case,write
from prepare import load_photo,names
from studio_models import extract_mask,estimate_depth,clean_plate
from scale_model import anchor
from relocate import render_move
from support import candidates
data,cache,out=map(Path,sys.argv[1:])
torch.set_num_threads(4)
cv2.setNumThreads(1)
rows=[]
@torch.inference_mode()
def run(name):
    _,ann,stored,_,goal,_=read_case(data,cache,name,False)
    rgb=load_photo(data,name)
    q=anchor(goal)
    p=cv2.minMaxLoc(cv2.distanceTransform(ann,cv2.DIST_L2,5))[3]
    clock=time.perf_counter
    t=[clock()]
    mask,_=extract_mask(rgb,point=p)
    t.append(clock())
    z=estimate_depth(rgb,'outdoor')
    t.append(clock())
    plate=clean_plate(rgb,mask)
    t.append(clock())
    a,b=candidates(z,mask,q)
    t.append(clock())
    result=render_move(rgb,mask,q,depth=z,background=plate,
                       contact_depths=(a.source_z,.5*(a.target_z+b.target_z)))
    t.append(clock())
    assert np.array_equal(mask,stored)
    assert math.isclose(result[1],2/(1/a.scale+1/b.scale))
    return dict(case=name,**dict(zip(['mask','depth','fill','candidates','render'],1000*np.diff(t))),
                total=(t[-1]-t[0])*1000)
ids=names(data)
run(ids[0])
for name in ids[:10]: rows.append(run(name))
write(out/'timing.csv',rows)
