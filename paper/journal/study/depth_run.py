"""Generate two depth caches independently of the target annotations."""
import time
import sys
from pathlib import Path
import numpy as np
import cv2

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root/'experiments/scale'))
from prepare import load_photo, names
from evaluate import write
from studio_models import estimate_depth

data, work, results = map(Path,sys.argv[1:])
cv2.setNumThreads(1)
times=[]
for mode in ('outdoor','indoor'):
    folder=work/mode
    folder.mkdir(parents=True, exist_ok=True)
    for i,name in enumerate(names(data)):
        image=load_photo(data,name)
        if not i:
            estimate_depth(image,mode)
        start=time.perf_counter()
        z=estimate_depth(image,mode)
        dt=time.perf_counter()-start
        assert np.isfinite(z).all() and z.min()>0
        np.save(folder/name,z)
        times.append(dict(case=name,model=mode,ms=1000*dt))
        if not i%30: print(mode,i,dt,flush=True)
write(results/'inference.csv',times)
