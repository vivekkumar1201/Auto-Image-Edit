"""Run from the repository root: PYTHONPATH=. python paper/single-photo/evaluate.py [second_photo.jpg]"""
import csv
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from benchmark_support import fixtures
from placement import placement_geometry, SurfaceChoice
from relocate import render_move, support_depth

OUT = Path(__file__).resolve().parent


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def disk(image, contact, radius):
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.circle(mask, (contact[0], contact[1]-radius), radius, 255, -1)
    result = image.copy()
    result[mask > 0] = (10, 100, 240)
    return result, mask


def ssim(a, b):
    a, b = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).astype(float) for i in (a, b)]
    def blur(i):
        return cv2.GaussianBlur(i, (11, 11), 1.5)[5:-5, 5:-5]
    x, y = blur(a), blur(b)
    va, vb, cov = blur(a*a)-x*x, blur(b*b)-y*y, blur(a*b)-x*y
    c1, c2 = 2.55**2, 7.65**2
    return float(np.mean(((2*x*y+c1)*(2*cov+c2))/((x*x+y*y+c1)*(va+vb+c2))))


def synthetic():
    plate = np.full((240, 480, 3), 60, np.uint8)
    rows = []
    for source in (2, 3, 4, 6, 8):
        source_contact = (90, 24+384//source)
        image, mask = disk(plate, source_contact, 48//source)
        for target in (2, 3, 4, 6, 8):
            if source == target:
                continue
            contact = (320, 24+384//target)
            truth, truth_mask = disk(plate, contact, 48//target)
            depth = np.where(np.indices(mask.shape)[1]<200, source, target)
            _, zs, zt, _ = placement_geometry(depth, mask, contact)
            conditions = {"fixed":dict(depth=depth, contact_depths=(target,target)),
                          "known_depth":dict(depth=depth, contact_depths=(zs,zt)),
                          "true_horizon":dict(horizon=24),
                          "lower_horizon":dict(horizon=34), "higher_horizon":dict(horizon=14)}
            for method, geometry in conditions.items():
                edited, _, *_ = render_move(image, mask, contact, background=plate, **geometry)
                # Same destination window across all methods for this pair.
                roi = np.s_[contact[1]-64:contact[1]+12, 286:355]
                a,b = edited[roi], truth[roi]
                pred,ref = a[:,:,2]>150, truth_mask[roi]>0
                span = np.ptp(np.where(pred)[1])
                rows.append(dict(source=source,target=target,method=method,
                    width_error=100*abs(span/(96/target)-1),
                    iou=(pred&ref).sum()/(pred|ref).sum(),ssim=ssim(a,b),
                    mse_rgb=np.mean((a.astype(float)-b)**2)))
    write_csv("disk-results.csv",rows)
    for method in conditions:
        subset=[r for r in rows if r['method']==method]
        means={k:np.mean([r[k] for r in subset]) for k in ('width_error','iou','ssim','mse_rgb')}
        print(method,means, 'pooled PSNR',10*np.log10(255**2/means['mse_rgb']))


def support_cases():
    rows=[]
    for label,depth,truth in fixtures():
        d=depth.copy()
        m=np.zeros(d.shape,np.uint8)
        m[3:7,3:8]=255
        d[7:11,2:9]=9
        for method in ('local','studio','studio_with_cue'):
            try:
                z=support_depth(d,m,25,25) if method=='local' else placement_geometry(d,m,(25,25))[2]
                value=float(100*abs(truth/z-1))
            except ValueError:
                value=None
                if method == 'studio_with_cue':
                    reference = (25,27) if truth==3 else (37,27)
                    chosen = placement_geometry(d,m,(25,25),reference)[2]
                    value=float(100*abs(truth/chosen-1))
            rows.append(dict(case=label,method=method,error_pct=value))
    print(rows)
    write_csv("support-results.csv", rows)


def photos(path):
    from studio import app
    client = app.test_client()
    records = []
    tiles=[]
    for photo, point, target in [(Path(app.static_folder)/'sample.jpg',[291,300],[156,443]),
                                 (path,[285,340],[48,350])]:
        with photo.open('rb') as handle:
            upload=client.post('/api/runs',data={'image':(handle,photo.name)})
        base='/api/runs/'+upload.json['id']
        record={"photo":photo.name,"point":point,"target":target}
        for stage, args in [('mask',dict(point=point)),('depth',dict(scene='outdoor')),
                            ('plate',{}),('place',dict(target=target,shadow=False))]:
            response=client.post(base+'/'+stage,json=args)
            assert response.status_code==200,response.data
            record[stage]=response.json
        strips=[]
        for name in ('source','mask','depth','plate','final'):
            data=client.get(base+'/files/'+name).data
            image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            strips.append(cv2.resize(image,(256,256),interpolation=cv2.INTER_AREA))
        tiles.append(np.hstack(strips))
        records.append(record)
    (OUT/'photo-results.json').write_text(json.dumps(records,indent=2))
    cv2.imwrite(str(OUT/'photographic-results.jpg'),np.vstack(tiles))
    print(records)


if __name__ == "__main__":
    synthetic()
    support_cases()
    if len(sys.argv)>1:
        photos(Path(sys.argv[1]))
