"""Evaluate scale policies on PixelMan's 162 ReS directions and controlled support fixtures.

Run with PYTHONPATH=. and RELOCATION_MODELS set; see the results report.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from benchmark_support import fixtures
from placement import SurfaceChoice, placement_geometry
from relocate import render_move
from studio_models import clean_plate, estimate_depth, extract_mask


def anchor(mask):
    x, y, w, h = cv2.boundingRect(mask)
    return (x+w//2, y+h-1), w


def evaluate_case(name, image, mask, depth, plate, target, truth, cue, physical, preview):
    source, width = anchor(mask)
    _, target_width = anchor(truth)
    direct_z = float(depth[target[1], target[0]])
    rows = []
    edits = {}
    for method in ('fixed', 'cursor', 'studio', 'studio_one_tap', 'known_depth'):
        row = dict(case=name, method=method, asked=False, status='ok', source_width=width,
                   target_width=target_width, source_z=None, target_z=None, scale=None,
                   width_error_pct=None, visible_iou=None, visible_contact_error_px=None,
                   wrong_surface=None)
        if method == 'known_depth' and physical is None:
            row['status'] = 'no_measured_depth'
            rows.append(row)
            continue
        try:
            if method == 'fixed':
                zs, zt = direct_z, direct_z
            elif method == 'cursor':
                zs = placement_geometry(depth, mask, source)[1]
                zt = direct_z
            elif method == 'known_depth':
                zs, zt = physical
            else:
                try:
                    _, zs, zt, _ = placement_geometry(depth, mask, target)
                except SurfaceChoice:
                    row['asked'] = True
                    if method == 'studio':
                        raise
                    _, zs, zt, _ = placement_geometry(depth, mask, target, cue)
            edited, scale, _, visible, _ = render_move(image, mask, target, depth=depth,
                                        background=plate, contact_depths=(zs,zt))
            pred = (visible > .5).astype('uint8')
            ref = truth > 0
            iou = np.sum((pred>0) & ref) / np.sum((pred>0) | ref)
            contact = np.linalg.norm(np.subtract(anchor(pred)[0], target)) if pred.any() else None
            row.update(source_z=zs, target_z=zt, scale=scale,
                       width_error_pct=100*abs(width*scale/target_width-1),
                       visible_iou=iou, visible_contact_error_px=contact)
            if physical and method != 'fixed':
                row['wrong_surface'] = abs(zt/physical[1]-1) > .1
            if preview:
                edits[method] = edited
        except SurfaceChoice:
            row['status'] = 'cue_unresolved' if method == 'studio_one_tap' else 'needs_cue'
        except ValueError as exc:
            row['status'] = str(exc)
        rows.append(row)
    return rows, edits


def photo_cases(data, output, point_prompt=False):
    items = json.loads((data/'ReS_dataset.json').read_text())
    for i, name in enumerate(items):
        stem, direction = name.split('_')
        other = stem+'_'+str(3-int(direction))
        image = cv2.imread(str(data/(name+'.jpg')), cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        h,w = image.shape[:2]
        size = tuple(round(v*384/max(w,h)) for v in (w,h))
        image = cv2.resize(image,size,interpolation=cv2.INTER_AREA)
        def load_mask(stem):
            raw = cv2.imread(str(data/(stem+'_mask.png')),cv2.IMREAD_GRAYSCALE)
            return cv2.resize((raw>127).astype('uint8')*255,size,interpolation=cv2.INTER_NEAREST)
        mask, truth = load_mask(name), load_mask(other)
        target, _ = anchor(truth)
        radius = max(4,min(16,round(min(size)/64)))
        # A reproducible guess using only the drop point, without any target surface label.
        dx = 3*radius if target[0]+3*radius < size[0] else -3*radius
        cue = (max(0,target[0]+dx), min(size[1]-1,target[1]+2*radius))
        if point_prompt:
            # Reproducible source click at the most interior annotated pixel.
            distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            _, _, _, point = cv2.minMaxLoc(distance)
            try:
                mask, _ = extract_mask(image, point=point)
                if not mask.any() or mask.all():
                    raise ValueError("No distinct object mask")
            except ValueError as exc:
                yield [dict(case=name, method=method, asked=False, status='mask: '+str(exc),
                            source_width=None, target_width=anchor(truth)[1], source_z=None, target_z=None,
                            scale=None, width_error_pct=None, visible_iou=None, visible_contact_error_px=None,
                            wrong_surface=None) for method in ('fixed','cursor','studio','studio_one_tap','known_depth')]
                continue
        depth = estimate_depth(image,'outdoor')
        plate = clean_plate(image,mask)
        rows, edits = evaluate_case(name,image,mask,depth,plate,target,truth,cue,None,i<4)
        if edits:
            ref = cv2.resize(cv2.imread(str(data/(other+'.jpg')),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION),size)
            panels = [('source',image),('observed target',ref)]
            for method in ('fixed','cursor','studio_one_tap'):
                panels.append((method,edits.get(method,np.zeros_like(image))))
            tiles = []
            for label,pic in panels:
                tile = cv2.copyMakeBorder(pic,32,0,0,0,cv2.BORDER_CONSTANT)
                cv2.putText(tile,label,(6,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                tiles.append(tile)
            cv2.imwrite(str(output/(name+'.jpg')),np.hstack(tiles))
        yield rows
        if (i+1)%20 == 0:
            print(f'{i+1}/{len(items)} paired directions',flush=True)


def controlled_cases():
    for label,depth,target_z in fixtures():
        d = depth.copy()
        mask = np.zeros(d.shape,'uint8')
        mask[3:7,3:9] = 255
        d[7:11,2:10] = 9
        plate = np.full((*d.shape,3),85,'uint8')
        image = plate.copy()
        image[mask>0] = [30,130,230]
        target = (25,25)
        w, h = round(6*9/target_z), round(4*9/target_z)
        truth = np.zeros_like(mask)
        truth[26-h:26,25-w//2:25-w//2+w] = 255
        cue = (25,27) if target_z==3 else (37,27)
        rows,_ = evaluate_case(label,image,mask,d,plate,target,truth,cue,(9,target_z),False)
        yield rows


def write_cases(path, cases):
    with path.open('w',newline='') as handle:
        writer = None
        for rows in cases:
            if writer is None:
                writer = csv.DictWriter(handle,fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('res_directory',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--point-prompt', action='store_true',
                        help='Simulate the source gesture and run MobileSAM; write to a separate output directory.')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    with torch.inference_mode():
        write_cases(args.out/'controlled.csv',controlled_cases())
        write_cases(args.out/'photographic.csv',photo_cases(args.res_directory,args.out,args.point_prompt))
