"""Two candidate depths from an observed contact and continuation of a support plane."""
import math
from translation import Motion, Evidence, fit_strip
from scale_model import measure, anchor


def candidates(depth, mask, q, fraction=.5):
    p = anchor(mask)
    q = tuple(q)
    local = measure(depth, p, q)
    raw = Motion(p, q, local.source_z, local.target_z, 'patch')
    mid = tuple(x + fraction*(y-x) for x,y in zip(p,q))
    strips = [fit_strip(depth,mask,p,mid,side) for side in (-1,1)]
    if not Evidence(raw,*strips).reliable():
        return raw, raw
    # Inverse depth is affine along a straight image segment.
    inv = [1/s.start + (1/s.end-1/s.start)/fraction for s in strips]
    if min(inv)<=0 or max(inv)>1.12*min(inv):
        return raw, raw
    z0=math.sqrt(strips[0].start*strips[1].start)
    if abs(math.log(z0/local.source_z))>math.log(1.12):
        return raw, raw
    support=1/math.sqrt(inv[0]*inv[1])
    return (Motion(p,q,z0,local.target_z,'observed'),
            Motion(p,q,z0,support,'continued'))
