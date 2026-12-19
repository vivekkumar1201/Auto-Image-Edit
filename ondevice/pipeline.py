"""V2 single-photo session.

open(photo)  -> depth (ONNX, Core ML EP when available), MobileSAM image embedding (MPS when available) and the
                GeoCalib horizon (MPS when available); each cached by image content.
select(pt)   -> source mask from a click (decoder only; reuses the cached embedding).
drag(q)      -> V2 scale for drop point q: hypotheses + fusion + conformal interval. CPU only, no networks;
                this is the interactive preview path.

Geometry runs on the photo resized to long side 384, as in training (experiments/v2/data.load_photo).
"""
from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

from geometry.horizon import geocalib_line
from ondevice.backends import ort_providers, sync, torch_device
from ondevice.cache import Cache, key
from translation_v2.calibration import Calibrator, features
from translation_v2.estimator import Estimator
from translation_v2.hypotheses import generate

REPO = Path(__file__).resolve().parents[1]
ARTIFACT = REPO / "studio_assets" / "v2_estimator.json"
LONG_SIDE = 384


def resize(photo):
    h, w = photo.shape[:2]
    size = tuple(round(v * LONG_SIDE / max(w, h)) for v in (w, h))
    return cv2.resize(photo, size, interpolation=cv2.INTER_AREA)


class Models:
    """Lazily loaded networks on the chosen backends."""

    def __init__(self, torch_backend="auto", ort_backend="auto", depth_model=None, horizon=True):
        self.device = torch_device(torch_backend)
        self.providers = ort_providers(ort_backend)
        self.depth_model = depth_model
        self.use_horizon = horizon
        self._depth = self._sam = self._geocalib = None

    def depth_session(self):
        if self._depth is None:
            import onnxruntime as ort
            from studio_models import verified
            path = self.depth_model or verified("outdoor.onnx")
            opts = ort.SessionOptions(); opts.intra_op_num_threads = 4
            self._depth = ort.InferenceSession(str(path), opts, providers=self.providers)
        return self._depth

    def sam(self):
        if self._sam is None:
            from mobile_sam import SamPredictor, sam_model_registry
            from studio_models import verified
            model = sam_model_registry["vit_t"](checkpoint=str(verified("mobile_sam.pt"))).eval().to(self.device)
            self._sam = SamPredictor(model)
        return self._sam

    def geocalib(self):
        if self._geocalib is None:
            from geocalib import GeoCalib
            self._geocalib = GeoCalib(weights="pinhole").to(self.device)
        return self._geocalib


def run_depth(session, image_bgr):
    """Identical preprocessing to studio_models.estimate_depth, on a given session."""
    h, w = image_bgr.shape[:2]
    size = tuple(max(14, round(518 * axis / max(w, h) / 14) * 14) for axis in (w, h))
    rgb = cv2.resize(image_bgr[:, :, ::-1], size, interpolation=cv2.INTER_CUBIC) / 255.
    tensor = ((rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)
    raw = session.run(None, {session.get_inputs()[0].name: tensor[None].astype("float32")})[0]
    return cv2.resize(raw.squeeze(), (w, h), interpolation=cv2.INTER_LINEAR)


class Session:
    def __init__(self, models=None, cache=None, artifact=ARTIFACT):
        self.models = models or Models()
        self.cache = cache or Cache()
        a = json.loads(Path(artifact).read_text())
        self.estimator = Estimator.from_dict(a["estimator"])
        self.calibrator = Calibrator.from_dict(a["calibrator"])
        self.timings = {}

    def _timed(self, name, fn):
        t = time.perf_counter(); out = fn(); sync(self.models.device)
        self.timings[name] = time.perf_counter() - t
        return out

    def open(self, photo_bgr):
        self.image = resize(photo_bgr)
        img = self.image
        tag = Path(str(self.models.depth_model or "outdoor.onnx")).name
        k = key(img, tag)
        hit = self.cache.get("depth", k)
        self.depth = hit["depth"] if hit else self._timed("depth", lambda: run_depth(self.models.depth_session(), img))
        if not hit:
            self.cache.put("depth", k, depth=self.depth)
        self._embed(img)
        self.horizon = None
        if self.models.use_horizon:
            kh = key(img, "geocalib-pinhole")
            hz = self.cache.get("horizon", kh)
            if hz is None:
                lam, cov, _ = self._timed("horizon", lambda: geocalib_line(img[..., ::-1], self.models.geocalib(),
                                                                           self.models.device))
                self.cache.put("horizon", kh, lam=lam, cov=cov); hz = dict(lam=lam, cov=cov)
            self.horizon = (np.asarray(hz["lam"]), np.asarray(hz["cov"]))
        return self

    def _embed(self, img):
        import torch
        pred = self.models.sam()
        ke = key(img, "mobile_sam_vit_t")
        hit = self.cache.get("embedding", ke)
        if hit is None:
            self._timed("sam_encode", lambda: pred.set_image(img, image_format="BGR"))
            self.cache.put("embedding", ke, features=pred.features.float().cpu().numpy(),
                           original=np.array(pred.original_size), input=np.array(pred.input_size))
        else:
            pred.reset_image()
            pred.features = torch.from_numpy(hit["features"]).to(pred.device)
            pred.original_size, pred.input_size = tuple(hit["original"].tolist()), tuple(hit["input"].tolist())
            pred.is_image_set = True

    def select(self, point=None, box=None):
        from studio_models import decode_selection
        mask, score = self._timed("sam_decode", lambda: decode_selection(self.models.sam(), box=box, point=point))
        self.mask = mask
        return mask, score

    def use_mask(self, mask):
        self.mask = mask.astype(np.uint8)
        return self

    def drag(self, q, name="drag", seed=0):
        """seed: RANSAC seed (fixed by default so the preview is deterministic; None derives it from q).
        RANSAC is not fully stable across seeds: see docs/v2/PHASE6_ONDEVICE.md."""
        t = time.perf_counter()
        rng = np.random.default_rng(zlib.crc32(repr(tuple(int(v) for v in q)).encode()) if seed is None else seed)
        hyps, ctx = generate(self.depth, self.mask, q, rng=rng, horizon=self.horizon)
        est = self.estimator.predict(hyps, ctx)
        phi = features(est, hyps, ctx)
        lo, hi = self.calibrator.interval(est.log_scale, phi, 0.2)
        self.timings[name] = time.perf_counter() - t
        return dict(scale=float(np.exp(est.log_scale)), log_scale=est.log_scale,
                    interval80=(float(np.exp(lo[0])), float(np.exp(hi[0]))), cluster=est.members,
                    probability=est.probability, hypotheses=[(h.name, h.surface, float(np.exp(h.x))) for h in hyps])
