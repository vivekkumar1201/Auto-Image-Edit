"""Phase 6: on-device V2 pipeline tests that need no network weights (synthetic depth, saved estimator)."""
import json
from pathlib import Path

import numpy as np

from ondevice.cache import Cache, key
from ondevice.pipeline import ARTIFACT, Session, resize
from translation_v2.calibration import Calibrator
from translation_v2.estimator import Estimator

ROOT = Path(__file__).resolve().parent


class NoModels:
    device = "cpu"


def floor_session(tmp_path):
    s = Session(NoModels(), Cache(tmp_path))
    h, w = 288, 384
    v = np.arange(h)[:, None] * np.ones((1, w))
    s.depth = (1.6 * 300 / np.maximum(v - 100, 1)).astype(np.float32)  # level camera, horizon at row 100
    s.horizon = None
    mask = np.zeros((h, w), np.uint8); mask[150:180, 170:200] = 255
    s.use_mask(mask)
    return s


def test_artifact_round_trip_and_metadata():
    a = json.loads(ARTIFACT.read_text())
    est = Estimator.from_dict(a["estimator"])
    assert Estimator.from_dict(est.to_dict()).to_dict() == est.to_dict()
    cal = Calibrator.from_dict(a["calibrator"])
    assert cal.quantile(0.05) >= cal.quantile(0.2) > 0
    assert a["n_train"] == 162 and a["config_name"].startswith("c")


def test_drag_preview_is_deterministic_and_enlarges_toward_camera(tmp_path):
    s = floor_session(tmp_path)
    a, b = s.drag((185, 260)), s.drag((185, 260))
    assert a == b
    assert a["scale"] > 1.0 and a["interval80"][0] < a["scale"] < a["interval80"][1]
    assert s.drag((185, 130))["scale"] < 1.0


def test_cache_round_trip(tmp_path):
    c = Cache(tmp_path)
    img = np.zeros((4, 5, 3), np.uint8)
    k = key(img, "x")
    assert c.get("depth", k) is None
    c.put("depth", k, depth=np.ones((4, 5)))
    assert np.array_equal(c.get("depth", k)["depth"], np.ones((4, 5)))
    assert key(img, "x") != key(img, "y") and key(img, "x") != key(img + 1, "x")
    assert Cache(tmp_path, enabled=False).get("depth", k) is None


def test_resize_matches_training_frame():
    assert resize(np.zeros((1000, 750, 3), np.uint8)).shape == (384, 288, 3)
