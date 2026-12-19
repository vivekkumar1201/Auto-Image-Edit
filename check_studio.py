"""Exercise real checkpoints and downloadable stage outputs with the gallery sample."""
import io
from pathlib import Path

import cv2
import numpy as np

from selection_review import suggest_box
from studio import app


def check():
    client = app.test_client()
    with Path(app.static_folder, "sample.jpg").open("rb") as photo:
        response = client.post("/api/runs", data={"image": (photo, "sample.jpg")})
    assert response.status_code == 200, response.data
    base = "/api/runs/" + response.json["id"]

    def process(stage, **args):
        response = client.post(base + "/" + stage, json=args)
        assert response.status_code == 200, response.data
        return response.json

    def load_png(name):
        response = client.get(base + "/files/" + name)
        assert response.status_code == 200
        image = cv2.imdecode(np.frombuffer(response.data, np.uint8), cv2.IMREAD_UNCHANGED)
        assert image.shape[:2] == (500, 500)
        return image

    original = load_png("source")
    assert not process("mask", box=[206, 151, 418, 396])["suggestBox"]
    mask = load_png("mask")
    assert 0.03 < np.mean(mask > 0) < 0.4
    assert np.array_equal(load_png("cutout")[:, :, 3], mask)
    for scene in ("indoor", "outdoor"):
        process("depth", scene=scene)
        meters = np.load(io.BytesIO(client.get(base+"/files/meters").data))
        assert meters.shape == mask.shape and np.all(np.isfinite(meters) & (meters > 0))
        assert load_png("depth").std() > 0
    process("plate")
    plate = load_png("plate")
    assert np.mean(np.abs(plate.astype(float)-original)[mask > 0]) > 5
    target = [156, 443]
    preview = process("preview", target=target)
    stats = process("place", target=target, shadow=True)
    assert 1.2 < stats["scale"] < 1.7 and stats["scale"] == preview["scale"]
    assert np.isclose(stats["sourceDepth"]/stats["targetDepth"], stats["scale"])
    for name in ("placement", "visibility", "shadow", "final"):
        assert np.any(load_png(name))
    assert np.any(load_png("final") != plate)
    calibrated = process("preview", target=target, rule="calibrated")
    applied = process("place", target=target, rule="calibrated")
    assert 0 < applied["scale"] == calibrated["scale"]
    assert applied["support"] == "Calibrated apparent width"
    assert np.any(load_png("final") != plate)
    assert client.post(base+"/place", json={"target": target, "rule": "invalid"}).status_code == 400
    k = [[450, 0, 250], [0, 450, 250], [0, 0, 1]]
    for rule in ("trajectory", "foreground", "surface"):
        preview = process("preview", target=target, rule=rule)
        result = process("place", target=target, rule=rule, intrinsics=k)
        assert result["scale"] == preview["scale"]
        motion = result["motion"]
        assert "cameraTranslation" not in preview["motion"]
        assert np.allclose(motion["path"][-1]["xy"], target)
        assert np.isclose(motion["cameraTranslation"][2], result["sourceDepth"]*motion["axialFraction"])
        assert np.isclose(motion["path"][-1]["scale"], result["scale"])
        assert load_png("final").any()
        if rule == "foreground":
            assert result["scale"] > 1
    edge_target = [156, 499]
    ambiguous = client.post(base+"/place", json={"target": edge_target})
    assert ambiguous.status_code == 422 and ambiguous.json["needsReference"]
    resolved = process("place", target=edge_target, reference=[156, 490])
    assert resolved["support"] == "Reference surface"
    assert client.post(base+"/place", json={"target": [-1, 50]}).status_code == 400
    selected = process("mask", point=[291, 300])
    assert selected["suggestBox"] == suggest_box(selected["confidence"])
    assert load_png("mask")[300, 291] == 255
    process("depth", scene="outdoor")
    process("plate")
    point_run = process("place", target=target)
    assert point_run["support"] == "Automatic support" and point_run["scale"] > 1
    print("Studio passed on both depth models. Sample scale:", stats["scale"])


if __name__ == "__main__":
    check()
