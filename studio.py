"""Single-user, local research studio. Run with python studio.py."""
import io
import json
import secrets
import time
from collections import OrderedDict
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
import torch
from flask import Flask, abort, jsonify, request, send_file
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

from placement import SurfaceChoice, placement_geometry
from relocate import render_move
from scale_model import anchor, measure
from selection_review import suggest_box
from translation import conditioned, continue_surface, estimate, solve
from studio_models import clean_plate, estimate_depth, extract_mask

WEIGHTS = json.loads(Path(__file__).with_name("scale_weights.json").read_text())
SCALE_WEIGHTS = WEIGHTS["combined"]
app = Flask(__name__, static_folder="studio_assets", static_url_path="/assets")
app.config["MAX_CONTENT_LENGTH"] = 16 << 20
torch.set_num_threads(4)
cv2.setNumThreads(2)
runs = OrderedDict()
lock = RLock()


@app.errorhandler(Exception)
def failure(error):
    if isinstance(error, SurfaceChoice):
        return jsonify(error=str(error), needsReference=True), 422
    if isinstance(error, HTTPException):
        return jsonify(error=error.description), error.code
    if isinstance(error, (ValueError, UnidentifiedImageError)):
        return jsonify(error=str(error)), 400
    app.logger.exception("Processing failed")
    return jsonify(error="Processing failed. Inspect the server log."), 500


@app.get("/")
def index():
    return app.send_static_file("studio.html")


@app.post("/api/runs")
def create():
    upload = request.files.get("image")
    if upload is None:
        abort(400, "Choose a photo")
    with Image.open(upload.stream) as photo:
        if photo.width * photo.height > 32_000_000:
            abort(400, "Choose a photo under 32 megapixels")
        photo = ImageOps.exif_transpose(photo)
        photo.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        image = cv2.cvtColor(np.asarray(photo.convert("RGB")), cv2.COLOR_RGB2BGR)
    if min(image.shape[:2]) < 16:
        abort(400, "Photo must be at least 16 pixels on each side")
    key = secrets.token_urlsafe(20)
    with lock:
        if len(runs) >= 4:
            runs.popitem(last=False)
        runs[key] = {"source": image}
    return jsonify(id=key, width=image.shape[1], height=image.shape[0])


def get_run(key):
    if key not in runs:
        abort(404, "This run expired. Reload the photo.")
    runs.move_to_end(key)
    return runs[key]


def coords(value, length, shape):
    if not isinstance(value, list) or len(value) != length or any(type(v) != int for v in value):
        abort(400, "Select valid image coordinates")
    if any(v < 0 or v >= shape[1-i%2] for i, v in enumerate(value)):
        abort(400, "Selection is outside the photo")
    return value


@app.post("/api/runs/<key>/<stage>")
def process(key, stage):
    args = request.get_json()
    if not isinstance(args, dict):
        abort(400, "Missing stage settings")
    with lock, torch.inference_mode():
        run = get_run(key)
        image = run["source"]
        started = time.monotonic()
        stats = {}
        if stage == "mask":
            if "point" in args:
                point = coords(args["point"], 2, image.shape)
                mask, score = extract_mask(image, point=point)
            else:
                box = coords(args.get("box"), 4, image.shape)
                if box[2] <= box[0] or box[3] <= box[1]:
                    abort(400, "Draw a box around the object")
                mask, score = extract_mask(image, box=box)
            if not mask.any() or mask.all():
                abort(400, "No distinct object found. Try a tighter selection.")
            run.clear()
            run.update(source=image, mask=mask, cutout=np.dstack([image, mask]))
            stats.update(confidence=score, suggestBox="point" in args and suggest_box(score))
            outputs = ["mask", "cutout"]
        elif stage == "depth":
            scene = args.get("scene")
            if scene not in ("indoor", "outdoor"):
                abort(400, "Select an indoor or outdoor model")
            depth = estimate_depth(image, scene)
            if not np.isfinite(depth).all() or depth.min() <= 0:
                abort(400, "Depth model produced invalid distances")
            low, high = np.percentile(depth, [2, 98])
            near = 1 - np.clip((depth-low)/max(high-low, 1e-6), 0, 1)
            run["depth"] = cv2.applyColorMap((near*255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            run["meters"] = depth
            outputs = ["depth"]
            stats.update(low=float(low), high=float(high))
        elif stage == "plate":
            if "mask" not in run:
                abort(409, "Segment the object first")
            run["plate"] = clean_plate(image, run["mask"])
            outputs = ["plate"]
        elif stage in ("preview", "place"):
            if not {"plate", "meters", "mask"} <= run.keys():
                abort(409, "Process the photo first")
            target = coords(args.get("target"), 2, image.shape)
            reference = coords(args["reference"], 2, image.shape) if args.get("reference") is not None else None
            depth, mask = run["meters"], run["mask"]
            rule = args.get("rule", "support")
            if rule in ("trajectory", "foreground", "surface"):
                evidence = estimate(depth, mask, target)
                solution = solve(evidence, image.shape[0], SCALE_WEIGHTS)
                if rule == "surface":
                    solution = continue_surface(depth, mask, evidence)
                if rule == "foreground":
                    solution = conditioned(solution, depth.shape, WEIGHTS["foreground_spread"])
                motion = solution.motion
                source, source_z = motion.source, motion.source_z
                target_z = solution.visibility_z
                scale, method = motion.scale, motion.mode
                stats["motion"] = solution.diagnostic(args.get("intrinsics"))
                stats["motion"]["effectiveTargetDepth"] = motion.target_z
            elif rule == "calibrated":
                source = anchor(mask)
                cues = measure(depth, source, target)
                source_z, target_z = cues.source_z, cues.target_z
                scale = cues.scale(SCALE_WEIGHTS)
                method = "Calibrated apparent width"
            elif rule == "support":
                source, source_z, target_z, method = placement_geometry(depth, mask, target, reference)
                scale = source_z / target_z
            else:
                abort(400, "Unknown placement rule")
            if stage == "preview":
                return jsonify(scale=scale, source=source, **stats)
            result, scale, footprint, visible, source = render_move(
                image, mask, target, depth=depth, background=run["plate"],
                contact_depths=(source_z, target_z), scale_override=scale)
            placement = run["plate"].copy()
            placement[footprint > 0.5] = (135, 235, 165)
            cv2.arrowedLine(placement, source, tuple(target), (245, 245, 245), 2)
            if "motion" in stats:
                for sample in stats["motion"]["path"][1:-1]:
                    xy = tuple(round(x) for x in sample["xy"])
                    cv2.circle(placement, xy, 4, (40, 170, 255), -1, cv2.LINE_AA)
            visibility = np.zeros_like(image)
            visibility[footprint > 0] = (82, 115, 240)
            visibility[visible > 0] = (135, 235, 165)
            shadow = np.zeros(mask.shape, np.float32)
            if args.get("shadow") and tuple(target) != source:
                _, _, w, h = cv2.boundingRect(mask)
                axes = (max(1, round(w*scale*0.32)), max(1, round(h*scale*0.025)))
                cv2.ellipse(shadow, tuple(target), axes, 0, 0, 360, 0.28, -1)
                shadow = cv2.GaussianBlur(shadow, (0, 0), max(1, axes[1]*0.7))
                shadow *= (1-visible) * ((depth >= 0.95*target_z) | (mask > 0))
                result = np.rint(result*(1-shadow[:, :, None])).astype(np.uint8)
            run.update(placement=placement, visibility=visibility, shadow=(255*shadow).astype(np.uint8), final=result)
            stats.update(scale=scale, sourceDepth=source_z, targetDepth=target_z, support=method)
            outputs = ["placement", "visibility", "shadow", "final"]
        else:
            abort(404)
        return jsonify(outputs=outputs, seconds=time.monotonic()-started, **stats)


@app.get("/api/runs/<key>/files/<name>")
def artifact(key, name):
    with lock:
        value = get_run(key).get(name)
        if value is None:
            abort(404)
        if name == "meters":
            stream = io.BytesIO()
            np.save(stream, value, allow_pickle=False)
            stream.seek(0)
            return send_file(stream, mimetype="application/octet-stream", download_name="depth-meters.npy",
                             as_attachment=True, max_age=0)
        ok, data = cv2.imencode(".png", value)
    if not ok:
        abort(500)
    return send_file(io.BytesIO(data.tobytes()), mimetype="image/png", download_name=name+".png", max_age=0)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=3000, threaded=True)
