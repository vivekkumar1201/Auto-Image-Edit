"""Time the local studio's actual point-to-destination flow on its bundled photo."""
import io
import json
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path


def block_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError(f"Local benchmark encountered network access: {event}")


def benchmark():
    import cv2
    import numpy as np
    from studio import app

    client = app.test_client()
    sample = Path(app.static_folder, "sample.jpg").read_bytes()
    records = []
    for state in ("first_edit", "models_cached"):
        started = time.perf_counter()
        response = client.post("/api/runs", data={"image": (io.BytesIO(sample), "sample.jpg")})
        if response.status_code != 200:
            raise RuntimeError(response.get_data(as_text=True))
        base = "/api/runs/" + response.json["id"]
        times = {}
        steps = (("mask", {"point": [291, 300]}), ("depth", {"scene": "outdoor"}),
                 ("plate", {}), ("place", {"target": [156, 443]}))
        for stage, inputs in steps:
            response = client.post(base + "/" + stage, json=inputs)
            if response.status_code != 200:
                raise RuntimeError(f"{stage}: {response.get_data(as_text=True)}")
            times[stage] = round(response.json["seconds"], 3)
        placement = response.json
        final = client.get(base + "/files/final")
        elapsed = time.perf_counter() - started
        if final.status_code != 200:
            raise RuntimeError("Could not export the edited image")
        pixels = cv2.imdecode(np.frombuffer(final.data, np.uint8), cv2.IMREAD_COLOR)
        if pixels is None or pixels.shape != (500, 500, 3) or not 1.2 < placement["scale"] < 1.7:
            raise RuntimeError("Unexpected sample edit or scale")
        records.append(dict(run=state, stage_seconds=times, edit_seconds=round(elapsed, 3),
                            scale=placement["scale"], support=placement["support"]))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = dict(system=platform.platform(), architecture=platform.machine(), backend="CPU",
                  sample="500x500 gallery dog", runs=records,
                  process_peak_rss_mib=round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1))
    directory = Path(tempfile.mkdtemp(prefix="device-results-", dir=Path.cwd()))
    (directory / "final.png").write_bytes(final.data)
    summary = json.dumps(report, indent=2)
    (directory / "report.json").write_text(summary + "\n")
    print(summary)
    print(f"Saved report and edited image to {directory}")


if __name__ == "__main__":
    sys.addaudithook(block_network)
    benchmark()
