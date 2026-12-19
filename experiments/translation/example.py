"""Export the real studio's example trajectories from one point and one destination."""

import argparse
import json
from pathlib import Path

from studio import app


def example(output):
    output.mkdir(exist_ok=True, parents=True)
    client = app.test_client()
    with Path(app.static_folder, "sample.jpg").open("rb") as source:
        key = client.post("/api/runs", data={"image": (source, "sample.jpg")}).json["id"]
    base = "/api/runs/" + key + "/"

    def process(stage, **kwargs):
        r = client.post(base + stage, json=kwargs)
        assert r.status_code == 200, r.data
        return r.json

    process("mask", point=[291, 300])
    process("depth", scene="outdoor")
    process("plate")
    for stage in ("source", "mask", "depth", "plate"):
        (output / (stage + ".png")).write_bytes(client.get(base + "files/" + stage).data)
    report = {}
    for rule in ("calibrated", "trajectory", "surface", "foreground"):
        result = process("place", target=[156, 443], rule=rule)
        result.pop("seconds")
        report[rule] = result
        for stage in ("placement", "final"):
            (output / (rule + "_" + stage + ".png")).write_bytes(
                client.get(base + "files/" + stage).data
            )
    (output / "motions.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    example(parser.parse_args().output)
