"""Build portable source distributions from repository files using only Python."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import argparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JOURNAL = ROOT / "paper/journal"


def packages():
    # The project root contains a single TeX entry point for automatic detection.
    paper = {"main.tex": JOURNAL / "manuscript.tex"}
    for name in ("translation.png", "choice.png", "ray.png", "budget.png",
                 "checkpoints.png", "gallery.jpg", "prompt_examples.jpg"):
        paper["figures/" + name] = JOURNAL / "figures" / name
    yield "Object-Translation-Overleaf.zip", paper

    files = ["mac-studio.sh", "requirements.txt", "requirements-studio.txt",
             "studio.py", "studio_models.py", "selection_review.py", "placement.py",
             "relocate.py", "benchmark_device.py", "check_studio.py",
             "scale_model.py", "scale_weights.json", "translation.py",
             "studio_assets/sample.jpg", "studio_assets/studio.js",
             "studio_assets/studio.css", "studio_assets/studio.html",
             "test_placement.py", "test_relocate.py", "test_scale_model.py",
             "test_selection_review.py", "test_translation.py"]
    mac = {"Relocation-Studio-Mac/" + name: ROOT / name for name in files}
    mac["Relocation-Studio-Mac/START.md"] = HERE / "START.md"
    yield "Relocation-Studio-Translation-Mac.zip", mac


def build(check):
    for name, files in packages():
        target = HERE / name
        if not check:
            with ZipFile(target, "w") as archive:
                for key, path in sorted(files.items()):
                    archive.writestr(ZipInfo(key), path.read_bytes(), compress_type=ZIP_DEFLATED)
        with ZipFile(target) as archive:
            if sorted(archive.namelist()) != sorted(files):
                raise ValueError(f"Unexpected entries in {name}")
            for key, path in files.items():
                if archive.read(key) != path.read_bytes():
                    raise ValueError(f"{name} differs from {path}")
        print(f"Verified {name} against {len(files)} source files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify without writing")
    build(parser.parse_args().check)
