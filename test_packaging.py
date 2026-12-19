"""Defect 1 guard: the Mac distribution must contain every local module the studio imports."""
import ast
import importlib.util
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def local_closure(entry):
    seen, todo = set(), [entry]
    while todo:
        name = todo.pop()
        if name in seen or not (ROOT / name).exists():
            continue
        seen.add(name)
        tree = ast.parse((ROOT / name).read_text())
        for node in ast.walk(tree):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                   [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level else []
            for m in mods:
                parts = m.split(".")
                for i in range(1, len(parts) + 1):  # packages: every __init__ on the way, then the module
                    base = "/".join(parts[:i])
                    for path in (base + ".py", base + "/__init__.py"):
                        if (ROOT / path).exists():
                            todo.append(path)
    return seen


def packaged():
    spec = importlib.util.spec_from_file_location("package", ROOT / "downloads/package.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files = dict(module.packages())["Relocation-Studio-Translation-Mac.zip"]
    return {k.split("/", 1)[1] for k in files}


class Packaging(unittest.TestCase):
    def test_studio_imports_are_packaged(self):
        missing = local_closure("studio.py") - packaged()
        self.assertFalse(missing, f"Mac package omits {sorted(missing)}")

    def test_v2_ondevice_imports_are_packaged(self):
        entries = ["ondevice/benchmark.py", "ondevice/export_coreml.py", "test_ondevice.py", "test_translation_v2.py"]
        missing = set().union(*(local_closure(e) for e in entries)) - packaged()
        self.assertFalse(missing, f"Mac package omits {sorted(missing)}")

    def test_json_weights_read_by_packaged_code_are_packaged(self):
        names = packaged()
        for py in (n for n in names if n.endswith(".py")):
            for ref in re.findall(r"""["']([\w./-]+\.json)["']""", (ROOT / py).read_text()):
                if (ROOT / ref).exists():
                    self.assertIn(ref, names, f"{py} reads {ref}, which is not packaged")


if __name__ == "__main__":
    unittest.main()
