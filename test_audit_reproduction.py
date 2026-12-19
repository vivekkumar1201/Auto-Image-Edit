"""Pin the independently recomputed 58-move foreground table (Phase 1 audit, annotated masks)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {  # method: (median APE %, mean APE %, hits within 10%)
    "fixed": (25.46, 27.35, 0), "raw_depth_ratio": (16.12, 22.46, 16),
    "fitted_depth": (14.61, 20.63, 20), "depth_plus_drag": (15.24, 22.52, 14),
    "foreground_conditioned": (10.77, 17.08, 28), "growth_prior": (9.63, 15.43, 30),
}


class Reproduction(unittest.TestCase):
    def test_foreground_table(self):
        with tempfile.TemporaryDirectory() as out:
            subprocess.run([sys.executable, str(ROOT / "experiments/audit_v2/reproduce_foreground.py"), out],
                           check=True, capture_output=True)
            res = json.loads((Path(out) / "foreground_audit.json").read_text())
        self.assertEqual((res["n_grow"], res["n_over_1p5"]), (58, 13))
        self.assertEqual(res["grouping_mismatches_vs_annotated"], {})
        got = {t["method"]: t for t in res["table"]}
        for m, (med, mean, hits) in EXPECTED.items():
            self.assertAlmostEqual(got[m]["median_ape"], med, places=2)
            self.assertAlmostEqual(got[m]["mean_ape"], mean, places=2)
            self.assertEqual(got[m]["within_10"], hits)


if __name__ == "__main__":
    unittest.main()
