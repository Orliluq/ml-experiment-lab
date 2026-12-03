import sys
import unittest
from pathlib import Path

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = PACKAGE_ROOT / "code"
sys.path.insert(0, str(CODE_DIR))

from bakery_control_system import (  # noqa: E402
    STAGE_RANGES,
    fuzzy_infer_continuous,
)


class FuzzyInferenceTests(unittest.TestCase):
    def test_centroid_defuzzification_returns_finite_outputs_for_each_stage(self):
        for stage, ranges in STAGE_RANGES.items():
            temperature = sum(ranges["T"]) / 2
            humidity = sum(ranges["H"]) / 2

            outputs = np.asarray(
                fuzzy_infer_continuous(temperature, humidity, stage)
            )

            self.assertTrue(np.isfinite(outputs).all())
            self.assertTrue(((0.0 <= outputs) & (outputs <= 1.0)).all())


if __name__ == "__main__":
    unittest.main()
