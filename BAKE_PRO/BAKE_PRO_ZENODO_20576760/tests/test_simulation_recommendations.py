import sys
import unittest
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = PACKAGE_ROOT / "code"
sys.path.insert(0, str(CODE_DIR))

from simulation_recommendations import (  # noqa: E402
    build_simulation_recommendations,
)


class SimulationRecommendationTests(unittest.TestCase):
    def test_success_guidance_includes_dynamic_settling_and_constraints(self):
        guidance = build_simulation_recommendations(
            {
                "Successful run": "Yes",
                "Peak violation T": 0.0,
                "Peak violation H": 0.0,
                "Settling time, min": 21.5,
                "Heat constraint active, Stage 3, %": 2.0,
                "Humidity constraint active, Stage 3, %": 12.0,
            }
        )

        self.assertEqual(guidance["tone"], "success")
        self.assertIn("21.5 min", guidance["summary"])
        self.assertTrue(
            any("restricciones simuladas" in tip["title"].lower() for tip in guidance["tips"])
        )

    def test_failed_guidance_mentions_only_observed_violations(self):
        guidance = build_simulation_recommendations(
            {
                "Successful run": "No",
                "Peak violation T": 3.0,
                "Peak violation H": 0.0,
                "Settling time, min": float("nan"),
            }
        )
        tips = guidance["tips"]

        self.assertEqual(guidance["tone"], "explore")
        self.assertTrue(any("3.00 °C" in tip["body"] for tip in tips))
        self.assertTrue(any("permanencia conjunta" in tip["body"] for tip in tips))
        self.assertFalse(any("pista de humedad" in tip["title"].lower() for tip in tips))


if __name__ == "__main__":
    unittest.main()
