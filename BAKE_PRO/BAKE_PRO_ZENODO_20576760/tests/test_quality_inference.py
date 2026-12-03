import sys
import unittest
from pathlib import Path

import joblib
import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = PACKAGE_ROOT / "code"
sys.path.insert(0, str(CODE_DIR))

from quality_inference import (  # noqa: E402
    EXPECTED_FEATURE_COLUMNS,
    predict_quality,
    validate_model_package,
)


MODEL_PATH = PACKAGE_ROOT / "models" / "quality_early_warning_v1.joblib"


class RecordingModel:
    def __init__(self):
        self.received_columns = None
        self.received_values = None

    def predict(self, frame):
        self.received_columns = tuple(frame.columns)
        self.received_values = frame.iloc[0].to_dict()
        return np.array([4.0])


def make_model_package(model=None):
    return {
        "model": model or RecordingModel(),
        "model_name": "test model",
        "model_version": "test",
        "feature_columns": list(EXPECTED_FEATURE_COLUMNS),
        "target_column": "integral_quality_score",
        "prediction_cutoff": "before_stage_3",
        "synthetic_data": True,
    }


def make_inputs():
    return {
        "time_stage1": 2.5,
        "temp_stage1": 115.0,
        "hum_stage1": 77.5,
        "temp_stage2": 245.0,
        "hum_stage2": 7.5,
    }


class QualityInferenceTests(unittest.TestCase):
    def test_loaded_model_predicts_finite_quality(self):
        self.assertTrue(MODEL_PATH.is_file(), "Train the model before testing.")
        model_package = joblib.load(MODEL_PATH)

        validate_model_package(model_package)
        prediction = predict_quality(model_package, make_inputs())

        self.assertTrue(np.isfinite(prediction))
        self.assertGreaterEqual(prediction, 1.0)
        self.assertLessEqual(prediction, 5.0)

    def test_model_receives_only_stage_one_and_two_features(self):
        model = RecordingModel()
        prediction = predict_quality(make_model_package(model), make_inputs())

        self.assertEqual(prediction, 4.0)
        self.assertEqual(model.received_columns, EXPECTED_FEATURE_COLUMNS)
        self.assertFalse(any("stage3" in name for name in model.received_columns))

    def test_stage_three_input_is_rejected(self):
        inputs = make_inputs()
        inputs["temp_stage3"] = 165.0

        with self.assertRaisesRegex(ValueError, "unexpected"):
            predict_quality(make_model_package(), inputs)

    def test_model_artifact_with_stage_three_feature_is_rejected(self):
        model_package = make_model_package()
        model_package["feature_columns"].append("temp_stage3")

        with self.assertRaisesRegex(ValueError, "approved pre-stage-3 inputs"):
            validate_model_package(model_package)


if __name__ == "__main__":
    unittest.main()
