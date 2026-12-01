import zipfile

import pandas as pd
import pytest

from src.data import bakepro


def _quality_frame():
    data = {col: [1.0, 2.0, 3.0] for col in bakepro.PROCESS_COLUMNS}
    data["time_stage2"] = [3.0, 3.0, 3.0]
    data["time_stage3"] = [33.0, 33.0, 33.0]
    for col in bakepro.QUALITY_COMPONENTS + [bakepro.TARGET]:
        data[col] = [4.0, 4.5, 5.0]
    return pd.DataFrame(data)


def test_safe_extract_rejects_path_traversal(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(RuntimeError):
        bakepro.safe_extract_zip(archive, tmp_path / "out")


def test_extract_and_verify_checksums(tmp_path):
    archive = tmp_path / "BAKE_PRO.zip"
    pkg = "BAKE_PRO_ZENODO/"
    good = b"a,b\n1,2\n"
    sums = f"{__import__('hashlib').sha256(good).hexdigest()}  ./data/x.csv\n{'0' * 64}  ./data/y.csv\n"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(pkg + "SHA256SUMS.txt", sums)
        zf.writestr(pkg + "data/x.csv", good)
        zf.writestr(pkg + "data/y.csv", b"tampered")
        zf.writestr(pkg + "code/generate_quality_dataset.py", "")
    bakepro.safe_extract_zip(archive, tmp_path / "out")
    root = bakepro.find_package_root(tmp_path / "out")
    checks = bakepro.verify_checksums(root).set_index("path")
    assert checks.loc["data/x.csv", "sha256_ok"]
    assert not checks.loc["data/y.csv", "sha256_ok"]


def test_roles_flag_constants_and_leakage():
    roles = bakepro.variable_roles(_quality_frame()).set_index("column")
    assert not roles.loc["time_stage2", "use_as_predictor"]
    assert not roles.loc["time_stage3", "use_as_predictor"]
    assert roles.loc["temp_stage1", "use_as_predictor"]
    assert roles.loc["porosity", "role"].startswith("quality_component")
    assert not roles.loc["porosity", "use_as_predictor"]
    assert roles.loc[bakepro.TARGET, "role"] == "target"


def test_features_available_at_each_prediction_moment():
    roles = bakepro.variable_roles(_quality_frame())
    assert bakepro.features_available_at("before_oven", roles) == []
    assert bakepro.features_available_at("after_stage1", roles) == ["time_stage1", "temp_stage1", "hum_stage1"]
    after2 = bakepro.features_available_at("after_stage2", roles)
    assert "time_stage2" not in after2 and "temp_stage2" in after2 and "temp_stage3" not in after2
    assert len(bakepro.features_available_at("end_of_cycle", roles)) == 7


def test_assert_no_leakage():
    bakepro.assert_no_leakage(["temp_stage1", "hum_stage3"])
    with pytest.raises(ValueError):
        bakepro.assert_no_leakage(["temp_stage1", "porosity"])


def test_verify_package_archive_rejects_unofficial_zip(tmp_path):
    archive = tmp_path / "BAKE_PRO.zip"
    archive.write_bytes(b"not the official package")
    with pytest.raises(ValueError):
        bakepro.verify_package_archive(archive)
    expected = bakepro.file_sha256(archive)
    assert bakepro.verify_package_archive(archive, expected_sha256=expected) == expected


def test_stage_end_minutes_reports_overruns():
    df = pd.DataFrame({"time_stage1": [2.5, 3.3], "time_stage2": [3.0, 3.0], "time_stage3": [33.0, 33.0]})
    ends = bakepro.stage_end_minutes(df).set_index("stage")
    assert ends.loc[1, "max_observed_end_min"] == 3.3
    assert ends.loc[3, "max_observed_end_min"] == 39.3
    assert ends.loc[1, "pct_cycles_after_nominal"] == 50.0
