"""Helpers for auditing the BAKE-PRO / ACS-Bakery Zenodo package.

The package (Zenodo DOI 10.5281/zenodo.22826528, file ``BAKE_PRO.zip``) ships a
control dataset and the deterministic generator of a *synthetic* quality
dataset. Nothing here trains a model.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

ZENODO_RECORD_ID = "22826528"
ZENODO_DOI = "10.5281/zenodo.22826528"
QUALITY_FILENAME = "quality_dataset_1009999.csv"
CONTROL_FILENAME = "control_dataset_21600.csv"
GENERATOR_SCRIPT = "generate_quality_dataset.py"

# Official BAKE_PRO.zip from the Zenodo record (MD5 published by Zenodo).
PACKAGE_MD5 = "c3e54ea7756f4e8aecfe5a5f355ff308"
PACKAGE_SHA256 = "91ae836e94dc65a23eec166644f146b265541f8032a8139bb9d16a30737577f0"

TARGET = "integral_quality_score"

QUALITY_COMPONENTS = [
    "appearance",
    "shape",
    "crust_color",
    "crumb_color",
    "crumb_texture",
    "porosity",
    "aroma",
    "taste",
    "crust_thickness",
]

PROCESS_COLUMNS = [
    f"{var}_stage{stage}" for stage in (1, 2, 3) for var in ("time", "temp", "hum")
]

# Nominal ranges from bakery_control_system.STAGE_RANGES.
STAGE_NOMINAL = {
    1: {"temp": (110.0, 120.0), "hum": (70.0, 85.0), "time": (2.0, 3.0)},
    2: {"temp": (240.0, 250.0), "hum": (5.0, 10.0), "time": (3.0, 3.0)},
    3: {"temp": (150.0, 180.0), "hum": (14.0, 16.0), "time": (33.0, 33.0)},
}
# Nominal end of each stage in the 39-minute cycle (bakery_control_system.STAGE_TIME_WINDOWS).
# Simulated durations can exceed the nominal window, so see ``stage_end_minutes`` for observed ends.
STAGE_END_MIN = {1: 3.0, 2: 6.0, 3: 39.0}

UNITS = {"time": "min", "temp": "°C", "hum": "%RH"}

# Prediction moments are stage-end events: number of completed stages.
PREDICTION_MOMENTS = {
    "before_oven": 0,
    "after_stage1": 1,
    "after_stage2": 2,
    "end_of_cycle": 3,
}


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract_zip(archive: Path, dest: Path) -> list[Path]:
    """Extract every member of ``archive`` into ``dest``, rejecting path traversal."""
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    extracted = []
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if target != dest and dest not in target.parents:
                raise RuntimeError(f"Unsafe path in archive: {member.filename!r}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    dst.write(chunk)
            extracted.append(target)
    return extracted


def verify_package_archive(path: Path, expected_sha256: str = PACKAGE_SHA256) -> str:
    """Refuse an archive that is not the official Zenodo package (its code is executed later)."""
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ValueError(
            f"{Path(path).name}: SHA-256 {actual} does not match the official BAKE_PRO.zip "
            f"({expected_sha256}). Download it again from https://doi.org/{ZENODO_DOI}."
        )
    return actual


def find_package_root(extract_dir: Path) -> Path:
    """Return the folder that contains ``SHA256SUMS.txt`` and ``code/``."""
    matches = sorted(Path(extract_dir).rglob("SHA256SUMS.txt"))
    for sums in matches:
        if (sums.parent / "code" / GENERATOR_SCRIPT).exists():
            return sums.parent
    raise FileNotFoundError("SHA256SUMS.txt + code/generate_quality_dataset.py not found")


def package_inventory(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(p for p in Path(root).rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        rows.append(
            {
                "path": rel,
                "folder": rel.split("/")[0] if "/" in rel else ".",
                "extension": path.suffix.lower(),
                "size_KB": round(path.stat().st_size / 1024, 1),
            }
        )
    return pd.DataFrame(rows)


def verify_checksums(root: Path) -> pd.DataFrame:
    """Compare files against the package's ``SHA256SUMS.txt``."""
    root = Path(root)
    rows = []
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(maxsplit=1)
        rel = rel.strip().lstrip("*")
        path = root / rel
        actual = file_sha256(path) if path.exists() else None
        rows.append(
            {
                "path": rel.removeprefix("./"),
                "exists": path.exists(),
                "sha256_ok": actual == expected,
            }
        )
    return pd.DataFrame(rows)


def regenerate_quality_dataset(root: Path, out_dir: Path, python: str = sys.executable) -> tuple[Path, str]:
    """Run the package's deterministic generator (seed=42) and move its CSV to ``out_dir``.

    Returns the CSV path and the generator's stdout.
    """
    code_dir = Path(root) / "code"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [python, GENERATOR_SCRIPT],
        cwd=code_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Generator failed:\n{result.stdout}\n{result.stderr}")
    produced = code_dir / QUALITY_FILENAME
    target = out_dir / QUALITY_FILENAME
    produced.replace(target)
    return target, result.stdout


def _split(col: str) -> tuple[str, int]:
    var, stage = col.split("_stage")
    return var, int(stage)


def variable_roles(df: pd.DataFrame) -> pd.DataFrame:
    """Data dictionary with the role each column may play in an early-warning model."""
    rows = []
    for col in df.columns:
        n_unique = int(df[col].nunique(dropna=True))
        row = {
            "column": col,
            "dtype": str(df[col].dtype),
            "n_unique": n_unique,
            "constant": n_unique <= 1,
        }
        if col in PROCESS_COLUMNS:
            var, stage = _split(col)
            lo, hi = STAGE_NOMINAL[stage][var]
            row.update(
                role="process_input",
                unit=UNITS[var],
                stage=stage,
                nominal_range=f"{lo:g}–{hi:g}",
                available_after_stage=stage,
                nominal_end_min=STAGE_END_MIN[stage],
                use_as_predictor=n_unique > 1,
            )
        elif col in QUALITY_COMPONENTS:
            row.update(
                role="quality_component (leakage)",
                unit="score 1–5",
                stage=None,
                nominal_range="1–5",
                available_after_stage=None,
                nominal_end_min=None,
                use_as_predictor=False,
            )
        elif col == TARGET:
            row.update(
                role="target",
                unit="score 1–5",
                stage=None,
                nominal_range="1–5",
                available_after_stage=None,
                nominal_end_min=None,
                use_as_predictor=False,
            )
        else:
            row.update(role="unknown", unit=None, stage=None, nominal_range=None, available_after_stage=None, nominal_end_min=None, use_as_predictor=False)
        rows.append(row)
    return pd.DataFrame(rows)


def features_available_at(moment: str, roles: pd.DataFrame) -> list[str]:
    """Non-constant process inputs whose stage has finished at ``moment``."""
    completed = PREDICTION_MOMENTS[moment]
    usable = roles[(roles.role == "process_input") & roles.use_as_predictor]
    return usable.loc[usable.available_after_stage <= completed, "column"].tolist()


def stage_end_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """Nominal vs. latest observed end minute of each stage (cumulative stage durations)."""
    durations = df[[f"time_stage{s}" for s in (1, 2, 3)]].cumsum(axis=1)
    return pd.DataFrame(
        {
            "stage": [1, 2, 3],
            "nominal_end_min": [STAGE_END_MIN[s] for s in (1, 2, 3)],
            "max_observed_end_min": durations.max().round(2).values,
            "pct_cycles_after_nominal": [
                round(100 * float((durations[f"time_stage{s}"] > STAGE_END_MIN[s] + 1e-9).mean()), 2) for s in (1, 2, 3)
            ],
        }
    )


def assert_no_leakage(features: list[str], target: str = TARGET) -> None:
    leaked = sorted(set(features) & set(QUALITY_COMPONENTS + [target]))
    if leaked:
        raise ValueError(f"Target leakage: {leaked}")
