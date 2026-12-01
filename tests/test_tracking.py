import re
from pathlib import Path

import pandas as pd
import pytest

from src.tracking import mlflow_registry as reg

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def runs():
    return reg.collect_runs(REPO)


def test_one_run_per_report_row(runs):
    reports = REPO / "reports" / "experiment_results"
    expected = {
        reg.EXPERIMENTS["04"]: len(pd.read_csv(reports / "04_model_comparison/all_runs_val.csv")),
        reg.EXPERIMENTS["05"]: len(pd.read_csv(reports / "05_final_evaluation/test_metrics.csv")),
        reg.EXPERIMENTS["06"]: len(pd.read_csv(reports / "06_explainability_shap/shap_vs_generator_agreement.csv")) + 3,
    }
    for exp, n in expected.items():
        assert sum(r.experiment == exp and not r.parent for r in runs) == n
        assert sum(r.experiment == exp and r.parent for r in runs) == 1


def test_every_run_is_labelled_synthetic_and_not_retrained(runs):
    for r in runs:
        assert r.tags["data_nature"] == reg.DATA_NATURE
        assert r.tags["retrained_for_logging"] == "false"
        assert len(r.tags["dataset_sha256"]) == 64


def test_test_metrics_never_live_where_selection_is_allowed(runs):
    for r in runs:
        has_test = any(k.startswith("test_") for k in r.metrics)
        if r.tags["selection_allowed"] == "true":
            assert not has_test and r.tags["evaluated_split"] == "val"
        if has_test:
            assert r.tags["selection_allowed"] == "false"


def test_scenario_c_is_end_of_cycle_and_generator_is_not_called_shap(runs):
    for r in runs:
        if r.params.get("escenario") == "C_evaluacion_final":
            assert "final del ciclo" in r.params["momento"] and "no es alerta temprana" in r.params["momento"]
        if r.tags.get("run_role") == "referencia_sintetica":
            assert r.metrics and not any(k.startswith("importancia_shap") for k in r.metrics)


def test_config_key_links_val_test_and_shap(runs):
    keys = {nb: {r.tags["config_key"] for r in runs if r.experiment == reg.EXPERIMENTS[nb] and "config_key" in r.tags}
            for nb in ("04", "05", "06")}
    assert keys["06"] <= keys["05"] <= keys["04"]


def test_logging_round_trip_is_idempotent(runs, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    subset = [r for r in runs if r.experiment == reg.EXPERIMENTS["05"]]
    for r in subset:
        r.artifacts = r.artifacts[:1]
    reg.log_runs(subset, uri, tmp_path / "artifacts")
    reg.log_runs(subset, uri, tmp_path / "artifacts")
    mlflow.set_tracking_uri(uri)
    logged = mlflow.search_runs(experiment_names=[reg.EXPERIMENTS["05"]])
    assert len(logged) == len(subset)
    xgb = logged[logged["tags.config_key"] == "C_evaluacion_final|xgboost|max_depth=4, n_estimators=683"]
    assert xgb["metrics.test_RMSE"].item() == pytest.approx(0.1959)


def test_commit_tags_are_plain_git_shas(runs):
    for r in runs:
        for k in ("report_commit", "code_commit"):
            assert re.fullmatch(r"[0-9a-f]{40}|unknown", r.tags[k])
        assert r.tags["report_lineage"] in {"exact", "shallow", "dirty", "shallow+dirty", "unknown"}
