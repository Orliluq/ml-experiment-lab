"""Register the frozen results of Notebooks 04–06 in MLflow.

Runs are built from the versioned reports, so nothing is retrained and
``test`` is never touched again: MLflow becomes an index of what the
notebooks already produced, with lineage back to the dataset, the split
and the commit that generated each report.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.models import candidates

LOGGED_BY = "src.tracking.mlflow_registry"
EXPERIMENT_PREFIX = "bakepro-sim"
BASELINE_MODEL = "media_train"  # predicts the train mean: uses no input variables
DATA_NATURE = "synthetic: methodology benchmark, not evidence for a real oven"
MOMENT = {
    "A_alerta_temprana": "fin de etapa 1 · alerta temprana limitada",
    "B_prediccion_intermedia": "fin de etapa 2 · predicción intermedia",
    "C_evaluacion_final": "final del ciclo · no es alerta temprana",
}
REPORT_DIRS = {
    "04": "experiment_results/04_model_comparison",
    "05": "experiment_results/05_final_evaluation",
    "06": "experiment_results/06_explainability_shap",
}
EXPERIMENTS = {
    "04": f"{EXPERIMENT_PREFIX}/04-model-comparison-val",
    "05": f"{EXPERIMENT_PREFIX}/05-final-evaluation-test",
    "06": f"{EXPERIMENT_PREFIX}/06-explainability-shap",
}
PROTOCOL = "experimental_design/experimental_protocol.json"


@dataclass
class RunSpec:
    experiment: str
    name: str
    params: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    artifacts: list[Path] = field(default_factory=list)
    parent: bool = False


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True,
                          text=True, check=True).stdout.strip()


def last_commit(repo_root: Path, path: str = ".") -> str:
    """Last commit touching ``path`` (``"unknown"`` outside a git checkout)."""
    try:
        return _git(repo_root, "log", "-1", "--format=%H", "--", path) or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def lineage(repo_root: Path, path: str = ".") -> str:
    """``exact``, or ``shallow``/``dirty`` when ``last_commit`` may not describe the files on disk."""
    try:
        flags = [f for f, on in (("shallow", _git(repo_root, "rev-parse", "--is-shallow-repository") == "true"),
                                 ("dirty", bool(_git(repo_root, "status", "--porcelain", "--", path)))) if on]
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return "+".join(flags) or "exact"


def config_key(scenario: str, model: str, hyperparameters: str | float | None) -> str:
    hp = hyperparameters if isinstance(hyperparameters, str) and hyperparameters not in ("", "—") else "—"
    return f"{scenario}|{model}|{hp}"


def _model_params(scenario: str, model: str, hyperparameters, features: list[str]) -> dict[str, str]:
    hp = config_key(scenario, model, hyperparameters).split("|")[2]
    if model == BASELINE_MODEL:
        features = []
    params = {
        "escenario": scenario,
        "momento": MOMENT[scenario],
        "modelo": model,
        "hiperparametros": hp,
        "n_variables": str(len(features)),
        "variables": ",".join(features) or "—",
    }
    if hp != "—":
        params.update({k: str(v) for k, v in candidates.parse_hyperparameters(hp).items()})
    return params


def _base_tags(protocol: dict, notebook: str, split: str, report_commit: str, code_commit: str,
               repo_root: Path, report_path: str) -> dict[str, str]:
    s = protocol["split"]
    return {
        "logged_by": LOGGED_BY,
        "data_nature": DATA_NATURE,
        "source_notebook": notebook,
        "evaluated_split": split,
        "selection_allowed": str(split != "test").lower(),
        "dataset_sha256": protocol["dataset_sha256"],
        "split_seed": str(s["seed"]),
        **{f"split_sha256_{k}": v for k, v in s["sha256_indices"].items()},
        "report_commit": report_commit,
        "code_commit": code_commit,
        "report_lineage": lineage(repo_root, report_path),
        "code_lineage": lineage(repo_root),
        "retrained_for_logging": "false",
    }


def _row_metrics(row: pd.Series, mapping: dict[str, str]) -> dict[str, float]:
    return {name: float(row[col]) for col, name in mapping.items() if col in row and pd.notna(row[col])}


def _parent(notebook: str, experiment: str, report_dir: Path, protocol_path: Path, tags: dict,
            description: str, metrics: dict[str, float] | None = None) -> RunSpec:
    artifacts = sorted(p for p in report_dir.iterdir() if p.is_file()) + [protocol_path]
    return RunSpec(
        experiment=experiment,
        name=f"NB{notebook} · resumen",
        params={"notebook": f"notebooks/{notebook}_*.ipynb"},
        metrics=metrics or {},
        tags={**tags, "run_role": "resumen", "mlflow.note.content": description,
              **{f"report_sha256.{p.name}": file_sha256(p) for p in artifacts}},
        artifacts=artifacts,
        parent=True,
    )


def nb04_runs(reports: Path, protocol: dict, base: dict) -> list[RunSpec]:
    d = reports / REPORT_DIRS["04"]
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    chosen = summary["chosen_hyperparameters"]
    tail = pd.read_csv(d / "lower_tail_error_val.csv")
    ceiling = protocol["theoretical_ceiling"]["R2"]
    runs = [_parent("04", EXPERIMENTS["04"], d, reports / PROTOCOL, base,
                    "Comparación de modelos en **validación** (datos simulados BAKE-PRO). "
                    "`test` no se usa. Cada run hijo es una configuración evaluada.",
                    {f"xgb_vs_rf_rmse_mejora_pct.{s}": v
                     for s, v in summary["xgboost_vs_rf_rmse_improvement_pct"].items()})]
    for _, r in pd.read_csv(d / "all_runs_val.csv").iterrows():
        feats = protocol["scenarios"][r.escenario]["features"]
        key = config_key(r.escenario, r.modelo, r.hiperparametros)
        hp = key.split("|")[2]
        selected = chosen.get(f"{r.escenario}|{r.modelo}", "—") == hp
        t = tail[(tail.escenario == r.escenario) & (tail.modelo == r.modelo)] if selected else tail.iloc[:0]
        metrics = _row_metrics(r, {"MAE": "val_MAE", "RMSE": "val_RMSE", "R2": "val_R2",
                                   "segundos_entrenamiento": "segundos_entrenamiento"})
        metrics["val_R2_techo_teorico"] = ceiling[r.escenario]
        if len(t):
            metrics.update(_row_metrics(t.iloc[0], {"MAE_cola_inferior": "val_MAE_cola_inferior",
                                                    "sesgo_cola_inferior": "val_sesgo_cola_inferior"}))
        runs.append(RunSpec(
            experiment=EXPERIMENTS["04"],
            name=f"{r.escenario[0]} · {r.modelo}" + ("" if hp == "—" else f" · {hp}"),
            params=_model_params(r.escenario, r.modelo, r.hiperparametros, feats),
            metrics=metrics,
            tags={**base, "run_role": "configuracion", "config_key": key,
                  "configuracion_elegida_en_val": str(selected).lower()},
        ))
    return runs


def nb05_runs(reports: Path, protocol: dict, base: dict) -> list[RunSpec]:
    d = reports / REPORT_DIRS["05"]
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    frozen = pd.read_csv(d / "frozen_configurations.csv")
    extra = {
        "lower_tail_test.csv": {"MAE_cola": "test_MAE_cola_inferior", "sesgo_cola": "test_sesgo_cola_inferior",
                                "solapamiento_10pct_inferior": "test_solapamiento_10pct_inferior"},
        "seed_stability.csv": {"RMSE_desv": "semillas_RMSE_desv", "R2_desv": "semillas_R2_desv"},
        "test_vs_ceiling.csv": {"fraccion_del_techo": "test_fraccion_del_techo_submuestra"},
    }
    tables = {name: pd.read_csv(d / name) for name in extra}
    runs = [_parent("05", EXPERIMENTS["05"], d, reports / PROTOCOL, base,
                    "Evaluación final en **test**, una sola vez, con configuraciones congeladas del NB04 "
                    "(datos simulados). Estas métricas **no** deben usarse para elegir modelos.")]
    for _, r in pd.read_csv(d / "test_metrics.csv").iterrows():
        feats = protocol["scenarios"][r.escenario]["features"]
        f = frozen[(frozen.escenario == r.escenario) & (frozen.modelo == r.modelo)]
        hp = f.hiperparametros.iloc[0] if len(f) else "—"
        metrics = _row_metrics(r, {"MAE": "test_MAE", "RMSE": "test_RMSE", "R2": "test_R2",
                                   "R2_val": "val_R2", "delta_R2_test_menos_val": "delta_R2_test_menos_val"})
        for col, name in (("RMSE_IC95", "test_RMSE"), ("R2_IC95", "test_R2")):
            lo, hi = json.loads(r[col])
            metrics[f"{name}_IC95_bajo"], metrics[f"{name}_IC95_alto"] = float(lo), float(hi)
        for table, mapping in extra.items():
            t = tables[table]
            t = t[(t.escenario == r.escenario) & (t.modelo == r.modelo)]
            if len(t):
                metrics.update(_row_metrics(t.iloc[0], mapping))
        runs.append(RunSpec(
            experiment=EXPERIMENTS["05"],
            name=f"{r.escenario[0]} · {r.modelo}",
            params=_model_params(r.escenario, r.modelo, hp, feats),
            metrics=metrics,
            tags={**base, "run_role": "evaluacion_test", "config_key": config_key(r.escenario, r.modelo, hp),
                  "mejor_por_validacion": str(summary["best_by_validation"][r.escenario] == r.modelo).lower()},
        ))
    return runs


def nb06_runs(reports: Path, protocol: dict, base: dict) -> list[RunSpec]:
    d = reports / REPORT_DIRS["06"]
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    frozen = pd.read_csv(reports / REPORT_DIRS["05"] / "frozen_configurations.csv")
    importance = pd.read_csv(d / "global_importance.csv")
    decomp = pd.read_csv(d / "error_decomposition_by_decile.csv").query("decil == 'D1'")
    tags = {**base, "explica": "predicciones del modelo (SHAP), no los pesos del generador",
            "importancia_es_causalidad": "false"}
    runs = [_parent("06", EXPERIMENTS["06"], d, reports / PROTOCOL, tags,
                    "Explicabilidad SHAP sobre 1.000 filas fijas de `test` (sin ajuste ni selección). "
                    "SHAP explica las predicciones del modelo; no recupera los pesos del generador ni demuestra "
                    "causalidad. La referencia del generador solo existe porque los datos son sintéticos.",
                    {"interaccion_cuota_fuera_diagonal.C_xgboost": summary["interaction_offdiagonal_share_C_xgboost"]})]

    def importance_metrics(scenario, model, prefix="importancia_shap"):
        imp = importance[(importance.escenario == scenario) & (importance.modelo == model)]
        return {f"{prefix}.{v}": float(x) for v, x in zip(imp.variable, imp.importancia)}

    for _, r in pd.read_csv(d / "shap_vs_generator_agreement.csv").iterrows():
        feats = protocol["scenarios"][r.escenario]["features"]
        f = frozen[(frozen.escenario == r.escenario) & (frozen.modelo == r.modelo)]
        hp = f.hiperparametros.iloc[0] if len(f) else "—"
        metrics = _row_metrics(r, {"spearman_importancia": "spearman_importancia_vs_generador",
                                   "corr_local_media": "corr_local_media_vs_generador",
                                   "corr_local_min": "corr_local_min_vs_generador",
                                   "escala_media": "escala_media_vs_generador",
                                   "cuota_generador_no_observada": "cuota_generador_no_observada"})
        metrics.update(importance_metrics(r.escenario, r.modelo))
        t = decomp[(decomp.escenario == r.escenario) & (decomp.modelo == r.modelo)]
        if len(t):
            metrics.update({f"decil_inferior.{c}": float(t.iloc[0][c])
                            for c in ("residuo", "brecha_del_modelo", "etapas_no_observadas", "ruido_irreducible")})
        runs.append(RunSpec(
            experiment=EXPERIMENTS["06"],
            name=f"{r.escenario[0]} · {r.modelo} · SHAP",
            params=_model_params(r.escenario, r.modelo, hp, feats),
            metrics=metrics,
            tags={**tags, "run_role": "explicacion_modelo", "config_key": config_key(r.escenario, r.modelo, hp),
                  "variable_top_modelo": r.top_modelo, "variable_top_generador": r.top_generador,
                  "variable_menor_concordancia": r.variable_peor},
        ))
    for scenario in MOMENT:
        runs.append(RunSpec(
            experiment=EXPERIMENTS["06"],
            name=f"{scenario[0]} · referencia del generador",
            params={"escenario": scenario, "momento": MOMENT[scenario], "modelo": "generador_sin_ruido",
                    "variables": ",".join(protocol["scenarios"][scenario]["features"])},
            metrics=importance_metrics(scenario, "generador", prefix="atribucion_generador"),
            tags={**tags, "run_role": "referencia_sintetica",
                  "explica": "Shapley de la función generadora; solo calculable porque el generador es conocido"},
        ))
    return runs


def collect_runs(repo_root: Path) -> list[RunSpec]:
    reports = Path(repo_root) / "reports"
    protocol = json.loads((reports / PROTOCOL).read_text(encoding="utf-8"))
    code_commit = last_commit(repo_root)
    builders = {"04": nb04_runs, "05": nb05_runs, "06": nb06_runs}
    runs = []
    for nb, build in builders.items():
        base = _base_tags(protocol, f"notebooks/{nb}", "test" if nb == "05" else ("val" if nb == "04" else "test (solo explicación)"),
                          last_commit(repo_root, f"reports/{REPORT_DIRS[nb]}"), code_commit,
                          repo_root, f"reports/{REPORT_DIRS[nb]}")
        if nb == "06":
            base["selection_allowed"] = "false"
        runs += build(reports, protocol, base)
    return runs


def default_tracking_uri(repo_root: Path) -> str:
    return f"sqlite:///{(Path(repo_root) / 'mlruns' / 'mlflow.db').resolve()}"


def log_runs(runs: list[RunSpec], tracking_uri: str, artifact_root: Path | None = None, replace: bool = True) -> pd.DataFrame:
    """Log ``runs``; with ``replace`` earlier runs from this module are deleted first (idempotent).

    ``artifact_root`` only applies to new experiments; ``None`` keeps the server's default store.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    location = Path(artifact_root) if artifact_root is not None else None
    if location is not None:
        location.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    logged = []
    for name in dict.fromkeys(r.experiment for r in runs):
        exp = client.get_experiment_by_name(name)
        exp_id = exp.experiment_id if exp else client.create_experiment(
            name, artifact_location=location and (location / name.replace("/", "__")).resolve().as_uri(),
            tags={"data_nature": DATA_NATURE})
        if replace:
            for old in client.search_runs([exp_id], f"tags.logged_by = '{LOGGED_BY}'", max_results=50_000):
                client.delete_run(old.info.run_id)
        parent = next(r for r in runs if r.experiment == name and r.parent)
        with mlflow.start_run(experiment_id=exp_id, run_name=parent.name) as p:
            _log_one(mlflow, parent)
            logged.append((name, parent.name, p.info.run_id))
            for spec in (r for r in runs if r.experiment == name and not r.parent):
                with mlflow.start_run(experiment_id=exp_id, run_name=spec.name, nested=True) as c:
                    _log_one(mlflow, spec)
                    logged.append((name, spec.name, c.info.run_id))
    return pd.DataFrame(logged, columns=["experimento", "run", "run_id"])


def _log_one(mlflow, spec: RunSpec) -> None:
    mlflow.log_params(spec.params)
    mlflow.log_metrics(spec.metrics)
    mlflow.set_tags(spec.tags)
    for path in spec.artifacts:
        mlflow.log_artifact(str(path), artifact_path="reports" if path.parent.name != "experimental_design" else "protocol")
