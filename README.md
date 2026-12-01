# ML Experiment Lab — Intelligent Bakery Process Monitoring

Proyecto de aprendizaje automático para **anticipar desviaciones de calidad del pan durante el horneado industrial** a partir de variables del proceso, y apoyar al operador con predicciones y alertas.

> **Decisión de alcance:** el modelo genera predicciones y alertas. **No controla el horno** ni envía instrucciones a sus actuadores.

## Estado actual: evaluación, explicabilidad y tracking sobre datos simulados

Reglas del proyecto:
- *Primero auditar, después decidir si los datos sirven para entrenar.*
- **Los resultados de BAKE-PRO no se presentan como evidencia de una panadería real.** El proyecto demuestra metodología, criterio técnico y capacidad de ingeniería.
- **BAKE-PRO sigue siendo un banco de pruebas sintético**, no un sistema validado para controlar la calidad de un horno real.
- SHAP explica las predicciones del modelo; no recupera los pesos del generador ni demuestra causalidad.

| Fuente | Naturaleza | Resultado de la puerta de calidad |
|---|---|---|
| [BAKE-PRO / ACS-Bakery](https://doi.org/10.5281/zenodo.22826528) | **Simulada** (generador, seed 42) | Solo como banco de pruebas metodológico; no se aprueba entrenar un modelo de producción |
| [USDA — imágenes de pan](https://doi.org/10.15482/USDA.ADC/29251832.v1) | **Experimental**, post-horneado | **Fuente secundaria no utilizable por ahora:** las etiquetas no pueden asignarse a los archivos publicados. Se conservan los hallazgos y no se inventan correspondencias |

Detalle: [Notebook 01](notebooks/01_bakepro_data_audit.ipynb), [Notebook 02](notebooks/02_usda_image_quality_audit.ipynb), [Notebook 03](notebooks/03_prediction_time_feasibility.ipynb), [Notebook 04](notebooks/04_model_comparison.ipynb), [Notebook 05](notebooks/05_final_evaluation.ipynb), [Notebook 06](notebooks/06_model_explainability_shap.ipynb), [Notebook 07](notebooks/07_experiment_tracking_mlflow.ipynb), [`reports/data_audit/`](reports/data_audit/), [limitaciones](docs/limitations.md).

## Estructura

```text
data/            datos descargados o regenerados (no versionados); ver data/README.md
notebooks/       01 auditoría BAKE-PRO · 02 auditoría USDA · 03 factibilidad y diseño experimental · 04 comparación de modelos · 05 evaluación final en test · 06 explicabilidad SHAP · 07 tracking con MLflow
src/data/        descarga, verificación, roles de variables y control de fuga
src/features/    proceso generador conocido de BAKE-PRO (techo teórico)
src/evaluation/  particiones reproducibles y métricas
src/models/      modelos candidatos
src/explainability/  SHAP de modelos y atribución de referencia del generador
src/tracking/    registro en MLflow de los resultados de 04–06 (sin reentrenar)
reports/         data_audit/ · experimental_design/ · experiment_results/
docs/            arquitectura, diccionario, procedencia, limitaciones
tests/           pruebas unitarias de src/
deployment/      (pendiente; AWS tras aprobar la puerta de calidad)
```

## Reproducir

```bash
pip install -r requirements.txt
python -m pytest -q tests
jupyter nbconvert --to notebook --execute --inplace notebooks/01_bakepro_data_audit.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_usda_image_quality_audit.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_prediction_time_feasibility.ipynb  # requiere el CSV del 01
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/04_model_comparison.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/05_final_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/06_model_explainability_shap.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/07_experiment_tracking_mlflow.ipynb  # solo lee reports/
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```

En Colab, el notebook clona este repositorio para importar `src/`. Si Zenodo responde con HTTP 403, descarga `BAKE_PRO.zip` a mano y define `BAKEPRO_ZIP=/ruta/BAKE_PRO.zip` (o `LOCAL_ARCHIVE` en el notebook). El Notebook 01 regenera un CSV de ~305 MB en `data/processed/`.

## Hoja de ruta

1. Auditoría de datos y EDA (Notebooks 01–02)
2. Factibilidad por momento de predicción y protocolo experimental (Notebook 03)
3. Experimentos, evaluación y explicabilidad (04–06), registrados en MLflow (07)
4. Despliegue en AWS (S3, SageMaker, Lambda + API Gateway) y monitoreo (Evidently, CloudWatch)

Más contexto: [`PROJECT_SCOPE.md`](PROJECT_SCOPE.md), [`docs/architecture.md`](docs/architecture.md).
