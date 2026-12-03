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
BAKE_PRO/        demos independientes de predicción sintética y gemelo digital
deployment/      (infraestructura AWS futura; las demos Streamlit son independientes)
```

El notebook [01_bakery_quality_data_audit.ipynb](notebooks/01_bakery_quality_data_audit.ipynb) es una auditoría complementaria del archivo publicado en Zenodo: guarda sus reportes en `reports/notebook_01/` y no reemplaza el Notebook 01 canónico ni genera el dataset usado por los experimentos.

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

### Demos independientes BAKE-PRO

El paquete [BAKE_PRO/BAKE_PRO_ZENODO_20576760/README.md](BAKE_PRO/BAKE_PRO_ZENODO_20576760/README.md) contiene dos flujos separados del pipeline de notebooks: predicción sintética de calidad y simulación del gemelo digital. Para ejecutar la demo de calidad en Windows:

```powershell
Set-Location BAKE_PRO\BAKE_PRO_ZENODO_20576760
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run code\quality_early_warning_app.py
```

La app de calidad usa el modelo y los resultados incluidos en `models/` y `results/early_warning/`. El dataset sintético completo solo es necesario para volver a entrenar o repetir el benchmark de Tabla 6; el README del paquete documenta esos comandos y la simulación de control. Ambas demos son sintéticas y no operan un horno real.

Para ejecutar el gemelo digital de control localmente en Windows:

```powershell
Set-Location BAKE_PRO\BAKE_PRO_ZENODO_20576760
python -m pip install -r requirements.txt
python -m streamlit run code\BAKE_PRO_Digital_Twin.py --server.port 8766
```

La interfaz del gemelo digital está en español y se adapta a pantallas móviles y de escritorio. Para publicarla como demostración en Streamlit Community Cloud, consulta la guía de despliegue del [README de BAKE-PRO](BAKE_PRO/BAKE_PRO_ZENODO_20576760/README.md#despliegue-en-streamlit-community-cloud). La publicación sigue siendo una simulación sintética; no controla un horno ni valida un proceso industrial.

En Colab, el notebook clona este repositorio para importar `src/`. Si Zenodo responde con HTTP 403, descarga `BAKE_PRO.zip` a mano y define `BAKEPRO_ZIP=/ruta/BAKE_PRO.zip` (o `LOCAL_ARCHIVE` en el notebook). El Notebook 01 regenera un CSV de ~305 MB en `data/processed/`.

## Hoja de ruta

1. Auditoría de datos y EDA (Notebooks 01–02)
2. Factibilidad por momento de predicción y protocolo experimental (Notebook 03)
3. Experimentos, evaluación y explicabilidad (04–06), registrados en MLflow (07)
4. Publicación de la demo sintética en Streamlit Community Cloud; AWS (S3, SageMaker, Lambda + API Gateway) y monitoreo (Evidently, CloudWatch) quedan para una fase futura, después de aprobar la puerta de calidad

Más contexto: [`PROJECT_SCOPE.md`](PROJECT_SCOPE.md), [`docs/architecture.md`](docs/architecture.md).
