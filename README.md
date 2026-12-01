# ML Experiment Lab — Intelligent Bakery Process Monitoring

Proyecto de aprendizaje automático para **anticipar desviaciones de calidad del pan durante el horneado industrial** a partir de variables del proceso, y apoyar al operador con predicciones y alertas.

> **Decisión de alcance:** el modelo genera predicciones y alertas. **No controla el horno** ni envía instrucciones a sus actuadores.

## Estado actual: auditoría de datos (sin modelo)

Regla del proyecto: *primero auditar, después decidir si los datos sirven para entrenar*.

| Fuente | Naturaleza | Resultado de la puerta de calidad |
|---|---|---|
| [BAKE-PRO / ACS-Bakery](https://doi.org/10.5281/zenodo.22826528) | **Simulada** (generador, seed 42) | Solo como banco de pruebas metodológico; no se aprueba entrenar un modelo de producción |
| [USDA — imágenes de pan](https://doi.org/10.15482/USDA.ADC/29251832.v1) | **Experimental**, post-horneado | No se integra con BAKE-PRO; las etiquetas no pueden asignarse a los archivos publicados |

Detalle: [Notebook 01](notebooks/01_bakepro_data_audit.ipynb), [Notebook 02](notebooks/02_usda_image_quality_audit.ipynb), [`reports/data_audit/`](reports/data_audit/), [limitaciones](docs/limitations.md).

## Estructura

```text
data/            datos descargados o regenerados (no versionados); ver data/README.md
notebooks/       01 auditoría BAKE-PRO · 02 auditoría USDA · 03–06 (pendientes)
src/data/        descarga, verificación, roles de variables y control de fuga
src/features/ src/models/ src/evaluation/   (pendientes)
reports/         data_audit/ (tablas y figuras generadas) · experiment_results/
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
```

En Colab, el notebook clona este repositorio para importar `src/`. Si Zenodo responde con HTTP 403, descarga `BAKE_PRO.zip` a mano y define `BAKEPRO_ZIP=/ruta/BAKE_PRO.zip` (o `LOCAL_ARCHIVE` en el notebook). El Notebook 01 regenera un CSV de ~305 MB en `data/processed/`.

## Hoja de ruta

1. Auditoría de datos y EDA ← **actual**
2. Análisis de integración y momento de predicción (Notebook 03)
3. Experimentos, evaluación y explicabilidad (04–06), con MLflow
4. Despliegue en AWS (S3, SageMaker, Lambda + API Gateway) y monitoreo (Evidently, CloudWatch)

Más contexto: [`PROJECT_SCOPE.md`](PROJECT_SCOPE.md), [`docs/architecture.md`](docs/architecture.md).
