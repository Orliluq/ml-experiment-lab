# Arquitectura prevista

> Estado: **propuesta**. Nada de esto se implementa antes de aprobar la puerta de calidad de los datos.

```text
Colab (Notebooks 01–07) ──► MLflow (experimentos, Notebook 07)
        │
        ▼
Amazon S3 (datos versionados, artefactos)
        │
        ▼
SageMaker Model Registry ──► SageMaker endpoint ──► Lambda + API Gateway ──► panel / alertas del operador
                                     │
                                     ▼
                         Evidently AI + CloudWatch (deriva, latencia, errores)
```

| Capa | Herramienta |
|---|---|
| Experimentación | Python, pandas, NumPy, scikit-learn (XGBoost solo si se justifica), SHAP |
| Seguimiento | MLflow |
| Almacenamiento | Amazon S3 |
| Modelos | SageMaker Model Registry |
| Inferencia | SageMaker endpoint, Lambda + API Gateway |
| Monitoreo | Evidently AI, Amazon CloudWatch |

**Fuera de alcance:** Amazon Bedrock y cualquier control de PLC, SCADA o actuadores.

**Credenciales y costos:** credenciales temporales con mínimo privilegio, nunca en el repositorio, y endpoints apagados cuando no se usan.

**Momentos de predicción:** se consideran tres versiones del modelo, una por momento (fin de etapa 1, 2 y 3; nominal min 3, 6 y 39), con las variables de `src/data/bakepro.py::features_available_at`.
