<div align="center">
  <h1>🥖 ML Experiment Lab</h1>
  <p><strong>Del dato a la miga:</strong> un laboratorio reproducible para explorar calidad de pan con Machine Learning, criterio y cero magia negra.</p>
  <p>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11"></a>
    <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-demos-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"></a>
    <img src="https://img.shields.io/badge/NumPy-computación-013243?logo=numpy&logoColor=white" alt="NumPy">
    <img src="https://img.shields.io/badge/pandas-datos-150458?logo=pandas&logoColor=white" alt="pandas">
    <img src="https://img.shields.io/badge/scikit--learn-modelos-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
    <img src="https://img.shields.io/badge/SHAP-explicabilidad-8A2BE2" alt="SHAP">
    <img src="https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white" alt="MLflow">
    <a href="LICENSE"><img src="https://img.shields.io/badge/Licencia-MIT-2E9D59.svg" alt="Licencia MIT"></a>
  </p>
  <p>✨ Investigación académica · 🧪 Datos sintéticos · 📊 Experimentos trazables</p>
</div>

> [!IMPORTANT]
> **Esto es una demostración académica, no una herramienta industrial.** Los modelos de calidad usan datos sintéticos; las apps no se conectan a hornos reales ni controlan actuadores.

<p align="center">
  <a href="#mapa-del-laboratorio">Explorar el flujo ↓</a> ·
  <a href="#arranque-rapido">Empezar rápido ↓</a> ·
  <a href="BAKE_PRO/BAKE_PRO_ZENODO_20576760/README.md#despliegue-en-streamlit-community-cloud">Desplegar demo ↓</a>
</p>

<a id="mapa-del-laboratorio"></a>
## 🗺️ El mapa del laboratorio

Dos caminos que se complementan, pero **no se mezclan**: las fuentes públicas pasan por auditoría; los experimentos de predicción se hacen con datos sintéticos. Las demos BAKE-PRO son otra línea independiente.

```mermaid
flowchart LR
  subgraph A["🔎 1 · Primero: auditar"]
    direction TB
    ACS["ACS-Bakery<br/>señales de proceso"] --> AUD["Auditoría<br/>calidad · procedencia · fuga"]
    USDA["Imágenes USDA<br/>etiquetas sin vínculo"] --> AUD
    AUD --> GATE["Puerta de calidad<br/>no se inventan etiquetas"]
  end

  subgraph B["🧪 2 · Después: experimentar"]
    direction LR
    GEN["Generador sintético<br/>semilla 42"] --> X["Señales de etapas 1 y 2<br/>5 entradas"]
    GEN --> Y["Calidad sintética<br/>target simulado"]
    X --> MODEL["Baseline + modelos"]
    Y --> MODEL
    MODEL --> EVAL["Evaluación + SHAP<br/>errores · sesgo"]
    EVAL --> OUT["Notebooks · reports<br/>MLflow"]
  end

  subgraph C["✨ 3 · Demos aparte"]
    direction TB
    QUALITY["Alerta temprana<br/>Streamlit"]
    TWIN["Gemelo digital<br/>Streamlit"]
    QUALITY --> HUMAN["Revisión humana<br/>no opera el horno"]
    TWIN --> HUMAN
  end

  classDef evidence fill:#e9f8f2,stroke:#15936b,color:#163d34
  classDef synthetic fill:#f1edff,stroke:#7754d6,color:#30225c
  classDef demo fill:#e7f8fc,stroke:#0c91ad,color:#163b47
  class ACS,USDA,AUD,GATE evidence
  class GEN,X,Y,MODEL,EVAL,OUT synthetic
  class QUALITY,TWIN,HUMAN demo
```

🧭 **¿Quieres hacer zoom, seguir las rutas o cambiar el tema?** [Descarga el HTML del mapa interactivo](docs/diagramas/ml-experiment-lab.dataflow.html). Su especificación editable está en [ml-experiment-lab.dataflow.json](docs/diagramas/ml-experiment-lab.dataflow.json). El contenido está en español; los controles del visor interactivo están en inglés.

## 🎒 ¿Qué hace este proyecto?

| Estación | Qué encontrarás |
|---|---|
| 🔍 **Auditoría** | Revisa estructura, procedencia, calidad de datos y posibles fugas antes de entrenar. |
| 🧠 **Experimentos ML** | Compara baselines y modelos; analiza error, residuos y explicabilidad con SHAP. |
| 🧵 **Trazabilidad** | Conserva notebooks, reportes y métricas; MLflow registra resultados sin reentrenar los experimentos. |
| 🎛️ **Demos BAKE-PRO** | Muestra una alerta de calidad sintética y un gemelo digital de control en apps Streamlit separadas. |

La pregunta de investigación es sencilla: **¿pueden señales disponibles antes de la etapa 3 anticipar un índice de calidad al final de un horneado simulado?** El modelo temprano utiliza cinco variables sintéticas de las etapas 1 y 2; no usa información futura del ciclo.

## 🧱 La puerta de calidad no se salta

| Fuente | Qué contiene | Decisión actual |
|---|---|---|
| [ACS-Bakery / BAKE-PRO](https://doi.org/10.5281/zenodo.22826528) | Archivo auditado de 21.600 filas con señales de proceso; sin calidad emparejada utilizable. | Se conserva como fuente de auditoría y banco de pruebas; **no** como etiqueta de calidad real. |
| [USDA — imágenes de pan](https://doi.org/10.15482/USDA.ADC/29251832.v1) | Imágenes y metadatos de calidad posteriores al horneado. | Las etiquetas no se pueden asignar a los archivos publicados; no inventamos correspondencias. |
| Generador local | Datos y objetivo sintéticos, reproducibles con semilla 42. | Se usan para explorar el flujo de ML y probar las demos, no para afirmar desempeño industrial. |

> 🧪 Las métricas describen el comportamiento frente a **supuestos del simulador**. SHAP explica las predicciones del modelo, pero no recupera las reglas internas del generador ni demuestra causalidad.

<a id="arranque-rapido"></a>
## 🚀 Arranque rápido

Desde la raíz del repositorio:

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
```

Para activar el entorno virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

En macOS/Linux: `source .venv/bin/activate`.

### 🧭 Recorrido de experimentos

| Notebook | Misión |
|---|---|
| [01 · Auditoría BAKE-PRO](notebooks/01_bakery_quality_data_audit.ipynb) | Auditar y documentar el dataset publicado. |
| [02 · Auditoría USDA](notebooks/02_usda_image_quality_audit.ipynb) | Revisar imágenes, metadatos y correspondencia de etiquetas. |
| [03 · Momento de predicción](notebooks/03_prediction_time_feasibility.ipynb) | Definir qué variables existen antes de cada predicción. |
| [04 · Comparación de modelos](notebooks/04_model_comparison.ipynb) | Comparar modelos con un protocolo reproducible. |
| [05 · Evaluación final](notebooks/05_final_evaluation.ipynb) | Medir el rendimiento en el conjunto de prueba. |
| [06 · Explicabilidad](notebooks/06_model_explainability_shap.ipynb) | Analizar atribuciones y límites de SHAP. |
| [07 · Tracking](notebooks/07_experiment_tracking_mlflow.ipynb) | Registrar resultados existentes en MLflow, sin reentrenar. |

El notebook [01_bakepro_data_audit.ipynb](notebooks/01_bakepro_data_audit.ipynb) es complementario: guarda sus reportes en `reports/notebook_01/`, no sustituye al Notebook 01 canónico ni genera el dataset de los experimentos.

<details>
  <summary>▶️ Ejecutar notebooks y abrir MLflow</summary>

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_bakery_quality_data_audit.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_usda_image_quality_audit.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_prediction_time_feasibility.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/04_model_comparison.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/05_final_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/06_model_explainability_shap.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/07_experiment_tracking_mlflow.ipynb
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```

El Notebook 03 necesita el CSV generado por el 01. El Notebook 07 solo lee `reports/`. El Notebook 01 puede regenerar un archivo de aproximadamente 305 MB en `data/processed/`.

En Colab, si Zenodo responde HTTP 403, descarga `BAKE_PRO.zip` manualmente y define `BAKEPRO_ZIP` (o `LOCAL_ARCHIVE` en el notebook) con su ruta local.

</details>

## 🎛️ Demos Streamlit BAKE-PRO

Son dos aplicaciones **independientes** del pipeline principal de notebooks. Ambas son sintéticas, no requieren AWS y no controlan un horno real.

### 🍞 Alerta temprana de calidad

```powershell
Set-Location BAKE_PRO\BAKE_PRO_ZENODO_20576760
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run code\quality_early_warning_app.py
```

### 🔥 Gemelo digital de control

```powershell
Set-Location BAKE_PRO\BAKE_PRO_ZENODO_20576760
python -m pip install -r requirements.txt
python -m streamlit run code\BAKE_PRO_Digital_Twin.py --server.port 8766
```

Para publicar el gemelo digital en Streamlit Community Cloud:

1. Repositorio: `https://github.com/Orliluq/ml-experiment-lab`; rama: `main`.
2. **Main file path:** `BAKE_PRO/BAKE_PRO_ZENODO_20576760/code/BAKE_PRO_Digital_Twin.py`.
3. En **Advanced settings**, selecciona Python 3.11. Streamlit encontrará `code/requirements.txt` junto al archivo principal.
4. No hacen falta secrets ni credenciales. Los modelos y archivos de la carpeta `BAKE_PRO/` deben estar publicados en GitHub.

La guía completa está en el [README de BAKE-PRO](BAKE_PRO/BAKE_PRO_ZENODO_20576760/README.md#despliegue-en-streamlit-community-cloud). El benchmark B3 genera archivos locales efímeros en Streamlit Cloud; no los consideres almacenamiento persistente.

## 🧰 Dentro de la caja

<details>
  <summary>Ver estructura del repositorio</summary>

```text
data/                 datos descargados o regenerados (no versionados)
notebooks/            auditoría · factibilidad · modelos · SHAP · tracking
src/data/             descarga, procedencia, roles de variables y fuga
src/features/         proceso generador conocido de BAKE-PRO
src/evaluation/       particiones reproducibles y métricas
src/models/           modelos candidatos
src/explainability/   SHAP y atribución de referencia
src/tracking/         registro de resultados en MLflow
reports/              auditorías, diseño experimental y resultados
docs/                 arquitectura, diccionario, procedencia y límites
docs/diagramas/       mapa interactivo del flujo de datos
tests/                pruebas unitarias del pipeline principal
BAKE_PRO/             demos sintéticas independientes y sus pruebas
deployment/           infraestructura AWS futura, aún no activada
```

</details>

## 🛣️ Próximas curvas

1. ✅ Auditar datos y declarar qué fuentes sí y no son utilizables.
2. ✅ Definir el momento de predicción y comparar modelos en una simulación.
3. ✅ Documentar evaluación, explicabilidad y seguimiento experimental.
4. 🚀 Publicar la demo sintética en Streamlit Community Cloud.
5. ☁️ Considerar AWS (S3, SageMaker, Lambda, API Gateway) y monitoreo solo después de superar la puerta de calidad con datos adecuados.

🔒 No hay conexión a PLC, SCADA, sensores ni actuadores. AWS es una posibilidad futura, no un servicio configurado en esta demo.

## 📄 Licencia y autoría

Este proyecto se distribuye bajo la [Licencia MIT](LICENSE). Los datasets, artículos y recursos de terceros conservan sus propias fuentes y condiciones de uso.

<div align="center">
  <sub>Hecho con 🥐, curiosidad y experimentos reproducibles · Desarrollado por <strong>Orli Dun</strong> · © 2026</sub>
</div>

<p align="center">
  <a href="PROJECT_SCOPE.md">Alcance</a> ·
  <a href="docs/architecture.md">Arquitectura prevista</a> ·
  <a href="docs/limitations.md">Limitaciones</a> ·
  <a href="LICENSE">Licencia MIT</a>
</p>
