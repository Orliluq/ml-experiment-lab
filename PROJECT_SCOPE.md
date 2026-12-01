# Intelligent Bakery Process Monitoring

## Alcance técnico del proyecto

**Línea:** AI Engineering + Machine Learning  
**Caso:** predicción temprana de desviaciones de calidad durante el horneado industrial de pan de sándwich.  
**Base conceptual:** Trabajo Práctico 327, Introducción a la Ingeniería de Sistemas, UNA (lapso 2026-2).

## 1. Objetivo

Diseñar e implementar un prototipo reproducible que analice variables disponibles durante el proceso de horneado y estime un indicador de calidad posterior o el riesgo de desviación, con el propósito de apoyar la supervisión y la toma de decisiones del operador.

El prototipo amplía tecnológicamente el subsistema de **Transformación** y el mecanismo transversal de **Control y retroalimentación** descritos en el TP. No sustituye los controles industriales existentes ni acciona equipos físicos.

## 2. Pregunta de investigación

¿Hasta qué punto las variables observadas durante el proceso de horneado permiten anticipar una desviación en la calidad del pan antes de finalizar el ciclo?

## 3. Unidad de análisis y objetivo ML

La unidad de análisis preferida es el ciclo de horneado, lote o episodio de producción. La unidad definitiva dependerá del esquema y la granularidad real del conjunto de datos.

La formulación inicial será de **regresión supervisada** si la fuente contiene un índice continuo de calidad medido o documentado. Una clasificación secundaria (por ejemplo, conforme / advertencia / desviación) solo se derivará cuando existan umbrales de calidad documentados y justificables. No se inventarán umbrales para mejorar artificialmente las métricas.

Las variables de entrada deberán estar disponibles antes del momento de predicción. Variables conocidas únicamente después de la inspección del producto terminado no podrán utilizarse como predictores de una alerta temprana.

## 4. Estrategia de datos

### Fuente primaria

ACS-Bakery: *Intelligent Control Models for Bread Baking Based on Regression Analysis*, registro Zenodo DOI `10.5281/zenodo.22826528`. El artículo asociado declara disponibilidad pública del conjunto usado para regresión de calidad y del código del gemelo digital. También reporta un conjunto independiente de 1.009.999 registros utilizado para análisis de calidad. El Notebook 01 consulta el registro y audita el esquema real antes de seleccionar variables.

- Datos: https://doi.org/10.5281/zenodo.22826528
- Artículo: https://www.mdpi.com/2076-3417/16/20/10165

**Criterio de aceptación:** solo se utilizará como base para predicción temprana si se confirma que contiene, o permite reconstruir legítimamente, la relación entre variables del proceso disponibles antes del resultado y una medida de calidad asociada al mismo ciclo/lote.

### Fuente secundaria opcional

El USDA publica un conjunto de imágenes y metadatos de calidad de pan, con atributos como color, porosidad y estructura. Puede servir para una futura etapa de inspección visual posterior al horneado, pero no se mezclará con las señales del horno sin un identificador común que permita emparejar cada imagen con su ciclo de producción.

- Catálogo: https://catalog.data.gov/dataset/data-and-code-from-ai-based-bread-quality-assessment-using-image-processing-techniques-and

### Simulación documentada

Si la fuente primaria no ofrece telemetría y calidad emparejadas, se construirá una simulación separada. La simulación tendrá supuestos, ecuaciones, rangos y semillas documentados, y se etiquetará como **sintética**. No se presentará como dato medido en una panificadora real ni se utilizará para afirmar validez industrial.

## 5. Alcance funcional

1. Adquirir datos públicos y registrar su procedencia, versión y licencia.
2. Auditar la estructura, calidad y cobertura de los datos.
3. Preparar variables y prevenir fuga de información.
4. Entrenar un baseline y modelos candidatos de ML.
5. Comparar modelos con validación apropiada para lotes, ciclos o tiempo.
6. Explicar predicciones mediante SHAP u otra técnica interpretable.
7. Registrar parámetros, métricas y artefactos con MLflow.
8. Versionar el modelo seleccionado y almacenarlo en Amazon S3.
9. Desplegar el modelo como endpoint de inferencia en Amazon SageMaker AI, sujeto a presupuesto y permisos.
10. Exponer una API de demostración y un dashboard de resultados.
11. Evaluar deriva de datos y comportamiento del servicio con Evidently AI y Amazon CloudWatch.

## 6. Fuera de alcance

- Amazon Bedrock: excluido porque no se dispone de autorización.
- Conexión a PLC, SCADA, sensores o maquinaria física.
- Control automático del horno o modificación de temperatura/velocidad en producción.
- Certificación de inocuidad alimentaria o validación de un proceso industrial real.
- Afirmaciones de ahorro, reducción de defectos o mejora productiva sin una prueba real que las respalde.

## 7. Arquitectura de referencia

**Experimentación:** Google Colab, Python, pandas, NumPy, scikit-learn, XGBoost (si procede) y SHAP.  
**Trazabilidad:** MLflow para parámetros, métricas y artefactos.  
**Almacenamiento:** Amazon S3 para datos permitidos, modelos, reportes y artefactos.  
**Gestión del modelo:** SageMaker Model Registry, si está habilitado en la cuenta.  
**Inferencia:** SageMaker AI Endpoint.  
**API de demostración:** AWS Lambda + Amazon API Gateway.  
**Monitoreo:** Evidently AI para análisis de datos/modelo y CloudWatch para registros, métricas y alarmas.

El primer notebook no requiere credenciales AWS. La conexión a AWS se incorporará en una fase posterior con IAM de mínimo privilegio y credenciales temporales siempre que sea posible. Los endpoints se apagarán o eliminarán al terminar las pruebas para controlar costos.

## 8. Plan experimental

- **Notebook 01 — Data Audit & EDA:** descarga, inventario, metadatos, tipos, nulos, duplicados, distribuciones y decisión de viabilidad.
- **Notebook 02 — Data Preparation:** definición del target, selección temporal de features, tratamiento de datos faltantes y división sin fuga.
- **Notebook 03 — Baseline & Model Experiments:** baseline y modelos candidatos; tuning documentado.
- **Notebook 04 — Evaluation & Error Analysis:** MAE, RMSE, R² y análisis por lote/turno; clasificación secundaria solo si procede.
- **Notebook 05 — Explainability:** análisis global y local con SHAP.
- **Notebook 06 — Experiment Tracking & Packaging:** MLflow, pipeline reproducible y empaquetado del modelo.
- **Fase AWS — Deployment & Monitoring:** S3, SageMaker AI, API, dashboard y monitoreo.

## 9. Criterios de evaluación

- MAE y RMSE como métricas de error de regresión.
- R² como referencia complementaria, nunca como única métrica.
- Validación por lote/ciclo o temporal cuando los datos lo permitan.
- Comparación con baseline sencillo.
- Revisión de residuos y errores por rangos de operación.
- Explicabilidad y revisión de coherencia de variables.
- Reproducibilidad: semilla, versiones, parámetros y procedencia del dataset.

Los umbrales de alerta se establecerán a partir de criterios de calidad de la fuente o del contexto documentado. No se aplicarán cortes elegidos después de observar los resultados del conjunto de prueba.

## 10. Entregables

- Repositorio GitHub sin datos personales del TP ni secretos.
- Notebooks reproducibles.
- Perfil y diccionario de datos.
- Comparativa de experimentos y reporte de evaluación.
- Artefacto versionado del modelo.
- Arquitectura AWS y API de demostración, si el presupuesto/permisos lo permiten.
- Dashboard y demostración.
- README técnico y presentación para charla.

## 11. Limitaciones y declaración de validez

El proyecto comenzará con datos públicos y potencialmente simulados. Por tanto, sus métricas mostrarán el desempeño en esos datos y no demostrarán por sí mismas desempeño en una línea industrial real. La validación externa requeriría datos reales emparejados de sensores y resultados de calidad, revisión de expertos de panificación y pruebas controladas.

## 12. Referencias iniciales

- Issabekova, L. S., et al. (2026). *Intelligent Hybrid Neuro-Fuzzy Control System for Industrial Bread Baking Ovens*. Applied Sciences, 16(20), 10165. https://doi.org/10.3390/app162010165
- Issabekova, L. (2026). *ACS-Bakery: Intelligent Control Models for Bread Baking Based on Regression Analysis*. Zenodo. https://doi.org/10.5281/zenodo.22826528
- U.S. Department of Agriculture, Agricultural Research Service. *Data and Code From: AI-Based bread quality assessment using image processing techniques and the developed BQe-CNN*. https://catalog.data.gov/dataset/data-and-code-from-ai-based-bread-quality-assessment-using-image-processing-techniques-and
