# Demostración sintética de calidad y control de horneado


<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Machine%20Learning-7656D6?style=for-the-badge" alt="Machine Learning" />
  <img src="https://img.shields.io/badge/Datos%20sint%C3%A9ticos-F0A23B?style=for-the-badge" alt="Datos sintéticos" />
  <img src="https://img.shields.io/badge/Licencia-MIT-2E9D59?style=for-the-badge" alt="Licencia MIT" />
</p>

<p align="center">
  <strong>✨ Proyecto personal y académico desarrollado por Orli Dun ✨</strong>
</p>

<p align="center">🥖 Ingeniería de sistemas · 🤖 Machine Learning · 📊 Experimentación reproducible</p>

## 🧭 ¿Qué es este proyecto?

Este proyecto es un prototipo académico de **ingeniería de sistemas y machine learning** aplicado al proceso de horneado de pan. Reúne dos líneas de experimentación que son independientes:

1. **Predicción sintética de calidad:** estima un índice de calidad al final de un ciclo simulado, antes de iniciar la etapa 3 y usando solo variables simuladas disponibles en las etapas 1 y 2.
2. **Simulación de control del horno:** compara controladores sobre un modelo digital del proceso. Esta línea incluye los experimentos de la Tabla 5 y su propia interfaz de gemelo digital.

La interfaz de predicción de calidad es distinta de la interfaz de control. El modelo de calidad no envía comandos al horno, no está conectado a sensores y no es una herramienta para decidir si un producto real cumple especificaciones.



## 📚 Origen de la inquietud: Trabajo Práctico 327

La motivación académica parte del **Trabajo Práctico 327 de la materia Introducción a la Ingeniería de Sistemas, UNA (lapso 2026-2)**. Desde la perspectiva del TP, la elaboración del pan puede analizarse como un sistema de transformación: recibe insumos, atraviesa etapas de proceso —como amasado, fermentación y horneado— y produce un resultado cuya calidad se revisa. El TP también ofrece el marco de **control y retroalimentación** para pensar cómo la información del proceso ayuda a supervisar el sistema. Este prototipo toma esa idea como contexto, pero delimita su alcance al horneado: no simula el amasado, la fermentación ni la línea completa de producción.

De esa representación surge la pregunta que guía esta extensión tecnológica: **si la calidad final se conoce al terminar el proceso, ¿es posible estimarla antes de completar el horneado a partir de señales observadas en etapas anteriores?** La pregunta conecta la transformación con la retroalimentación: anticipar una posible variación podría ser útil para supervisar un proceso, siempre que hubiera datos válidos y criterios de calidad confiables.

El TP aporta el **contexto y la inquietud**, no evidencia de que un modelo de IA funcione ni una solicitud de automatizar una panadería. Para explorar la idea de forma reproducible sin atribuir resultados a una planta real, esta versión usa una simulación documentada. Por tanto, el prototipo muestra cómo se podría estructurar el análisis; no demuestra que esas predicciones funcionen en producción.


## 🎯 Objetivo y pregunta experimental

El objetivo es construir una demostración reproducible que entrene un modelo con datos sintéticos y estime el índice de calidad sintético al cierre de un ciclo, **antes de iniciar la etapa 3**. El modelo de alerta temprana recibe cinco variables:

- duración, temperatura y humedad sintéticas de la etapa 1;
- temperatura y humedad sintéticas de la etapa 2.

La duración de la etapa 2 es constante en el generador y se excluye del modelo. Tampoco se utilizan variables de la etapa 3 ni las puntuaciones de calidad individuales como entradas.

**Pregunta experimental:** ¿hasta qué punto las variables sintéticas disponibles al terminar la etapa 2 permiten estimar el índice de calidad calculado al terminar la etapa 3 dentro de esta simulación?



## 🧪 Datos y alcance de los resultados


### 🔎 ACS-Bakery: fuente auditada, no etiqueta del modelo de calidad

El Notebook 01 consultó el registro ACS-Bakery de Zenodo (`10.5281/zenodo.22826528`) y auditó el archivo disponible: 21.600 filas con señales de proceso/control. En ese archivo auditado no se encontró una medida de calidad emparejada que pudiera usarse como etiqueta supervisada para este modelo. Por eso, el CSV descargado sirve como referencia para la auditoría del esquema, pero **no se presenta como el conjunto de entrenamiento del predictor de calidad**.

El artículo asociado menciona por separado un conjunto de 1.009.999 registros para análisis de calidad. El archivo sintético de igual tamaño creado por este paquete es otro conjunto: fue generado localmente con supuestos y semilla conocidos. La coincidencia en la cantidad de filas no significa que los datasets sean iguales.


### 🧬  Dataset de calidad sintético

`code/generate_quality_dataset.py` genera 1.009.999 observaciones reproducibles con semilla 42. Las entradas representan variables de proceso por etapa y el índice de calidad se calcula a partir de penalizaciones, combinaciones y ruido definidos en el propio generador. Son **supuestos de simulación**, no mediciones de una panadería, relaciones causales confirmadas ni criterios de calidad industrial.

El archivo resultante se guarda en `data/synthetic/quality_dataset_1009999.csv` y se excluye de Git por su tamaño; se puede volver a generar localmente.


### ⚖️  Dos experimentos de ML, con propósitos distintos

| Experimento | Momento de predicción | Variables de entrada | Interpretación |
|---|---|---|---|
| Tabla 6, benchmark de ciclo completo | Con datos de las tres etapas | Nueve variables de proceso | Comparación retrospectiva; **no** es alerta temprana. |
| Alerta temprana | Antes de iniciar la etapa 3 | Cinco variables de las etapas 1 y 2 | Estimación anticipada dentro de la simulación sintética. |

Las métricas solo describen el desempeño sobre datos generados por este simulador. La partición aleatoria no prueba generalización a otros lotes, hornos, formulaciones ni condiciones industriales.


### 📈 Resultados locales de referencia

En la corrida registrada, el MLP (32,16) obtuvo:

- **Tabla 6, ciclo completo:** MAE 0,1623; RMSE 0,2031; R² 0,6865.
- **Alerta temprana, antes de etapa 3:** MAE 0,2451; RMSE 0,3061; R² 0,2878.

La alerta temprana tiene menor desempeño porque no puede usar las señales de la etapa 3. Su R² es modesto. Además, el análisis por quintiles muestra sobreestimación en el extremo de menor calidad (error medio +0,381) y subestimación en el de mayor calidad (error medio -0,329). La interfaz muestra estos límites junto con la predicción para evitar presentar el resultado como una certeza.

Las métricas guardadas son resultados de experimentos sintéticos reproducibles, **no resultados de pruebas industriales**. La Tabla 6 de referencia del manuscrito está en `results/table6/table6_reference_metrics.csv`; las corridas realizadas desde este paquete escriben archivos separados con sus propios resultados.


## 🚀 Ejecutar la demo local de calidad

Desde la raíz de este paquete:

```bash
python -m pip install -r requirements.txt
python -m streamlit run code/quality_early_warning_app.py
```

La aplicación pide las cinco señales de entrada, estima un índice en escala 1–5 y muestra el desempeño de prueba, las variables usadas y el sesgo observado en los extremos. La interfaz se adapta a pantallas estrechas y es independiente del gemelo digital de control.

El modelo versionado debe estar en `models/quality_early_warning_v1.joblib`. Si necesitas regenerarlo:

```bash
python code/generate_quality_dataset.py
python code/train_early_quality_model.py
```


### ✅ Pruebas del predictor

Desde la raíz del paquete:

```bash
python -m unittest discover -s tests -v
```

Las pruebas verifican que el artefacto existente se carga y produce una predicción finita, que el modelo solo recibe las cinco variables aprobadas y que se rechazan entradas o artefactos que incluyan variables de la etapa 3.


## 📊 Reproducir la Tabla 6 sintética

Desde la raíz del paquete:

```bash
python code/generate_quality_dataset.py
python code/compare_algorithms_table6.py
```

El benchmark de ciclo completo compara cinco algoritmos con las mismas 20.000 observaciones de entrenamiento y las mismas 202.000 filas de prueba. El experimento de escalabilidad compara Gradient Boosting y MLP con 200.000 observaciones de entrenamiento. Los resultados nuevos se guardan en:

- `results/table6/table6_fair_results.csv`
- `results/table6/table6_scalability_results.csv`
- `results/table6/table6_experiment_info.txt`


## 🔥 Línea separada: simulación de control (Tabla 5)

La línea de control simula un ciclo de 39 minutos con intervalo de control de 5 segundos. El benchmark B3 compara controladores en 100 escenarios pareados con semilla 42. Sus métricas corresponden a esa simulación; no son una demostración de control directo de un horno industrial.

Los scripts usan los artefactos versionados en `models/` automáticamente; si colocas una versión local junto al código, esa versión tiene prioridad. Desde la raíz de este paquete, ejecuta:

```bash
python code/stage_B3_N100_supervisory.py
```

La interfaz de control independiente también carga los artefactos desde `models/`:

```bash
python -m streamlit run code/BAKE_PRO_Digital_Twin.py --server.port 8766
```

Es un prototipo de investigación, no una HMI/SCADA industrial.

### Despliegue en Streamlit Community Cloud

La aplicación de control está preparada para publicarse como demostración en Streamlit Community Cloud. La interfaz está en español, es responsiva y no requiere secretos ni credenciales externas.

1. Confirma que el repositorio y la rama de GitHub incluyan `code/BAKE_PRO_Digital_Twin.py`, `code/requirements.txt`, los módulos Python de `code/` y los artefactos `models/mlp_control_model.joblib` y `models/mlp_control_scaler.joblib`.
2. En Streamlit Community Cloud, crea una app y selecciona este repositorio y la rama que contiene esos archivos.
3. Usa `BAKE_PRO/BAKE_PRO_ZENODO_20576760/code/BAKE_PRO_Digital_Twin.py` como **Main file path**.
4. En **Advanced settings**, selecciona Python 3.11, la versión usada para validar el proyecto.
5. Despliega la app. Streamlit encontrará `code/requirements.txt` junto al archivo principal y usará esas dependencias específicas, en lugar del `requirements.txt` de la raíz del repositorio.

No agregues secretos a la configuración de Streamlit: esta demo no utiliza claves ni servicios externos. La app y los artefactos deben estar incluidos en GitHub para que Cloud pueda instalarlos y cargarlos. El almacenamiento local del servicio es efímero; los archivos generados por el benchmark B3 no deben considerarse persistentes.


## ⚠️ Límites y trabajo futuro

- Los datos y las etiquetas del predictor de calidad son sintéticos.
- El prototipo no está validado con datos emparejados de sensores y calidad real.
- No establece límites de aceptación ni clasifica productos como conformes o defectuosos.
- No se conecta a PLC, SCADA, sensores ni maquinaria; no controla el horno.
- No demuestra mejoras de calidad, ahorro ni reducción de defectos.
- No requiere AWS. Streamlit Community Cloud puede alojar esta demo sintética, pero publicarla no la convierte en un sistema operativo ni valida su uso industrial.

Una validación industrial exigiría datos reales de proceso emparejados con resultados de calidad del mismo lote/ciclo, revisión de especialistas, criterios documentados y pruebas controladas. Hasta entonces, el propósito de este proyecto es **académico y demostrativo**: explorar un flujo reproducible de modelado e ilustrar cómo una inquietud de análisis de sistemas puede convertirse en una pregunta de ML, declarando con claridad lo que los resultados sí y no permiten concluir.



## 📄 Licencia

Este proyecto se distribuye bajo la **Licencia MIT**. Puedes consultar los términos en el archivo [`LICENSE`](LICENSE).

La licencia aplica al contenido original de este repositorio. Los datasets, publicaciones y recursos de terceros mencionados conservan sus respectivas fuentes y condiciones de uso.



## 📚 Referencias y contexto

- Trabajo Práctico 327, Introducción a la Ingeniería de Sistemas, UNA, lapso 2026-2 (contexto académico del proyecto).
- Issabekova, L. S., et al. (2026). *Intelligent Hybrid Neuro-Fuzzy Control System for Industrial Bread Baking Ovens*. Applied Sciences, 16(20), 10165. https://doi.org/10.3390/app162010165
- Issabekova, L. (2026). *ACS-Bakery: Intelligent Control Models for Bread Baking Based on Regression Analysis*. Zenodo. https://doi.org/10.5281/zenodo.22826528
