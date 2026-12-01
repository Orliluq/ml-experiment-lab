# Diccionario de datos

## BAKE-PRO — `quality_dataset_1009999.csv` (simulado)

Unidad de análisis: **una fila = un ciclo de horneado simulado**, con un valor agregado por etapa. Filas i.i.d., sin `batch_id`, `run_id` ni marca temporal.

| Columna | Unidad | Rango nominal | Disponible desde | Rol |
|---|---|---|---|---|
| `time_stage1` | min | 2–3 | fin etapa 1 (nominal min 3) | predictor |
| `temp_stage1` | °C | 110–120 | fin etapa 1 | predictor |
| `hum_stage1` | %RH | 70–85 | fin etapa 1 | predictor |
| `time_stage2` | min | 3 (constante) | fin etapa 2 (nominal min 6) | **excluida: constante** |
| `temp_stage2` | °C | 240–250 | fin etapa 2 | predictor |
| `hum_stage2` | %RH | 5–10 | fin etapa 2 | predictor |
| `time_stage3` | min | 33 (constante) | fin etapa 3 (nominal min 39) | **excluida: constante** |
| `temp_stage3` | °C | 150–180 | fin etapa 3 | predictor |
| `hum_stage3` | %RH | 14–16 | fin etapa 3 | predictor |
| `appearance`, `shape`, `crust_color`, `crumb_color`, `crumb_texture`, `porosity`, `aroma`, `taste`, `crust_thickness` | puntuación 1–5 | — | después del ciclo | **excluidas: fuga** (componen el objetivo) |
| `integral_quality_score` | puntuación 1–5 | — | después del ciclo | **objetivo** = media de los 9 criterios |

`time_stage1` puede superar su ventana (hasta ≈ 3,35 min en ≈ 3 % de los ciclos) y retrasa los finales siguientes; por eso la disponibilidad se define por fin de etapa y no por minuto fijo (`stage_end_minutes`).

Los roles se calculan en código con `src/data/bakepro.py::variable_roles` y se exportan a `reports/data_audit/bakepro/variable_roles.csv`.

## BAKE-PRO — `control_dataset_21600.csv` (simulado)

| Columna | Descripción |
|---|---|
| `Stage` | etapa 1–3 |
| `Time` | minuto dentro del ciclo (0–40) |
| `T`, `H` | temperatura (°C) y humedad (%RH) simuladas |
| `Heater`, `Humidifier` | acción binaria del controlador |

No contiene calidad; no se usa para predecir calidad.

## USDA — `bread_image_metadata.xlsx` (82 filas)

| Columna | Descripción |
|---|---|
| `Image` | ruta relativa `images/<crumb\|color>/<categoría>/<n>.jpg` |
| `LabelType` | `crumb` o `color` |
| `Category` | miga: `one` … `five` en pasos de 0,5 (escala 1–5); color: `creamy`, `dark tan`, `dark yellow`, `dull`, `slightly yellow`, `tan`, `very yellow`, `yellow` |

## USDA — `bread_porosity_data.xlsx` (45 filas)

| Columna | Descripción |
|---|---|
| `ImagePath` | ruta absoluta de la máquina original (`E:/bread project as of may 14/images/crumb/...`) |
| `CrumbCategory` | categoría de miga (parseada con `src/data/usda.py::crumb_score`) |
| `PorosityPercent` | % de píxeles de poro según `imageprocessingandporosity1.m` |
