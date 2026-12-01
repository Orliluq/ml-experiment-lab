# Procedencia de los datos

## 1. ACS-Bakery / BAKE-PRO (fuente principal, **simulada**)

| Campo | Valor |
|---|---|
| Publicación | Zenodo, DOI [`10.5281/zenodo.22826528`](https://doi.org/10.5281/zenodo.22826528) (registro 22826528), 2026-09-18 |
| Artículo | Applied Sciences, DOI [`10.3390/app162010165`](https://doi.org/10.3390/app162010165) |
| Licencia | CC BY 4.0 (según los metadatos de Zenodo) |
| Archivo | `BAKE_PRO.zip`, 388.118 bytes, MD5 `c3e54ea7756f4e8aecfe5a5f355ff308` |
| Integridad | 16/16 archivos coinciden con `SHA256SUMS.txt` |
| Naturaleza | **Sintética.** `generate_quality_dataset.py` (seed 42) genera 1.009.999 ciclos simulados; `control_dataset_21600.csv` contiene estados del controlador |

El CSV de calidad no se publica en Zenodo: se regenera de forma determinista y su SHA-256 queda en `reports/data_audit/bakepro/data_profile.json`.

## 2. USDA — evaluación visual de pan (fuente secundaria, **experimental**)

| Campo | Valor |
|---|---|
| Publicación | Ag Data Commons, DOI [`10.15482/USDA.ADC/29251832.v1`](https://doi.org/10.15482/USDA.ADC/29251832.v1) · [Data.gov](https://catalog.data.gov/dataset/data-and-code-from-ai-based-bread-quality-assessment-using-image-processing-techniques-and) |
| Artículo | Int. J. Food Sci. Technol., DOI [`10.1093/ijfood/vvag010`](https://doi.org/10.1093/ijfood/vvag010) |
| Licencia | CC0 1.0 |
| Acceso | API de figshare, artículo 29251832 (103 archivos con MD5 por archivo) |
| Naturaleza | Fotografías reales de miga y corteza, etiquetadas por expertos después del horneado; porosidad calculada con MATLAB |

## 3. Clasificación de resultados

Cada resultado del proyecto se etiqueta como **observado**, **simulado** o **experimental**. Hasta ahora no hay datos observados de un horno industrial.

## 4. Qué no se sube

Datos crudos o regenerados, el TP, artículos en PDF, credenciales y datos personales.
