# data/

El repositorio **no redistribuye datos**. Cada notebook descarga o regenera lo que necesita aquí:

| Carpeta | Contenido | Origen |
|---|---|---|
| `raw/bakepro/` | `BAKE_PRO.zip` y su extracción | Zenodo `10.5281/zenodo.22826528` (Notebook 01) |
| `processed/bakepro/` | `quality_dataset_1009999.csv` (~305 MB, sintético) | Regenerado con `generate_quality_dataset.py` (Notebook 01) |
| `raw/usda/` | Excel, descriptor, MATLAB e imágenes | Ag Data Commons `10.15482/USDA.ADC/29251832.v1` (Notebook 02) |

Si Zenodo bloquea la descarga (HTTP 403), baja `BAKE_PRO.zip` a mano desde el registro oficial (el notebook rechaza cualquier ZIP cuyo SHA-256 no coincida) y define `BAKEPRO_ZIP=/ruta/BAKE_PRO.zip`, o asigna `LOCAL_ARCHIVE` en el Notebook 01.

Procedencia y licencias: [`docs/data_provenance.md`](../docs/data_provenance.md).
