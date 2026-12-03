"""Responsive Streamlit UI for the synthetic early-warning quality model."""

import json
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from quality_inference import EXPECTED_FEATURE_COLUMNS, predict_quality


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PACKAGE_ROOT / "models" / "quality_early_warning_v1.joblib"
METADATA_PATH = (
    PACKAGE_ROOT / "results" / "early_warning" / "run_metadata.json"
)
ERROR_SUMMARY_PATH = (
    PACKAGE_ROOT
    / "results"
    / "early_warning"
    / "error_by_quality_quintile.csv"
)

DISPLAY_NAMES = {
    "time_stage1": "Duración de etapa 1 (min)",
    "temp_stage1": "Temperatura de etapa 1 (°C)",
    "hum_stage1": "Humedad de etapa 1 (%)",
    "temp_stage2": "Temperatura de etapa 2 (°C)",
    "hum_stage2": "Humedad de etapa 2 (%)",
}

ROUTE_STEPS = [
    {
        "id": "tp327",
        "nav": "1 · Origen",
        "name": "La inquietud",
        "context": "TP 327",
        "title": "La pregunta nace de una mirada de sistemas",
        "description": (
            "El TP 327 aporta el marco de transformación y retroalimentación. "
            "De allí surge la pregunta: ¿se puede anticipar la calidad final "
            "con señales observadas antes de terminar el horneado?"
        ),
        "tag": "CONTEXTO ACADÉMICO",
    },
    {
        "id": "process",
        "nav": "2 · Proceso",
        "name": "Horneado",
        "context": "Sistema delimitado",
        "title": "Delimitamos el sistema al horneado",
        "description": (
            "La demostración representa señales de las etapas 1 y 2 y un "
            "resultado al final de la etapa 3. No simula amasado, fermentación "
            "ni toda una línea de producción."
        ),
        "tag": "ALCANCE DEL PROTOTIPO",
    },
    {
        "id": "synthetic",
        "nav": "3 · Datos",
        "name": "Datos",
        "context": "Simulados",
        "title": "El recorrido usa datos sintéticos",
        "description": (
            "Un generador local crea las señales y calcula una etiqueta de "
            "calidad según supuestos explícitos. No son mediciones de una "
            "panadería ni evidencia industrial."
        ),
        "tag": "NO SON DATOS DE PLANTA",
    },
    {
        "id": "model",
        "nav": "4 · Modelo IA",
        "name": "Estimación",
        "context": "Antes de etapa 3",
        "title": "El modelo estima antes de la etapa 3",
        "description": (
            "El modelo recibe cinco señales de las etapas 1 y 2. La duración "
            "de la etapa 2 es constante y queda excluida. Ninguna variable de "
            "la etapa 3 se usa como entrada."
        ),
        "tag": "5 ENTRADAS APROBADAS",
    },
    {
        "id": "review",
        "nav": "5 · Revisión",
        "name": "Evaluación",
        "context": "Límites visibles",
        "title": "La estimación termina en una revisión humana",
        "description": (
            "El R² de 0,288 es modesto y hay sesgo en los quintiles extremos. "
            "La demo comunica esos límites; no controla el horno ni decide "
            "si un producto cumple."
        ),
        "tag": "NO CONTROLA EL HORNO",
    },
]

st.set_page_config(
    page_title="Predicción sintética de calidad",
    page_icon="🍞",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(35, 122, 127, .16), transparent 34%),
            linear-gradient(180deg, #0d1724 0%, #101a28 56%, #0c1521 100%);
    }
    .block-container {max-width: 1120px; padding: 2rem 1.5rem 3rem;}
    [data-testid="stHeader"] {background: transparent;}
    h1 {letter-spacing: -.04em; font-weight: 750;}
    h2, h3 {letter-spacing: -.02em;}
    [data-testid="stAlert"] {border-radius: 14px; border: 1px solid rgba(244, 190, 92, .3);}
    [data-testid="stMetric"] {
        background: rgba(255,255,255,.045);
        border: 1px solid rgba(148, 176, 201, .16);
        border-radius: 16px;
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricValue"] {font-weight: 750;}
    [data-testid="stForm"] {
        background: rgba(255,255,255,.025);
        border: 1px solid rgba(148, 176, 201, .16);
        border-radius: 18px;
        padding: 1rem 1rem .75rem;
    }
    [data-testid="stRadioGroup"] {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: .55rem;
    }
    label[data-testid="stRadioOption"] {
        display: flex;
        min-width: 0;
        min-height: 2.8rem;
        justify-content: center;
        align-items: center;
        background: rgba(255,255,255,.045);
        border: 1px solid rgba(148, 176, 201, .18);
        border-radius: 12px;
        padding: .4rem .55rem;
        transition: border-color .18s ease, background .18s ease, transform .18s ease;
    }
    label[data-testid="stRadioOption"] > div > div:first-child {display: none;}
    label[data-testid="stRadioOption"] > div {justify-content: center;}
    label[data-testid="stRadioOption"]:has(input:checked) {
        background: rgba(42, 127, 119, .34);
        border-color: #54d6c2;
        color: #e4fff9;
    }
    label[data-testid="stRadioOption"]:hover {
        border-color: #54d6c2;
        transform: translateY(-1px);
    }
    .route-shell {
        margin: 1.25rem 0 1rem;
        padding: 1.25rem 1.25rem 1rem;
        background: linear-gradient(135deg, rgba(23, 42, 59, .94), rgba(17, 31, 46, .92));
        border: 1px solid rgba(148, 176, 201, .2);
        border-radius: 22px;
        box-shadow: 0 18px 48px rgba(0,0,0,.18);
    }
    .route-heading {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: .75rem;
        margin-bottom: 1.1rem;
        color: #b7c8d8;
        font-size: .73rem;
        font-weight: 750;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .route-count {
        color: #63dec9;
        letter-spacing: .04em;
        white-space: nowrap;
    }
    .route-map {
        position: relative;
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        align-items: start;
        gap: .25rem;
    }
    .route-line {
        position: absolute;
        z-index: 0;
        top: 23px;
        left: 9%;
        right: 9%;
        height: 3px;
        border-radius: 99px;
        background: linear-gradient(90deg, #54d6c2 0%, #54d6c2 var(--route-progress), #61788b var(--route-progress), #61788b 100%);
        opacity: .8;
    }
    .route-stop {
        position: relative;
        z-index: 1;
        display: flex;
        min-width: 0;
        flex-direction: column;
        align-items: center;
        text-align: center;
    }
    .route-marker {
        display: grid;
        width: 48px;
        height: 48px;
        place-items: center;
        border: 2px solid #536a7d;
        border-radius: 50%;
        background: #16283a;
        color: #aec0d0;
        font-size: .8rem;
        font-weight: 800;
        box-shadow: 0 0 0 6px rgba(19, 39, 56, .9);
    }
    .route-stop.is-complete .route-marker {
        border-color: #54d6c2;
        background: #153d3d;
        color: #9af4e5;
    }
    .route-stop.is-active .route-marker {
        border-color: #80f0dd;
        background: linear-gradient(145deg, #1a766d, #205d72);
        color: white;
        box-shadow: 0 0 0 6px rgba(84, 214, 194, .12), 0 0 24px rgba(84, 214, 194, .28);
    }
    .route-name {
        margin-top: .75rem;
        color: #edf5fb;
        font-size: .83rem;
        font-weight: 750;
    }
    .route-context {
        margin-top: .2rem;
        color: #91a6b8;
        font-size: .7rem;
        line-height: 1.35;
    }
    .route-copy {display: flex; flex-direction: column; align-items: center;}
    .step-detail {
        margin: .7rem 0 1.1rem;
        padding: 1.1rem 1.25rem;
        border: 1px solid rgba(84, 214, 194, .25);
        border-left: 4px solid #54d6c2;
        border-radius: 14px;
        background: linear-gradient(110deg, rgba(30, 75, 79, .35), rgba(21, 39, 56, .45));
    }
    .step-detail-tag {
        color: #75e2d0;
        font-size: .68rem;
        font-weight: 800;
        letter-spacing: .11em;
    }
    .step-detail-title {
        margin: .35rem 0;
        color: #f0f7fb;
        font-size: 1.1rem;
        font-weight: 750;
    }
    .step-detail-copy {
        margin: 0;
        color: #bdcbd7;
        line-height: 1.65;
    }
    @media (max-width: 720px) {
        .block-container {padding: 1.2rem .85rem 2rem;}
        [data-testid="stRadioGroup"] {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .route-shell {padding: 1rem .85rem;}
        .route-map {grid-template-columns: 1fr; gap: .4rem;}
        .route-line {
            top: 22px;
            bottom: 22px;
            left: 22px;
            right: auto;
            width: 3px;
            height: auto;
            background: linear-gradient(180deg, #54d6c2 0%, #54d6c2 var(--route-progress), #61788b var(--route-progress), #61788b 100%);
        }
        .route-stop {
            min-height: 56px;
            flex-direction: row;
            align-items: center;
            gap: .85rem;
            text-align: left;
        }
        .route-marker {flex: 0 0 46px; width: 46px; height: 46px;}
        .route-name {margin-top: 0;}
        .route-context {margin-top: .15rem;}
        .route-copy {align-items: flex-start;}
        .route-heading {font-size: .65rem;}
        [data-testid="stMetric"] {padding: .8rem;}
        [data-testid="stMetricValue"] {font-size: 1.25rem;}
    }
    @media (max-width: 420px) {
        .route-heading {align-items: flex-start; flex-direction: column;}
        [data-testid="stRadioGroup"] {grid-template-columns: 1fr 1fr;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_package(model_path: str):
    model_package = joblib.load(model_path)
    from quality_inference import validate_model_package

    validate_model_package(model_package)
    return model_package


@st.cache_data
def load_run_metadata(metadata_path: str):
    return json.loads(Path(metadata_path).read_text(encoding="utf-8"))


@st.cache_data
def load_error_summary(error_summary_path: str):
    return pd.read_csv(error_summary_path)


st.title("Predicción temprana de calidad")
st.caption("Demostración independiente del gemelo digital de control BAKE-PRO")
st.warning(
    "**Demostración sintética:** los datos y la calidad estimada son generados "
    "por simulación. Esta herramienta no está validada con producción real, "
    "no determina conformidad del producto y no debe usarse para operar un horno."
)

selected_route_id = st.session_state.get("route_step_id", ROUTE_STEPS[0]["id"])
selected_route_index = next(
    (
        index
        for index, step in enumerate(ROUTE_STEPS)
        if step["id"] == selected_route_id
    ),
    0,
)
route_stops = []
route_progress = selected_route_index / (len(ROUTE_STEPS) - 1) * 100
for index, step in enumerate(ROUTE_STEPS):
    state_class = (
        "is-active"
        if index == selected_route_index
        else "is-complete"
        if index < selected_route_index
        else ""
    )
    route_stops.append(
        f'<div class="route-stop {state_class}">'
        f'<span class="route-marker">{index + 1:02d}</span>'
        f'<span class="route-copy">'
        f'<span class="route-name">{escape(step["name"])}</span>'
        f'<span class="route-context">{escape(step["context"])}</span>'
        "</span></div>"
    )
st.markdown(
    '<section class="route-shell" aria-label="Ruta de la demostración">'
    '<div class="route-heading"><span>Ruta de la demostración</span>'
    f'<span class="route-count">Paso {selected_route_index + 1} de {len(ROUTE_STEPS)}</span>'
    f'</div><div class="route-map" style="--route-progress: {route_progress:.1f}%">'
    '<div class="route-line" aria-hidden="true"></div>'
    f'{"".join(route_stops)}'
    "</div></section>",
    unsafe_allow_html=True,
)
st.caption("Selecciona una parada para entender el paso y sus límites.")
selected_route_id = st.radio(
    "Explora los pasos de la ruta",
    options=[step["id"] for step in ROUTE_STEPS],
    format_func=lambda step_id: next(
        step["nav"] for step in ROUTE_STEPS if step["id"] == step_id
    ),
    horizontal=True,
    label_visibility="collapsed",
    key="route_step_id",
)
selected_step = next(
    step for step in ROUTE_STEPS if step["id"] == selected_route_id
)
st.markdown(
    '<section class="step-detail" aria-live="polite">'
    f'<div class="step-detail-tag">{escape(selected_step["tag"])}</div>'
    f'<div class="step-detail-title">{escape(selected_step["title"])}</div>'
    f'<p class="step-detail-copy">{escape(selected_step["description"])}</p>'
    "</section>",
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file():
    st.error(
        "No se encontró el modelo de calidad. Desde la raíz del paquete, "
        "ejecuta `python code/generate_quality_dataset.py` y después "
        "`python code/train_early_quality_model.py`."
    )
    st.stop()

model_package = load_model_package(str(MODEL_PATH))
metadata = load_run_metadata(str(METADATA_PATH))
error_summary = load_error_summary(str(ERROR_SUMMARY_PATH))

st.subheader("Entradas disponibles antes de la etapa 3")
st.write(
    "Introduce las señales de las etapas 1 y 2. La duración de la etapa 2 "
    "es fija en el simulador y se excluye; ninguna señal de la etapa 3 llega "
    "al modelo."
)

with st.form("early_quality_prediction"):
    first_column, second_column = st.columns(2)
    with first_column:
        time_stage1 = st.number_input(
            DISPLAY_NAMES["time_stage1"],
            min_value=1.65,
            max_value=3.35,
            value=2.5,
            step=0.05,
            help="Rango sintético generado para la duración de la etapa 1.",
        )
        temp_stage1 = st.number_input(
            DISPLAY_NAMES["temp_stage1"],
            min_value=100.0,
            max_value=130.0,
            value=115.0,
            step=0.5,
        )
        hum_stage1 = st.number_input(
            DISPLAY_NAMES["hum_stage1"],
            min_value=55.0,
            max_value=100.0,
            value=77.5,
            step=0.5,
        )
    with second_column:
        temp_stage2 = st.number_input(
            DISPLAY_NAMES["temp_stage2"],
            min_value=200.0,
            max_value=260.0,
            value=245.0,
            step=0.5,
        )
        hum_stage2 = st.number_input(
            DISPLAY_NAMES["hum_stage2"],
            min_value=0.0,
            max_value=15.0,
            value=7.5,
            step=0.5,
        )
        st.caption("Duración de etapa 2: 3 min (constante; excluida del modelo).")

    submitted = st.form_submit_button(
        "Estimar calidad sintética",
        width="stretch",
        type="primary",
    )

if submitted:
    inputs = {
        "time_stage1": time_stage1,
        "temp_stage1": temp_stage1,
        "hum_stage1": hum_stage1,
        "temp_stage2": temp_stage2,
        "hum_stage2": hum_stage2,
    }
    prediction = predict_quality(model_package, inputs)
    st.subheader("Resultado de la simulación")
    st.metric("Índice de calidad estimado", f"{prediction:.2f} / 5")
    st.caption(
        "Estimación continua para datos sintéticos. No es una probabilidad, "
        "una categoría de aceptación ni un umbral de calidad."
    )

st.divider()
st.subheader("Desempeño y límites conocidos")
test_metrics = metadata["selected_model_test_metrics"]
metric_columns = st.columns(3)
metric_columns[0].metric("R² en prueba", f"{test_metrics['R2']:.3f}")
metric_columns[1].metric("MAE en prueba", f"{test_metrics['MAE']:.3f}")
metric_columns[2].metric("RMSE en prueba", f"{test_metrics['RMSE']:.3f}")
st.caption(
    f"Modelo: {metadata['selected_model']} v{metadata['model_version']} · "
    f"{metadata['test_samples']:,} filas sintéticas de prueba · "
    "corte de predicción: antes de etapa 3."
)

if len(error_summary) >= 2:
    lowest_quality = error_summary.iloc[0]
    highest_quality = error_summary.iloc[-1]
    st.warning(
        "El R² de 0,288 es modesto y los errores muestran sesgo en los "
        "extremos: el modelo tiende a **sobreestimar** la calidad del quintil "
        f"más bajo (error medio {lowest_quality['mean_error']:+.3f}) y a "
        "**subestimarla** en el quintil más alto "
        f"(error medio {highest_quality['mean_error']:+.3f}). La validación "
        "solo mide consistencia con los supuestos del generador sintético."
    )
    edge_errors = error_summary.iloc[[0, -1]][
        ["quality_quintile", "samples", "mean_error", "MAE", "RMSE"]
    ].rename(
        columns={
            "quality_quintile": "Quintil de calidad real",
            "samples": "Observaciones",
            "mean_error": "Error medio (predicción - real)",
            "MAE": "MAE",
            "RMSE": "RMSE",
        }
    )
    st.dataframe(
        edge_errors,
        hide_index=True,
        width="stretch",
    )

with st.expander("Variables que recibe el modelo"):
    st.dataframe(
        pd.DataFrame(
            {
                "Señal": [DISPLAY_NAMES[name] for name in EXPECTED_FEATURE_COLUMNS],
                "Nombre usado por el modelo": EXPECTED_FEATURE_COLUMNS,
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.info(
        "El modelo recibe cinco señales de las etapas 1 y 2. No recibe "
        "variables de la etapa 3 ni las puntuaciones de calidad individuales."
    )
