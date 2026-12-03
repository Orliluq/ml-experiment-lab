from collections.abc import Mapping
from math import isfinite
from typing import TypedDict


class Tip(TypedDict):
    icon: str
    title: str
    body: str


class SimulationRecommendations(TypedDict):
    tone: str
    title: str
    summary: str
    tips: list[Tip]


def build_simulation_recommendations(
    metrics: Mapping[str, float | str],
) -> SimulationRecommendations:
    """Create experiment-focused suggestions from a completed simulation."""
    successful = metrics["Successful run"] == "Yes"
    temperature_violation = float(metrics["Peak violation T"])
    humidity_violation = float(metrics["Peak violation H"])
    settling_time = float(metrics["Settling time, min"])
    heat_constraint = float(
        metrics.get("Heat constraint active, Stage 3, %", 0.0)
    )
    humidity_constraint = float(
        metrics.get("Humidity constraint active, Stage 3, %", 0.0)
    )

    if successful:
        summary = (
            f"El simulador mantuvo ambas señales dentro de sus bandas desde "
            f"{settling_time:.1f} min hasta el cierre."
            if isfinite(settling_time)
            else "El simulador cumplió su criterio de estabilidad al cierre."
        )
        tips: list[Tip] = [
            {
                "icon": "search",
                "title": "Explora el asentamiento",
                "body": (
                    "Sigue las curvas de temperatura y humedad desde el punto "
                    "de estabilidad para ver cómo termina cada etapa."
                ),
            },
            {
                "icon": "tune",
                "title": "Compara controladores",
                "body": (
                    "Repite con las mismas condiciones iniciales y cambia "
                    "solo el controlador para comparar resultados."
                ),
            },
        ]
        if heat_constraint > 0 or humidity_constraint > 0:
            tips.append(
                {
                    "icon": "shield",
                    "title": "Mira las restricciones simuladas",
                    "body": (
                        f"Se activaron en etapa 3: calor {heat_constraint:.1f}% "
                        f"y humedad {humidity_constraint:.1f}% de las muestras. "
                        "Compáralo con las curvas internas del controlador."
                    ),
                }
            )
        else:
            tips.append(
                {
                    "icon": "air",
                    "title": "Prueba un escenario distinto",
                    "body": (
                        "Activa la perturbación simulada y observa si el "
                        "sistema recupera el mismo comportamiento."
                    ),
                }
            )
        return {
            "tone": "success",
            "title": "¡Ciclo estable en esta simulación!",
            "summary": summary,
            "tips": tips,
        }

    tips = []
    if temperature_violation > 0:
        tips.append(
            {
                "icon": "device_thermostat",
                "title": "Sigue la pista de temperatura",
                "body": (
                    f"La mayor separación de su banda simulada fue "
                    f"{temperature_violation:.2f} °C. Localiza en la curva "
                    "roja cuándo aparece."
                ),
            }
        )
    if humidity_violation > 0:
        tips.append(
            {
                "icon": "water_drop",
                "title": "Sigue la pista de humedad",
                "body": (
                    f"La mayor separación de su banda simulada fue "
                    f"{humidity_violation:.2f} %RH. Ubica el tramo en la "
                    "curva azul."
                ),
            }
        )
    if not isfinite(settling_time):
        tips.append(
            {
                "icon": "explore",
                "title": "Busca el punto de recuperación",
                "body": (
                    "No se alcanzó el criterio de permanencia conjunta hasta "
                    "el cierre. Revisa las curvas de etapa 3."
                ),
            }
        )
    tips.append(
        {
            "icon": "science",
            "title": "Haz una prueba limpia",
            "body": (
                "Repite variando una sola condición simulada cada vez para "
                "ver cuál cambia el resultado."
            ),
        }
    )
    if len(tips) == 1:
        tips.insert(
            0,
            {
                "icon": "monitoring",
                "title": "Inspecciona la trayectoria",
                "body": (
                    "Compara las curvas con las bandas del modelo y observa "
                    "en qué etapa se separan."
                ),
            },
        )

    return {
        "tone": "explore",
        "title": "¡Hay pistas nuevas para explorar!",
        "summary": (
            "Esta corrida no cumplió el criterio simulado de permanencia "
            "conjunta dentro de las bandas hasta el cierre."
        ),
        "tips": tips,
    }
