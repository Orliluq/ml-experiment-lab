# Limitaciones

## BAKE-PRO
- **Datos simulados.** Las métricas de cualquier modelo miden cuánto se reconstruye la fórmula del generador, no el desempeño en un horno real.
- **Sin estructura de dependencia.** No hay lotes, turnos ni orden temporal. Una partición aleatoria es la única posible, y no estima la deriva ni la generalización entre lotes.
- **Agregación por etapa.** Hay un valor por etapa, no series temporales, así que no hay telemetría intra-etapa para la detección temprana.
- **Fin de etapa variable.** La etapa 1 puede durar hasta ≈ 3,35 min, así que los momentos de predicción son eventos de fin de etapa, no minutos fijos.
- **Variables muertas.** `time_stage2` y `time_stage3` son constantes; el término `H1 × t3` del generador no aporta variación.
- **Forma funcional impuesta.** La U invertida alrededor del punto medio nominal es un supuesto del generador.
- **Techo conocido.** El techo teórico por escenario (R² ≈ 0,17 / 0,31 / 0,71) existe porque se conoce la fórmula del generador. En un horno real no existe y no es evidencia de desempeño real.
- **Explicabilidad (Notebook 06).** SHAP explica las predicciones del modelo; no recupera los pesos del generador ni implica causalidad. La comparación con el Shapley del generador solo es posible porque los datos son sintéticos.
- **Fuga.** Los 9 criterios de calidad definen el objetivo y no pueden usarse como entradas.

## USDA
- **Estado:** fuente secundaria documentada, **no utilizable por ahora**. No se inventan correspondencias imagen↔etiqueta; solo se reconsidera si los autores publican el mapeo.
- **Sin correspondencia imagen↔etiqueta** en los archivos publicados (82 archivos con 8 nombres distintos y sin carpetas).
- **Muestra mínima:** 2–5 imágenes por clase; 5 pares de imágenes idénticas.
- **Post-horneado:** no sirve para anticipar el resultado del ciclo.
- **Porosidad** derivada por umbralización en MATLAB, no medida físicamente; no es monótona con la puntuación del experto.

## Integración
- **No hay identificador común** entre BAKE-PRO y USDA, por eso no se fusionan.

## Alcance operativo
- El sistema genera predicciones y alertas para el operador. **No controla el horno** ni envía órdenes a actuadores, PLC o SCADA.
