# Orquestación multimodal de DISASTER AI

Este documento describe cómo el prototipo conecta la recepción de evidencias, el análisis por modalidad, la fusión de resultados y la verificación humana. La arquitectura sigue el diseño y los límites reportados en [`DISASTER_AI_v3.ipynb`](./Notebooks/DISASTER_AI_v3.ipynb).

## Flujo general

```mermaid
flowchart TD
    U[Interfaz web o cliente HTTP] --> API[API FastAPI]
    API --> V[Validación de entradas]
    V --> IMG[Imagen: clasificador visual]
    V --> VID[Video: muestreo de fotogramas y clasificador visual]
    V --> TXT[Texto: XLM-R y reglas léxicas]
    V --> AUD[Audio de voz: Whisper y análisis del texto]
    V --> AST[Audio ambiental: AST]
    V --> MET[Coordenadas y fecha: contexto NASA POWER]
    IMG --> F[Fusión auditable]
    VID --> F
    TXT --> F
    AUD --> F
    AST --> F
    MET --> F
    F --> R[Reporte: tipo estimado, prioridad y evidencias]
    R --> DB[Persistencia SQLite y bitácora]
    R --> H[Verificación pendiente]
    H --> OP[Operador autorizado]
    OP --> DB
```

La interfaz web y los clientes HTTP consumen la misma API. Las modalidades pueden faltar; la fusión registra cuáles se usaron y cuáles no estuvieron disponibles.

## Análisis por modalidad

| Entrada | Procesamiento | Aporte a la orquestación |
|---|---|---|
| Imagen | Clasificador visual EfficientNet-B0 | Apoyo a tipo de evento y evidencia visual |
| Video | Muestreo de fotogramas con OpenCV y clasificador visual | Resumen de evidencia visual a partir de fotogramas |
| Texto | XLM-R y reglas léxicas auditables | Tipo candidato y señales de riesgo, ayuda o daño |
| Audio de voz | Whisper transcribe; el texto transcrito pasa al análisis de texto | Evidencia textual derivada de voz |
| Audio ambiental | AST clasifica sonidos como fuego, lluvia, tormenta, viento u otros | Apoyo débil al tipo; no transcribe voz |
| Coordenadas y fecha | NASA POWER y modelos de series temporales | Contexto meteorológico reciente; nunca determina por sí solo el tipo del incidente |

El clasificador de texto fue entrenado con categorías humanitarias en inglés. El análisis léxico español es una ayuda basada en reglas, y no equivale a una evaluación de modelos en español. Whisper se integró funcionalmente, pero no se midió WER con grabaciones reales.

## Fusión y prioridad

1. Cada modalidad aporta evidencia con un significado propio. El sistema no suma directamente probabilidades de tareas distintas.
2. El apoyo a cada tipo se combina mediante una regla tipo *noisy-OR*, con factores de fiabilidad por modalidad y un tope de 0.97. El umbral para declarar un tipo es 0.35; si el apoyo es insuficiente, el resultado queda indeterminado.
3. Si modalidades visuales o textuales apoyan tipos distintos, se registra el conflicto, se resta prioridad y el tipo puede quedar indeterminado para revisión.
4. La prioridad se calcula con reglas trazables: señales de riesgo para personas, solicitud de ayuda, daños, evidencia visual, corroboración, audio y contexto. Las reglas activadas y los topes aplicados quedan en el reporte.
5. Se limita la contribución acumulada de señales textuales para no contar varias señales del mismo texto como fuentes independientes. Sin evidencia propia de incidente, la prioridad queda Informativa; una sola modalidad no puede producir prioridad Crítica.

Los pesos, umbrales y niveles son supuestos internos del prototipo, no una escala oficial ni una calibración con decisiones reales de operadores. La confianza resultante tampoco es una probabilidad calibrada de que el desastre haya ocurrido.

## Reporte, persistencia y revisión humana

El reporte integrado incluye el tipo estimado y sus candidatos, la confianza orientativa, el nivel y puntaje de prioridad, las reglas activadas, las modalidades usadas y faltantes, alertas y entidades sugeridas. La verificación siempre comienza como `pendiente`; solo un operador autenticado puede confirmarla, descartarla o solicitar más información. Los cambios de estado se guardan en SQLite junto con una bitácora.

Las sugerencias de derivación no implican conexión oficial con Defensa Civil, COEL, COER, bomberos u otras autoridades. El sistema apoya la revisión y no confirma emergencias ni sustituye a las autoridades competentes.

## Modelos y despliegue

FastAPI expone las predicciones por modalidad y el endpoint de reporte integrado. La aplicación web consume esa API. Los modelos locales se validan mediante `manifest.json` y huellas SHA-256 para comprobar que coincidan con los artefactos registrados. El notebook documenta entrenamiento, evaluación y registro en MLflow; los pesos de modelos y las bases locales no forman parte de esta documentación.

La fusión se probó con escenarios funcionales diseñados. El informe no presenta una evaluación cuantitativa de extremo a extremo con reportes multimodales reales etiquetados.

## Referencias del proyecto

- Notebook de entrenamiento y MLOps: [`DISASTER_AI_v3.ipynb`](./Notebooks/DISASTER_AI_v3.ipynb).
- Informe: describe la arquitectura y el flujo de procesamiento en las figuras 1 y 2.
