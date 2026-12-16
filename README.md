# Proyecto DESASTER AI

Sistema multimodal para analizar y priorizar reportes de desastres naturales mediante imagen, series temporales, texto y audio.

## Versiones

- [`DISASTER_AI_v1.ipynb`](./Notebooks/DISASTER_AI_v1.ipynb): primera versión del notebook de entrenamiento y despliegue.
- [`DISASTER_AI_v2.ipynb`](./Notebooks/DISASTER_AI_v2.ipynb): segunda versión del notebook.
- [`DISASTER_AI_v3.ipynb`](./Notebooks/DISASTER_AI_v3.ipynb): versión corregida para nuevo entrenamiento, con ajustes de evaluación, fusión y MLOps.

## Informe

- [Informe técnico](./disaster_ai_overleaf__1_.pdf)
- [Versión anterior del informe](./Informes/disaster_ai_Grupo3_.pdf)

## Arquitectura y orquestación

El flujo de recepción, análisis multimodal, fusión de evidencias y verificación humana está descrito en [`ORQUESTACION.md`](./ORQUESTACION.md).

## Aplicación SENTINEL

El código fuente del prototipo SENTINEL se conserva como subproyecto en [`sentinel-main/`](./sentinel-main/). Sus instrucciones de instalación, configuración, límites y pruebas están en [`sentinel-main/sentinel_app/README.md`](./sentinel-main/sentinel_app/README.md). Los pesos de modelos no se incluyen; revisa las licencias indicadas antes de usar artefactos externos.

## Uso

1. Abre la versión deseada dentro de `Notebooks/` en Google Colab.
2. Selecciona una ejecución con GPU T4.
3. Ejecuta las celdas en orden.
4. Revisa las fuentes, licencias y requisitos de cada dataset antes de usar los resultados.

## Alcance

Este proyecto es una herramienta de apoyo. Las predicciones no sustituyen la evaluación de operadores humanos ni la confirmación de una emergencia real.
