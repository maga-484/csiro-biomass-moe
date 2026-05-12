# CSIRO Biomass MoE

Aplicación de la arquitectura **Shared Expert MoE** al dataset de biomasa de pasturas (CSIRO).

## Estructura

- `data/`: imágenes y CSVs (descargar desde Kaggle)
- `features/`: vectores de características preextraídos
- `shared_expert/`: código de la arquitectura (copiado de `shared-experts-moe`)
- `scripts/`: extracción, catálogo, entrenamiento, evaluación, monitoreo

## Uso

1. Descargar dataset CSIRO desde Kaggle y colocar en `data/`
2. Extraer características: `python scripts/extract_features.py`
3. Construir catálogo de silos: `python scripts/build_catalog.py`
4. Entrenar modelo: `python scripts/train_shared.py`
5. Evaluar: `python scripts/evaluate.py`

## Dependencias

Ver `requirements.txt`.

## Licencia MIT