# Análisis de consistencia de predicciones

## Muestra analizada
- Imagen: `ID1001187975.jpg`
- Predicciones del modelo (SharedExpertMoE, sin post-procesamiento):

| Variable | Valor predicho (g) |
|----------|-------------------|
| Dry_Green_g | 24.754 |
| Dry_Dead_g | 38.956 |
| Dry_Clover_g | 0.462 |
| GDM_g | 21.852 |
| Dry_Total_g | 61.637 |

## Relaciones esperadas (definición del dataset)

- `GDM_g` = `Dry_Green_g` + `Dry_Clover_g` → se espera ≈ 25.216 g
- `Dry_Total_g` = `Dry_Green_g` + `Dry_Dead_g` + `Dry_Clover_g` → se espera ≈ 64.172 g

## Discrepancias encontradas

| Relación | Valor esperado | Valor predicho | Diferencia |
|----------|----------------|----------------|------------|
| GDM_g | 25.216 | 21.852 | -3.364 g |
| Dry_Total_g | 64.172 | 61.637 | -2.535 g |

## ¿Por qué ocurre esto?

El modelo fue entrenado para minimizar la **pérdida ponderada** según los pesos de evaluación de Kaggle:
- `Dry_Total_g`: 0.5
- `GDM_g`: 0.2
- Los tres componentes individuales: 0.1 cada uno.

Para mejorar la precisión del total (que tiene mayor peso), el modelo "sacrifica" la precisión de los componentes individuales, permitiendo que la suma de éstos no coincida exactamente con el total. Es una **decisión de optimización matemática**, no un error del modelo.

## Solución: post-procesamiento

Se puede forzar la consistencia después de la inferencia:

```python
df['Dry_Total_g'] = df['Dry_Green_g'] + df['Dry_Dead_g'] + df['Dry_Clover_g']
df['GDM_g'] = df['Dry_Green_g'] + df['Dry_Clover_g']