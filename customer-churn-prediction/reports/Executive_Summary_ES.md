# Predicción de abandono en telecomunicaciones

[English version](./Executive_Summary.md)

## Resumen ejecutivo

El modelo señala a los clientes con más riesgo de cancelar para que el equipo de retención pueda priorizar. Se evaluó en un conjunto de prueba estratificado del 20 %, después de excluir `Churn Score`, `CLTV`, `Churn Label` y `Churn Reason`, que filtran el objetivo.

## El problema

La tasa de churn del dataset es del 26,54 %. Cada cliente que se va supone ingresos mensuales perdidos y un costo de adquisición que hay que volver a pagar para reemplazarlo. Los clientes que se fueron representaban unos 139.130,85 USD al mes.

## Qué se hizo

El modelo XGBoost calcula la probabilidad de abandono de cada cliente. El pipeline agrupa a los clientes por riesgo bajo, medio y alto, mide la importancia de las variables con gain y SHAP y estima el ahorro neto de una campaña bajo supuestos explícitos.

## Escenario de ahorro sin verificar

El ahorro neto anualizado va de **−12.222,60 a +17.369,91 USD**, de modo que la campaña también podría dar pérdidas. Se supone que se retiene entre el 15 % y el 35 % de los clientes contactados y que cada oferta cuesta entre el 10 % y el 25 % del cargo mensual. El costo se aplica a todas las ofertas, incluidas las enviadas a falsos positivos, y la anualización supone 12 meses con el mismo resultado neto.

Estos rangos salen de fuentes de baja calidad (GrowSurf, Paylode) y no están verificados.

## Motivos de abandono

El análisis descriptivo de `Churn Reason` en el archivo de IBM identifica los tres motivos más frecuentes entre los 1.869 clientes que se fueron.

1. Actitud del personal de soporte (10,3 %).
2. Un competidor ofrece mayor velocidad de descarga (10,1 %).
3. Un competidor ofrece más datos (8,7 %).

## Rendimiento del modelo

- ROC-AUC **0,8566** (IC del 95 %: 0,8363–0,8765), PR-AUC **0,6711**, Brier **0,1324**.
- Precision@10 % de **78,01 %** entre los 141 clientes de mayor riesgo.
- Con el umbral elegido (**0,7368**) el recall es de **21,66 %** y la precisión de **81,82 %**: se detectan **81 de los 374** clientes que se fueron.

Validación cruzada (5 folds × 2 repeticiones, media ± desviación estándar):

| Modelo | ROC-AUC | PR-AUC |
| --- | ---: | ---: |
| XGBoost | 0,8622 ± 0,0108 | 0,6850 ± 0,0210 |
| Regresión logística | 0,8582 ± 0,0099 | 0,6765 ± 0,0208 |
| Clasificador dummy | 0,5000 ± 0,0000 | 0,2654 ± 0,0001 |

XGBoost solo supera ligeramente a la regresión logística, y la diferencia es menor que la desviación estándar. La regresión logística es una alternativa más simple.

## Segmentación por riesgo

En el conjunto de prueba, 882 clientes quedaron en riesgo bajo, 402 en medio y 125 en alto.

## Variables más importantes

- Mayor gain: `Contract_Month-to-month` (91,2156), `Online Security_No` (26,3041) e `Internet Service_Fiber optic` (20,4171).
- Mayor media de SHAP absoluto en test: `Contract_Month-to-month` (0,6555), `Tenure Months` (0,3947) y `Dependents_No` (0,3643).

Las cifras y los rankings completos están en [`results/metrics.json`](../results/metrics.json).

## Ideas de retención por segmento

Estas son acciones propuestas.

- **Riesgo alto:** llamada personalizada en las siguientes 48 horas, oferta de pasar a un contrato anual con descuento y soporte técnico prioritario.
- **Riesgo medio:** correo con beneficios exclusivos y una encuesta corta de satisfacción para detectar fricciones.
- **Riesgo bajo:** programa de fidelización y venta cruzada de servicios adicionales.

## Cómo reproducirlo

Pipeline modular en Python (`src/`), con XGBoost y parada temprana sobre validación. Desde el directorio del proyecto:

```bash
python -m pip install -r requirements.txt   # fija xgboost==3.1.3
python -m src.pipeline
```

## Limitaciones

- Con el umbral elegido, la mayoría de los clientes que se van pasan inadvertidos.
- Los supuestos del escenario de ahorro no están verificados.
- Los datos son una sola foto de un solo dataset.
