# Predicción de churn – Telecomunicaciones

[English version](README.md)

Modelo de churn para una empresa de telecomunicaciones, construido con XGBoost sobre el dataset IBM Telco Customer Churn. Ordena a los clientes según su riesgo de irse, muestra qué variables pesan más y da una cifra aproximada de lo que una campaña de retención podría ahorrar o perder.

## El problema

El churn reduce los ingresos recurrentes y cada cliente perdido hay que reemplazarlo con un costo. La idea es ordenar a los clientes para que un equipo de retención empiece por los que tienen más probabilidad de irse.

## Datos

- Fuente: IBM Telco Customer Churn (archivo Excel, 7.043 clientes)
- Variable objetivo: `Churn Value`
- Variables: contrato, antigüedad, cargos, servicios y datos demográficos
- Se descartan `Churn Score`, `CLTV`, `Churn Label` y `Churn Reason` porque filtran el objetivo. Un test lo comprueba (`tests/test_leakage.py`).

### Momento de la predicción

IBM documenta el corte como el cierre del trimestre fiscal Q3, sin indicar el año. `Tenure Months` y `Total Charges` se calculan hasta esa fecha, así que predecir en otro momento haría que esas dos variables no sean comparables con las del entrenamiento. Fuente: [IBM Community, Telco customer churn (2019)](https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113).

## Método

- Los datos se dividen 60/20/20 en entrenamiento, validación y prueba, estratificados por churn. El número de rondas de boosting se elige con parada temprana sobre validación. El conjunto de prueba se usa una sola vez, al final.
- XGBoost se compara con una regresión logística y con un clasificador de referencia (dummy), con validación cruzada de 5 folds repetida dos veces.
- Los intervalos de confianza salen de un bootstrap sobre el conjunto de prueba.
- El umbral de decisión se elige en validación maximizando el beneficio esperado, con supuestos explícitos de costo de la oferta y tasa de éxito.
- La importancia de las variables se reporta por gain y con SHAP.

## Resultados (conjunto de prueba, 20 %)

- ROC-AUC **0,8566** (IC del 95 %: 0,8363–0,8765), PR-AUC **0,6711**, Brier **0,1324**.
- Precision@10 % de **78,01 %** entre los 141 clientes de mayor riesgo.
- Con el umbral elegido (**0,7368**) el recall es de **21,66 %** y la precisión de **81,82 %**: el modelo detecta **81 de los 374** clientes que se fueron.

Validación cruzada (5 folds × 2 repeticiones, media ± desviación estándar):

| Modelo | ROC-AUC | PR-AUC |
| --- | ---: | ---: |
| XGBoost | 0,8622 ± 0,0108 | 0,6850 ± 0,0210 |
| Regresión logística | 0,8582 ± 0,0099 | 0,6765 ± 0,0208 |
| Clasificador dummy | 0,5000 ± 0,0000 | 0,2654 ± 0,0001 |

XGBoost solo supera ligeramente a la regresión logística, y la diferencia es menor que la desviación estándar de cualquiera de las dos métricas. Con este dataset, el modelo más simple sería una opción perfectamente razonable.

### Ahorro: un escenario sin verificar, no un resultado

Según los supuestos, el ahorro neto anualizado va de **−12.222,60 a +17.369,91 USD**, de modo que la campaña también podría dar pérdidas. El escenario supone que se retiene entre el 15 % y el 35 % de los clientes contactados y que cada oferta cuesta entre el 10 % y el 25 % del cargo mensual, incluidas las ofertas enviadas a falsos positivos. Esos rangos salen de fuentes de baja calidad (GrowSurf, Paylode) y no los he verificado.

Los números completos están en [`results/metrics.json`](results/metrics.json).

## Estructura

```
customer-churn-prediction/
├── app.py            app de Streamlit
├── panel/            archivos de la interfaz
├── notebooks/        análisis exploratorio
├── reports/          resumen ejecutivo en ambos idiomas
├── results/          metrics.json generado por el pipeline
├── src/              carga de datos, preprocesamiento, modelado y métricas de negocio
└── tests/            test de fuga de datos y prueba rápida del pipeline
```

## Cómo ejecutarlo

Clona el repositorio completo para incluir `portfolio_ui/`. Guarda el archivo de IBM en `data/raw/Telco_customer_churn.xlsx`.

```bash
python -m pip install -r requirements.txt   # fija xgboost==3.1.3
python -m src.pipeline                      # entrena y escribe models/ y results/
python -m pytest -q tests
streamlit run app.py
```

[Resumen ejecutivo](./reports/Executive_Summary_ES.md)

## Limitaciones

- Con el umbral elegido el recall es bajo: la mayoría de los clientes que se van no quedan marcados.
- Es una sola foto de un solo dataset, sin más información sobre la fecha de los datos que el trimestre.
- Los supuestos de negocio del escenario de ahorro no están verificados.
