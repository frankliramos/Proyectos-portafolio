# Ficha del modelo XGBoost de pronóstico de ventas minoristas

[English version](./MODEL_CARD.md)

Franklin Ramos · v1.0 · marzo de 2026 · MIT  
Formato de Mitchell et al. (2019). [Google Model Cards](https://modelcards.withgoogle.com/about)

## Datos y uso previsto

El modelo estima las unidades vendidas por día, tienda y familia de producto durante 15 días. El [notebook 02](./notebooks/02_modelado_ventas.ipynb) registra 2.947.428 filas procesadas.

La exportación de validación abarca 54 tiendas y 33 familias de productos. La tabla procesada tiene 27 columnas. El notebook selecciona variables de ventas y transacciones anteriores, calendario, precio del petróleo, tipo y grupo de tienda, familia y promociones.

| Grupo de variables | Columnas |
|-------------|---------|
| Rezagos de ventas | `sales_lag_16`, `sales_lag_21`, `sales_lag_30` |
| Medias móviles de ventas | `sales_roll_mean_7`, `sales_roll_mean_14`, `sales_roll_mean_30` |
| Rezagos de transacciones | `trans_lag_16`, `trans_lag_21` |
| Medias móviles de transacciones | `trans_roll_mean_7`, `trans_roll_mean_14`, `trans_roll_mean_28` |
| Calendario y petróleo | `month`, `day_of_week`, `is_weekend`, `is_holiday`, `dcoilwtico` |
| Tienda y producto | `store_nbr`, `type`, `cluster`, `family`, `onpromotion` |

La tabla también incluye `year`, `city` y `state`, que quedan fuera de las entradas del modelo.

## Entrenamiento y validación

El ensayo de 15 días ajusta `log1p(sales)` con XGBoost usando `tree_method='hist'`, `device='cuda'`, tasa de aprendizaje de 0,03 y profundidad máxima de 10. El modelo usa los mismos 15 días finales para la parada temprana y para calcular el RMSLE y el WAPE. Por eso, estas métricas no ofrecen una evaluación independiente. El notebook lleva a cero las predicciones negativas en escala logarítmica y aplica `expm1` para recuperar las unidades.

| Evaluación | Métrica | Valor |
|------------|--------|-------|
| Últimos 15 días | RMSLE | 0,40 |
| Últimos 15 días | WAPE | 16,9 % |
| Ensayo de 30 días | RMSE de validación en escala logarítmica | 0,5925 |

El registro del ensayo de 30 días incluye la ronda 1.277. El experimento de 15 días usa una única partición temporal.

## Limitaciones

La validación abarca tiendas y familias de Ecuador. El modelo estima unidades y el panel muestra predicciones guardadas. Queda por evaluar las decisiones de inventario y los horizontes superiores a 15 días. El preprocesamiento desplaza las ventanas móviles 16 observaciones y rellena los valores de transacciones faltantes con promedios por tienda antes de la división temporal.

Sin el CSV, el panel público muestra los valores de validación fijos del código (RMSLE de 0,40 y WAPE de 16,9 %). Con `dashboard/data_forecast.csv`, muestra además las ventas diarias y el error por tienda y categoría.

## Referencias

- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
- [Competencia Store Sales de Kaggle y datos de Corporación Favorita](https://www.kaggle.com/c/store-sales-time-series-forecasting)
