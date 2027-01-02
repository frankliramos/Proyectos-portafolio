# Análisis de ventas por canal con AWS y SQL

[English version](README.md)

¿Qué canal generó más ingresos cada mes? La consulta cruza los pedidos con un catálogo de canales, cuenta las ventas completadas, suma sus importes en pesos chilenos y asigna una posición mensual. Los pedidos cancelados se excluyen y los canales empatados comparten posición.

**Validación** · La consulta se ejecutó en Amazon Athena el 1 de enero de 2027 y devolvió las cuatro filas esperadas. También se prueba en local con SQLite.

**Flujo en AWS** · Amazon S3 almacena los CSV, AWS Glue Data Catalog registra el esquema y Amazon Athena ejecuta la consulta SQL sobre los archivos.

## Datos

| Archivo | Contenido |
|---|---|
| [orders.csv](data/orders/orders.csv) | 10 pedidos sintéticos con fecha ISO (AAAA-MM-DD), canal, estado e importe entero en CLP |
| [channels.csv](data/channels/channels.csv) | Catálogo de 3 canales con identificadores únicos |

## Ejecutar en Athena

El script [athena.sh](athena.sh) usa Bash y AWS CLI v2. Desde esta carpeta puedes revisar los comandos sin cuenta ni credenciales. Sustituye el nombre de ejemplo por el de tu bucket.

```bash
bash athena.sh --dry-run ejemplo-ventas us-east-2
```

El modo `--dry-run` solo imprime los comandos. `QUERY_EXECUTION_ID` representa el identificador que Athena devolvería por cada consulta.

### Presupuesto y costo estimado

Antes de ejecutar, abre **Billing and Cost Management → Budgets**. Crea un presupuesto mensual de costos de 1 USD y configura una alerta por correo al alcanzar el 80 % del gasto real. La alerta puede llegar con retraso y no detiene el gasto. [AWS Budgets](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html)

Una ejecución con estos CSV debería costar menos de 0,01 USD en `us-east-1`. Con la tarifa de referencia de 5 USD por TB, el mínimo facturable de 10 MB por consulta equivale a unos 0,00005 USD para el SELECT. Las sentencias DDL no tienen cargo en Athena. S3 cobra por solicitudes y almacenamiento. La estimación supone que el catálogo se mantiene dentro del primer millón de objetos y accesos gratuitos de Glue. [Athena](https://aws.amazon.com/athena/pricing/) · [S3](https://aws.amazon.com/s3/pricing/) · [Glue](https://aws.amazon.com/glue/pricing/)

### Pasos

1. Configura AWS CLI v2 con un perfil de laboratorio que pueda operar en S3, Athena y Glue Data Catalog. Usa un bucket privado existente en la misma región que Athena. El grupo de trabajo `primary` debe aceptar la ubicación de resultados indicada por el script. [Configuración del grupo de trabajo](https://docs.aws.amazon.com/athena/latest/ug/workgroups-settings-override.html)
2. Ejecuta `bash athena.sh BUCKET REGION` con tus valores. Guarda el ID de 19 dígitos que aparece al inicio, incluso si algún paso falla.
3. El script sube los dos CSV a `portfolio-sales/ID/data/`, ejecuta por separado las tres sentencias de [01_catalog.sql](sql/01_catalog.sql) en la base `portfolio_sales_ID` y espera a que termine cada una. Luego ejecuta [02_monthly_sales.sql](sql/02_monthly_sales.sql) y muestra los resultados. Compara las cuatro filas con la tabla de abajo. Athena deja sus archivos en `portfolio-sales/ID/results/`.

### Limpieza

Sustituye `BUCKET`, `REGION` e `ID` por los valores de la ejecución. Revisa primero los comandos y luego confirma escribiendo el ID cuando el script lo pida.

```bash
bash athena.sh --dry-run cleanup BUCKET REGION ID
bash athena.sh cleanup BUCKET REGION ID
```

La limpieza elimina las tablas externas, la base y los objetos bajo el prefijo exclusivo de esa ejecución. Conserva el bucket. Si el bucket tiene versionado, S3 puede conservar versiones anteriores.

## Resultado

| Ejecución en Athena | Valor |
|---|---|
| Fecha y región | 2027-01-01, `us-east-2` |
| ID de la consulta | `d92f4d94-a842-4314-80dd-ac148af8fa22` |
| Motor | Athena engine version 3 |
| Estado | `SUCCEEDED` |
| Datos leídos | 468 bytes, los dos CSV completos |
| Tiempo total | 905 ms |

Los recursos de AWS se eliminaron después de guardar estos datos.


| Mes | Canal | Pedidos completados | Ingresos (CLP) | Posición |
|---|---|---:|---:|---:|
| 2026-01 | Online | 2 | 40.000 | 1 |
| 2026-01 | Tienda | 1 | 30.000 | 2 |
| 2026-02 | Online | 2 | 40.000 | 1 |
| 2026-02 | Tienda | 2 | 40.000 | 1 |

Online lideró en enero y empató con Tienda en febrero. La consulta excluyó los pedidos cancelados. Marketplace quedó fuera del ranking porque todos sus pedidos estaban cancelados.

Desde esta carpeta, `python3 -m unittest -v` ejecuta la consulta de análisis contra los mismos CSV mediante SQLite y verifica las cuatro filas.

## Panel

[![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-aws-sales.streamlit.app/)

Para ejecutarlo en local:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Filtra por mes, compara los canales y muestra la consulta SQL y la ejecución en Athena. Repite la consulta con SQLite, sin conectarse a AWS. Está en español e inglés.

![Panel](../assets/proyecto5-dashboard.png)

## Estructura del proyecto

```
aws-sales-analytics/
├── app.py                  panel de Streamlit
├── athena.sh               ejecuta y limpia el flujo de Athena
├── data/                   pedidos y canales sintéticos
├── sql/                    catálogo y consulta de ventas mensuales
└── test_monthly_sales.py   comprueba la consulta con SQLite
```
