# Análisis de ventas por canal con AWS y SQL

¿Qué canal generó más ingresos cada mes? La consulta cruza los pedidos con un catálogo de canales, cuenta las ventas completadas, suma sus importes en pesos chilenos y asigna una posición mensual. Los pedidos cancelados se excluyen y los canales empatados comparten posición.

**Validación** · La consulta de ventas solo se probó en local con SQLite. La ejecución en Amazon Athena está pendiente.

**Flujo previsto en AWS** · Amazon S3 almacenará los CSV, AWS Glue Data Catalog registrará el esquema y Amazon Athena ejecutará la consulta SQL sobre los archivos.

## Datos

| Archivo | Contenido |
|---|---|
| [orders.csv](data/orders/orders.csv) | 10 pedidos sintéticos con fecha ISO (AAAA-MM-DD), canal, estado e importe entero en CLP |
| [channels.csv](data/channels/channels.csv) | Catálogo de 3 canales con identificadores únicos |

## Ejecutar en AWS

1. Usa una cuenta de laboratorio con permisos para S3, Athena y Glue Data Catalog. Crea un bucket privado dedicado al proyecto y mantenlo en la misma región que Athena.
2. Sube los archivos a `portfolio-sales/data/orders/orders.csv` y `portfolio-sales/data/channels/channels.csv` dentro del bucket. Athena lee el contenido del prefijo de cada tabla. [Tablas externas en Athena](https://docs.aws.amazon.com/athena/latest/ug/creating-tables.html).
3. Selecciona un grupo de trabajo de Athena con resultados administrados o configura `s3://TU-BUCKET/portfolio-sales/results/` como ubicación de resultados si el grupo usa S3. [Ubicación de resultados](https://docs.aws.amazon.com/athena/latest/ug/query-results-specify-location.html).
4. En [01_catalog.sql](sql/01_catalog.sql), cambia las dos apariciones de `REEMPLAZA-BUCKET` por el nombre del bucket. En el editor de Athena, selecciona `AwsDataCatalog` y ejecuta las tres sentencias por separado, en orden.
5. Selecciona la base `portfolio_sales` y ejecuta [02_monthly_sales.sql](sql/02_monthly_sales.sql). Compara las filas con la tabla de abajo. Guarda el CSV de resultados y registra el motor de Athena y los bytes escaneados para documentar la ejecución.
6. Al terminar, elimina las tablas `orders` y `channels` y luego la base `portfolio_sales`. En S3, vacía y elimina el bucket si lo creaste para el ejercicio. Eliminar las tablas externas retira sus metadatos de Glue. [Comportamiento de tablas externas](https://docs.aws.amazon.com/athena/latest/ug/creating-tables.html).

## Resultado esperado

| Mes | Canal | Pedidos completados | Ingresos (CLP) | Posición |
|---|---|---:|---:|---:|
| 2026-01 | Online | 2 | 40.000 | 1 |
| 2026-01 | Tienda | 1 | 30.000 | 2 |
| 2026-02 | Online | 2 | 40.000 | 1 |
| 2026-02 | Tienda | 2 | 40.000 | 1 |

En la prueba local, Online lideró en enero y empató con Tienda en febrero. La consulta excluyó los pedidos cancelados. Marketplace quedó fuera del ranking porque todos sus pedidos estaban cancelados.

Desde esta carpeta, `python3 -m unittest -v` ejecuta la consulta de análisis contra los mismos CSV mediante SQLite y verifica las cuatro filas.

## English summary

Monthly sales analysis with synthetic order and channel data. The planned AWS workflow uses Amazon S3 for the CSV files, AWS Glue Data Catalog for the schemas and Amazon Athena for the SQL query. The query joins both tables, filters completed orders and ranks channels by monthly revenue, preserving ties. The query has only been tested locally with SQLite. The Athena run is pending. Run `python3 -m unittest -v` to check the four expected rows.
