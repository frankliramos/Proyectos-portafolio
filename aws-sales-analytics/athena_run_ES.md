# Ejecución en Athena del 2027-01-01

[English](athena_run.md)

Transcripción de la salida registrada de `athena.sh` (pedidos sintéticos), no es una exportación de AWS. Los recursos de AWS se borraron después. Los nombres de campo se conservan como en la consola.

| Campo | Valor |
|---|---|
| query_id | d92f4d94-a842-4314-80dd-ac148af8fa22 |
| status | SUCCEEDED |
| type | DML |
| engine | Athena engine version 3 |
| region | us-east-2 |
| bytes scanned | 468 |
| time (ms) | 905 |
| submitted | 2027-01-01T19:45:42.184-03:00 |
| database | portfolio_sales_2027010119453028846 |

| sales_month | channel_name | completed_orders | revenue_clp | revenue_rank |
|---|---|---|---|---|
| 2026-01 | Online | 2 | 40000 | 1 |
| 2026-01 | Tienda | 1 | 30000 | 2 |
| 2026-02 | Online | 2 | 40000 | 1 |
| 2026-02 | Tienda | 2 | 40000 | 1 |
