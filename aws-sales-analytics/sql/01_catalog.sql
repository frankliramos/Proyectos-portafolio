CREATE DATABASE IF NOT EXISTS portfolio_sales;

CREATE EXTERNAL TABLE IF NOT EXISTS portfolio_sales.orders (
    order_id BIGINT,
    order_date STRING,
    channel_id STRING,
    status STRING,
    amount_clp BIGINT
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 's3://REEMPLAZA-BUCKET/portfolio-sales/data/orders/'
TBLPROPERTIES ('skip.header.line.count' = '1');

CREATE EXTERNAL TABLE IF NOT EXISTS portfolio_sales.channels (
    channel_id STRING,
    channel_name STRING
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 's3://REEMPLAZA-BUCKET/portfolio-sales/data/channels/'
TBLPROPERTIES ('skip.header.line.count' = '1');
