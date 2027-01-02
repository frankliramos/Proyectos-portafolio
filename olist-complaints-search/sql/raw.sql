-- Tablas con las mismas columnas que los CSV de Olist.
CREATE SCHEMA IF NOT EXISTS raw;
CREATE TABLE IF NOT EXISTS raw.customers (
    customer_id text PRIMARY KEY, customer_unique_id text, customer_zip_code_prefix text,
    customer_city text, customer_state text);
CREATE TABLE IF NOT EXISTS raw.orders (
    order_id text PRIMARY KEY, customer_id text, order_status text, order_purchase_timestamp timestamp,
    order_approved_at timestamp, order_delivered_carrier_date timestamp,
    order_delivered_customer_date timestamp, order_estimated_delivery_date timestamp);
CREATE TABLE IF NOT EXISTS raw.order_items (
    order_id text, order_item_id int, product_id text, seller_id text, shipping_limit_date timestamp,
    price numeric, freight_value numeric, PRIMARY KEY (order_id, order_item_id));
CREATE TABLE IF NOT EXISTS raw.products (
    product_id text PRIMARY KEY, product_category_name text, product_name_lenght int,
    product_description_lenght int, product_photos_qty int, product_weight_g int, product_length_cm int,
    product_height_cm int, product_width_cm int);
CREATE TABLE IF NOT EXISTS raw.category_translation (
    product_category_name text PRIMARY KEY, product_category_name_english text);
-- review_id se repite en pedidos distintos: la clave es el par.
CREATE TABLE IF NOT EXISTS raw.order_reviews (
    review_id text, order_id text, review_score smallint, review_comment_title text,
    review_comment_message text, review_creation_date timestamp, review_answer_timestamp timestamp,
    PRIMARY KEY (review_id, order_id));
