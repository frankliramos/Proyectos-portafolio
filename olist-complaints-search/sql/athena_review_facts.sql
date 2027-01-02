-- La misma unión que review_facts.sql, en el dialecto de Athena. Las tablas de origen solo tienen texto.
CREATE TABLE review_facts
WITH (format = 'PARQUET', external_location = '{location}') AS
WITH items AS (
    SELECT order_id, product_id, seller_id,
           sum(CAST(price AS decimal(12, 2))) OVER (PARTITION BY order_id) AS order_price,
           row_number() OVER (PARTITION BY order_id
                              ORDER BY CAST(price AS decimal(12, 2)) DESC, CAST(order_item_id AS integer)) AS position
    FROM order_items
),
deliveries AS (
    SELECT order_id, customer_id,
           CAST(CAST(order_delivered_customer_date AS timestamp) AS date) AS delivered_on,
           CAST(CAST(order_estimated_delivery_date AS timestamp) AS date) AS estimated_on
    FROM orders
)
SELECT r.review_id, r.order_id, CAST(r.review_score AS integer) AS score,
       trim(regexp_replace(r.review_comment_message, '\s+', ' ')) AS body,
       CASE WHEN o.delivered_on IS NULL THEN 'sin entrega'
            WHEN o.delivered_on > o.estimated_on THEN 'tarde'
            ELSE 'a tiempo' END AS delivery,
       date_diff('day', o.estimated_on, o.delivered_on) AS delay_days,
       CAST(CAST(r.review_creation_date AS timestamp) AS date) AS reviewed_on,
       c.customer_state AS state,
       coalesce(t.product_category_name_english, p.product_category_name) AS category,
       i.seller_id, i.order_price
FROM order_reviews r
JOIN deliveries o ON o.order_id = r.order_id
JOIN customers c ON c.customer_id = o.customer_id
LEFT JOIN items i ON i.order_id = r.order_id AND i.position = 1
LEFT JOIN products p ON p.product_id = i.product_id
LEFT JOIN category_translation t ON t.product_category_name = p.product_category_name
WHERE trim(regexp_replace(r.review_comment_message, '\s+', ' ')) <> ''
