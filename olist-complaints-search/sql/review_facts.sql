-- Une cada reseña con texto a lo que ocurrió con su pedido.
CREATE OR REPLACE VIEW raw.review_facts AS
WITH items AS (
    SELECT order_id, product_id, seller_id,
           sum(price) OVER (PARTITION BY order_id) AS order_price,
           row_number() OVER (PARTITION BY order_id ORDER BY price DESC, order_item_id) AS position
    FROM raw.order_items
)
SELECT r.review_id, r.order_id, r.review_score AS score,
       trim(regexp_replace(r.review_comment_message, '\s+', ' ', 'g')) AS body,
       CASE WHEN o.order_delivered_customer_date IS NULL THEN 'sin entrega'
            WHEN CAST(o.order_delivered_customer_date AS date) > CAST(o.order_estimated_delivery_date AS date) THEN 'tarde'
            ELSE 'a tiempo' END AS delivery,
       CAST(o.order_delivered_customer_date AS date) - CAST(o.order_estimated_delivery_date AS date) AS delay_days,
       CAST(r.review_creation_date AS date) AS reviewed_on,
       c.customer_state AS state,
       coalesce(t.product_category_name_english, p.product_category_name) AS category,
       i.seller_id, i.order_price
FROM raw.order_reviews r
JOIN raw.orders o ON o.order_id = r.order_id
JOIN raw.customers c ON c.customer_id = o.customer_id
LEFT JOIN items i ON i.order_id = r.order_id AND i.position = 1   -- producto más caro del pedido
LEFT JOIN raw.products p ON p.product_id = i.product_id
LEFT JOIN raw.category_translation t ON t.product_category_name = p.product_category_name
WHERE trim(regexp_replace(r.review_comment_message, '\s+', ' ', 'g')) <> '';
