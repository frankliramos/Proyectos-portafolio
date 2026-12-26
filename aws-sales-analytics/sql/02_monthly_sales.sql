WITH monthly_sales AS (
    SELECT
        SUBSTR(o.order_date, 1, 7) AS sales_month,
        c.channel_name,
        COUNT(*) AS completed_orders,
        SUM(o.amount_clp) AS revenue_clp
    FROM orders AS o
    JOIN channels AS c ON c.channel_id = o.channel_id
    WHERE o.status = 'completed'
    GROUP BY SUBSTR(o.order_date, 1, 7), c.channel_name
)
SELECT
    sales_month,
    channel_name,
    completed_orders,
    revenue_clp,
    DENSE_RANK() OVER (PARTITION BY sales_month ORDER BY revenue_clp DESC) AS revenue_rank
FROM monthly_sales
ORDER BY sales_month, revenue_rank, channel_name;
