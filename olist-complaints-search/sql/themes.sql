-- Para cada tema, toma las reseñas más cercanas y mide qué pasó con esos pedidos.
WITH themes AS (
    SELECT * FROM unnest(%(themes)s::text[], %(vectors)s::text[]) AS t(theme, vector)
),
nearest AS (
    SELECT t.theme, r.*
    FROM themes t
    CROSS JOIN LATERAL (
        SELECT score, delivery, delay_days FROM reviews
        ORDER BY embedding <=> t.vector::vector LIMIT %(size)s
    ) r
    UNION ALL
    SELECT '(todas las reseñas)', score, delivery, delay_days FROM reviews
)
SELECT theme, count(*) AS reviews, round(avg(score), 2) AS average_score,
       round(100.0 * avg((delivery <> 'a tiempo')::int), 1) AS late_or_missing_pct,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY delay_days) FILTER (WHERE delivery = 'tarde') AS median_days_late
FROM nearest
GROUP BY theme
ORDER BY late_or_missing_pct DESC;
