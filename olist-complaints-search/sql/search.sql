-- Búsqueda híbrida con filtros: orden por significado y por palabras (Reciprocal Rank Fusion).
WITH filtered AS NOT MATERIALIZED (
    SELECT * FROM reviews
    WHERE score <= %(max_score)s
      AND (%(delivery)s::text IS NULL OR delivery = %(delivery)s)
      AND (%(category)s::text IS NULL OR category = %(category)s)
),
semantic AS (
    SELECT review_id, order_id, row_number() OVER (ORDER BY distance) AS position
    FROM (SELECT review_id, order_id, embedding <=> %(vector)s::vector AS distance
          FROM filtered ORDER BY embedding <=> %(vector)s::vector LIMIT 50) AS nearest
),
words AS (
    SELECT review_id, order_id, row_number() OVER (ORDER BY ts_rank_cd(lexemes, q) DESC, review_id, order_id) AS position
    FROM filtered, websearch_to_tsquery('portuguese', %(query)s) AS q
    WHERE lexemes @@ q
    ORDER BY position
    LIMIT 50
)
SELECT r.score, r.delivery, r.delay_days, r.category, r.seller_id, r.body,
       coalesce(1.0 / (60 + s.position), 0) + coalesce(1.0 / (60 + w.position), 0) AS points
FROM semantic s
FULL JOIN words w USING (review_id, order_id)
JOIN reviews r USING (review_id, order_id)
ORDER BY points DESC, review_id, order_id
LIMIT %(limit)s;
