-- Búsqueda híbrida: se combinan el orden por significado y el orden por palabras (Reciprocal Rank Fusion).
WITH semantica AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> %(vector)s::vector) AS puesto
    FROM documentos
    WHERE coleccion = %(coleccion)s AND estrellas BETWEEN %(min)s AND %(max)s
    ORDER BY embedding <=> %(vector)s::vector
    LIMIT 50
),
palabras AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(lexico, q) DESC, id) AS puesto
    FROM documentos, websearch_to_tsquery('spanish', %(consulta)s) AS q
    WHERE coleccion = %(coleccion)s AND estrellas BETWEEN %(min)s AND %(max)s AND lexico @@ q
    ORDER BY ts_rank_cd(lexico, q) DESC, id
    LIMIT 50
)
SELECT d.id, d.estrellas, d.texto,
       coalesce(1.0 / (60 + s.puesto), 0) + coalesce(1.0 / (60 + p.puesto), 0) AS puntaje
FROM semantica s
FULL JOIN palabras p USING (id)
JOIN documentos d ON d.coleccion = %(coleccion)s AND d.id = coalesce(s.id, p.id)
ORDER BY puntaje DESC, d.id
LIMIT %(limite)s;
