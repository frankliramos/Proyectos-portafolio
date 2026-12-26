CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documentos (
    coleccion  text NOT NULL,
    id         text NOT NULL,
    texto      text NOT NULL,
    estrellas  smallint CHECK (estrellas BETWEEN 1 AND 5),
    embedding  vector(768) NOT NULL,
    lexico     tsvector GENERATED ALWAYS AS (to_tsvector('spanish', texto)) STORED,
    PRIMARY KEY (coleccion, id)
);

CREATE INDEX IF NOT EXISTS documentos_embedding ON documentos USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS documentos_lexico ON documentos USING gin (lexico);
