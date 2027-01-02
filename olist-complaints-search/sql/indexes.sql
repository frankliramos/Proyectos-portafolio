CREATE INDEX IF NOT EXISTS reviews_embedding ON reviews USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS reviews_lexemes ON reviews USING gin (lexemes);
ANALYZE reviews;
