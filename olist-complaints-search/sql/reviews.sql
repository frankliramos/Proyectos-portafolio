CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS reviews (
    review_id   text NOT NULL,
    order_id    text NOT NULL,
    score       smallint NOT NULL CHECK (score BETWEEN 1 AND 5),
    body        text NOT NULL,
    delivery    text NOT NULL CHECK (delivery IN ('a tiempo', 'tarde', 'sin entrega')),
    delay_days  int,
    reviewed_on date NOT NULL,
    state       text NOT NULL,
    category    text,
    seller_id   text,
    order_price numeric,
    embedding   vector(768) NOT NULL,
    lexemes     tsvector GENERATED ALWAYS AS (to_tsvector('portuguese', body)) STORED,
    PRIMARY KEY (review_id, order_id)
);
