-- The store: every indexed document and its chunks, with each chunk's vector. Safe to run again: nothing here
-- changes a table that is already there. Applied by `python -m store.db`. There are no migrations: after changing
-- this file, drop the tables (DROP TABLE chunks, documents), run it again and index the files again.

CREATE EXTENSION IF NOT EXISTS vector;          -- pgvector: the vector type and its distance operators

CREATE TABLE IF NOT EXISTS documents (
    id          text PRIMARY KEY,               -- the parser's id: the first 16 characters of the file's sha256
    name        text NOT NULL,                  -- the file's name, "office_lease.pdf"
    source_path text NOT NULL,                  -- where the file was when it was indexed
    sha256      text NOT NULL,                  -- of the file's bytes: the same hash means the same file, so it is skipped
    pipeline    text NOT NULL,                  -- the code and model that made its chunks and vectors (store/index.py)
    text        text NOT NULL,                  -- the parsed text, which every chunk's start and end point into
    page_starts integer[] NOT NULL,             -- where each page starts in the text; a spreadsheet's sheets are pages
    pages       integer NOT NULL,
    tokens      integer NOT NULL,               -- an estimate of the whole document as sent: every passage with its headings
    indexed_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS documents_sha256 ON documents (sha256);

CREATE TABLE IF NOT EXISTS chunks (
    id           text PRIMARY KEY,
    document_id  text NOT NULL REFERENCES documents (id) ON DELETE CASCADE,   -- a document's chunks go with it
    position     integer NOT NULL,              -- the chunk's place in its document, from 0
    start        integer NOT NULL,              -- its characters in the document's text
    "end"        integer NOT NULL,              -- quoted: END is an SQL word
    page         integer NOT NULL,
    heading      text NOT NULL,
    table_header text NOT NULL,
    text         text NOT NULL,
    embedding    vector(384) NOT NULL,          -- e5-small's vector of the chunk's search text
    UNIQUE (document_id, position)              -- also the index that filters chunks by document
);
