"""The store (step 21's storage, built early): every indexed document and its chunks in Postgres, each chunk with its
vector, so a file is parsed and embedded once and later work finds it by its document id.

    python -m store.db          # create the tables; safe to run again

DATABASE_URL in the repo's .env names the database, such as postgresql:///docqa?host=/tmp.
"""
import hashlib
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from answer.tables import SPREADSHEETS
from shapes import CHARS_PER_TOKEN, Chunk, Document

SCHEMA = Path(__file__).with_name("schema.sql")

load_dotenv(Path(__file__).parent.parent / ".env")      # reads DATABASE_URL from the repo's .env file


def connect() -> psycopg.Connection:
    """A new connection. In a with block, everything inside is one transaction: committed at the end of the block, or
    rolled back if anything in it raises."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        sys.exit("No database: create a file named .env in the repo folder containing DATABASE_URL=postgresql:///docqa")
    return psycopg.connect(url)


def setup() -> None:
    with connect() as connection:
        connection.execute(SCHEMA.read_text())


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_vector(vector) -> str:
    """A vector in pgvector's text form, "[0.1,0.2,...]". Each number is written so it reads back exactly."""
    return "[" + ",".join(str(float(number)) for number in vector) + "]"


def find(sha256: str, pipeline: str) -> str | None:
    """The id of the stored document with this hash, made by this pipeline, or None."""
    with connect() as connection:
        row = connection.execute("SELECT id FROM documents WHERE sha256 = %s AND pipeline = %s",
                                 (sha256, pipeline)).fetchone()
    return row[0] if row else None


def move(document_id: str, source: str, name: str) -> None:
    """A stored file met at a path or under a name it wasn't indexed with: its document follows it there, and a version
    indexed earlier from that path goes, as when a file changes."""
    with connect() as connection:
        connection.execute("DELETE FROM documents WHERE source_path = %s AND id <> %s", (source, document_id))
        connection.execute("UPDATE documents SET source_path = %s, name = %s WHERE id = %s",
                           (source, name, document_id))


def save(document: Document, chunks: list[Chunk], vectors, source: str, sha256: str, pipeline: str) -> None:
    """Write a document and its chunks, each with its vector, replacing any earlier version from the same source. One
    transaction: if anything fails part way, all of it is rolled back, and the earlier version is still there whole."""
    tokens = round(sum(len(chunk.search_text) for chunk in chunks) / CHARS_PER_TOKEN)
    with connect() as connection, connection.cursor() as cursor:
        cursor.execute("DELETE FROM documents WHERE source_path = %s OR id = %s", (source, document.id))
        cursor.execute("INSERT INTO documents (id, name, source_path, sha256, pipeline, text, page_starts, pages, "
                       "tokens) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                       (document.id, document.name, source, sha256, pipeline, document.text, document.page_starts,
                        len(document.page_starts), tokens))
        # COPY streams all the rows in one command, where an INSERT per chunk would wait for the server each time.
        with cursor.copy('COPY chunks (id, document_id, position, start, "end", page, heading, table_header, text, '
                         'embedding) FROM STDIN') as copy:
            for position, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
                copy.write_row((chunk.id, document.id, position, chunk.start, chunk.end, chunk.page, chunk.heading,
                                chunk.table_header, chunk.text, as_vector(vector)))


def load_documents(ids: list[str]) -> list[Document]:
    """The stored documents, in the order of ids. A KeyError names any id that isn't stored."""
    with connect() as connection:
        rows = connection.execute("SELECT id, name, text, page_starts FROM documents WHERE id = ANY(%s)",
                                  (list(ids),)).fetchall()
    found = {row[0]: Document(*row) for row in rows}         # the columns are in the dataclass's order
    missing = [document_id for document_id in ids if document_id not in found]
    if missing:
        raise KeyError(f"not in the store: {', '.join(missing)}")
    return [found[document_id] for document_id in dict.fromkeys(ids)]


def load_chunks(ids: list[str]) -> list[Chunk]:
    """The chunks of these documents and no others: the documents in the order of ids, each one's chunks in order."""
    with connect() as connection:
        rows = connection.execute('SELECT id, document_id, start, "end", page, heading, table_header, text FROM chunks '
                                  "WHERE document_id = ANY(%s) ORDER BY array_position(%s::text[], document_id), position",
                                  (list(ids), list(ids))).fetchall()
    return [Chunk(*row) for row in rows]


def source_files(ids: list[str]) -> list[Path]:
    """The files these documents were indexed from. The tables tool reads the spreadsheets among them, so each
    spreadsheet is checked to hold the same bytes as when it was indexed; it never reads the others."""
    with connect() as connection:
        rows = connection.execute("SELECT source_path, sha256 FROM documents WHERE id = ANY(%s)", (list(ids),)).fetchall()
    for source, sha256 in rows:
        path = Path(source)
        if path.suffix.lower() in SPREADSHEETS and not (path.is_file() and file_hash(path) == sha256):
            raise RuntimeError(f"{source} has changed or is gone since it was indexed: index it again "
                               "(python -m store.index)")
    return [Path(source) for source, _ in rows]


def remove(sources: list[str]) -> int:
    """Take the documents indexed from these paths out of the store, their chunks with them. Returns how many."""
    with connect() as connection:
        return connection.execute("DELETE FROM documents WHERE source_path = ANY(%s)", (sources,)).rowcount


if __name__ == "__main__":
    setup()
    print("The store's tables are ready.")
