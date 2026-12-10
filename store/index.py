"""Index files into the store: parse, chunk and embed each file once, then save it with its vectors.

    python -m store.index eval/documents bench/documents      # files or folders
    python -m store.index --remove eval/documents/nda.md      # take files out of the store

A file whose bytes are stored already, by the same pipeline, is skipped, so indexing a folder again parses only new
and changed files. A changed file replaces the version indexed from the same path, in one transaction. The tables
must exist first: python -m store.db.
"""
import hashlib
import sys
import time
from pathlib import Path

from chunking.chunker import chunk_document
from parsing.parser import Parser
from search.vector import MODEL_NAME, Embedder
from shapes import Chunk, Document
from store.db import file_hash, find, load_chunks, load_documents, move, remove, save

ROOT = Path(__file__).parent.parent
# What makes a file's stored chunks and vectors: the parser's code, the chunker's code and the embedding model. Change
# any of them and this hash changes, so every file is indexed again (tests/test_bench_set.py keys its cache this way).
PIPELINE = hashlib.sha256((ROOT / "parsing" / "parser.py").read_bytes()
                          + (ROOT / "chunking" / "chunker.py").read_bytes() + MODEL_NAME.encode()).hexdigest()[:16]


def index(paths: list[Path], parser: Parser | None = None, embedder: Embedder | None = None) -> list[str]:
    """Make sure every file is in the store, and return their document ids in order. Only a file whose bytes aren't
    stored yet is parsed, chunked and embedded, and the parser and the embedder are loaded only then."""
    ids = []
    for path in paths:
        sha256 = file_hash(path)
        stored = find(sha256, PIPELINE)
        if stored:
            move(stored, str(path.resolve()), path.name)       # in case the file was moved or renamed since
            ids.append(stored)
            continue
        started = time.perf_counter()
        parser, embedder = parser or Parser(ocr_lang=["eng"]), embedder or Embedder()
        document = parser.parse(path)
        chunks = add(document, str(path.resolve()), sha256, embedder)
        print(f"indexed {path.name}: {len(chunks)} chunks in {time.perf_counter() - started:.1f} s")
        ids.append(document.id)
    return ids


def add(document: Document, source: str, sha256: str, embedder: Embedder) -> list[Chunk]:
    """Chunk a parsed document, embed its chunks and save it all, replacing the version from the same source."""
    chunks = chunk_document(document)
    save(document, chunks, embedder.embed_passages([chunk.search_text for chunk in chunks]), source, sha256, PIPELINE)
    return chunks


def load_files(paths: list[Path]) -> tuple[list[Document], list[Chunk]]:
    """Index the files (nothing to do for those already stored), then read them back: documents and chunks, in order."""
    ids = index(paths)
    return load_documents(ids), load_chunks(ids)


if __name__ == "__main__":
    named = [Path(argument) for argument in sys.argv[1:] if argument != "--remove"]
    files = [file for path in named for file in (sorted(path.iterdir()) if path.is_dir() else [path])
             if not file.name.startswith(".")]
    started = time.perf_counter()
    if "--remove" in sys.argv:
        print(f"removed {remove([str(file.resolve()) for file in files])} documents")
    else:
        index(files)
        print(f"{len(files)} files in the store, {time.perf_counter() - started:.1f} s")
