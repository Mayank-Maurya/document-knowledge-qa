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
from importlib.metadata import version
from pathlib import Path

from chunking.chunker import chunk_document
from parsing.parser import Parser
from search.vector import Embedder
from shapes import Chunk, Document
from store.db import file_hash, find, load_chunks, load_documents, move, remove, save

ROOT = Path(__file__).parent.parent
# What makes a file's stored text, chunks and vectors: the parser and the Docling versions under it, the chunker,
# Chunk.search_text in shapes.py (what is embedded), and the embedder in search/vector.py (its model, its "passage: "
# prefix and max_length). A change to any of them changes the hash, and every file is indexed again.
PIPELINE_FILES = ["parsing/parser.py", "chunking/chunker.py", "shapes.py", "search/vector.py"]
DOCLING = ["docling", "docling-core", "docling-parse"]


def pipeline(root: Path = ROOT) -> str:
    code = b"".join((root / name).read_bytes() for name in PIPELINE_FILES)
    return hashlib.sha256(code + "".join(version(package) for package in DOCLING).encode()).hexdigest()[:16]


PIPELINE = pipeline()


def index(paths: list[Path], parser: Parser | None = None, embedder: Embedder | None = None) -> list[str]:
    """Make sure every file is in the store, and return their document ids in order. Only a file whose bytes aren't
    stored yet is parsed, chunked and embedded, and the parser and the embedder are loaded only then. A file that fails
    doesn't stop the others: they are indexed, then a RuntimeError names every file that failed."""
    ids, failed = [], []
    for path in paths:
        try:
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
        except Exception as error:          # any error at all: one bad file must not stop a folder of good ones
            print(f"failed {path.name}: {type(error).__name__}: {error}")
            failed.append(f"{path}: {type(error).__name__}: {error}")
            continue
        print(f"indexed {path.name}: {len(chunks)} chunks in {time.perf_counter() - started:.1f} s")
        ids.append(document.id)
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(paths)} files failed to index:\n" + "\n".join(failed))
    return ids


def add(document: Document, source: str, sha256: str, embedder: Embedder) -> list[Chunk]:
    """Chunk a parsed document, embed its chunks and save it all, replacing the version from the same source. A
    document with no chunks (a blank scan, an empty file) is saved too, so it is skipped the next time."""
    chunks = chunk_document(document)
    texts = [chunk.search_text for chunk in chunks]
    save(document, chunks, embedder.embed_passages(texts) if texts else [], source, sha256, PIPELINE)
    return chunks


def files_in(paths: list[Path]) -> list[Path]:
    """The files named, and the files in the folders named (not their subfolders), without hidden ones (".DS_Store")."""
    files = []
    for path in paths:
        files += sorted(file for file in path.iterdir() if file.is_file()) if path.is_dir() else [path]
    return [file for file in files if not file.name.startswith(".")]


def load_files(paths: list[Path]) -> tuple[list[Document], list[Chunk]]:
    """Index the files (nothing to do for those already stored), then read them back: documents and chunks, in order."""
    ids = index(paths)
    return load_documents(ids), load_chunks(ids)


if __name__ == "__main__":
    files = files_in([Path(argument) for argument in sys.argv[1:] if argument != "--remove"])
    started = time.perf_counter()
    if "--remove" in sys.argv:
        print(f"removed {remove([str(file.resolve()) for file in files])} documents")
    else:
        try:
            index(files)
        except RuntimeError as error:
            sys.exit(str(error))            # exit status 1; the other files are in the store
        print(f"{len(files)} files in the store, {time.perf_counter() - started:.1f} s")
