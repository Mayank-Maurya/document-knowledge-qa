import re
from importlib.metadata import version

import pytest

from answer.ask import build_search
from chunking.chunker import chunk_document
from parsing.common import file_id
from search.vector import Embedder
from shapes import Document
from store.db import connect, load_chunks, load_documents, remove, source_files
from store.index import ROOT, add, files_in, index, pipeline

LEDGER = """## Sheet: Clients

| ID | Name | City |
| - | - | - |
| C-001 | Qamar Lantern Trading LLC | Dubai |
| C-002 | شركة النخيل للتجارة | Abu Dhabi |

## Sheet: Invoices

| Invoice | Client | Net |
| - | - | - |
| INV-2026-0147 | C-001 | 4000 |
"""
POLICY = "# Expense policy\n\n## 1. Scope\n\nStaff may claim travel.\n\n## 2. Limits\n\nHotels up to AZD 900 a night.\n"
SHORTER = "# Expense policy\n\nStaff may claim nothing.\n"


class FakeParser:
    """Reads a text file as it is, a page starting at each "## Sheet:" line, like a spreadsheet's. Counts its calls."""

    def __init__(self):
        self.calls = 0

    def parse(self, path) -> Document:
        self.calls += 1
        text = path.read_text()
        starts = [match.start() for match in re.finditer(r"^## Sheet: ", text, re.MULTILINE)] or [0]
        return Document(id=file_id(path), name=path.name, text=text, page_starts=starts)


class WrongSizeEmbedder:
    """Gives vectors one number short, which the store refuses after it has begun replacing the document."""

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 383 for _ in texts]


def counts(document_id: str) -> tuple[int, int]:
    """(documents, chunks) in the store, and how many chunks that document has."""
    with connect() as connection:
        return (connection.execute("SELECT count(*) FROM documents").fetchone()[0],
                connection.execute("SELECT count(*) FROM chunks WHERE document_id = %s", (document_id,)).fetchone()[0])


def test_indexing_then_loading_gives_back_the_same_document_and_chunks(store, topics, tmp_path):
    path = tmp_path / "ledger.xlsx.md"
    path.write_text(LEDGER)
    document = FakeParser().parse(path)
    ids = index([path], FakeParser(), topics)
    assert ids == [document.id]
    assert load_documents(ids) == [document]
    assert load_documents(ids)[0].sheets() == document.sheets() == {"Clients": (0, LEDGER.index("## Sheet: Invoices")),
                                                                    "Invoices": (LEDGER.index("## Sheet: Invoices"), len(LEDGER))}
    assert load_chunks(ids) == chunk_document(document) and len(load_chunks(ids)) == 2


def test_an_unchanged_file_is_skipped_and_a_changed_one_replaced_with_no_chunks_left_over(store, topics, tmp_path):
    parser, path = FakeParser(), tmp_path / "policy.md"
    path.write_text(POLICY)
    first = index([path], parser, topics)
    assert index([path], parser, topics) == first
    assert (parser.calls, topics.calls) == (1, 1)                  # the second time, nothing parsed or embedded

    path.write_text(SHORTER)
    second = index([path], parser, topics)
    assert second != first and (parser.calls, topics.calls) == (2, 2)
    assert counts(first[0]) == (1, 0)                              # one document; none of the old one's chunks
    assert load_chunks(second) == chunk_document(parser.parse(path))
    with pytest.raises(KeyError, match=first[0]):
        load_documents(first)


def test_a_change_to_the_parser_chunker_or_model_indexes_a_stored_file_again(store, topics, tmp_path, monkeypatch):
    parser, path = FakeParser(), tmp_path / "policy.md"
    path.write_text(POLICY)
    first = index([path], parser, topics)
    monkeypatch.setattr("store.index.PIPELINE", "another chunker")
    assert index([path], parser, topics) == first and parser.calls == 2
    assert counts(first[0]) == (1, 2)                              # replaced, not stored twice


def test_a_file_with_no_chunks_is_stored_empty_and_skipped_the_next_time(store, topics, tmp_path):
    parser, path = FakeParser(), tmp_path / "blank.md"
    path.write_text("# Scanned page\n")                          # a heading alone: no chunks
    ids = index([path], parser, topics)
    assert index([path], parser, topics) == ids and parser.calls == 1
    assert load_documents(ids)[0].name == "blank.md" and load_chunks(ids) == []


def test_the_pipeline_hash_changes_with_each_file_and_docling_version_that_shapes_the_vectors(tmp_path, monkeypatch):
    names = ["parsing/parser.py", "chunking/chunker.py", "shapes.py", "search/vector.py"]
    for name in names:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    before = pipeline(tmp_path)
    for name in names:
        original = (tmp_path / name).read_bytes()
        (tmp_path / name).write_bytes(original + b"\n# changed")
        assert pipeline(tmp_path) != before, name
        (tmp_path / name).write_bytes(original)
    for changed in ("docling", "docling-core", "docling-parse"):
        monkeypatch.setattr("store.index.version", lambda package: "99.0" if package == changed else version(package))
        assert pipeline(tmp_path) != before, changed


def test_a_crash_while_replacing_a_file_leaves_the_earlier_version_whole(store, topics, tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(POLICY)
    first = index([path], FakeParser(), topics)
    before = load_documents(first), load_chunks(first)

    path.write_text(SHORTER)
    with pytest.raises(RuntimeError, match="384 dimensions"):
        index([path], FakeParser(), WrongSizeEmbedder())
    assert (load_documents(first), load_chunks(first)) == before
    assert counts(first[0]) == (1, len(before[1]))


def test_a_file_that_fails_is_named_after_the_others_are_indexed(store, topics, tmp_path):
    class FailsOnBad(FakeParser):
        def parse(self, path) -> Document:
            if path.name == "bad.md":
                raise RuntimeError("conversion failed")
            return super().parse(path)
    bad, good = tmp_path / "bad.md", tmp_path / "good.md"
    bad.write_text(SHORTER), good.write_text(POLICY)
    with pytest.raises(RuntimeError, match=r"1 of 2 files failed to index:\n.*bad.md: RuntimeError: conversion failed"):
        index([bad, good], FailsOnBad(), topics)
    assert [document.name for document in load_documents([file_id(good)])] == ["good.md"]


def test_a_folder_gives_its_files_but_not_its_subfolders_or_hidden_files(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("b.md", "a.pdf", ".DS_Store", "sub/c.md"):
        (tmp_path / name).write_text("x")
    gone = tmp_path / "removed.md"                    # a file named on its own is kept, for --remove
    assert files_in([tmp_path, gone]) == [tmp_path / "a.pdf", tmp_path / "b.md", gone]


def test_two_documents_chunks_stay_apart(store, topics, tmp_path):
    (tmp_path / "policy.md").write_text(POLICY)
    (tmp_path / "ledger.md").write_text(LEDGER)
    policy, ledger = index([tmp_path / "policy.md", tmp_path / "ledger.md"], FakeParser(), topics)
    assert {chunk.doc_id for chunk in load_chunks([ledger])} == {ledger}
    assert [chunk.doc_id for chunk in load_chunks([ledger, policy])] == [ledger] * 2 + [policy] * 2   # in the ids' order


def test_a_moved_and_renamed_file_is_followed_by_its_document(store, topics, tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    old, new = tmp_path / "a" / "ledger.csv", tmp_path / "b" / "ledger 2026.csv"
    old.write_text(LEDGER)
    ids = index([old], FakeParser(), topics)
    old.rename(new)
    parser = FakeParser()
    assert index([new], parser, topics) == ids and parser.calls == 0      # the same bytes: still not parsed again
    assert source_files(ids) == [new.resolve()]
    assert load_documents(ids)[0].name == "ledger 2026.csv"                # the tables tool matches files by name
    assert remove([str(new.resolve())]) == 1


def test_the_tables_tool_checks_only_spreadsheets_so_a_moved_pdf_does_not_matter(store, topics, tmp_path):
    pdf, ledger = tmp_path / "policy.pdf", tmp_path / "ledger.csv"
    pdf.write_text(POLICY), ledger.write_text(LEDGER)
    ids = index([pdf, ledger], FakeParser(), topics)
    pdf.unlink()
    assert ledger.resolve() in source_files(ids)


def test_the_files_come_in_the_order_of_the_ids(store, topics, tmp_path):
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    first.write_text(LEDGER), second.write_text(POLICY)
    ids = index([first, second], FakeParser(), topics)
    assert source_files(ids[::-1]) == [second.resolve(), first.resolve()]


def test_remove_takes_a_file_and_its_chunks_out(store, topics, tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(POLICY)
    ids = index([path], FakeParser(), topics)
    assert remove([str(path.resolve())]) == 1
    assert load_chunks(ids) == []


def test_the_tables_tool_gets_a_file_only_while_it_holds_the_bytes_that_were_indexed(store, topics, tmp_path):
    path = tmp_path / "ledger.csv"
    path.write_text(LEDGER)
    ids = index([path], FakeParser(), topics)
    assert source_files(ids) == [path.resolve()]
    path.write_text(LEDGER.replace("4000", "4500"))
    with pytest.raises(RuntimeError, match="has changed or is gone since it was indexed"):
        source_files(ids)


def test_a_search_over_one_document_finds_nothing_from_another_at_any_stage(store):
    embedder = Embedder()
    add(Document(id="lease", name="lease.md", page_starts=[0], text="# Lease\n\n## 1. Term\n\nThe lease is for five "
                 "years.\n\n## 2. Insurance\n\nThe Tenant insures its fit-out.\n"), "lease.md", "lease", embedder)
    add(Document(id="other", name="other.md", page_starts=[0],
                 text="# Deposit\n\nThe security deposit is AZD 64,500, paid on signing.\n"), "other.md", "other", embedder)
    question = "How much is the security deposit?"
    assert build_search(["lease", "other"])(question)[0].chunk_id == "other-0000"     # it is the best match
    trace = {}
    build_search(["lease"])(question, trace)
    stages, = trace["searches"]
    found = {hit["chunk_id"] for stage in ("keyword", "vector", "hybrid", "reranked") for hit in stages[stage]}
    assert found == {"lease-0000", "lease-0001"}
