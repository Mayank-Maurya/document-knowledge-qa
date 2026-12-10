import re

import psycopg
import pytest

from chunking.chunker import chunk_document
from parsing.common import file_id
from shapes import Document
from store.db import connect, load_chunks, load_documents, remove, source_files
from store.index import index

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


def test_a_crash_while_replacing_a_file_leaves_the_earlier_version_whole(store, topics, tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(POLICY)
    first = index([path], FakeParser(), topics)
    before = load_documents(first), load_chunks(first)

    path.write_text(SHORTER)
    with pytest.raises(psycopg.errors.DataException, match="384 dimensions"):
        index([path], FakeParser(), WrongSizeEmbedder())
    assert (load_documents(first), load_chunks(first)) == before
    assert counts(first[0]) == (1, len(before[1]))


def test_two_documents_chunks_stay_apart(store, topics, tmp_path):
    (tmp_path / "policy.md").write_text(POLICY)
    (tmp_path / "ledger.md").write_text(LEDGER)
    policy, ledger = index([tmp_path / "policy.md", tmp_path / "ledger.md"], FakeParser(), topics)
    assert {chunk.doc_id for chunk in load_chunks([ledger])} == {ledger}
    assert [chunk.doc_id for chunk in load_chunks([ledger, policy])] == [ledger] * 2 + [policy] * 2   # in the ids' order


def test_remove_takes_a_file_and_its_chunks_out(store, topics, tmp_path):
    path = tmp_path / "policy.md"
    path.write_text(POLICY)
    ids = index([path], FakeParser(), topics)
    assert remove([str(path.resolve())]) == 1
    assert load_chunks(ids) == []


def test_the_tables_tool_gets_a_file_only_while_it_holds_the_bytes_that_were_indexed(store, topics, tmp_path):
    path = tmp_path / "ledger.md"
    path.write_text(LEDGER)
    ids = index([path], FakeParser(), topics)
    assert source_files(ids) == [path.resolve()]
    path.write_text(LEDGER.replace("4000", "4500"))
    with pytest.raises(RuntimeError, match="has changed or is gone since it was indexed"):
        source_files(ids)
