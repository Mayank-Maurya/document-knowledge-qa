import pytest

from chunking.chunker import chunk_document
from eval.score import EVAL, answer_range, load_questions, overlaps, score, searchable, sheet_range
from parsing.parser import Parser
from store.index import files_in
from shapes import Chunk, Document, Hit


def make_chunk(number: int, start: int, end: int, doc_id: str = "doc1") -> Chunk:
    return Chunk(id=f"c{number}", doc_id=doc_id, start=start, end=end, page=1, heading="", table_header="", text="")


CHUNKS = [make_chunk(n, n * 100, n * 100 + 100) for n in range(30)]   # c0 is characters 0-100, c1 is 100-200, ...
IN_C2 = ("doc1", 250, 260)                                               # an answer inside chunk c2
IN_C9 = ("doc1", 950, 960)


def question(text: str, ranges: list, kind: str = "paraphrase") -> dict:
    return {"question": text, "type": kind, "ranges": ranges}


def fake_search(results: dict[str, list[int]]):
    """A search that returns fixed chunk numbers for each question, best first, with scores 9, 8, 7..."""
    def search(query: str, top_k: int) -> list[Hit]:
        return [Hit(chunk_id=f"c{n}", score=10.0 - rank, rank=rank, found_by="fake")
                for rank, n in enumerate(results[query], start=1)][:top_k]
    return search


def scores_for(found: list[int], ranges: list) -> tuple:
    averages, _ = score(fake_search({"q": found}), [question("q", ranges)], CHUNKS)
    return averages["all"]


def test_answer_at_rank_one_scores_perfectly():
    assert scores_for([2, 5], [IN_C2]) == (1, 1.0, 1.0, 1.0)


def test_mrr_is_one_over_the_rank_of_the_first_right_chunk():
    assert scores_for([7, 8, 2], [IN_C2]) == pytest.approx((1, 1.0, 1.0, 1 / 3))


def test_an_answer_below_rank_five_counts_only_for_recall_at_20():
    assert scores_for([10, 11, 12, 13, 14, 2], [IN_C2]) == pytest.approx((1, 0.0, 1.0, 1 / 6))


def test_an_answer_not_returned_scores_zero():
    assert scores_for([5, 6], [IN_C2]) == (1, 0.0, 0.0, 0.0)


def test_two_passage_recall_is_the_share_of_passages_found():
    assert scores_for([2, 4], [IN_C2, IN_C9]) == (1, 0.5, 0.5, 1.0)
    assert scores_for([2, 4, 9], [IN_C2, IN_C9]) == (1, 1.0, 1.0, 1.0)


def test_relevant_means_overlapping_characters_in_the_same_document():
    chunk = make_chunk(2, 200, 300)
    assert overlaps(chunk, ("doc1", 290, 310))
    assert not overlaps(chunk, ("doc1", 300, 310))             # starts where the chunk ends: no shared character
    assert not overlaps(chunk, ("doc2", 250, 260))             # same characters, other document
    assert not overlaps(make_chunk(2, 200, 300, doc_id="doc2"), IN_C2)


def test_scores_are_averaged_per_type_and_overall():
    questions = [question("q1", [IN_C2], "exact"), question("q2", [IN_C9], "paraphrase")]
    averages, _ = score(fake_search({"q1": [2], "q2": [7, 9]}), questions, CHUNKS)
    assert averages["exact"] == (1, 1.0, 1.0, 1.0)
    assert averages["paraphrase"] == (1, 1.0, 1.0, 0.5)
    assert averages["all"] == (2, 1.0, 1.0, 0.75)


def test_unanswerable_questions_are_left_out_of_recall_but_their_top_score_is_kept():
    questions = [question("q1", [IN_C2], "exact"), question("q2", [], "unanswerable")]
    averages, top_scores = score(fake_search({"q1": [2], "q2": [5, 6]}), questions, CHUNKS)
    assert averages["all"][0] == 1
    assert "unanswerable" not in averages
    assert top_scores == {"answerable": 9.0, "unanswerable": 9.0}


def test_answer_range_finds_the_quote_and_fails_loudly_when_it_cannot():
    document = Document(id="doc1", name="lease.md", text="The notice period is 60 days. The fee is 5%.", page_starts=[0])
    assert answer_range(document, "60 days") == ("doc1", 21, 28)
    with pytest.raises(ValueError, match="found 0 times"):
        answer_range(document, "90 days")
    with pytest.raises(ValueError, match="found 2 times"):
        answer_range(document, "The")


def test_every_golden_answer_is_found_once_and_sits_inside_a_chunk():
    # If the parser or a document changes, this catches a golden answer that no longer matches the text,
    # or one that no chunk could ever return (in a heading line or a table's header row).
    parser = Parser(ocr_lang=["eng"])
    documents = [parser.parse(path) for path in files_in([EVAL / "documents"])]
    questions = load_questions(documents)
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    assert len(questions) >= 40
    for golden in questions:
        for answer in golden["ranges"]:
            assert any(overlaps(chunk, answer) for chunk in chunks), golden["id"]
        if golden["type"] in ("two_parts", "multi_hop"):
            # Separate facts, or one fact leading to the next: no one chunk may hold them all.
            holders = [{chunk.id for chunk in chunks if overlaps(chunk, answer)} for answer in golden["ranges"]]
            assert not set.intersection(*holders), golden["id"]


def test_a_worked_out_answer_is_left_out_of_search_scoring_and_its_range_is_its_sheet():
    assert not searchable({"question": "How many invoices are overdue?",
                           "answers": [{"document": "ledger.xlsx", "sheet": "Invoices"}]})
    clients, invoices = "## Sheet: Clients\n\n| ID |\n\n", "## Sheet: Invoices\n\n| Invoice |\n\n"
    document = Document(id="ledger", name="ledger.xlsx", text=clients + invoices, page_starts=[0, len(clients)])
    assert sheet_range(document, "Invoices") == ("ledger", len(clients), len(clients + invoices))
    with pytest.raises(ValueError, match="no sheet named 'Fees' in ledger.xlsx"):
        sheet_range(document, "Fees")


def test_follow_ups_are_left_out_of_search_scoring():
    assert searchable({"question": "What is the annual rent in the third lease year?", "answers": []})
    assert not searchable({"question": "And in the third year?", "history": [{"question": "q", "answer": "a"}]})
