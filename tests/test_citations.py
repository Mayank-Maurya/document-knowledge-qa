import os

import pytest

from answer.citations import marker_problems, sentences, write_cited
from shapes import Chunk, Hit

# Three chunks from two pages of one document, each with its own character range.
CHUNKS = [Chunk(id="c1", doc_id="doc1", start=0, end=40, page=1, heading="1. Term", table_header="",
                text="The lease is for five years."),
          Chunk(id="c2", doc_id="doc1", start=40, end=95, page=1, heading="6. Deposit", table_header="",
                text="The Tenant shall pay a security deposit of AZD 64,500."),
          Chunk(id="c3", doc_id="doc1", start=1200, end=1260, page=2, heading="10. Insurance", table_header="",
                text="The Tenant shall insure its fit-out for AZD 5 million.")]
BY_ID = {chunk.id: chunk for chunk in CHUNKS}
NAMES = {"doc1": "lease.pdf"}


def hits(*chunk_ids: str) -> list[Hit]:
    return [Hit(chunk_id=chunk_id, score=0.0, rank=rank, found_by="test") for rank, chunk_id in enumerate(chunk_ids, start=1)]


class FakeModel:
    """Stands in for the language model: remembers what it was sent and gives fixed replies, in order."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, model: str, messages: list[dict], max_tokens: int) -> str:
        self.calls.append(messages)
        return self.replies.pop(0)


def test_sentences_end_after_their_markers_wherever_the_full_stop_is():
    assert sentences("The lease is for five years [P1]. The deposit is AZD 64,500 [P2][P3].") == [
        "The lease is for five years [P1].", "The deposit is AZD 64,500 [P2][P3]."]
    assert sentences("The deposit is AZD 64,500. [P2] Cover is AZD 5 million. [P3]") == [
        "The deposit is AZD 64,500. [P2]", "Cover is AZD 5 million. [P3]"]
    assert sentences("A fee of AZD 4.80 applies [P1].\n\nIt is deducted [P2].") == [
        "A fee of AZD 4.80 applies [P1].", "It is deducted [P2]."]


def test_a_valid_answer_has_no_problems():
    assert marker_problems("The lease is for five years [P1]. The deposit is AZD 64,500 [P2][P3].", shown=3) == []


def test_a_marker_that_was_never_shown_is_a_problem():
    assert marker_problems("The deposit is AZD 64,500 [P2][P7].", shown=3) == [
        "[P7] was never shown: the passages were P1 to P3."]
    assert marker_problems("The deposit is AZD 64,500 [P0].", shown=3) == [
        "[P0] was never shown: the passages were P1 to P3."]


def test_a_sentence_without_a_marker_is_a_problem():
    assert marker_problems("The lease is for five years. The deposit is AZD 64,500 [P2].", shown=3) == [
        'This sentence has no marker: "The lease is for five years."']


def test_a_sentence_saying_what_the_documents_dont_say_needs_no_marker():
    assert marker_problems("The documents don't say.", shown=3) == []
    assert marker_problems("The lease is for five years [P1]. The documents don't say who pays the deposit.",
                           shown=3) == []


def test_a_valid_answer_is_not_sent_back():
    model = FakeModel("The deposit is AZD 64,500 [P2].")
    answer = write_cited("How much is the deposit?", hits("c1", "c2"), BY_ID, NAMES, model)
    assert len(model.calls) == 1
    assert answer.text == "The deposit is AZD 64,500 [P2]." and answer.problems == []


def test_invalid_markers_are_sent_back_once_with_what_was_wrong():
    model = FakeModel("The deposit is AZD 64,500 [P7].", "The deposit is AZD 64,500 [P2].")
    answer = write_cited("How much is the deposit?", hits("c1", "c2"), BY_ID, NAMES, model)
    first, second = model.calls
    assert second[:2] == first                                       # the same rules, passages and question
    assert second[2] == {"role": "assistant", "content": "The deposit is AZD 64,500 [P7]."}
    assert second[3]["role"] == "user"
    assert "[P7] was never shown: the passages were P1 to P2." in second[3]["content"]
    assert answer.text == "The deposit is AZD 64,500 [P2]." and answer.problems == []
    assert answer.citations == {"P2": "c2"}


def test_still_invalid_after_the_retry_keeps_the_answer_and_marks_the_problem():
    model = FakeModel("The deposit is AZD 64,500.", "The deposit is AZD 64,500 [P9]. It is refundable [P1].")
    answer = write_cited("How much is the deposit?", hits("c1", "c2"), BY_ID, NAMES, model)
    assert len(model.calls) == 2                                     # asked once more, not twice
    assert answer.text == "The deposit is AZD 64,500 [P9]. It is refundable [P1]."
    assert answer.problems == ["[P9] was never shown: the passages were P1 to P2."]
    assert answer.citations == {"P1": "c1"}                          # the never-shown marker points nowhere


def test_each_marker_maps_to_the_chunk_shown_under_it_with_its_page_and_characters():
    model = FakeModel("Cover is AZD 5 million [P1]. The deposit is AZD 64,500 [P3].")
    answer = write_cited("q", hits("c3", "c1", "c2"), BY_ID, NAMES, model)
    assert answer.citations == {"P1": "c3", "P3": "c2"}
    located = {marker: (BY_ID[chunk_id].doc_id, BY_ID[chunk_id].page, BY_ID[chunk_id].start, BY_ID[chunk_id].end)
               for marker, chunk_id in answer.citations.items()}
    assert located == {"P1": ("doc1", 2, 1200, 1260), "P3": ("doc1", 1, 40, 95)}


def test_markers_beyond_the_context_budget_count_as_never_shown():
    many = [Chunk(id=f"m{n}", doc_id="doc1", start=0, end=1, page=1, heading="", table_header="", text=f"Fact {n}.")
            for n in range(1, 8)]
    model = FakeModel("Fact six [P6].", "Fact six [P6].")
    answer = write_cited("q", hits(*(chunk.id for chunk in many)), {chunk.id: chunk for chunk in many}, NAMES, model)
    assert answer.problems == ["[P6] was never shown: the passages were P1 to P5."]


live = pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY in .env")


@live
def test_live_a_two_part_answer_cites_both_passages():
    answer = write_cited("How long is the lease, and how much is the deposit?", hits("c1", "c2", "c3"), BY_ID, NAMES)
    assert answer.problems == []
    assert {"P1", "P2"} <= set(answer.citations)
