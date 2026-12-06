import os

import pytest

from answer.model import WRITER_MODEL
from answer.writer import CONTEXT_BUDGET, REFUSAL, build_prompt, is_refusal, write
from shapes import Chunk, Hit


def make_chunk(number: int, text: str, page: int = 1, heading: str = "") -> Chunk:
    return Chunk(id=f"c{number}", doc_id="doc1", start=0, end=len(text), page=page,
                 heading=heading, table_header="", text=text)


CHUNKS = [make_chunk(n, f"Passage text {n}.", page=n, heading=f"Section {n}") for n in range(1, 8)]
BY_ID = {chunk.id: chunk for chunk in CHUNKS}
NAMES = {"doc1": "lease.pdf"}


def hits(*numbers: int) -> list[Hit]:
    return [Hit(chunk_id=f"c{n}", score=0.0, rank=rank, found_by="test") for rank, n in enumerate(numbers, start=1)]


class FakeModel:
    """Stands in for the language model: remembers what it was sent and gives fixed replies, in order."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, model: str, messages: list[dict], max_tokens: int) -> str:
        self.calls.append((model, messages))
        return self.replies.pop(0)


def test_the_prompt_is_rules_then_numbered_passages_then_the_question():
    system, user = build_prompt("What is the rent?", [BY_ID["c3"], BY_ID["c1"]], NAMES)
    assert system["role"] == "system" and REFUSAL in system["content"]
    assert user["role"] == "user"
    assert user["content"] == ("Passages:\n\n"
                               "[P1] lease.pdf, page 3\nSection 3\nPassage text 3.\n\n"
                               "[P2] lease.pdf, page 1\nSection 1\nPassage text 1.\n\n"
                               "Question: What is the rent?")


def test_write_shows_only_the_best_hits_up_to_the_context_budget():
    model = FakeModel("An answer [P1].")
    assert write("q", hits(7, 6, 5, 4, 3, 2, 1), BY_ID, NAMES, model) == "An answer [P1]."
    (model_name, messages), = model.calls
    assert model_name == WRITER_MODEL
    prompt = messages[1]["content"]
    assert CONTEXT_BUDGET == 5
    assert "[P5] lease.pdf, page 3\n" in prompt           # the fifth hit is c3
    assert "[P6]" not in prompt and "Passage text 2." not in prompt and "Passage text 1." not in prompt


def test_only_the_exact_refusal_sentence_counts_as_a_refusal():
    assert is_refusal("The documents don't say.")
    assert is_refusal("  The documents don't say.\n")
    assert not is_refusal("The rent is AZD 258,000 [P1]. The documents don't say.")


# Live: a real call to the model. Skipped when there is no key, as on CI.
live = pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY in .env")


@live
def test_live_the_writer_answers_from_the_passage_and_refuses_without_one():
    chunks = {"c1": make_chunk(1, "The Tenant shall pay a security deposit of AZD 64,500."),
              "c2": make_chunk(2, "The office is closed on public holidays.")}
    answer = write("How much is the security deposit?", hits(1), chunks, NAMES)
    assert "64,500" in answer and "[P1]" in answer
    assert is_refusal(write("How much is the security deposit?", hits(2), chunks, NAMES))
