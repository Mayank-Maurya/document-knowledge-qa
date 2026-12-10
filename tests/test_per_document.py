import json
import os

import httpx
import pytest

import answer.per_document as per_document
from answer.model import JUDGE_MODEL
from answer.per_document import CELL_MODEL, answer_document, answer_from
from chunking.chunker import chunk_document
from search.vector import Embedder
from shapes import Document
from store.index import add

TEXT = """# Lease of Unit 4, Harbour Row

## 1. Rent

The Tenant shall pay the Landlord rent of NVD 120,000 a year, payable quarterly in advance.

## 2. Alienation

The Tenant may sublet the Premises, but only with the Landlord's prior written consent.

## 3. Insurance

The Landlord shall insure the Building against fire, flood and storm damage for its full rebuilding cost.

## 4. Use

The Tenant shall use the Premises only as offices.

## 5. Notices

Any notice under this Lease must be in writing and delivered by hand or by recorded delivery.
"""
LEASE = Document(id="lease-x", name="lease_x.md", text=TEXT, page_starts=[0])
CHUNKS = chunk_document(LEASE)          # [P1] rent, [P2] alienation, [P3] insurance, [P4] use, [P5] notices

RENT = {"id": "rent", "question": "What is the annual rent the tenant must pay?", "type": "amount"}
DEPOSIT = {"id": "deposit", "question": "How much security deposit must the tenant pay?", "type": "amount"}
START = {"id": "start", "question": "On what date does the lease start?", "type": "date"}
SUBLET = {"id": "sublet", "question": "May the tenant sublet the premises?", "type": "yes/no"}
INSURER = {"id": "insurer", "question": "Who must insure the building?", "type": "choice",
           "options": ["the landlord", "the tenant"]}


def reply(*answers: dict) -> str:
    return json.dumps({"answers": list(answers)})


class FakeModel:
    """Stands in for the language model: remembers what it was sent and gives fixed replies, in order."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, model: str, messages: list[dict], max_tokens: int) -> str:
        self.calls.append((model, messages))
        return self.replies.pop(0)


class FakeJudge:
    """Stands in for the judge model: remembers what it was sent and gives one fixed verdict."""

    def __init__(self, supported: bool = True, reason: str = "The passage says so."):
        self.reply = json.dumps({"supported": supported, "reason": reason})
        self.calls = []

    def __call__(self, model: str, messages: list[dict], max_tokens: int) -> str:
        self.calls.append((model, messages[-1]["content"]))
        return self.reply


def no_judge(model: str, messages: list[dict], max_tokens: int) -> str:
    raise AssertionError("the judge should not have been asked")


@pytest.fixture
def stored(store):
    """The lease in the test store, indexed with real vectors, so it can be searched."""
    add(LEASE, "lease_x.md", "lease-x", Embedder())


def test_a_short_document_goes_whole_from_the_store_with_all_its_questions_in_one_call(stored, topics):
    add(Document(id="other", name="other.md", text="# Deposit\n\nThe deposit is NVD 9,999.\n", page_starts=[0]),
        "other.md", "other", topics)
    model = FakeModel(reply({"id": "rent", "status": "not found"}, {"id": "insurer", "status": "not found"}))
    cells = answer_document("lease-x", [RENT, INSURER], model, no_judge)
    (model_name, messages), = model.calls
    assert model_name == CELL_MODEL
    prompt = messages[1]["content"]
    assert all(chunk.text in prompt for chunk in CHUNKS) and "9,999" not in prompt
    assert "- rent (amount): What is the annual rent the tenant must pay?" in prompt
    assert "- insurer (choice: the landlord | the tenant): Who must insure the building?" in prompt
    assert [cell.question_id for cell in cells] == ["rent", "insurer"]


def test_a_long_document_is_searched_inside_itself_for_each_question(stored, monkeypatch):
    # Room for one passage (these are 88 to 149 characters) per question, whatever a token is counted as.
    monkeypatch.setattr(per_document, "PASSAGE_TOKENS", 160 / per_document.CHARS_PER_TOKEN)
    model = FakeModel(reply(), reply())
    answer_document("lease-x", [RENT, INSURER], model, no_judge)
    assert len(model.calls) == 2                                   # one call per question
    rent, insurer = (messages[1]["content"] for _, messages in model.calls)
    assert "rent of NVD 120,000 a year" in rent and "[P2]" not in rent and "Who must insure" not in rent
    assert "shall insure the Building" in insurer and "[P2]" not in insurer and "annual rent" not in insurer


def test_the_size_is_counted_on_what_is_sent_each_passage_with_its_headings(stored, monkeypatch):
    sent = sum(len(chunk.search_text) for chunk in CHUNKS)
    assert sent > len(TEXT)                                        # the headings repeat in every passage
    # A threshold, for two questions, that the document's text is under and the passages sent are over.
    monkeypatch.setattr(per_document, "PASSAGE_TOKENS", (len(TEXT) + sent) / 2 / per_document.CHARS_PER_TOKEN / 2)
    model = FakeModel(reply(), reply())
    answer_document("lease-x", [RENT, INSURER], model, no_judge)
    assert len(model.calls) == 2                                   # long: searched, one call per question


def test_short_or_long_counts_the_questions_asked(stored, monkeypatch):
    sent = sum(len(chunk.search_text) for chunk in CHUNKS) / per_document.CHARS_PER_TOKEN
    monkeypatch.setattr(per_document, "PASSAGE_TOKENS", 0.75 * sent)     # one question's passages < the document < two's
    two = FakeModel(reply())
    answer_document("lease-x", [RENT, INSURER], two, no_judge)
    (_, messages), = two.calls
    assert all(chunk.text in messages[1]["content"] for chunk in CHUNKS)      # short: whole, one call
    one = FakeModel(reply())
    answer_document("lease-x", [RENT], one, no_judge)
    (_, messages), = one.calls
    assert not all(chunk.text in messages[1]["content"] for chunk in CHUNKS)  # long: only the passages found


def test_a_document_not_in_the_store_raises_before_any_call(store):
    model = FakeModel()
    with pytest.raises(KeyError, match="not in the store: lease-x"):
        answer_document("lease-x", [RENT], model, no_judge)
    assert model.calls == []


def test_the_reply_becomes_typed_cells_citing_their_passages_in_the_document():
    model = FakeModel("```json\n" + reply(
        {"id": "rent", "status": "answered", "value": "NVD 120,000", "condition": "", "passages": ["P1"]},
        {"id": "sublet", "status": "answered", "value": "yes",
         "condition": "only with the Landlord's prior written consent", "passages": ["[P2]"]},
        {"id": "insurer", "status": "answered", "value": "The Landlord", "passages": ["P3"]}) + "\n```")
    rent, sublet, insurer = answer_from(LEASE, [RENT, SUBLET, INSURER], CHUNKS, model, FakeJudge())
    assert (rent.value, rent.answer_type, rent.status, rent.reason) == ("NVD 120,000", "amount", "answered", "")
    assert (sublet.value, sublet.condition) == ("Yes", "only with the Landlord's prior written consent")
    assert insurer.value == "the landlord"                         # written the way the option is
    for cell, clause in ((rent, "rent of NVD 120,000 a year"), (sublet, "may sublet"),
                         (insurer, "shall insure the Building")):
        (start, end), = cell.citations
        assert cell.doc_id == "lease-x" and clause in TEXT[start:end]


def test_the_judge_checks_the_answer_with_its_condition_against_the_cited_passage():
    judge = FakeJudge()
    answer_from(LEASE, [SUBLET], CHUNKS, FakeModel(reply({"id": "sublet", "status": "answered", "value": "Yes",
        "condition": "only with the Landlord's prior written consent", "passages": ["P2"]})), judge)
    (model_name, prompt), = judge.calls
    assert model_name == JUDGE_MODEL
    assert prompt == (f"Passage:\n{CHUNKS[1].search_text}\n\nSentence:\n"
                      "The answer to \"May the tenant sublet the premises?\" is: Yes, only with the Landlord's prior "
                      "written consent")


def test_not_found_not_applicable_and_unclear_keep_no_value():
    model = FakeModel(reply({"id": "deposit", "status": "not found", "value": "0", "passages": ["P1"]},
                            {"id": "sublet", "status": "not applicable", "value": "No"},
                            {"id": "rent", "status": "unclear", "value": "NVD 120,000", "passages": ["P1"]}))
    cells = answer_from(LEASE, [DEPOSIT, SUBLET, RENT], CHUNKS, model, no_judge)
    assert [(cell.status, cell.value, cell.citations) for cell in cells] == [
        ("not found", None, []), ("not applicable", None, []), ("unclear", None, [])]


def test_an_answer_its_passage_does_not_back_needs_review_with_no_value():
    # The lease lets the tenant sublet; a "No" the judge can't find in the passage must not survive.
    judge = FakeJudge(False, "The passage lets the Tenant sublet with consent.")
    cell, = answer_from(LEASE, [SUBLET], CHUNKS, FakeModel(reply(
        {"id": "sublet", "status": "answered", "value": "No", "passages": ["P2"]})), judge)
    assert (cell.status, cell.value, cell.citations) == ("needs review", None, [])
    assert cell.reason == '"No": The passage lets the Tenant sublet with consent.'


def test_a_number_the_cited_passage_lacks_needs_review_without_asking_the_judge():
    cell, = answer_from(LEASE, [DEPOSIT], CHUNKS, FakeModel(reply(
        {"id": "deposit", "status": "answered", "value": "NVD 30,000", "passages": ["P1"]})), no_judge)
    assert (cell.status, cell.value, cell.reason) == ("needs review", None, '"NVD 30,000": not in the passage: 30,000')


def test_an_answer_citing_no_passage_it_was_shown_needs_review():
    model = FakeModel(reply({"id": "rent", "status": "answered", "value": "NVD 120,000", "passages": ["P9"]},
                            {"id": "insurer", "status": "answered", "value": "the landlord", "passages": []}))
    cells = answer_from(LEASE, [RENT, INSURER], CHUNKS, model, no_judge)
    assert [(cell.status, cell.value) for cell in cells] == [("needs review", None)] * 2
    assert cells[0].reason == "\"NVD 120,000\" cites no passage it was shown: ['P9']"


def test_a_value_outside_the_questions_options_needs_review():
    model = FakeModel(reply({"id": "sublet", "status": "answered", "value": "Maybe", "passages": ["P2"]},
                            {"id": "insurer", "status": "answered", "value": "the agent", "passages": ["P3"]}))
    sublet, insurer = answer_from(LEASE, [SUBLET, INSURER], CHUNKS, model, no_judge)
    assert (sublet.status, sublet.value, sublet.reason) == ("needs review", None, '"Maybe" is not one of: Yes, No')
    assert (insurer.status, insurer.value) == ("needs review", None)


def test_a_date_or_amount_without_a_digit_needs_review_even_if_the_judge_agrees():
    model = FakeModel(reply({"id": "deposit", "status": "answered", "value": "None", "passages": ["P1"]},
                            {"id": "start", "status": "answered", "value": "the signing date", "passages": ["P1"]}))
    deposit, start = answer_from(LEASE, [DEPOSIT, START], CHUNKS, model, FakeJudge())
    assert (deposit.status, deposit.value, deposit.reason) == ("needs review", None, '"None" has no digit, so it is no amount')
    assert (start.status, start.value) == ("needs review", None)


@pytest.mark.parametrize("question", [SUBLET | {"type": "Yes/No"}, INSURER | {"options": []}, {"id": "x", "question": "?"}])
def test_an_unknown_type_or_a_choice_without_options_raises_before_any_call(question):
    model = FakeModel()
    with pytest.raises(ValueError):
        answer_from(LEASE, [RENT, question], CHUNKS, model, no_judge)
    assert model.calls == []


@pytest.mark.parametrize("error", [RuntimeError("anthropic/claude-haiku-5.5 ran out of tokens before finishing its reply"),
                                   httpx.ReadTimeout("timed out")])
def test_a_judge_that_fails_fails_only_its_cell(error):
    def failing_judge(model: str, messages: list[dict], max_tokens: int) -> str:
        raise error
    model = FakeModel(reply({"id": "rent", "status": "answered", "value": "NVD 120,000", "passages": ["P1"]},
                            {"id": "deposit", "status": "not found"}))
    rent, deposit = answer_from(LEASE, [RENT, DEPOSIT], CHUNKS, model, failing_judge)
    assert (rent.status, rent.value) == ("needs review", None)
    assert rent.reason.startswith(f'"NVD 120,000": the judge failed: {type(error).__name__}')
    assert deposit.status == "not found"                           # kept, though the call that found it was paid for


def test_a_question_the_reply_leaves_out_needs_review():
    model = FakeModel(reply({"id": "rent", "status": "not found"}))
    rent, deposit = answer_from(LEASE, [RENT, DEPOSIT], CHUNKS, model, no_judge)
    assert rent.status == "not found"
    assert (deposit.status, deposit.value, deposit.reason) == ("needs review", None, "the reply has no answer to this question")


def test_a_reply_with_no_json_raises_for_the_job_runner_to_retry():
    with pytest.raises(ValueError):
        answer_from(LEASE, [RENT], CHUNKS, FakeModel("I couldn't find these answers."), no_judge)


live = pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY in .env")


@live
def test_live_a_stated_answer_is_cited_and_a_missing_one_is_not_found(stored):
    rent, deposit = answer_document("lease-x", [RENT, DEPOSIT])
    assert rent.status == "answered" and "120,000" in rent.value
    (start, end), = rent.citations
    assert "rent of NVD 120,000 a year" in TEXT[start:end]
    assert (deposit.status, deposit.value) == ("not found", None)
