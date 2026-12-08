import json
import os

import pytest

from answer.ask import ask, retrieve
from answer.chat import chat
from answer.model import JUDGE_MODEL, WRITER_MODEL
from answer.rewrite import KEEP_TURNS, REWRITE_MODEL, RULES, rewrite
from search.hybrid import fuse
from shapes import Chunk, Hit

RENT = [{"question": "What is the annual rent in the first lease year?",
         "answer": "The annual rent in the first lease year is AZD 258,000 [P1]."}]


def reply(question: str, *parts: str) -> str:
    return json.dumps({"question": question, "parts": list(parts) or [question]})


class FakeModel:
    """Stands in for every model: the rewrite's replies, the writer's and the judge's, each from its own list, told
    apart by the system message. Remembers every call."""

    def __init__(self, rewrites=(), answers=(), verdict='{"supported": true, "reason": "It says so."}'):
        self.rewrites, self.answers, self.verdict = list(rewrites), list(answers), verdict
        self.calls = []

    def __call__(self, model: str, messages: list[dict], max_tokens: int) -> str:
        self.calls.append((model, messages))
        if messages[0]["content"] == RULES:
            return self.rewrites.pop(0)
        return self.answers.pop(0) if model == WRITER_MODEL else self.verdict


def test_the_rewrite_gets_the_conversation_and_returns_the_standalone_question_and_its_parts():
    model = FakeModel(["Sure:\n```json\n" + reply("What is the annual rent in the third lease year?") + "\n```"])
    result = rewrite(RENT, "And in the third year?", model)
    assert result == {"question": "What is the annual rent in the third lease year?",
                      "parts": ["What is the annual rent in the third lease year?"]}
    (name, messages), = model.calls
    assert name == REWRITE_MODEL == JUDGE_MODEL
    assert messages[1]["content"] == ("Conversation so far:\n\nQuestion: What is the annual rent in the first lease "
                                      "year?\nAnswer: The annual rent in the first lease year is AZD 258,000 [P1]."
                                      "\n\nNewest question: And in the third year?")


def test_without_a_conversation_the_prompt_says_so_and_empty_parts_mean_the_question_itself():
    model = FakeModel([json.dumps({"question": "What is the VAT rate?", "parts": []})])
    assert rewrite([], "What is the VAT rate?", model)["parts"] == ["What is the VAT rate?"]
    assert model.calls[0][1][1]["content"] == "No conversation so far.\n\nNewest question: What is the VAT rate?"


def test_only_the_last_few_turns_are_sent():
    turns = [{"question": f"Question {n}?", "answer": f"Answer {n} [P1]."} for n in range(1, KEEP_TURNS + 3)]
    model = FakeModel([reply("q")])
    rewrite(turns, "And then?", model)
    prompt = model.calls[0][1][1]["content"]
    assert "Question 1?" not in prompt and "Question 2?" not in prompt
    assert all(f"Question {n}?" in prompt for n in range(3, KEEP_TURNS + 3))


@pytest.mark.parametrize("bad", ["I can't help with that.", '{"question": "q"}', '{"question": "q", "parts": "q"}',
                                 '{"question": "", "parts": ["q"]}', '{"question": "q", "parts": [3]}'])
def test_an_unreadable_rewrite_falls_back_to_the_question_as_typed_and_says_why(bad):
    result = rewrite(RENT, "And in the third year?", FakeModel([bad]))
    assert (result["question"], result["parts"]) == ("And in the third year?", ["And in the third year?"])
    assert result["failed"]


def test_a_rewrite_cut_off_by_max_tokens_falls_back_too():
    def cut_off(model: str, messages: list[dict], max_tokens: int) -> str:
        raise RuntimeError(f"{model} ran out of tokens before finishing its reply")
    assert rewrite(RENT, "And in the third year?", cut_off)["parts"] == ["And in the third year?"]


def hits(*chunk_ids: str) -> list[Hit]:
    return [Hit(chunk_id, 1.0, rank, "test") for rank, chunk_id in enumerate(chunk_ids, start=1)]


# What a fake search returns for each query, best first.
RESULTS = {"What is the VAT rate?": hits("vat1", "vat2", "vat3"),
           "Who signed the lease?": hits("lease1", "lease2"),
           "What is the VAT rate, and who signed the lease?": hits("mixed1", "mixed2")}


def fake_search(question: str, trace: dict | None = None) -> list[Hit]:
    if trace is not None:
        trace.setdefault("searches", []).append({"query": question})
    return RESULTS[question]


def test_one_part_is_searched_once_and_its_hits_are_used_as_they_are():
    trace = {}
    standalone, found = retrieve("What is the VAT rate?", fake_search, [], FakeModel([reply("What is the VAT rate?")]),
                                 trace)
    assert (standalone, found) == ("What is the VAT rate?", RESULTS["What is the VAT rate?"])
    assert [search["query"] for search in trace["searches"]] == ["What is the VAT rate?"]
    assert trace["rewrite"]["parts"] == ["What is the VAT rate?"]


def test_each_part_is_searched_and_the_lists_are_merged_by_rank():
    question = "What is the VAT rate, and who signed the lease?"
    trace = {}
    model = FakeModel([reply(question, "What is the VAT rate?", "Who signed the lease?")])
    standalone, found = retrieve(question, fake_search, [], model, trace)
    assert standalone == question
    assert found == fuse([RESULTS["What is the VAT rate?"], RESULTS["Who signed the lease?"]])
    assert [hit.chunk_id for hit in found[:4]] == ["vat1", "lease1", "vat2", "lease2"]     # each part's best first
    assert [search["query"] for search in trace["searches"]] == ["What is the VAT rate?", "Who signed the lease?"]


def test_each_parts_best_passage_reaches_the_writer_even_when_the_other_part_ranks_many_chunks_fairly_high():
    first = hits(*[f"a{n}" for n in range(1, 11)])
    second = hits("b1", "a10", "a9", "a8", "a7", "a6")      # middling in both lists: they'd win on two small scores
    def two_searches(question: str, trace: dict | None = None) -> list[Hit]:
        return first if question == "Part one?" else second
    _, found = retrieve("q", two_searches, [], FakeModel([reply("q", "Part one?", "Part two?")]))
    assert [hit.chunk_id for hit in found[:2]] == ["a1", "b1"]


def test_without_the_rewrite_the_question_is_searched_as_typed_and_no_model_is_asked():
    def no_model(model: str, messages: list[dict], max_tokens: int) -> str:
        raise AssertionError("nothing should be rewritten")
    trace = {}
    question = "What is the VAT rate, and who signed the lease?"
    assert retrieve(question, fake_search, RENT, no_model, trace, rewrite_question=False) == (question, RESULTS[question])
    assert "rewrite" not in trace


CHUNKS = {hit.chunk_id: Chunk(id=hit.chunk_id, doc_id="d", start=0, end=10, page=1, heading="", table_header="",
                              text=f"Passage {hit.chunk_id}.") for found in RESULTS.values() for hit in found}


def test_the_writer_gets_the_standalone_question():
    model = FakeModel([reply("What is the VAT rate?")], ["It is 5% [P1]."])
    answer = ask("What is it?", fake_search, CHUNKS, {"d": "vat.docx"}, model, history=[{"question": "VAT?",
                                                                                         "answer": "VAT is a tax [P1]."}])
    assert answer.citations == {"P1": "vat1"}
    writer_prompt = next(messages for name, messages in model.calls if name == WRITER_MODEL)
    assert writer_prompt[1]["content"].endswith("Question: What is the VAT rate?")


def test_chat_keeps_the_conversation_and_shows_the_rewrite_when_it_differs(capsys):
    typed = iter(["What is the VAT rate?", "And who signed the lease?", ""])
    model = FakeModel([reply("What is the VAT rate?"), reply("Who signed the lease?")],
                      ["It is 5% [P1].", "The CFO signed it [P1]."])
    history = chat(fake_search, CHUNKS, {"d": "docs"}, model, read=lambda prompt: next(typed))
    assert history == [{"question": "What is the VAT rate?", "answer": "It is 5% [P1]."},
                       {"question": "Who signed the lease?", "answer": "The CFO signed it [P1]."}]
    second_rewrite = [messages for name, messages in model.calls if messages[0]["content"] == RULES][1]
    assert "Question: What is the VAT rate?\nAnswer: It is 5% [P1]." in second_rewrite[1]["content"]
    shown = capsys.readouterr().out
    assert shown.count("Searched as:") == 1 and "Searched as: Who signed the lease?" in shown


live = pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY in .env")


@live
def test_live_a_follow_up_is_made_standalone_and_a_two_part_question_is_split():
    follow_up = rewrite(RENT, "And in the third year?")
    assert "third" in follow_up["question"].lower() and "rent" in follow_up["question"].lower()
    assert len(follow_up["parts"]) == 1
    two = rewrite([], "What is the standard VAT rate, and who signed the office lease for the tenant?")
    assert len(two["parts"]) == 2
