import json
import os
import re

import pytest

import answer.agent as agent
from answer.agent import FINISH, MAX_READ, MAX_STEPS, TOOLS, list_documents
from answer.model import JUDGE_MODEL, WRITER_MODEL, usage
from shapes import Chunk, Document, Hit

LEASE = Document(id="lease", name="lease.pdf", text="x" * 3000, page_starts=[0, 1500])
CLIENTS, INVOICES = "## Sheet: Clients\n\n| ID | Name |\n\n", "## Sheet: Invoices\n\n| Invoice | ID |\n\n"
LEDGER = Document(id="ledger", name="ledger.xlsx", text=CLIENTS + INVOICES, page_starts=[0, len(CLIENTS)])
DOCUMENTS = [LEASE, LEDGER]


def make_chunk(chunk_id: str, page: int, text: str, doc_id: str = "lease") -> Chunk:
    return Chunk(id=chunk_id, doc_id=doc_id, start=0, end=10, page=page, heading="", table_header="", text=text)


CHUNKS = [make_chunk("c1", 1, "The lease is for five years."),
          make_chunk("c2", 1, "The Tenant shall pay a security deposit of AZD 64,500."),
          make_chunk("c3", 2, "Signed for the Tenant: Priya Raman, Chief Financial Officer.")]
BY_ID = {chunk.id: chunk for chunk in CHUNKS}
RESULTS = {"security deposit": ["c2", "c1"], "lease term": ["c1", "c3"]}


def search(query: str, trace: dict | None = None) -> list[Hit]:
    """A fake search with fixed results, recorded the way answer.ask's search records them."""
    if trace is not None:
        trace.setdefault("searches", []).append({"query": query})
    return [Hit(chunk_id, 1.0, rank, "test") for rank, chunk_id in enumerate(RESULTS.get(query, []), start=1)]


def tool_call(name: str, number: int = 1, **arguments) -> dict:
    return {"id": f"call-{name}-{number}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


class ScriptedModel:
    """Stands in for the model with tools: each reply is a list of tool calls or a text answer, given in order.
    Remembers the messages and tools of every call."""

    def __init__(self, *replies, tokens_per_call: int = 0):
        self.replies, self.tokens_per_call = list(replies), tokens_per_call
        self.calls = []

    def __call__(self, model: str, messages: list[dict], max_tokens: int, tools: list[dict]) -> dict:
        self.calls.append({"model": model, "messages": list(messages), "tools": tools})
        usage["prompt_tokens"] += self.tokens_per_call
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            return {"role": "assistant", "content": reply}
        return {"role": "assistant", "content": None, "tool_calls": reply}


def judge(model: str, messages: list[dict], max_tokens: int) -> str:
    return '{"supported": true, "reason": "It says so."}'


def run(model: ScriptedModel, question: str = "How much is the deposit?", **options):
    trace = {}
    result = agent.answer(question, search, DOCUMENTS, BY_ID, model=model, judge=judge, trace=trace, **options)
    return result, trace


def tool_results(call: dict) -> list[str]:
    return [message["content"] for message in call["messages"] if message["role"] == "tool"]


def test_tool_results_go_back_to_the_model_and_markers_count_across_the_whole_run():
    model = ScriptedModel([tool_call("search", query="security deposit")], [tool_call("search", query="lease term")],
                          "The deposit is AZD 64,500 [P1]. The lease is for five years [P2]. Priya Raman signed it [P3].")
    result, trace = run(model)
    assert model.calls[0]["tools"] == TOOLS and model.calls[0]["model"] == WRITER_MODEL
    assert model.calls[0]["messages"][1] == {"role": "user", "content": "Question: How much is the deposit?"}
    first, = tool_results(model.calls[1])
    assert first == ("[P1] lease.pdf, page 1\nThe Tenant shall pay a security deposit of AZD 64,500.\n\n"
                     "[P2] lease.pdf, page 1\nThe lease is for five years.")
    second = tool_results(model.calls[2])[1]
    assert second == "[P2] was shown above.\n\n[P3] lease.pdf, page 2\nSigned for the Tenant: Priya Raman, Chief Financial Officer."
    assert result.citations == {"P1": "c2", "P2": "c1", "P3": "c3"} and result.problems == []
    assert [verdict.supported for verdict in result.verdicts] == [True, True, True]
    assert trace["passages"] == {"P1": "c2", "P2": "c1", "P3": "c3"}
    assert [search["query"] for search in trace["searches"]] == ["security deposit", "lease term"]
    assert trace["steps"] == [
        {"step": 1, "tool": "search", "arguments": {"query": "security deposit"}, "result": "P1, P2"},
        {"step": 2, "tool": "search", "arguments": {"query": "lease term"}, "result": "P2 again, P3"}]
    assert trace["agent"] == {"steps": 2, "stop": "it answered"}


def test_each_tool_call_of_a_round_gets_its_own_result():
    model = ScriptedModel([tool_call("search", 1, query="security deposit"), tool_call("list_documents", 2)],
                          "The deposit is AZD 64,500 [P1].")
    run(model)
    sent = [message for message in model.calls[1]["messages"] if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in sent] == ["call-search-1", "call-list_documents-2"]
    assert model.calls[1]["messages"][2]["tool_calls"][1]["function"]["name"] == "list_documents"


def test_list_documents_gives_pages_and_each_sheet():
    assert list_documents(DOCUMENTS) == ("lease.pdf: 2 pages\n"
                                         "ledger.xlsx: 2 pages, one sheet per page: page 1 is Clients, page 2 is Invoices")


def test_read_gives_the_passages_on_those_pages_and_mistakes_go_back_as_the_result():
    model = ScriptedModel([tool_call("read", document="lease.pdf", pages=[2])],
                          [tool_call("read", document="contract.pdf", pages=[1])],
                          [tool_call("read", document="lease.pdf", pages=[3])],
                          [tool_call("read", document="lease.pdf", pages="all")],
                          [tool_call("searh", query="deposit")],
                          [{"id": "call-x", "type": "function", "function": {"name": "search", "arguments": "{query"}}],
                          "Priya Raman signed it [P1].")
    result, trace = run(model)
    results = tool_results(model.calls[-1])
    assert results[0] == "[P1] lease.pdf, page 2\nSigned for the Tenant: Priya Raman, Chief Financial Officer."
    assert results[1] == "No document is named 'contract.pdf'. The documents are: lease.pdf, ledger.xlsx."
    assert results[2] == results[3] == "lease.pdf has pages 1 to 2: ask for some of those."
    assert results[4].startswith("searh is not a tool, or its arguments are wrong")
    assert results[5].startswith("The arguments aren't valid JSON")
    assert result.citations == {"P1": "c3"} and trace["agent"]["steps"] == 6


def test_read_returns_at_most_a_few_passages_and_says_how_to_get_the_rest():
    many = {f"r{n}": make_chunk(f"r{n}", 1 + n % 2, f"Row {n}.") for n in range(2 * MAX_READ + 6)}   # 13 on each page

    def read_pages(pages: list[int]) -> str:
        model = ScriptedModel([tool_call("read", document="lease.pdf", pages=pages)], "Row 0 [P1].")
        agent.answer("q", search, DOCUMENTS, many, model=model, judge=judge)
        result, = tool_results(model.calls[1])
        return result
    one_page = read_pages([1])
    assert f"[P{MAX_READ}] lease.pdf" in one_page and f"[P{MAX_READ + 1}]" not in one_page
    assert one_page.endswith("3 more passages on this page were left out: search for those you need.")
    assert read_pages([1, 2]).endswith(f"{MAX_READ + 6} more passages on these pages were left out: read fewer pages "
                                       "at a time.")


def test_after_the_last_step_the_model_must_answer_without_tools():
    searches = [[tool_call("search", query="security deposit")] for _ in range(MAX_STEPS)]
    model = ScriptedModel(*searches, "The deposit is AZD 64,500 [P1].")
    result, trace = run(model)
    assert len(model.calls) == MAX_STEPS + 1
    last = model.calls[-1]
    assert last["tools"] == [] and last["messages"][-1] == {"role": "user", "content": FINISH}
    assert trace["agent"] == {"steps": MAX_STEPS, "stop": f"it reached the limit of {MAX_STEPS} steps"}
    assert result.citations == {"P1": "c2"}


def test_past_the_token_budget_the_model_must_answer_without_tools():
    model = ScriptedModel([tool_call("search", query="security deposit")], [tool_call("search", query="lease term")],
                          "The deposit is AZD 64,500 [P1].", tokens_per_call=agent.TOKEN_BUDGET // 2 + 1)
    result, trace = run(model)
    assert len(model.calls) == 3 and model.calls[-1]["tools"] == []
    assert trace["agent"]["steps"] == 2 and "over the budget" in trace["agent"]["stop"]


def test_a_marker_that_was_never_shown_is_sent_back_once_without_tools():
    model = ScriptedModel([tool_call("search", query="security deposit")], "The deposit is AZD 64,500 [P7].",
                          "The deposit is AZD 64,500 [P1].")
    result, _ = run(model)
    retry = model.calls[-1]
    assert retry["tools"] == []
    assert retry["messages"][-2] == {"role": "assistant", "content": "The deposit is AZD 64,500 [P7]."}
    assert "[P7] was never shown: the passages were P1 to P2." in retry["messages"][-1]["content"]
    assert result.text == "The deposit is AZD 64,500 [P1]." and result.citations == {"P1": "c2"}


def test_earlier_turns_go_in_the_question_without_their_markers():
    model = ScriptedModel("The documents don't say.")
    result, _ = run(model, "And the deposit?", history=[{"question": "How long is the lease?",
                                                         "answer": "The lease is for five years [P1]."}])
    assert model.calls[0]["messages"][1]["content"] == ("Earlier question: How long is the lease?\n"
                                                        "Earlier answer: The lease is for five years .\n\n"
                                                        "Question: And the deposit?")
    assert result.citations == {} and result.verdicts == []


live = pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY in .env")


MINUTES = Document(id="minutes", name="minutes.docx", text="x" * 500, page_starts=[0])
RESIGNATION = make_chunk("m1", 1, "Priya Raman has resigned as Chief Financial Officer with effect from 31 October "
                         "2026. The board appointed Ahmed Karimi as interim Chief Financial Officer from 1 November "
                         "2026.", doc_id="minutes")


@live
def test_live_the_agent_finds_fact_a_then_searches_for_fact_b():
    by_id = BY_ID | {RESIGNATION.id: RESIGNATION}

    def word_search(query: str, trace: dict | None = None) -> list[Hit]:
        """The chunks that share a word of five letters or more with the query, so a search must name what it wants."""
        words = {word for word in re.findall(r"\w+", query.lower()) if len(word) >= 5}
        found = [chunk.id for chunk in by_id.values() if words & set(re.findall(r"\w+", chunk.text.lower()))]
        return [Hit(chunk_id, 1.0, rank, "test") for rank, chunk_id in enumerate(found, start=1)]
    trace = {}
    result = agent.answer("Who takes over from the person who signed the lease for the tenant?", word_search,
                          [LEASE, MINUTES], by_id, trace=trace)
    assert "Ahmed Karimi" in result.text and result.problems == []
    assert {"c3", "m1"} <= set(result.citations.values())
    assert trace["agent"]["steps"] >= 2
