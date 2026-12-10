from dataclasses import asdict

import pytest

from answer.ask import build_search
from answer.model import WRITER_MODEL, JUDGE_MODEL, usage
from answer.tables import QUERY, Tables
from eval.explain import journey, show
from eval.trace import record_calls, run, run_agent
from search.hybrid import fuse
from search.keyword import KeywordIndex
from search.vector import Embedder
from shapes import Chunk, Document, Hit
from store.db import save


def make_chunk(number: int, text: str = "", heading: str = "") -> Chunk:
    return Chunk(id=f"c{number}", doc_id="doc1", start=number * 100, end=number * 100 + 100, page=1,
                 heading=heading, table_header="", text=text)


LEASE = [make_chunk(1, "The lease is for five years.", "2. Term"),
         make_chunk(2, "On signing, the Tenant shall pay a security deposit of AZD 64,500.", "6. Security deposit"),
         make_chunk(3, "The Tenant shall insure its fit-out for at least AZD 5 million.", "10. Insurance"),
         make_chunk(4, "التسجيل في ضريبة الشركات مجاني.", "")]
BY_ID, NAMES = {chunk.id: chunk for chunk in LEASE}, {"doc1": "lease.pdf"}
QUESTION = "How much is the security deposit?"


@pytest.fixture
def search(store):
    save(Document(id="doc1", name="lease.pdf", text="x" * 500, page_starts=[0]), LEASE,
         Embedder().embed_passages([chunk.search_text for chunk in LEASE]), source="lease.pdf", sha256="lease",
         pipeline="test")
    return build_search(["doc1"])


def test_search_records_each_stage_and_returns_what_it_returns_without_a_trace(search):
    trace = {}
    hits = search(QUESTION, trace)
    assert hits == search(QUESTION)
    stages, = trace["searches"]
    assert stages["query"] == QUESTION
    assert stages["keyword"] == [asdict(hit) for hit in KeywordIndex(LEASE).search(QUESTION, top_k=50)]
    assert {hit["found_by"] for hit in stages["vector"]} == {"vector"} and len(stages["vector"]) == 4
    # hybrid is the fusion of the two recorded lists, and the reranker re-sorts exactly those chunks
    recorded = [[Hit(**hit) for hit in stages[stage]] for stage in ("keyword", "vector")]
    assert stages["hybrid"] == [asdict(hit) for hit in fuse(recorded)]
    assert stages["reranked"] == [asdict(hit) for hit in hits]
    assert sorted(hit["chunk_id"] for hit in stages["reranked"]) == sorted(hit["chunk_id"] for hit in stages["hybrid"])
    assert list(trace["seconds"]) == ["keyword", "vector", "fusion", "rerank"]


def test_each_search_is_added_to_the_trace_and_its_seconds_to_the_running_times(search):
    trace = {}
    search(QUESTION, trace)
    first = dict(trace["seconds"])
    search("Who insures the fit-out?", trace)
    assert [entry["query"] for entry in trace["searches"]] == [QUESTION, "Who insures the fit-out?"]
    assert all(trace["seconds"][stage] > first[stage] for stage in first)


def spending(*costs: float):
    """A fake model that adds to the running totals the way call_model does, each call costing the next amount."""
    costs = list(costs)

    def model(model_name: str, messages: list[dict], max_tokens: int) -> str:
        usage["prompt_tokens"] += 1000
        usage["completion_tokens"] += 50
        usage["cost"] += costs.pop(0)
        return f"reply to {messages[-1]['content']}"
    return model


def test_each_model_call_is_recorded_with_its_own_tokens_and_cost():
    trace = {"calls": []}
    recorded = record_calls(spending(0.01, 0.002), trace, "write")
    assert recorded("some/model", [{"role": "user", "content": "first"}], 100) == "reply to first"
    recorded("some/model", [{"role": "user", "content": "second"}], 100)
    first, second = trace["calls"]
    assert first["messages"] == [{"role": "user", "content": "first"}] and first["reply"] == "reply to first"
    assert (first["step"], first["model"]) == ("write", "some/model")
    assert (first["prompt_tokens"], first["completion_tokens"]) == (1000, 50)
    assert (second["prompt_tokens"], second["completion_tokens"]) == (1000, 50)     # not the running total
    assert first["cost"] == pytest.approx(0.01) and second["cost"] == pytest.approx(0.002)


class FakeModel:
    """The writer's reply first, then the judge's."""

    def __init__(self, *replies: str):
        self.replies = list(replies)

    def __call__(self, model: str, messages: list[dict], max_tokens: int) -> str:
        return self.replies.pop(0)


def fake_search(question: str, trace: dict) -> list[Hit]:
    """Search as if the deposit chunk came second, with c4 found by nothing."""
    hits = [Hit(chunk_id, 1.0, rank, "test") for rank, chunk_id in enumerate(["c1", "c2", "c3"], start=1)]
    trace["searches"].append({"query": question} | {stage: [asdict(hit) for hit in hits]
                                                    for stage in ("keyword", "vector", "hybrid", "reranked")})
    return hits


def test_run_records_the_rewrite_passages_calls_citations_verdicts_and_chunks():
    model = FakeModel('{"question": "How much is the security deposit on the lease?", "parts": '
                      '["How much is the security deposit on the lease?"]}',
                      "The deposit is AZD 64,500 [P2]. The lease is for 6 years [P1].",
                      '{"supported": true, "reason": "It says so."}')
    golden = {"id": "q", "type": "paraphrase", "answers": [], "ranges": [("doc1", 450, 460)]}     # inside c4
    trace = run(QUESTION, fake_search, BY_ID, NAMES, model, golden)
    assert trace["question"] == QUESTION
    assert trace["rewrite"]["parts"] == ["How much is the security deposit on the lease?"]
    assert [search["query"] for search in trace["searches"]] == ["How much is the security deposit on the lease?"]
    assert trace["passages"] == {"P1": "c1", "P2": "c2", "P3": "c3"}
    assert trace["citations"] == {"P1": "c1", "P2": "c2"}
    assert [call["step"] for call in trace["calls"]] == ["rewrite", "write", "check"]
    assert [call["model"] for call in trace["calls"]] == [JUDGE_MODEL, WRITER_MODEL, JUDGE_MODEL]
    assert trace["calls"][1]["messages"][1]["content"].endswith("Question: How much is the security deposit on the lease?")
    assert [(verdict["supported"], verdict["decided_by"]) for verdict in trace["verdicts"]] == [
        (True, "judge"), (False, "number check")]
    assert sorted(trace["chunks"]) == ["c1", "c2", "c3", "c4"]        # c4 holds the answer, though nothing found it
    assert trace["chunks"]["c2"] == asdict(BY_ID["c2"]) and trace["documents"] == NAMES
    assert {"rewrite", "write", "check"} <= set(trace["seconds"])


def stage(*numbers: int) -> list[dict]:
    """A stage's hits, best first: chunk numbers with scores 0.9, 0.8, ..."""
    return [{"chunk_id": f"c{n}", "rank": rank, "score": 1 - rank / 10, "found_by": "test"}
            for rank, n in enumerate(numbers, start=1)]


def test_the_journey_has_each_chunks_rank_and_score_in_every_stage():
    chunks = {f"c{n}": asdict(make_chunk(n)) for n in range(1, 40)}
    trace = {"golden": {"ranges": [("doc1", 3150, 3160)]},              # inside c31, which no search found
             "searches": [{"keyword": stage(*range(1, 13)), "vector": stage(12, 11, 13, 14, 15, 16, 17, 18, 19, 2),
                           "hybrid": stage(12, 2, 11, 13, 1, 3, 14, 4, 5, 15, 6, 16, 7, 17, 8),
                           "reranked": stage(14, 2, 6, 13, 17, 12, 1, 3, 11, 16, 15, 4, 5, 7, 8)}],
             "passages": {"P1": "c14", "P2": "c2", "P3": "c6", "P4": "c13", "P5": "c17"},
             "chunks": chunks}
    rows = {row["chunk_id"]: row for row in journey(trace)}
    assert rows["c2"]["keyword"] == (2, pytest.approx(0.8)) and rows["c2"]["vector"] == (10, pytest.approx(0.0))
    assert (rows["c2"]["hybrid"][0], rows["c2"]["reranked"][0], rows["c2"]["marker"]) == (2, 2, "P2")
    assert rows["c14"]["keyword"] is None and rows["c14"]["marker"] == "P1"
    assert rows["c31"]["gold"] and all(rows["c31"][name] is None for name in ("keyword", "vector", "hybrid", "reranked"))
    # the reranked top 10, the top 5 of each other stage, every passage shown and the gold chunk; nothing else
    assert set(rows) == {"c14", "c2", "c6", "c13", "c17", "c12", "c1", "c3", "c11", "c16", "c4", "c5", "c15", "c31"}
    assert [row["chunk_id"] for row in journey(trace)][:3] == ["c14", "c2", "c6"]
    assert journey(trace)[-3:] == [rows["c4"], rows["c5"], rows["c31"]]        # c31 was never reranked: last


def test_with_several_searches_the_journey_gives_each_chunks_best_place_in_any_of_them():
    chunks = {f"c{n}": asdict(make_chunk(n)) for n in range(1, 10)}
    first = {"keyword": stage(1, 2), "vector": stage(2, 1), "hybrid": stage(1, 2), "reranked": stage(2, 1)}
    second = {"keyword": stage(3, 2), "vector": stage(3), "hybrid": stage(3, 2, 4), "reranked": stage(3, 2, 4)}
    trace = {"golden": None, "searches": [first, second], "passages": {"P1": "c2", "P2": "c3"}, "chunks": chunks}
    rows = {row["chunk_id"]: row for row in journey(trace)}
    assert set(rows) == {"c1", "c2", "c3", "c4"}                  # c4: in the second search's reranked top 10 only
    assert rows["c2"]["keyword"][0] == 2 and rows["c2"]["reranked"][0] == 1      # rank 2 in both, then 1 in the first
    assert rows["c3"]["reranked"][0] == 1 and rows["c3"]["vector"][0] == 1      # found by the second search only
    assert rows["c1"]["reranked"][0] == 2


def test_a_trace_saved_before_step_13_with_one_search_is_still_shown(capsys):
    chunks = {f"c{n}": asdict(make_chunk(n, f"Text {n}.")) for n in range(1, 4)}
    old = {"question": QUESTION, "golden": None, "passages": {"P1": "c2"}, "chunks": chunks, "documents": NAMES,
           "search": {name: stage(2, 1, 3) for name in ("keyword", "vector", "hybrid", "reranked")},
           "calls": [{"step": "write", "model": WRITER_MODEL, "messages": [{"role": "user", "content": "the prompt"}],
                      "reply": "It is AZD 5 [P1].", "seconds": 1.0, "prompt_tokens": 10, "completion_tokens": 5,
                      "cost": 0.001}],
           "answer": "It is AZD 5 [P1].", "citations": {"P1": "c2"}, "problems": [], "verdicts": [], "seconds": {}}
    show(old)
    shown = capsys.readouterr().out
    assert f"Search 1 of 1: {QUESTION}" in shown and "lease.pdf p1 200-300" in shown


def test_an_agent_run_records_each_step_every_call_its_searches_and_the_passages_shown(capsys):
    replies = [{"role": "assistant", "content": None, "tool_calls": [
                   {"id": "call-1", "type": "function", "function": {"name": "search", "arguments": '{"query": "deposit"}'}}]},
               {"role": "assistant", "content": "The deposit is AZD 64,500 [P2]."}]

    def tool_model(model_name: str, messages: list[dict], max_tokens: int, tools: list[dict]) -> dict:
        return replies.pop(0)
    documents = [Document(id="doc1", name="lease.pdf", text="x" * 500, page_starts=[0])]
    trace = run_agent(QUESTION, fake_search, documents, BY_ID, tool_model,
                      FakeModel('{"supported": true, "reason": "It says so."}'))
    assert [call["step"] for call in trace["calls"]] == ["agent", "agent", "check"]
    # each call keeps the messages it was sent, not the list the agent went on adding to
    assert [len(call["messages"]) for call in trace["calls"][:2]] == [2, 4]
    assert trace["steps"] == [{"step": 1, "tool": "search", "arguments": {"query": "deposit"}, "result": "P1, P2, P3"}]
    assert [search["query"] for search in trace["searches"]] == ["deposit"]
    assert trace["passages"] == {"P1": "c1", "P2": "c2", "P3": "c3"} and trace["citations"] == {"P2": "c2"}
    assert trace["agent"] == {"steps": 1, "stop": "it answered"} and "agent" in trace["seconds"]
    assert sorted(trace["chunks"]) == ["c1", "c2", "c3"] and trace["documents"] == NAMES
    show(trace)
    shown = capsys.readouterr().out
    assert 'search({"query": "deposit"}) → P1, P2, P3' in shown and "answered: The deposit is AZD 64,500 [P2]." in shown


def test_an_agent_trace_keeps_the_chunks_it_read_without_searching():
    replies = [{"role": "assistant", "content": None, "tool_calls": [{"id": "call-1", "type": "function", "function": {
                   "name": "read", "arguments": '{"document": "lease.pdf", "pages": [1]}'}}]},
               {"role": "assistant", "content": "The deposit is AZD 64,500 [P2]."}]
    documents = [Document(id="doc1", name="lease.pdf", text="x" * 500, page_starts=[0])]
    trace = run_agent(QUESTION, fake_search, documents, BY_ID, lambda *arguments: replies.pop(0),
                      FakeModel('{"supported": true, "reason": "It says so."}'))
    assert trace["searches"] == [] and sorted(trace["chunks"]) == ["c1", "c2", "c3", "c4"]


def test_one_agent_runs_query_results_stay_out_of_the_next_runs_trace(tmp_path):
    (tmp_path / "rates.csv").write_text("Service,Rate\nAudit,900\n")
    rates = Document(id="rates", name="rates.csv", text="| Service | Rate |\n| - | - |\n| Audit | 900 |\n", page_starts=[0])
    asks = {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1", "type": "function", "function": {
        "name": "query_table", "arguments": '{"sql": "SELECT rate FROM rates"}'}}]}
    replies = [asks, {"role": "assistant", "content": "An audit costs 900 [P1]."},
               {"role": "assistant", "content": "The documents don't say."}]
    worked_out = {"id": "q", "type": "table_math", "answers": [{"document": "rates.csv", "sheet": "rates"}],
                  "ranges": [("rates", 0, len(rates.text))]}
    tables, by_id = Tables([tmp_path / "rates.csv"], [rates]), {}
    runs = [run_agent(question, fake_search, [rates], by_id, lambda *arguments: replies.pop(0),
                      FakeModel('{"supported": true, "reason": "It says so."}'), worked_out, tables=tables)
            for question in ("What does an audit cost?", "What does payroll cost?")]
    assert [any(QUERY in chunk_id for chunk_id in run["chunks"]) for run in runs] == [True, False]
    assert by_id == {}
