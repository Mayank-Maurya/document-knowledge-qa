from dataclasses import asdict

from eval.diagnose import diagnose
from shapes import Chunk

# Thirty chunks of one document: c0 is characters 0-100, c1 is 100-200, ...
CHUNKS = {f"c{n}": asdict(Chunk(id=f"c{n}", doc_id="d", start=n * 100, end=n * 100 + 100, page=1, heading="",
                                table_header="", text="")) for n in range(30)}
IN_C2, IN_C9 = ("d", 250, 260), ("d", 950, 960)
ANSWER = "The deposit is AZD 64,500 [P1]."


def hits(*numbers: int) -> list[dict]:
    return [{"chunk_id": f"c{n}", "rank": rank, "score": 1.0, "found_by": "test"} for rank, n in enumerate(numbers, start=1)]


def make_trace(keyword=(2,), vector=(), fused=(2,), reranked=(2,), cited=("P1",), answer=ANSWER, flagged=False) -> dict:
    """A trace in which search found the given chunk numbers, best first; the reranked top 5 were shown."""
    passages = {f"P{number}": f"c{n}" for number, n in enumerate(reranked[:5], start=1)}
    return {"question": "q", "answer": answer, "chunks": CHUNKS, "passages": passages,
            "searches": [{"query": "q", "keyword": hits(*keyword), "vector": hits(*vector), "hybrid": hits(*fused),
                          "reranked": hits(*reranked)}],
            "citations": {marker: passages[marker] for marker in cited},
            "verdicts": [{"sentence": answer, "supported": not flagged, "reason": "", "decided_by": "judge"}]}


def question(*ranges) -> dict:
    return {"id": "q", "type": "paraphrase", "answers": [{"document": "d", "quote": "..."}] * len(ranges),
            "ranges": list(ranges)}


def stop(trace: dict, gold: dict, grade: dict | None = None) -> tuple:
    diagnosis = diagnose(trace, gold, grade)
    last = diagnosis["steps"][-1]
    return diagnosis["stop"], last["result"], last["note"]


RIGHT = {"correct": True, "grounded": True, "reason": "all key facts"}


def test_an_unanswerable_question_passes_only_if_the_writer_refused():
    refused = diagnose(make_trace(answer="The documents don't say.", cited=()), question())
    assert (refused["stop"], len(refused["steps"])) == (None, 1)
    assert stop(make_trace(), question())[:2] == (1, "no")


def test_an_answer_split_across_two_chunks_stops_at_the_chunker():
    assert stop(make_trace(), question(("d", 190, 210)))[:2] == (3, "no")


def test_an_answer_neither_search_found_stops_at_search():
    assert stop(make_trace(keyword=(5, 6), vector=(7,), fused=(5, 6, 7), reranked=(5, 6, 7)), question(IN_C2)) == (
        4, "no", "best rank: keyword —, vector —")
    found_by_vector = diagnose(make_trace(keyword=(5,), vector=(7, 2), fused=(2, 5, 7), reranked=(2, 5, 7)),
                               question(IN_C2))
    assert found_by_vector["steps"][3] | {"question": ""} == {
        "number": 4, "question": "", "result": "yes", "note": "best rank: keyword —, vector 2"}


def test_an_answer_lost_in_fusion_or_reranking_says_where():
    assert stop(make_trace(keyword=(5, 2), fused=(5,), reranked=(5,)), question(IN_C2)) == (
        5, "no", "not in the fused top 50")
    assert stop(make_trace(fused=(2, 3, 4, 5, 6, 7, 8), reranked=(3, 4, 5, 6, 7, 8, 2)), question(IN_C2)) == (
        5, "no", "reranked to 7, not among the 5 shown")


def test_without_a_grade_the_answer_and_checker_are_not_judged_and_the_walk_goes_on():
    diagnosis = diagnose(make_trace(), question(IN_C2))
    assert diagnosis["stop"] is None
    assert [step["result"] for step in diagnosis["steps"]] == ["yes", "yes", "yes", "yes", "yes", "?", "yes", "?"]


def test_a_wrong_or_refused_answer_stops_at_the_writer():
    assert stop(make_trace(), question(IN_C2), {"correct": False, "grounded": True, "reason": "AZD 46,500"})[:2] == (6, "no")
    refused = make_trace(answer="The documents don't say.", cited=())
    assert stop(refused, question(IN_C2)) == (6, "no", "the writer refused, but the documents answer it")


def test_a_citation_on_the_wrong_passage_stops_at_citations():
    trace = make_trace(fused=(4, 2), reranked=(4, 2), cited=("P1",))       # the answer is in P2, the answer cites P1
    assert stop(trace, question(IN_C2), RIGHT) == (7, "no", "the answer cites P1; the answer is in P2")


def test_the_checker_is_wrong_when_it_flags_a_grounded_answer_or_passes_an_ungrounded_one():
    assert stop(make_trace(flagged=True), question(IN_C2), RIGHT)[2].startswith("false alarm")
    ungrounded = {"correct": True, "grounded": False, "reason": ""}
    assert stop(make_trace(), question(IN_C2), ungrounded)[2].startswith("missed")
    assert stop(make_trace(flagged=True), question(IN_C2), ungrounded)[0] is None
    assert stop(make_trace(), question(IN_C2), RIGHT)[0] is None


def test_a_two_passage_question_needs_every_passage_and_reports_partial_results():
    assert stop(make_trace(keyword=(2, 3)), question(IN_C2, IN_C9))[:2] == (4, "1 of 2")
    assert stop(make_trace(keyword=(5,)), question(IN_C2, IN_C9))[:2] == (4, "0 of 2")
    lost = make_trace(keyword=(2, 9), fused=(2, 3, 4, 5, 6, 7, 9), reranked=(2, 3, 4, 5, 6, 7, 9))
    assert stop(lost, question(IN_C2, IN_C9)) == (5, "1 of 2", "quote 2 reranked to 7, not among the 5 shown")
    both = make_trace(keyword=(2, 9), fused=(2, 9), reranked=(2, 9), cited=("P1",))
    assert stop(both, question(IN_C2, IN_C9), RIGHT)[:2] == (7, "1 of 2")


def test_a_chunk_found_by_any_of_the_searches_counts_and_the_note_gives_its_best_rank():
    trace = make_trace(keyword=(5,), vector=(6,), fused=(5, 6), reranked=(5, 6))
    trace["searches"].append({"query": "part 2", "keyword": hits(7, 2), "vector": hits(2), "hybrid": hits(2, 7),
                              "reranked": hits(2, 7)})
    trace["passages"] = {"P1": "c5", "P2": "c2"}
    steps = diagnose(trace, question(IN_C2))["steps"]
    assert (steps[3]["result"], steps[3]["note"]) == ("yes", "best rank: keyword 2, vector 1")
    assert (steps[4]["result"], steps[4]["note"]) == ("yes", "shown as P2")
    trace["searches"][0]["keyword"] = hits(5, 6, 9, 2)                       # found by both searches: the best rank
    assert diagnose(trace, question(IN_C2))["steps"][3]["note"] == "best rank: keyword 2, vector 1"


def test_a_chunk_the_agent_read_without_searching_counts_as_found():
    read_only = make_trace(keyword=(5,), fused=(5,), reranked=(5,))
    read_only["passages"]["P2"] = "c2"                                   # shown by read, found by no search
    assert diagnose(read_only, question(IN_C2))["stop"] == 4
    steps = diagnose(read_only | {"agent": {"steps": 1, "stop": "it answered"}}, question(IN_C2))["steps"]
    assert [step["result"] for step in steps[3:5]] == ["yes", "yes"]


def test_for_the_agent_a_search_or_ranking_miss_also_blames_its_searches():
    agent = {"agent": {"steps": 2, "stop": "it answered"}}
    missed = make_trace(keyword=(5,), fused=(5,), reranked=(5,)) | agent
    assert diagnose(missed, question(IN_C2))["cause"] == (
        "search (3, 5), or the agent searched for the wrong thing or stopped too early (14)")
    lost = make_trace(keyword=(5, 2), fused=(5,), reranked=(5,)) | agent
    assert diagnose(lost, question(IN_C2))["cause"] == (
        "ranking (6, 7) or the context budget (8), or the agent searched for the wrong thing or stopped too early (14)")
    wrong = make_trace() | agent
    assert diagnose(wrong, question(IN_C2), {"correct": False, "grounded": True, "reason": ""})["cause"] == "writer (8)"


def test_a_search_miss_after_the_rewrite_changed_the_question_also_blames_the_rewrite():
    missed = make_trace(keyword=(5,), fused=(5,), reranked=(5,))
    assert diagnose(missed, question(IN_C2))["cause"] == "search (3, 5)"
    missed["rewrite"] = {"question": "q", "parts": ["q"]}                    # left as it was typed
    assert diagnose(missed, question(IN_C2))["cause"] == "search (3, 5)"
    missed["rewrite"] = {"question": "What is the deposit?", "parts": ["What is the deposit?"]}
    assert diagnose(missed, question(IN_C2))["cause"] == "search (3, 5), or the rewrite changed the question (13)"
    lost = make_trace(keyword=(5, 2), fused=(5,), reranked=(5,)) | {"rewrite": missed["rewrite"]}
    assert diagnose(lost, question(IN_C2))["cause"] == "ranking (6, 7) or the context budget (8)"


def test_a_worked_out_answer_skips_the_chunk_steps_and_needs_a_query_on_its_sheet():
    worked_out = {"id": "q", "type": "table_math", "answers": [{"document": "d", "sheet": "Invoices"}],
                  "ranges": [("d", 1000, 2000)]}                    # the sheet: chunks c10 to c19
    rows_only = make_trace(keyword=(12,), fused=(12,), reranked=(12,))       # one search found a row, but no query ran
    diagnosis = diagnose(rows_only, worked_out, {"correct": False, "grounded": True, "reason": "it counted 3 rows"})
    assert [step["result"] for step in diagnosis["steps"]] == ["yes", "yes", "—", "—", "no"]
    assert (diagnosis["stop"], diagnosis["cause"]) == (5, "the tables tool (15): no query on the sheet reached the writer")

    queried = make_trace(keyword=(12,), fused=(12,), reranked=(12,), cited=())
    queried["passages"]["P2"] = "d-sql-1a2b3c4d"
    queried["chunks"] = CHUNKS | {"d-sql-1a2b3c4d": asdict(Chunk(id="d-sql-1a2b3c4d", doc_id="d", start=1000, end=2000,
                                                                 page=1, heading="Query on Invoices", table_header="",
                                                                 text="SQL: SELECT count(*) FROM invoices"))}
    queried["citations"] = {"P2": "d-sql-1a2b3c4d"}
    wrong = diagnose(queried, worked_out, {"correct": False, "grounded": True, "reason": "said 36, not 37"})
    assert wrong["steps"][4]["note"] == "query results shown as P2"
    assert (wrong["stop"], wrong["cause"]) == (6, "the agent's SQL (15) or the writer (8): read the query and its result")
    assert diagnose(queried, worked_out, RIGHT)["stop"] is None


def test_a_worked_out_answer_that_cites_a_row_instead_of_its_query_stops_at_citations():
    worked_out = {"id": "q", "type": "table_math", "answers": [{"document": "d", "sheet": "Invoices"}],
                  "ranges": [("d", 1000, 2000)]}
    trace = make_trace(keyword=(12,), fused=(12,), reranked=(12,))           # P1 is c12, a row of the sheet
    trace["passages"]["P2"] = "d-sql-1a2b3c4d"
    trace["chunks"] = CHUNKS | {"d-sql-1a2b3c4d": asdict(Chunk(id="d-sql-1a2b3c4d", doc_id="d", start=1000, end=2000,
                                                               page=1, heading="Query on Invoices", table_header="",
                                                               text="SQL: SELECT count(*) FROM invoices"))}
    diagnosis = diagnose(trace, worked_out, RIGHT)
    assert (diagnosis["stop"], diagnosis["cause"]) == (7, "citations (9)")
