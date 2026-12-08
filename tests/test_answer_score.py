import json
import os
from dataclasses import asdict
from pathlib import Path

import pytest

from eval.answer_score import JUDGE_MODEL, check_judge, flips, grade, grade_answer, previous_run, select, summarise
from answer.tables import QUERY
from shapes import Chunk

QUESTIONS = json.loads((Path(__file__).parent.parent / "eval" / "questions.json").read_text())
BY_ID = {question["id"]: question for question in QUESTIONS}
DEPOSIT = BY_ID["paraphrase-05"]                       # one key fact: "a security deposit of AZD 64,500"
# Two key facts, fixed here so the tests don't change when the eval's key facts do.
NOTICE = BY_ID["paraphrase-06"] | {"key_facts": ["on 31 December 2029", "at least six months' written notice"]}
UNANSWERABLE = BY_ID["none-01"]
PASSAGE = {"P1": "office_lease.pdf, page 1\n6. Security deposit\nOn signing, the Tenant shall pay a security "
                 "deposit of AZD 64,500, equal to three months' rent for the first lease year."}


class FakeGrader:
    """Stands in for the grader model: remembers what it was sent and gives fixed replies, in order."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, model: str, messages: list[dict], max_tokens: int) -> str:
        self.calls.append((model, messages[-1]["content"]))
        return self.replies.pop(0)


def verdict(*facts: tuple[bool, bool], grounded: bool = True) -> str:
    """The grader's JSON: (found, contradicted) for each key fact."""
    return json.dumps({"facts": [{"fact": "a fact", "found": found, "contradicted": contradicted}
                                 for found, contradicted in facts], "grounded": grounded, "reason": "because"})


def no_model(model: str, messages: list[dict], max_tokens: int) -> str:
    raise AssertionError("the grader should not have been asked")


def test_every_follow_up_has_one_or_two_earlier_turns_and_every_two_part_question_two_answers():
    for question in QUESTIONS:
        if question["type"] == "follow_up":
            assert 1 <= len(question["history"]) <= 2, question["id"]
            assert all(turn["question"].strip() and turn["answer"].strip() for turn in question["history"])
        else:
            assert "history" not in question, question["id"]
        if question["type"] == "two_parts":
            assert len({answer["document"] for answer in question["answers"]}) == 2, question["id"]


def test_every_answerable_question_has_a_reference_and_key_facts():
    for question in QUESTIONS:
        if question["answers"]:
            assert question["reference"].strip(), question["id"]
            assert question["key_facts"] and all(fact.strip() for fact in question["key_facts"]), question["id"]
        else:
            assert "reference" not in question and "key_facts" not in question, question["id"]


def test_refusals_are_graded_by_code_without_asking_the_grader():
    refusal = "The documents don't say."
    assert grade_answer(UNANSWERABLE, refusal, {}, no_model) | {"reason": ""} == {
        "refused": True, "correct": True, "grounded": None, "facts": [], "reason": ""}
    answered = grade_answer(UNANSWERABLE, "Royalties are taxed at 5% [P1].", PASSAGE, no_model)
    assert (answered["refused"], answered["correct"]) == (False, False)
    refused = grade_answer(DEPOSIT, refusal, {}, no_model)
    assert (refused["refused"], refused["correct"], refused["grounded"]) == (True, False, None)


def test_correct_needs_every_key_fact_found_and_none_contradicted():
    answer = "The Tenant may end the lease on 31 December 2029 with six months' notice [P1]."
    assert grade_answer(NOTICE, answer, PASSAGE, FakeGrader(verdict((True, False), (True, False))))["correct"]
    assert not grade_answer(NOTICE, answer, PASSAGE, FakeGrader(verdict((True, False), (False, False))))["correct"]
    assert not grade_answer(NOTICE, answer, PASSAGE, FakeGrader(verdict((True, True), (True, False))))["correct"]
    ungrounded = grade_answer(NOTICE, answer, PASSAGE, FakeGrader(verdict((True, False), (True, False), grounded=False)))
    assert ungrounded["correct"] and ungrounded["grounded"] is False


def test_the_grader_gets_the_question_reference_key_facts_answer_and_cited_passages():
    grader = FakeGrader("```json\n" + verdict((True, False)) + "\n```\nDone.")
    assert grade_answer(DEPOSIT, "The deposit is AZD 64,500 [P1].", PASSAGE, grader)["correct"]
    (model, prompt), = grader.calls
    assert model == JUDGE_MODEL
    assert prompt == (f"Question: {DEPOSIT['question']}\n\nReference answer: {DEPOSIT['reference']}\n\n"
                      f"Key facts:\n1. a security deposit of AZD 64,500\n\n"
                      f"Answer to grade:\nThe deposit is AZD 64,500 [P1].\n\n"
                      f"Passages it cites:\n\n[P1] {PASSAGE['P1']}")


def test_a_follow_up_is_graded_with_the_turns_before_it():
    follow_up = BY_ID["follow-01"]
    grader = FakeGrader(verdict((True, False)))
    grade_answer(follow_up, "In the third lease year the rent is AZD 273,712 [P1].", PASSAGE, grader)
    (_, prompt), = grader.calls
    turn, = follow_up["history"]
    assert prompt.startswith(f"Earlier question: {turn['question']}\nEarlier answer: {turn['answer']}\n\n"
                             f"Question: And in the third year?\n\nReference answer: ")


def test_a_grader_that_skips_a_key_fact_fails_loudly():
    with pytest.raises(ValueError, match="judged 1 key facts instead of 2"):
        grade_answer(NOTICE, "The lease ends early [P1].", PASSAGE, FakeGrader(verdict((True, False))))


def test_citation_exact_means_every_answer_passage_is_cited_and_the_grader_call_is_recorded():
    chunks = {f"c{n}": asdict(Chunk(id=f"c{n}", doc_id="d", start=n * 100, end=n * 100 + 100, page=1, heading="",
                                    table_header="", text=f"Passage {n}.")) for n in range(1, 4)}
    question = DEPOSIT | {"ranges": [("d", 150, 160), ("d", 350, 360)]}           # inside c1 and c3
    trace = {"answer": "It is AZD 64,500 [P1][P2].", "citations": {"P1": "c1", "P2": "c3"}, "chunks": chunks,
             "documents": {"d": "lease.pdf"}, "seconds": {}, "calls": []}
    result = grade(trace, question, FakeGrader(verdict((True, False))))
    assert result["citation_exact"] and result["correct"]
    assert [call["step"] for call in trace["calls"]] == ["grade"] and "grade" in trace["seconds"]
    trace["citations"] = {"P1": "c1", "P2": "c2"}
    assert not grade(trace, question, FakeGrader(verdict((True, False))))["citation_exact"]


def test_a_worked_out_answer_is_cited_exactly_only_by_a_query_result():
    row = Chunk(id="d-0003", doc_id="d", start=100, end=200, page=1, heading="", table_header="",
                text="| INV-2026-0001 | CL-0006 | Overdue |")             # a row of the sheet: it doesn't show the count
    query = Chunk(id=f"d{QUERY}1a2b3c4d", doc_id="d", start=0, end=1000, page=1, heading="Query on Invoices",
                  table_header="", text="SQL: SELECT count(*) FROM invoices WHERE status = 'Overdue'\n\n| 37 |")
    question = BY_ID["math-01"] | {"ranges": [("d", 0, 1000)]}               # the whole sheet
    trace = {"answer": "37 invoices are overdue [P1].", "citations": {"P1": row.id}, "documents": {"d": "ledger.xlsx"},
             "chunks": {chunk.id: asdict(chunk) for chunk in (row, query)}, "seconds": {}, "calls": []}
    assert not grade(trace, question, FakeGrader(verdict((True, False))))["citation_exact"]
    trace["citations"] = {"P1": query.id}
    assert grade(trace, question, FakeGrader(verdict((True, False))))["citation_exact"]


def test_a_selector_is_a_question_id_a_type_or_a_document():
    assert select(QUESTIONS, []) == QUESTIONS
    assert [question["id"] for question in select(QUESTIONS, ["office_lease.pdf"])] == [
        "exact-02", "paraphrase-05", "paraphrase-06", "two-04", "two-06", "table-01", "follow-01", "parts-03",
        "multi-03"]
    picked = [question["id"] for question in select(QUESTIONS, ["arabic", "two-03", "none-02"])]
    assert picked == ["two-03"] + [f"arabic-0{n}" for n in range(1, 8)] + ["none-02"]
    assert select(QUESTIONS, ["no-such-thing"]) == []


def test_flips_are_only_counted_for_questions_in_both_runs():
    previous = {"a": {"correct": True}, "b": {"correct": False}, "c": {"correct": True}, "e": {"correct": True}}
    current = {"a": {"correct": False}, "b": {"correct": True}, "c": {"correct": True}, "d": {"correct": False},
               "e": {"error": "cut off"}}
    assert flips(previous, current) == ["a: correct → wrong", "b: wrong → correct"]


def test_the_previous_run_is_the_last_one_in_the_same_mode(tmp_path):
    def summary(folder: str, mode: str | None, correct: bool) -> None:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "summary.json").write_text(json.dumps(
            ({"mode": mode} if mode else {}) | {"questions": {"q": {"correct": correct}}}))
    assert previous_run("rewrite", tmp_path) == {}
    summary("2026-12-07-154753", None, True)                  # before step 13: searched as typed
    summary("2026-12-08-100000-rewrite", "rewrite", False)
    summary("2026-12-08-110000-no-rewrite", "no-rewrite", False)
    summary("2026-12-08-120000-rewrite", "rewrite", True)
    assert previous_run("rewrite", tmp_path) == {"q": {"correct": True}}
    assert previous_run("no-rewrite", tmp_path) == {"q": {"correct": False}}
    (tmp_path / "2026-12-08-110000-no-rewrite" / "summary.json").unlink()
    assert previous_run("no-rewrite", tmp_path) == {"q": {"correct": True}}


def test_the_summary_keeps_the_answers_own_cost_and_seconds_without_the_grading():
    trace = {"golden": DEPOSIT, "diagnosis": {"stop": None},
             "grade": {"refused": False, "correct": True, "grounded": True, "citation_exact": True},
             "calls": [{"step": "write", "cost": 0.01}, {"step": "check", "cost": 0.002}, {"step": "grade", "cost": 0.5}],
             "seconds": {"rewrite": 1.0, "write": 4.0, "grade": 9.0}}
    result = summarise(trace)
    assert result["cost"] == pytest.approx(0.012) and result["seconds"] == pytest.approx(5.0)
    assert result["steps"] is None
    assert summarise(trace | {"agent": {"steps": 3, "stop": "it answered"}})["steps"] == 3


def test_check_judge_counts_agreement_and_lists_each_disagreement(tmp_path):
    # The shape of the file sent to the labeller, with the labeller's grades added.
    labels = [{"id": "paraphrase-05", "question": DEPOSIT["question"], "reference": DEPOSIT["reference"],
               "key_facts": DEPOSIT["key_facts"], "answer": "The deposit is AZD 64,500 [P1].", "passages": PASSAGE,
               "correct": True, "grounded": True, "note": ""},
              {"id": "paraphrase-06", "question": NOTICE["question"], "reference": NOTICE["reference"],
               "key_facts": NOTICE["key_facts"], "answer": "It may end on 31 December 2029 [P1].", "passages": PASSAGE,
               "correct": False, "grounded": False, "note": "leaves out the notice; P1 is the deposit"}]
    path = tmp_path / "answer_grades.json"
    path.write_text(json.dumps(labels))
    # check_judge reads the key facts from questions.json, so the fake finds every one of them.
    all_found = [(True, False)] * len(BY_ID["paraphrase-06"]["key_facts"])
    grader = FakeGrader(verdict((True, False)), verdict(*all_found, grounded=False))
    agreed, disagreements = check_judge(path, grader)
    assert agreed == {"correct": [True, False], "grounded": [True, True]}
    assert disagreements == ["paraphrase-06 correct: you said False, the grader True\n"
                             "    you: leaves out the notice; P1 is the deposit\n    grader: because"]


live = pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY in .env")


@live
def test_live_the_grader_passes_a_right_answer_and_fails_a_wrong_one():
    right = grade_answer(DEPOSIT, "On signing, the Tenant pays a security deposit of AZD 64,500 [P1].", PASSAGE)
    assert right["correct"] and right["grounded"]
    wrong = grade_answer(DEPOSIT, "On signing, the Tenant pays a security deposit of AZD 46,500 [P1].", PASSAGE)
    assert not wrong["correct"]
