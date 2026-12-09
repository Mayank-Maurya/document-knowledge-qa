import csv
import json

import pytest

from eval.bench import (COLUMNS, a_is_first, check_hand, cited_files, grade, right_file, sign_test, split,
                        strip_markers)

QUESTIONS = [
    {"id": "q1", "type": "exact", "question": "How much is the deposit?", "reference": "AZD 64,500.",
     "key_facts": ["AZD 64,500"], "files": ["lease.pdf"]},
    {"id": "q2", "type": "two_files", "question": "Who signed the lease, and who replaces her?",
     "reference": "Priya Raman; Ahmed Karimi.", "key_facts": ["Priya Raman", "Ahmed Karimi"],
     "files": ["lease.pdf", "minutes.docx"]},
    {"id": "q3", "type": "not_found", "question": "What is the royalty rate?", "reference": "The documents don't say.",
     "key_facts": [], "files": []},
]
OURS = {"system": "ours", "questions_file": "q.json", "results": [
    {"id": "q1", "answer": "The deposit is AZD 64,500 [P1].", "cited_files": ["lease.pdf"], "seconds": 9.0, "cost": 0.02},
    {"id": "q2", "answer": "Priya Raman signed it [P1]. Ahmed Karimi replaces her [P2][P3].",
     "cited_files": ["lease.pdf", "minutes.docx"], "seconds": 15.0, "cost": 0.03},
    {"id": "q3", "answer": "The documents don't say.", "cited_files": [], "seconds": 5.0, "cost": 0.01}]}
OTHER = {"system": "other app", "questions_file": "q.json", "results": [
    {"id": "q1", "answer": "The deposit is AZD 64,500. [[1]][[11]]", "cited_files": ["lease.pdf", "nda.md"],
     "seconds": 20.0, "cost": None},
    {"id": "q2", "answer": "", "cited_files": [], "seconds": 200.0, "cost": None, "error": "took too long"},
    {"id": "q3", "answer": "The royalty rate is 5% [1].", "cited_files": ["nda.md"], "seconds": 18.0, "cost": None}]}


class FakeJudge:
    """Stands in for the judge model: finds a key fact when the answer states it, and a refusal when the answer says
    the documents don't say. Keeps every prompt it was sent."""

    def __init__(self):
        self.prompts = []

    def __call__(self, model: str, messages: list[dict], max_tokens: int) -> str:
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        answer = prompt.split("Answer to grade:\n")[-1].split("Answer to judge:\n")[-1].split("\n\nPassages")[0]
        if "Key facts:" not in prompt:
            return json.dumps({"refused": "don't say" in answer, "reason": "judged"})
        facts = prompt.split("Key facts:\n")[1].split("\n\nAnswer to grade")[0].splitlines()
        return json.dumps({"facts": [{"fact": fact, "found": fact.split(". ", 1)[1] in answer, "contradicted": False}
                                     for fact in facts], "grounded": True, "reason": "judged"})


def test_cited_files_are_the_documents_of_the_cited_passages_and_queries_once_each():
    trace = {"documents": {"d1": "lease.pdf", "d2": "ledger.xlsx", "d3": "nda.md"},
             "chunks": {"d1-0": {"doc_id": "d1"}, "d1-4": {"doc_id": "d1"}, "d2-sql-ab12": {"doc_id": "d2"},
                        "d3-1": {"doc_id": "d3"}},          # shown to the writer, not cited
             "citations": {"P1": "d1-4", "P2": "d2-sql-ab12", "P3": "d1-0"}}
    assert cited_files(trace) == ["lease.pdf", "ledger.xlsx"]


@pytest.mark.parametrize("answer, stripped", [
    ("The deposit is AZD 64,500 [P1]. It is paid on signing [P1][P3].",
     "The deposit is AZD 64,500. It is paid on signing."),                              # ours
    ("The deposit is AZD 64,500. [[1]][[11]] It is paid on signing [[2, 11]].",
     "The deposit is AZD 64,500. It is paid on signing."),                              # the other app's own markers
    ("The deposit is AZD 64,500 [1]. It is paid on signing [2, 3] or later [2-4].",
     "The deposit is AZD 64,500. It is paid on signing or later."),                     # the other app, renumbered
    ("See [the lease](https://example.com) [draft].", "See [the lease](https://example.com) [draft]."),
])
def test_strip_markers_takes_out_every_citation_style_and_nothing_else(answer, stripped):
    assert strip_markers(answer) == stripped


def test_right_file_needs_every_file_that_holds_the_answer_among_those_cited():
    assert right_file(QUESTIONS[1], ["minutes.docx", "lease.pdf", "nda.md"]) is True     # an extra file is fine
    assert right_file(QUESTIONS[1], ["lease.pdf"]) is False
    assert right_file(QUESTIONS[0], []) is False
    assert right_file(QUESTIONS[2], ["nda.md"]) is None                                  # no file answers it
    # The eval set names its answers' documents instead of "files".
    assert right_file({"type": "exact", "answers": [{"document": "nda.md", "quote": "x"}]}, ["nda.md"]) is True


def test_a_and_b_are_a_seeded_coin_flip_per_question():
    ids = [f"q{number}" for number in range(40)]
    flips = [a_is_first(question_id) for question_id in ids]
    assert flips == [a_is_first(question_id) for question_id in ids]          # the same on every run
    assert 10 < sum(flips) < 30                                               # each app is A about half the time
    assert flips != [a_is_first(question_id, seed=7) for question_id in ids]  # the seed decides


def test_grade_judges_each_answer_blind_and_writes_the_sheet_and_its_key(tmp_path):
    (tmp_path / "q.json").write_text(json.dumps(QUESTIONS))
    (tmp_path / "ours.json").write_text(json.dumps(OURS))
    (tmp_path / "other.json").write_text(json.dumps(OTHER))
    judge = FakeJudge()
    folder = grade(tmp_path / "q.json", [tmp_path / "ours.json", tmp_path / "other.json"], judge)

    # Five answers judged: the other app's failed run is wrong without asking. The judge saw no marker, no app's name,
    # and no cited file or passage.
    assert len(judge.prompts) == 5
    assert not any(text in prompt for prompt in judge.prompts
                   for text in ("[P", "[[", "[1]", "ours", "other app", "lease.pdf", "nda.md", "Passages it cites"))
    grades = json.loads((folder / "grades.json").read_text())["systems"]
    assert {question_id: grade["correct"] for question_id, grade in grades["ours"].items()} == {
        "q1": True, "q2": True, "q3": True}
    assert {question_id: grade["correct"] for question_id, grade in grades["other app"].items()} == {
        "q1": True, "q2": False, "q3": False}
    assert [grades["other app"][question_id]["right_file"] for question_id in ("q1", "q2", "q3")] == [True, False, None]

    key = json.loads((folder / "key.json").read_text())["questions"]
    with (folder / "hand_grades.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == COLUMNS
    for row in rows:
        assert key[row["id"]] == ({"A": "ours", "B": "other app"} if a_is_first(row["id"])
                                  else {"A": "other app", "B": "ours"})
        by_system = {key[row["id"]][label]: (row[f"answer {label}"], row[f"files {label}"]) for label in "AB"}
        ours = next(result for result in OURS["results"] if result["id"] == row["id"])
        assert by_system["ours"] == (strip_markers(ours["answer"]), ", ".join(ours["cited_files"]))
        assert "[" not in row["answer A"] + row["answer B"]
        assert row["correct A"] == row["correct B"] == ""


def test_check_hand_counts_agreement_with_the_judge_and_names_the_app_on_each_disagreement(tmp_path):
    (tmp_path / "q.json").write_text(json.dumps(QUESTIONS))
    (tmp_path / "ours.json").write_text(json.dumps(OURS))
    (tmp_path / "other.json").write_text(json.dumps(OTHER))
    folder = grade(tmp_path / "q.json", [tmp_path / "ours.json", tmp_path / "other.json"], FakeJudge())
    key = json.loads((folder / "key.json").read_text())["questions"]
    # The hand grades: right on every answer but the other app's q1, which the judge passed; q3's left blank.
    mine = {("ours", "q1"): "y", ("ours", "q2"): "Y", ("other app", "q1"): "n", ("other app", "q2"): "no"}
    with (folder / "hand_grades.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for label in "AB":
            row[f"correct {label}"] = mine.get((key[row["id"]][label], row["id"]), "")
        row["note"] = "it misreads the deposit" if row["id"] == "q1" else ""
    with (folder / "hand_grades.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    agreed, disagreements = check_hand(folder)
    assert sorted(agreed) == [False, True, True, True]
    label = "A" if key["q1"]["A"] == "other app" else "B"
    assert disagreements == [f"q1 {label} (other app): you said wrong, the judge right\n"
                             "    you: it misreads the deposit\n    judge: judged"]

    # Grading again keeps the sheet with your grades in it.
    grade(tmp_path / "q.json", [tmp_path / "ours.json", tmp_path / "other.json"], FakeJudge())
    assert check_hand(folder) == (agreed, disagreements)


@pytest.mark.parametrize("wins, losses, p", [
    (6, 4, 772 / 1024),         # a coin flip
    (9, 1, 22 / 1024),          # not one
    (3, 0, 0.25),
    (5, 5, 1.0),
    (0, 0, 1.0),                # no question only one app got right
])
def test_sign_test_is_the_exact_two_sided_binomial(wins, losses, p):
    assert sign_test(wins, losses) == pytest.approx(p)
    assert sign_test(losses, wins) == pytest.approx(p)


def test_split_sorts_each_question_by_which_app_got_it_right_and_leaves_out_ungraded_ones():
    first = {"a": {"correct": True}, "b": {"correct": True}, "c": {"correct": False}, "d": {"correct": False},
             "e": {"correct": None}}
    second = {"a": {"correct": True}, "b": {"correct": False}, "c": {"correct": True}, "d": {"correct": False},
              "e": {"correct": True}}
    assert split(first, second) == (["b"], ["c"], ["a"], ["d"])


def test_the_report_scores_each_app_shows_the_split_and_walks_our_wrong_answers_through_their_traces(tmp_path):
    ours = json.loads(json.dumps(OURS))
    ours["results"][2]["answer"] = "The royalty rate is 5% [P1]."         # q3: no document says, and it answered
    other = json.loads(json.dumps(OTHER))
    other["results"][2]["answer"] = "The documents don't say what the royalty rate is."
    (tmp_path / "q.json").write_text(json.dumps(QUESTIONS))
    (tmp_path / "ours.json").write_text(json.dumps(ours))
    (tmp_path / "other.json").write_text(json.dumps(other))
    # q3's trace, as the runner saves it: the question with its answer ranges (none), and the answer.
    (tmp_path / "ours-traces").mkdir()
    (tmp_path / "ours-traces" / "q3.json").write_text(json.dumps(
        {"answer": ours["results"][2]["answer"], "chunks": {}, "golden": QUESTIONS[2] | {"ranges": []}}))
    folder = grade(tmp_path / "q.json", [tmp_path / "ours.json", tmp_path / "other.json"], FakeJudge())
    report = (folder / "report.md").read_text()

    # ours: seconds 9, 15, 5 and costs 0.02, 0.03, 0.01; q1 and q2 right and citing every file, q3 wrong.
    assert "| ours | **all** | 3 | 67% (2/3) | 100% (2/2) | 0% (0/1) | 9.0 | 15.0 | $0.0200 |" in report
    assert "| ours | exact | 1 | 100% (1/1) | 100% (1/1) | — | 9.0 | 9.0 | $0.0200 |" in report
    # The other app reports no cost; its q2 run failed.
    assert "| other app | **all** | 3 | 67% (2/3) | 50% (1/2) | 100% (1/1) | 20.0 | 200.0 | not measured |" in report
    assert "| 1 | 1 | 1 | 0 |" in report                     # only ours: q2, only the other app: q3, both: q1
    assert "Only ours: q2. Only other app: q3. Neither: none." in report
    assert "p = 1.000" in report
    assert ("- **q3** (not_found; other app right): step 1, the writer should have refused (8): "
            "no document answers it, but the writer answered") in report
    assert "## Why other app got these wrong" not in report      # it has no traces
