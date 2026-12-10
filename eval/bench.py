"""Step 23: a head-to-head eval against the other app, on a question set the app was never tuned on.

    python -m eval.bench run QUESTIONS DOCUMENTS RESULTS    # our system at its best, on any question set and folder
    python -m eval.bench run ... --model anthropic/claude-haiku-5.5   # the same, with another model writing
    python -m eval.bench grade QUESTIONS RESULTS RESULTS    # judge both apps' answers blind
    python -m eval.bench check-hand FOLDER                  # your hand grades against the judge's

A results file is plain JSON, the same for both apps, so the other app's runner writes it too:
{"system": ..., "questions_file": ..., "results": [{"id", "answer", "cited_files", "seconds", "cost"}, ...]}
A question whose run failed has "error", an empty answer and no cost. Run again to answer only those: the answers
already there are kept.

Grading is blind. Both answers lose their citation markers ([P1] gives us away, [[1]] the other app), and the judge
(the grader of step 12) sees only the question, its reference and key facts, and the answer. A not-found question is
correct when the answer says the documents don't give it. Code decides the right file: the answer cites every file in
the question's "files". grade writes, beside the first results file, the judge's grades (grades.json), a sheet to
grade by hand in which each question's answers are A and B in a seeded random order (hand_grades.csv), and the key to
which app is A (key.json). Fill in "correct A" and "correct B" with y or n, then run check-hand.

grade also writes report.md: each app's scores overall and per question type, the question-by-question split with its
sign test, and, for an app with traces (ours), the step that failed on each question it got wrong (step 11's
diagnosis).
"""
import csv
import json
import math
import random
import re
import sys
import time
from datetime import date
from pathlib import Path
from statistics import mean, median

import httpx

from answer import agent, citations
from answer.ask import build_search
from answer.model import Model, call_model, usage
from answer.tables import Tables
from chunking.chunker import chunk_document
from eval.answer_score import JUDGE_MODEL, MAX_GRADE_TOKENS, grade_answer
from eval.diagnose import diagnose
from eval.score import document_paths, load_documents, load_questions
from eval.trace import run_agent, save

OURS = "ours"
SEED = 23                 # the A/B coin flips: fixed, so the sheet and its key come out the same on every run
NOT_FOUND = {"not_found", "unanswerable"}       # question types no document answers
# A citation marker in either app's style: ours [P1], the other app's [[1]], [[2, 11]], [1] or [2-4]. Not a Markdown
# link's text, [1](...).
MARKER = re.compile(r"[ \t]*\[{1,2}P?\d+(?:\s*[,;\u2013\u2014-]\s*P?\d+)*\]{1,2}(?!\()")
SHEET, KEY, GRADES, REPORT = "hand_grades.csv", "key.json", "grades.json", "report.md"
COLUMNS = ["id", "question", "reference", "key facts", "answer A", "files A", "answer B", "files B",
           "correct A", "correct B", "note"]
YES, NO = {"y", "yes", "1", "true"}, {"n", "no", "0", "false"}

# Step 12's grader rules for correct, without grounded: the judge sees no passages.
BLIND_RULES = """You grade an answer to a question about a set of documents.

You get the question, a reference answer, the key facts a correct answer must contain, and the answer to grade.

1. For each key fact, in the order given: "found" is true if the answer states it, in any wording or number format. "contradicted" is true if the answer says something that conflicts with it, such as a different amount, date or party.
2. Extra correct detail is fine.

Reply with JSON only, in this shape:
{"facts": [{"fact": "the key fact", "found": true or false, "contradicted": true or false}], "reason": "one short sentence"}"""
REFUSAL_RULES = """You judge an answer to a question about a set of documents. The documents don't answer this question.

"refused" is true if the answer says the documents don't give what was asked, or declines to answer; related facts alongside are fine. It is false if the answer gives an answer to the question as fact.

Reply with JSON only, in this shape:
{"refused": true or false, "reason": "one short sentence"}"""


def traces_folder(results: Path) -> Path:
    """Where a run keeps each answer's trace (step 11): beside its results file, as <name>-traces/."""
    return results.with_name(f"{results.stem}-traces")


def cited_files(trace: dict) -> list[str]:
    """The files an answer cites: each cited passage's document, a query result's included."""
    return sorted({trace["documents"][trace["chunks"][chunk_id]["doc_id"]] for chunk_id in trace["citations"].values()})


def run(questions_path: Path, folder: Path, out: Path, model: str | None = None) -> None:
    """Answer every question with the agent and the tables tool (Stage F's best setting), on the folder's files
    parsed, chunked and indexed the way the eval documents are. Results are saved after every question. model, if
    given, writes the answers and runs the agent instead of WRITER_MODEL; the checker stays as it is."""
    if model:       # the agent, and its retry of an answer with wrong markers, ask for WRITER_MODEL by name
        agent.WRITER_MODEL = citations.WRITER_MODEL = model
    documents = load_documents(folder)
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    by_id = {chunk.id: chunk for chunk in chunks}
    search, tables = build_search(chunks), Tables(document_paths(folder), documents)
    questions = load_questions(documents, questions_path)
    results = {result["id"]: result for result in json.loads(out.read_text())["results"]
               if "error" not in result} if out.exists() else {}
    for question in questions:
        if question["id"] in results:
            continue
        started = time.perf_counter()
        try:
            trace = run_agent(question["question"], search, documents, by_id, golden=question,
                              history=question.get("history", []), tables=tables)
        except (RuntimeError, ValueError, httpx.HTTPError) as error:
            if str(error).startswith("OpenRouter said 402"):     # out of credit: stop, the answers so far are saved
                raise
            result = {"id": question["id"], "answer": "", "cited_files": [],
                      "seconds": time.perf_counter() - started, "cost": None, "error": str(error)}
        else:
            save(trace, traces_folder(out) / f"{question['id']}.json")
            result = {"id": question["id"], "answer": trace["answer"], "cited_files": cited_files(trace),
                      "seconds": time.perf_counter() - started, "cost": sum(call["cost"] for call in trace["calls"])}
        results[question["id"]] = result
        save({"system": f"{OURS} ({model.split('/')[-1]})" if model else OURS, "questions_file": str(questions_path),
              "results": [results[each["id"]] for each in questions if each["id"] in results]}, out)
        print(f"{question['id']:<15}{result['seconds']:>6.1f} s  ${result['cost'] or 0:.4f}  "
              f"{result.get('error') or ', '.join(result['cited_files']) or 'cites nothing'}")


def strip_markers(text: str) -> str:
    """The answer without its citation markers, so their style doesn't give the app away."""
    return MARKER.sub("", text).strip()


def files_of(question: dict) -> list[str]:
    """The files that hold the answer: the question's "files", or the eval set's answer documents."""
    return question.get("files") or sorted({answer["document"] for answer in question.get("answers", [])})


def not_found(question: dict) -> bool:
    return question["type"] in NOT_FOUND or not files_of(question)


def right_file(question: dict, cited: list[str]) -> bool | None:
    """Does the answer cite every file that holds the answer? None for a question no file answers."""
    return None if not_found(question) else set(files_of(question)) <= set(cited)


def a_is_first(question_id: str, seed: int = SEED) -> bool:
    """Is the first results file's answer shown as A for this question? A coin flip seeded by the question's id, so
    it doesn't depend on the order of the questions."""
    return random.Random(f"{seed}:{question_id}").random() < 0.5


def judge(question: dict, answer: str, model: Model = call_model) -> dict:
    """{"correct", "reason"} for one answer without its markers. correct is None when the judge's reply couldn't be
    read: that answer is left out of the scores."""
    if not answer:
        return {"correct": False, "reason": "no answer: the run failed"}
    try:
        if not_found(question):
            earlier = "".join(f"Earlier question: {turn['question']}\nEarlier answer: {turn['answer']}\n\n"
                              for turn in question.get("history", []))
            reference = f"Reference answer: {question['reference']}\n\n" if question.get("reference") else ""
            prompt = f"{earlier}Question: {question['question']}\n\n{reference}Answer to judge:\n{answer}"
            reply = model(JUDGE_MODEL, [{"role": "system", "content": REFUSAL_RULES},
                                        {"role": "user", "content": prompt}], MAX_GRADE_TOKENS)
            verdict, _ = json.JSONDecoder().raw_decode(reply, reply.index("{"))
            return {"correct": verdict["refused"] is True, "reason": verdict["reason"]}
        # grade_answer takes a question with "answers" as answerable.
        result = grade_answer(question | {"answers": files_of(question)}, answer, None, model, BLIND_RULES)
        return {"correct": result["correct"], "reason": result["reason"]}
    except (RuntimeError, ValueError, KeyError, httpx.HTTPError) as error:
        if str(error).startswith("OpenRouter said 402"):
            raise
        return {"correct": None, "reason": f"not graded: {error}"}


def grade(questions_path: Path, results_paths: list[Path], model: Model = call_model) -> Path:
    """Judge both apps' answers blind, and write the grades, the hand-grading sheet and its key beside the first
    results file. Returns that folder. A sheet already there is kept, as it may hold your grades."""
    questions = json.loads(questions_path.read_text())
    runs = [json.loads(path.read_text()) for path in results_paths]
    systems = [run["system"] for run in runs]
    if systems[0] == systems[1]:
        sys.exit(f"Both results files are from {systems[0]}")
    answers = [{result["id"]: result for result in run["results"]} for run in runs]
    missing = [f"{system} {question['id']}" for system, by_id in zip(systems, answers) for question in questions
               if question["id"] not in by_id]
    if missing:
        sys.exit(f"No answer from {', '.join(missing)}: run it again first.")

    grades, key, rows = {system: {} for system in systems}, {}, []
    for question in questions:
        shown = {}
        for system, by_id in zip(systems, answers):
            result = by_id[question["id"]]
            text = strip_markers(result["answer"])
            grades[system][question["id"]] = judge(question, text, model) | {
                "type": question["type"], "not_found": not_found(question),
                "right_file": right_file(question, result["cited_files"]),
                "seconds": result["seconds"], "cost": result["cost"]}
            shown[system] = [text, ", ".join(result["cited_files"])]
        a, b = systems if a_is_first(question["id"]) else systems[::-1]
        key[question["id"]] = {"A": a, "B": b}
        rows.append([question["id"], question["question"], question.get("reference", ""),
                     "; ".join(question.get("key_facts", [])), *shown[a], *shown[b], "", "", ""])

    folder = results_paths[0].parent
    save({"seed": SEED, "questions": key}, folder / KEY)
    save({"judge": JUDGE_MODEL, "questions_file": str(questions_path), "systems": grades}, folder / GRADES)
    if (folder / SHEET).exists():
        print(f"Kept {folder / SHEET}, which may hold your grades: delete it for a new one.")
    else:
        with (folder / SHEET).open("w", newline="") as file:
            csv.writer(file).writerows([COLUMNS, *rows])
    (folder / REPORT).write_text(report(questions_path, questions, grades, results_paths))
    return folder


def percent(values: list) -> str:
    """"80% (8/10)": how many are true, of those that apply (None doesn't), or "—" when none apply."""
    values = [value for value in values if value is not None]
    return f"{sum(values) / len(values):.0%} ({sum(values)}/{len(values)})" if values else "—"


def p90(values: list[float]) -> float:
    """The 90th percentile by nearest rank: the value 90% of the values are at or under."""
    return sorted(values)[math.ceil(0.9 * len(values)) - 1]


def scores(grades: list[dict]) -> list[str]:
    """A score table's cells for some answers: how many, correct, right file, not found, seconds, cost."""
    seconds, costs = [grade["seconds"] for grade in grades], [grade["cost"] for grade in grades if grade["cost"] is not None]
    return [str(len(grades)), percent([grade["correct"] for grade in grades]),
            percent([grade["right_file"] for grade in grades]),
            percent([grade["correct"] for grade in grades if grade["not_found"]]),
            f"{median(seconds):.1f}", f"{p90(seconds):.1f}", f"${mean(costs):.4f}" if costs else "not measured"]


def split(first: dict[str, dict], second: dict[str, dict]) -> tuple[list[str], list[str], list[str], list[str]]:
    """The questions only the first app got right, only the second, both, and neither. A question the judge couldn't
    grade for either app is left out."""
    only_first, only_second, both, neither = [], [], [], []
    for question_id, grade in first.items():
        mine, theirs = grade["correct"], second[question_id]["correct"]
        if mine is not None and theirs is not None:
            (both if mine and theirs else only_first if mine else only_second if theirs else neither).append(question_id)
    return only_first, only_second, both, neither


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test: the chance of a split at least this uneven if, on each question only one app got
    right, either app were as likely to be that one. Questions both or neither got right say nothing."""
    n = wins + losses
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n)


def cause(path: Path, grade: dict) -> str:
    """The step that failed on a wrong answer, walked through its trace (step 11), in one line."""
    if not path.exists():
        return "no trace: the run failed"
    trace = json.loads(path.read_text())
    question = trace["golden"]
    if "answers" not in question and not not_found(question):
        return "no answer passages in the questions file to walk the trace against"
    diagnosis = diagnose(trace, {"answers": [], **question}, {"correct": False, "grounded": None, "reason": grade["reason"]})
    return f"step {diagnosis['stop']}, {diagnosis['cause']}: {diagnosis['steps'][-1]['note']}"


def report(questions_path: Path, questions: list[dict], grades: dict[str, dict], results_paths: list[Path]) -> str:
    """The report in Markdown: the score table, the split and its sign test, and why each wrong answer of an app with
    traces went wrong."""
    first, second = grades
    types = list(dict.fromkeys(question["type"] for question in questions))
    lines = [f"# {first} against {second}", "",
             f"{len(questions)} questions from {questions_path}, graded blind by {JUDGE_MODEL} on {date.today()}. "
             f"Answers: {', '.join(f'{path} ({system})' for system, path in zip(grades, results_paths))}.", "",
             "Correct is the judge's; right file means the answer cites every file that holds the answer; not found is "
             "correct on the questions no document answers. Seconds are each answer's, end to end.", "",
             "| App | Questions | n | Correct | Right file | Not found | Median s | 90th pct s | Average cost |",
             "|---|---|---|---|---|---|---|---|---|"]
    for system in grades:
        for kind in types + ["all"]:
            rows = [grades[system][question["id"]] for question in questions if kind in ("all", question["type"])]
            lines.append("| " + " | ".join([system, "**all**" if kind == "all" else kind, *scores(rows)]) + " |")

    only_first, only_second, both, neither = split(grades[first], grades[second])
    graded = len(only_first) + len(only_second) + len(both) + len(neither)
    lines += ["", "## Question by question", "",
              f"| Only {first} right | Only {second} right | Both right | Neither |", "|---|---|---|---|",
              f"| {len(only_first)} | {len(only_second)} | {len(both)} | {len(neither)} |", "",
              f"Only {first}: {', '.join(only_first) or 'none'}. Only {second}: {', '.join(only_second) or 'none'}. "
              f"Neither: {', '.join(neither) or 'none'}.", "",
              f"Sign test on the {len(only_first) + len(only_second)} questions only one app got right: "
              f"p = {sign_test(len(only_first), len(only_second)):.3f} (exact, two-sided). Under 0.05, a split this "
              "uneven is unlikely to be chance."]
    if graded < len(questions):
        lines.append(f"{len(questions) - graded} questions are left out: the judge couldn't grade an answer.")

    for system, path in zip(grades, results_paths):
        if not traces_folder(path).exists():
            continue
        other = second if system == first else first
        wrong = [question for question in questions if grades[system][question["id"]]["correct"] is False]
        lines += ["", f"## Why {system} got these wrong", ""]
        lines += [f"- **{question['id']}** ({question['type']}; {other} "
                  f"{ {True: 'right', False: 'wrong', None: 'ungraded'}[grades[other][question['id']]['correct']]}): "
                  + cause(traces_folder(path) / f"{question['id']}.json", grades[system][question["id"]])
                  for question in wrong] or ["None."]
    return "\n".join(lines) + "\n"


def check_hand(folder: Path) -> tuple[list[bool], list[str]]:
    """Your grades in the sheet against the judge's, on every answer you graded and the judge could: whether you
    agree on each, and each disagreement with the app named. Prints both."""
    key = json.loads((folder / KEY).read_text())["questions"]
    grades = json.loads((folder / GRADES).read_text())["systems"]
    agreed, disagreements = [], []
    with (folder / SHEET).open(newline="") as file:
        for row in csv.DictReader(file):
            for label in "AB":
                mark = row[f"correct {label}"].strip().lower()
                if not mark:
                    continue
                if mark not in YES | NO:
                    sys.exit(f"{row['id']} correct {label}: write y or n, not {mark!r}")
                system = key[row["id"]][label]
                judged = grades[system][row["id"]]
                if judged["correct"] is None:
                    continue
                agreed.append((mark in YES) == judged["correct"])
                if not agreed[-1]:
                    disagreements.append(f"{row['id']} {label} ({system}): you said {'right' if mark in YES else 'wrong'}, "
                                         f"the judge {'right' if judged['correct'] else 'wrong'}\n"
                                         f"    you: {row['note']}\n    judge: {judged['reason']}")
    if agreed:
        print(f"The judge agrees with you on {sum(agreed)} of {len(agreed)} answers ({sum(agreed) / len(agreed):.0%})")
    else:
        print(f"No hand grades yet: fill in correct A and correct B in {folder / SHEET} with y or n.")
    print("\n".join(disagreements))
    return agreed, disagreements


if __name__ == "__main__":
    model = sys.argv.pop(sys.argv.index("--model") + 1) if "--model" in sys.argv[:-1] else None
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    arguments = [Path(arg) for arg in sys.argv[2:] if arg != "--model"]
    if command == "run" and len(arguments) == 3:
        run(*arguments, model)
    elif command == "grade" and len(arguments) == 3:
        folder = grade(arguments[0], arguments[1:])
        print(f"Saved to {folder}: {REPORT}, {GRADES}, {SHEET}, {KEY}\n{usage['calls']} judge calls, ${usage['cost']:.4f}")
    elif command == "check-hand" and len(arguments) == 1:
        check_hand(arguments[0])
    else:
        sys.exit(__doc__)
