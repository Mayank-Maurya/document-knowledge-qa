"""Step 23: a head-to-head eval against the other app, on a question set the app was never tuned on.

    python -m eval.bench run QUESTIONS DOCUMENTS RESULTS    # our system at its best, on any question set and folder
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
"""
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

import httpx

from answer.ask import build_search
from answer.model import Model, call_model, usage
from answer.tables import Tables
from chunking.chunker import chunk_document
from eval.answer_score import JUDGE_MODEL, MAX_GRADE_TOKENS, grade_answer
from eval.score import document_paths, load_documents, load_questions
from eval.trace import run_agent, save

OURS = "ours"
SEED = 23                 # the A/B coin flips: fixed, so the sheet and its key come out the same on every run
NOT_FOUND = {"not_found", "unanswerable"}       # question types no document answers
# A citation marker in either app's style: ours [P1], the other app's [[1]], [[2, 11]], [1] or [2-4]. Not a Markdown
# link's text, [1](...).
MARKER = re.compile(r"[ \t]*\[{1,2}P?\d+(?:\s*[,;\u2013\u2014-]\s*P?\d+)*\]{1,2}(?!\()")
SHEET, KEY, GRADES = "hand_grades.csv", "key.json", "grades.json"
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


def run(questions_path: Path, folder: Path, out: Path) -> None:
    """Answer every question with the agent and the tables tool (Stage F's best setting), on the folder's files
    parsed, chunked and indexed the way the eval documents are. Results are saved after every question."""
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
        save({"system": OURS, "questions_file": str(questions_path),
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
    return folder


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
    command, arguments = sys.argv[1] if len(sys.argv) > 1 else "", [Path(arg) for arg in sys.argv[2:]]
    if command == "run" and len(arguments) == 3:
        run(*arguments)
    elif command == "grade" and len(arguments) == 3:
        folder = grade(arguments[0], arguments[1:])
        print(f"Saved to {folder}: {GRADES}, {SHEET}, {KEY}\n{usage['calls']} judge calls, ${usage['cost']:.4f}")
    elif command == "check-hand" and len(arguments) == 1:
        check_hand(arguments[0])
    else:
        sys.exit(__doc__)
