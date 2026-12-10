"""Step 16 experiment: 10 made-up leases × 10 questions (eval/make_leases.py), answered three ways.

    python -m eval.per_document_experiments OUT.json 1 2 3        # the three ways, with Haiku 5.5
    python -m eval.per_document_experiments OUT.json 2-sonnet     # way 2 with Sonnet 5.5; adds to OUT.json

1. One call per question, with the whole document.
2. One call per document, with the whole document and all 10 questions: answer_document's short path.
3. One call per question, with the passages found inside the document: answer_document's long path. The threshold is
   lowered to 0 for this way only, so every lease takes it; lease 10 is over the real threshold and takes it anyway.

The leases are put in the store first, chunked and embedded once like an indexed file, and skipped while their text
stays the same. Every answer is checked the same way (answer/per_document.py): the judge is Haiku 5.5 in every way.
Then each cell is graded against the answer key in code: exact for yes/no and choices, the same date or amount however
it is written, and the key word for the two text questions, so no model grades. Scores are per question, because an
average hides a broken column. Ways already in OUT.json are kept, so ways can be run one at a time.
"""
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import answer.per_document as per_document
from answer.model import WRITER_MODEL, call_model, usage
from answer.per_document import NOT_ANSWERED, answer_document, answer_from
from chunking.chunker import chunk_document
from eval.make_leases import QUESTIONS, leases
from search.vector import Embedder
from shapes import Document
from store.db import find
from store.index import add

WAYS = {"1": "one call per question, whole document", "2": "one call per document, whole document",
        "3": "one call per question, passages found in the document",
        "2-sonnet": "one call per document, whole document (Sonnet 5.5)"}
DATE_FORMATS = ("%d %B %Y", "%B %d, %Y", "%Y-%m-%d", "%d/%m/%Y")


def as_date(text: str) -> datetime | None:
    for date_format in DATE_FORMATS:
        try:
            return datetime.strptime(text.strip().rstrip("."), date_format)
        except ValueError:
            pass
    return None


def as_amount(text: str) -> float | None:
    match = re.search(r"\d[\d,]*(?:\.\d+)?", text)
    return float(match.group().replace(",", "")) if match else None


def grade(value: str | None, status: str, expected: str, kind: str) -> str:
    """right, or how it went wrong: invented (a value where the key has none), missed (no value where it has one),
    needs review (a value the check refused), wrong value, or failed (the call raised)."""
    if status == "failed":
        return "failed"
    if expected in NOT_ANSWERED:
        return "right" if status == expected else "invented" if status == "answered" else "wrong non-answer"
    if status == "needs review":
        return "needs review"
    if status != "answered":
        return "missed"
    if kind == "date":
        same = as_date(value) is not None and as_date(value) == as_date(expected)
    elif kind == "amount":
        same = as_amount(value) == as_amount(expected)
    elif kind == "text":          # each word of the key, "6 month" or "office", starts a word of the answer, and a
        # number matches whole: "month" is in "months", but "3" is not in "2030"
        same = all(re.search(rf"\b{re.escape(word)}" + (r"\b" if word.isdigit() else ""), value.lower())
                   for word in expected.split())
    else:
        same = value.lower() == expected.lower()
    return "right" if same else "wrong value"


def metered(spent: dict, part: str):
    """call_model, adding each call's tokens, cost and seconds to spent[part]."""
    def call(model_name: str, messages: list[dict], max_tokens: int) -> str:
        before, started = dict(usage), time.perf_counter()
        try:
            return call_model(model_name, messages, max_tokens)
        finally:
            row = spent.setdefault(part, dict.fromkeys(("calls", "prompt_tokens", "completion_tokens", "cost", "seconds"), 0))
            row["seconds"] += time.perf_counter() - started
            for key in ("calls", "prompt_tokens", "completion_tokens", "cost"):
                row[key] += usage[key] - before[key]
    return call


def store(documents: list[Document]) -> None:
    """Put the leases in the store, as if each were an indexed file: chunked and embedded only when its text is new."""
    hashes = {document.id: hashlib.sha256(document.text.encode()).hexdigest() for document in documents}
    new = [document for document in documents if find(hashes[document.id]) != document.id]
    embedder = Embedder() if new else None
    for document in new:
        add(document, f"eval/make_leases.py: {document.name}", hashes[document.id], embedder)


def run(way: str) -> dict:
    """Every lease, the given way: each cell with its grade, the calls' tokens, cost and seconds, and the wall time."""
    spent = {}
    model, judge = metered(spent, "answer"), metered(spent, "check")
    per_document.CELL_MODEL = WRITER_MODEL if way == "2-sonnet" else per_document.JUDGE_MODEL
    per_document.LONG = 0 if way == "3" else per_document.GRID_QUESTIONS * per_document.PASSAGE_TOKENS
    cells, started = [], time.perf_counter()
    made = leases()
    store([document for document, _ in made])
    for document, expected in made:
        chunks = chunk_document(document)
        # The unit that fails together: one question in way 1, the whole document in ways 2 and 3.
        units = [[question] for question in QUESTIONS] if way == "1" else [QUESTIONS]
        for questions in units:
            try:
                if way == "3":
                    found = answer_document(document, questions, model, judge)
                else:
                    found = answer_from(document, questions, chunks, model, judge)
            except (ValueError, KeyError, TypeError, RuntimeError) as error:
                found = [{"question_id": question["id"], "status": "failed", "value": None,
                          "reason": f"{type(error).__name__}: {error}"[:300]} for question in questions]
            for question, cell in zip(questions, found):
                cell = cell if isinstance(cell, dict) else asdict(cell)
                key = expected[question["id"]]
                cells.append({"document": document.name, **cell, "expected": key,
                              "grade": grade(cell["value"], cell["status"], key, question["type"])})
        print(f"  {document.name}: {sum(c['grade'] == 'right' for c in cells if c['document'] == document.name)} of "
              f"{len(QUESTIONS)} right")
    return {"way": WAYS[way], "model": per_document.CELL_MODEL, "seconds": time.perf_counter() - started,
            "spent": spent, "cells": cells}


def report(ways: dict) -> None:
    """The summary per way, then the score per question."""
    print(f"\n{'way':<10}{'right':>7}{'invented':>10}{'wrong':>7}{'missed':>8}{'review':>8}{'failed':>8}"
          f"{'calls':>7}{'tokens in':>11}{'out':>9}{'checks':>8}{'seconds':>9}{'cost':>9}")
    for name, result in ways.items():
        grades = [cell["grade"] for cell in result["cells"]]
        answer, check = result["spent"].get("answer", {}), result["spent"].get("check", {})
        print(f"{name:<10}{grades.count('right'):>7}{grades.count('invented'):>10}"
              f"{grades.count('wrong value') + grades.count('wrong non-answer'):>7}{grades.count('missed'):>8}"
              f"{grades.count('needs review'):>8}{grades.count('failed'):>8}{answer.get('calls', 0):>7}"
              f"{answer.get('prompt_tokens', 0):>11,}{answer.get('completion_tokens', 0):>9,}{check.get('calls', 0):>8}"
              f"{result['seconds']:>9.0f}{answer.get('cost', 0) + check.get('cost', 0):>9.3f}")
    print(f"\n{'question':<16}" + "".join(f"{name:>10}" for name in ways))
    for question in QUESTIONS:
        print(f"{question['id']:<16}" + "".join(
            f"{sum(c['grade'] == 'right' for c in result['cells'] if c['question_id'] == question['id']):>7} of 10"
            for result in ways.values()))
    print("\nNot right:")
    for name, result in ways.items():
        for cell in result["cells"]:
            if cell["grade"] != "right":
                print(f"  way {name}, {cell['document']} {cell['question_id']}: {cell['grade']}, expected "
                      f"{cell['expected']!r}, got {cell['status']} {cell['value']!r} {cell.get('reason', '')[:160]}")


if __name__ == "__main__":
    out, chosen = Path(sys.argv[1]), sys.argv[2:]
    results = json.loads(out.read_text()) if out.exists() else {"date": f"{datetime.now():%Y-%m-%d}", "ways": {}}
    for way in chosen:
        print(f"way {way}: {WAYS[way]}")
        results["ways"][way] = run(way)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    report(results["ways"])
