"""Step 23: a head-to-head eval against the other app, on a question set the app was never tuned on.

    python -m eval.bench run QUESTIONS DOCUMENTS RESULTS    # our system at its best, on any question set and folder

A results file is plain JSON, the same for both apps, so the other app's runner writes it too:
{"system": ..., "questions_file": ..., "results": [{"id", "answer", "cited_files", "seconds", "cost"}, ...]}
A question whose run failed has "error", an empty answer and no cost. Run again to answer only those: the answers
already there are kept.
"""
import json
import sys
import time
from pathlib import Path

import httpx

from answer.ask import build_search
from answer.tables import Tables
from chunking.chunker import chunk_document
from eval.score import document_paths, load_documents, load_questions
from eval.trace import run_agent, save

OURS = "ours"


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


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 5:
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        sys.exit(__doc__)
