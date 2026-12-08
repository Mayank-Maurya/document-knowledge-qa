"""Step 11: record everything that happens to one question, then explain it.

    python -m eval.trace paraphrase-05                               # an eval question, by its id (a follow-up gets its turns)
    python -m eval.trace "What is the notice period?" contract.docx  # any question, on any files you name
    python -m eval.trace show eval/runs/<file>.json                  # print a saved trace again

A trace is a plain dict, saved as JSON under eval/runs/: the question's rewrite (step 13), the hits of each stage of
every search run, the passages shown to the writer, every model call (the exact messages, the reply, seconds, tokens
and cost), the citations, the checker's verdicts and the seconds each stage took. An agent's trace (step 14) also has
each tool it ran, with the arguments and a short result. It keeps every chunk it mentions, so a saved trace can be shown on its
own. For an eval question it also keeps the question with its answer ranges, and the diagnosis.
"""
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable

from answer import agent
from answer.ask import build_search, retrieve
from answer.checker import check_answer
from answer.citations import write_cited
from answer.model import Model, ToolModel, call_model, call_with_tools, usage
from answer.tables import Tables
from answer.writer import CONTEXT_BUDGET
from chunking.chunker import chunk_document
from eval.diagnose import diagnose
from eval.explain import STAGES, show
from eval.score import load_questions, overlaps
from parsing.parser import Parser
from shapes import Answer, Chunk, Document, Verdict

EVAL = Path(__file__).parent
RUNS = EVAL / "runs"        # git ignores this folder


def record_calls(model: Model, trace: dict, step: str) -> Model:
    """The same model, but every call is added to trace["calls"]: what was sent, the reply, the seconds, and the
    tokens and cost of that one call."""
    def recorded(model_name: str, messages: list[dict], max_tokens: int, *tools: list[dict]) -> str | dict:
        before = dict(usage)          # call_model adds each call's tokens and cost to these running totals
        started = time.perf_counter()
        reply = model(model_name, messages, max_tokens, *tools)
        # A copy of the messages: the agent (step 14) goes on adding to its list after the call.
        trace["calls"].append({"step": step, "model": model_name, "messages": list(messages), "reply": reply,
                               "seconds": time.perf_counter() - started,
                               "prompt_tokens": usage["prompt_tokens"] - before["prompt_tokens"],
                               "completion_tokens": usage["completion_tokens"] - before["completion_tokens"],
                               "cost": usage["cost"] - before["cost"]})
        return reply
    return recorded


def decided_by(verdict: Verdict) -> str:
    """Which part of the checker decided: the number check (its reasons start this way, see answer/checker.py)
    or the judge model."""
    return "number check" if verdict.reason.startswith("not in the passage:") else "judge"


def run(question: str, search: Callable[..., list], by_id: dict[str, Chunk], names: dict[str, str],
        model: Model = call_model, golden: dict | None = None, history: list[dict] = (),
        rewrite_question: bool = True) -> dict:
    """Answer the question the way answer.ask does (rewrite, search, write, cite, check) and return the trace.
    golden is the eval question, with its answer ranges, when the question is one; history the turns before it.
    rewrite_question=False searches the question as typed, as before step 13."""
    trace = {"question": question, "golden": golden, "seconds": {}, "calls": [], "searches": []}
    started = time.perf_counter()
    standalone, hits = retrieve(question, search, history, record_calls(model, trace, "rewrite"), trace, rewrite_question)
    if rewrite_question:
        # The rewrite's own seconds: everything retrieve took, less the searches, which add up their own stages.
        trace["seconds"]["rewrite"] = time.perf_counter() - started - sum(trace["seconds"].values())
    trace["passages"] = {f"P{number}": hit.chunk_id for number, hit in enumerate(hits[:CONTEXT_BUDGET], start=1)}

    started = time.perf_counter()
    answer = write_cited(standalone, hits, by_id, names, record_calls(model, trace, "write"))
    trace["seconds"]["write"] = time.perf_counter() - started
    started = time.perf_counter()
    check_answer(answer, by_id, record_calls(model, trace, "check"))
    trace["seconds"]["check"] = time.perf_counter() - started
    return finish(trace, answer, by_id, names)


def run_agent(question: str, search: Callable[..., list], documents: list[Document], by_id: dict[str, Chunk],
              model: ToolModel = call_with_tools, judge: Model = call_model, golden: dict | None = None,
              history: list[dict] = (), tables: Tables | None = None) -> dict:
    """Answer the question with the agent loop (step 14) and return the trace: every model call, each tool it ran,
    each search among them, and every passage it was shown. tables adds the tables tool (step 15)."""
    trace = {"question": question, "golden": golden, "seconds": {}, "calls": [], "searches": [], "steps": []}
    # A copy: the agent adds its query results to by_id, and they mustn't reach the next question's trace or reads.
    by_id = dict(by_id)
    started = time.perf_counter()
    answer = agent.answer(question, search, documents, by_id, history, tables,
                          model=record_calls(model, trace, "agent"), judge=record_calls(judge, trace, "check"),
                          trace=trace)
    # The searches add up their own stages' seconds; the rest is the agent's: its model calls, its other tools and
    # the checker.
    trace["seconds"]["agent"] = time.perf_counter() - started - sum(trace["seconds"].values())
    return finish(trace, answer, by_id, {document.id: document.name for document in documents})


def finish(trace: dict, answer: Answer, by_id: dict[str, Chunk], names: dict[str, str]) -> dict:
    """Add the answer, its citations and verdicts, and every chunk the trace mentions, so it can be shown on its own."""
    golden = trace["golden"]
    trace["answer"], trace["citations"], trace["problems"] = answer.text, answer.citations, answer.problems
    trace["verdicts"] = [asdict(verdict) | {"decided_by": decided_by(verdict)} for verdict in answer.verdicts]
    # Every chunk the trace mentions: the search hits, every passage shown (an agent can read pages without
    # searching), and the chunks that hold the eval answer, even when no search found them.
    mentioned = {hit["chunk_id"] for search in trace["searches"] for stage in STAGES for hit in search[stage]}
    mentioned |= set(trace["passages"].values())
    if golden:
        mentioned |= {chunk.id for chunk in by_id.values() if any(overlaps(chunk, answer) for answer in golden["ranges"])}
    trace["chunks"] = {chunk_id: asdict(by_id[chunk_id]) for chunk_id in sorted(mentioned)}
    trace["documents"] = names
    return trace


def save(data: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return path


if __name__ == "__main__":
    if sys.argv[1] == "show":
        show(json.loads(Path(sys.argv[2]).read_text()))
        sys.exit()

    paths = [Path(path) for path in sys.argv[2:]] or sorted((EVAL / "documents").iterdir())
    parser = Parser(ocr_lang=["eng"])
    documents = [parser.parse(path) for path in paths]
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    by_id, names = {chunk.id: chunk for chunk in chunks}, {document.id: document.name for document in documents}
    # An eval question's id works on the eval documents only, where its answer's characters are known.
    golden = {} if sys.argv[2:] else {question["id"]: question for question in load_questions(documents)}
    question = golden.get(sys.argv[1])

    text = question["question"] if question else sys.argv[1]
    trace = run(text, build_search(chunks), by_id, names, golden=question, history=(question or {}).get("history", []))
    if question:
        trace["diagnosis"] = diagnose(trace, question)
    show(trace)
    path = save(trace, RUNS / f"{datetime.now():%Y-%m-%d-%H%M%S}-{question['id'] if question else 'question'}.json")
    print(f"\nsaved to {path}")
