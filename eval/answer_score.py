"""Step 12: score whole answers, the way eval/score.py scores search.

    python -m eval.answer_score                          # every eval question
    python -m eval.answer_score office_lease.pdf table   # only some: a question id, a type, or a document name
    python -m eval.answer_score --no-rewrite follow_up   # search each question as typed, as before step 13
    python -m eval.answer_score --agent multi_hop        # the agent loop (step 14), with the tables tool (15)
    python -m eval.answer_score check-judge [file]       # the grader against hand grades (eval/answer_grades.json)

Each question goes through the whole pipeline with a trace (step 11), and its answer gets four scores:
- correct: it states every key fact in eval/questions.json and contradicts none (the grader model decides);
- grounded: every sentence is backed by the passages it cites (the grader model decides);
- citation exact: it cites every passage that holds the answer (code decides, from the answer's characters);
- refused when it should: an unanswerable question gets exactly "The documents don't say." (code decides).
An answerable question that is refused is wrong, without asking the grader.

Each question's trace, grade and diagnosis is saved to eval/runs/<date-time>-<mode>/<id>.json (python -m eval.trace
show <file> prints one), and the scores to summary.json beside them, to compare with the next run of the same mode.
"""
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import httpx

from answer.ask import build_search
from answer.model import Model, call_model, usage
from answer.tables import Tables
from answer.writer import is_refusal
from chunking.chunker import chunk_document
from eval.diagnose import cited_chunks, chunks_of, diagnose, gold_rank, ranges_found
from eval.explain import mark
from eval.score import load_documents, load_questions
from eval.trace import RUNS, record_calls, run, run_agent, save

JUDGE_MODEL = "anthropic/claude-haiku-5.5"    # grades the answers: cheap, and its own constant so it can be swapped
MAX_GRADE_TOKENS = 3000       # Haiku 5.5 reasons before replying, and that counts too
EVAL = Path(__file__).parent
LABELS = EVAL / "answer_grades.json"          # answers graded by hand, to check the grader against

GRADER_RULES = """You grade an answer to a question about a set of documents.

You get the question, a reference answer, the key facts a correct answer must contain, the answer to grade, and the passages the answer cites. The answer ends each sentence with the markers of its passages, such as [P1].

1. For each key fact, in the order given: "found" is true if the answer states it, in any wording or number format. "contradicted" is true if the answer says something that conflicts with it, such as a different amount, date or party.
2. "grounded" is true if every sentence of the answer is backed by the passages it cites. A sentence saying what the documents don't say needs no passage.
3. Extra correct detail is fine.

Reply with JSON only, in this shape:
{"facts": [{"fact": "the key fact", "found": true or false, "contradicted": true or false}], "grounded": true or false, "reason": "one short sentence"}"""


def grade_answer(question: dict, answer: str, passages: dict[str, str] | None, model: Model = call_model,
                 rules: str = GRADER_RULES) -> dict:
    """Grade one answer to an eval question. passages maps each marker the answer cites to the passage's text; None
    shows the grader the answer alone, with rules that don't ask for grounded (step 23's blind grading).
    Refusals are graded by code; anything else by the grader. Returns refused, correct, grounded (None for a
    refusal), the grader's verdict on each key fact, and a reason."""
    refused = is_refusal(answer)
    if not question["answers"]:
        reason = "refused, as it should" if refused else "answered, but no document answers it"
        return {"refused": refused, "correct": refused, "grounded": None, "facts": [], "reason": reason}
    if refused:
        return {"refused": True, "correct": False, "grounded": None, "facts": [],
                "reason": "refused, but the documents answer it"}

    key_facts = "\n".join(f"{number}. {fact}" for number, fact in enumerate(question["key_facts"], start=1))
    # A follow-up means nothing without the turns before it.
    earlier = "".join(f"Earlier question: {turn['question']}\nEarlier answer: {turn['answer']}\n\n"
                      for turn in question.get("history", []))
    prompt = (f"{earlier}Question: {question['question']}\n\nReference answer: {question['reference']}\n\n"
              f"Key facts:\n{key_facts}\n\nAnswer to grade:\n{answer}")
    if passages is not None:
        prompt += "\n\nPassages it cites:\n\n" + "\n\n".join(f"[{marker}] {text}" for marker, text in passages.items())
    reply = model(JUDGE_MODEL, [{"role": "system", "content": rules}, {"role": "user", "content": prompt}],
                  MAX_GRADE_TOKENS)
    # The first JSON object in the reply, read the way the checker reads its judge (answer/checker.py).
    verdict, _ = json.JSONDecoder().raw_decode(reply, reply.index("{"))
    facts = verdict["facts"]
    if len(facts) != len(question["key_facts"]):
        raise ValueError(f"the grader judged {len(facts)} key facts instead of {len(question['key_facts'])}")
    correct = all(fact["found"] and not fact["contradicted"] for fact in facts)
    return {"refused": False, "correct": correct, "grounded": verdict.get("grounded"), "facts": facts,
            "reason": verdict["reason"]}


def cited_passages(trace: dict) -> dict[str, str]:
    """Each marker the answer cites, with its passage as the writer saw it: document, page, heading and text."""
    chunks, names = chunks_of(trace), trace["documents"]
    passages = {}
    for marker, chunk_id in trace["citations"].items():
        chunk = chunks[chunk_id]
        passages[marker] = f"{names[chunk.doc_id]}, page {chunk.page}\n{chunk.search_text}"
    return passages


def grade(trace: dict, question: dict, model: Model = call_model) -> dict:
    """The four scores for one traced answer. The grader's call and seconds are added to the trace."""
    started = time.perf_counter()
    result = grade_answer(question, trace["answer"], cited_passages(trace), record_calls(model, trace, "grade"))
    trace["seconds"]["grade"] = time.perf_counter() - started
    ranges, cited = question["ranges"], cited_chunks(trace, question)
    result["citation_exact"] = ranges_found(ranges, cited, chunks_of(trace)) == len(ranges) if ranges else None
    return result


def select(questions: list[dict], selectors: list[str]) -> list[dict]:
    """The questions any selector matches: a question id, a type, or the name of a document that answers it.
    No selectors: every question."""
    if not selectors:
        return questions
    return [question for question in questions if question["id"] in selectors or question["type"] in selectors
            or any(answer["document"] in selectors for answer in question["answers"])]


HEADER = (f"{'question':<15}{'keyword':>8}{'vector':>7}{'hybrid':>7}{'rerank':>7}  {'shown':<7}{'cited':<7}"
          f"{'checker':<9}{'correct':<9}{'grounded':<10}stop")


def line(trace: dict) -> str:
    """One question's line: the rank of the answer's best chunk in each search stage, the marker it was shown
    under, whether the answer cites it, how many sentences the checker passed, the grade, and the diagnosis."""
    golden, result, diagnosis = trace["golden"], trace["grade"], trace["diagnosis"]
    ranks = [gold_rank(trace, stage, golden["ranges"]) or "—" for stage in ("keyword", "vector", "hybrid", "reranked")]
    chunks = chunks_of(trace)
    shown = [marker for marker, chunk_id in trace["passages"].items()
             if ranges_found(golden["ranges"], [chunk_id], chunks)]
    checker = f"{sum(verdict['supported'] for verdict in trace['verdicts'])}/{len(trace['verdicts'])}"
    stop = f"{diagnosis['stop']}: {diagnosis['cause']}" if diagnosis["stop"] else "—"
    return (f"{golden['id']:<15}{ranks[0]:>8}{ranks[1]:>7}{ranks[2]:>7}{ranks[3]:>7}  {','.join(shown) or '—':<7}"
            f"{mark(result['citation_exact']):<7}{checker:<9}{mark(result['correct']):<9}"
            f"{mark(result['grounded']):<10}{stop}")


def summarise(trace: dict) -> dict:
    """What summary.json keeps of one question. Its cost and seconds are the answer's own, without the grading."""
    result = trace["grade"]
    return {"type": trace["golden"]["type"], "answerable": bool(trace["golden"]["answers"]),
            "refused": result["refused"], "correct": result["correct"], "grounded": result["grounded"],
            "citation_exact": result["citation_exact"], "stop": trace["diagnosis"]["stop"],
            "cost": sum(call["cost"] for call in trace["calls"] if call["step"] != "grade"),
            "seconds": sum(seconds for stage, seconds in trace["seconds"].items() if stage != "grade"),
            "steps": trace["agent"]["steps"] if "agent" in trace else None}


def average(values: list, form: str) -> str:
    """The average of the values that are there, formatted, or "—" when none are (a summary from before they were
    kept)."""
    values = [value for value in values if value is not None]
    return form.format(sum(values) / len(values)) if values else "—"


def count(values: list) -> str:
    """"7/9": how many are true, out of the ones that apply (None doesn't), or "—" when none apply."""
    values = [value for value in values if value is not None]
    return f"{sum(values)}/{len(values)}" if values else "—"


def print_scores(results: dict[str, dict]) -> None:
    """The scores per question type, in the order the questions file lists them, then for all questions."""
    groups = defaultdict(list)
    for result in results.values():
        if "error" not in result:
            groups[result["type"]].append(result)
    groups["all"] = [result for rows in list(groups.values()) for result in rows]
    print(f"{'type':<14}{'n':>3}  {'correct':<9}{'grounded':<10}{'citation exact':<16}{'refused when it should':<24}"
          f"{'wrongly refused':<17}{'cost':>8}{'seconds':>9}{'steps':>7}")
    for kind, rows in groups.items():
        answerable = [row for row in rows if row["answerable"]]
        unanswerable = [row for row in rows if not row["answerable"]]
        print(f"{kind:<14}{len(rows):>3}  {count([row['correct'] for row in rows]):<9}"
              f"{count([row['grounded'] for row in rows]):<10}{count([row['citation_exact'] for row in rows]):<16}"
              f"{count([row['refused'] for row in unanswerable]):<24}{count([row['refused'] for row in answerable]):<17}"
              f"{average([row.get('cost') for row in rows], '${:.4f}'):>8}"
              f"{average([row.get('seconds') for row in rows], '{:.1f}'):>9}"
              f"{average([row.get('steps') for row in rows], '{:.1f}'):>7}")


def flips(previous: dict[str, dict], current: dict[str, dict]) -> list[str]:
    """The questions in both runs whose answer went from correct to wrong, or from wrong to correct."""
    changed = []
    for question_id, now in current.items():
        before = previous.get(question_id, {})
        if "correct" in now and "correct" in before and now["correct"] != before["correct"]:
            changed.append(f"{question_id}: {'wrong → correct' if now['correct'] else 'correct → wrong'}")
    return changed


def previous_run(mode: str, runs: Path = RUNS) -> dict[str, dict]:
    """The questions in the last summary of a run in the same mode, or nothing before the first. Run folders sort
    by time. Runs from before step 13 have no mode: they searched each question as typed."""
    summaries = [json.loads(path.read_text()) for path in sorted(runs.glob("*/summary.json"))]
    same = [summary for summary in summaries if summary.get("mode", "no-rewrite") == mode]
    return same[-1]["questions"] if same else {}


def check_judge(path: Path, model: Model = call_model) -> tuple[dict[str, list[bool]], list[str]]:
    """Grade the hand-graded answers in the file again, and count how often the grader agrees on correct and on
    grounded. Each entry has id, answer, passages (marker -> text), and your correct, grounded and note.
    Returns the agreements and the disagreements, and prints them."""
    questions = {question["id"]: question for question in json.loads((EVAL / "questions.json").read_text())}
    labels = json.loads(path.read_text())
    ungraded = [label["id"] for label in labels if "correct" not in label or "grounded" not in label]
    if ungraded:
        sys.exit(f"Grade these by hand first (correct, grounded and a note): {', '.join(ungraded)}")
    agreed, disagreements = {"correct": [], "grounded": []}, []
    for label in labels:
        result = grade_answer(questions[label["id"]], label["answer"], label["passages"], model)
        for score in ("correct", "grounded"):
            if result[score] is None or label[score] is None:      # a refusal has nothing to be grounded
                continue
            agreed[score].append(result[score] == label[score])
            if result[score] != label[score]:
                disagreements.append(f"{label['id']} {score}: you said {label[score]}, the grader {result[score]}\n"
                                     f"    you: {label.get('note', '')}\n    grader: {result['reason']}")
    for score, agreements in agreed.items():
        print(f"{score}: the grader agrees with you on {sum(agreements)} of {len(agreements)}")
    print("\n".join(disagreements))
    return agreed, disagreements


if __name__ == "__main__":
    if sys.argv[1:2] == ["check-judge"]:
        path = Path(sys.argv[2]) if len(sys.argv) > 2 else LABELS
        if not path.exists():
            sys.exit(f"No hand grades yet: {path}")
        check_judge(path)
        print(f"\n{usage['calls']} grader calls, ${usage['cost']:.4f}")
        sys.exit()

    mode = "agent" if "--agent" in sys.argv else "no-rewrite" if "--no-rewrite" in sys.argv else "rewrite"
    selectors = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    documents = load_documents()
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    by_id, names = {chunk.id: chunk for chunk in chunks}, {document.id: document.name for document in documents}
    questions = load_questions(documents)
    unknown = [selector for selector in selectors if not select(questions, [selector])]
    if unknown:
        sys.exit(f"Nothing matches {', '.join(unknown)}: use a question id, a type or a document name.")
    questions = select(questions, selectors)
    search = build_search(chunks)
    tables = Tables(sorted((EVAL / "documents").iterdir()), documents) if mode == "agent" else None
    previous, folder = previous_run(mode), RUNS / f"{datetime.now():%Y-%m-%d-%H%M%S}-{mode}"

    results = {}
    started = time.perf_counter()
    print(HEADER)
    for question in questions:
        try:
            if mode == "agent":
                trace = run_agent(question["question"], search, documents, by_id, golden=question,
                                  history=question.get("history", []), tables=tables)
            else:
                trace = run(question["question"], search, by_id, names, golden=question,
                            history=question.get("history", []), rewrite_question=mode == "rewrite")
            trace["grade"] = grade(trace, question)
            trace["diagnosis"] = diagnose(trace, question, trace["grade"])
        except (RuntimeError, ValueError, httpx.HTTPError) as error:
            # One cut-off or unreadable reply shouldn't lose a paid run of 48 questions; running out of credit should.
            if str(error).startswith("OpenRouter said 402"):
                raise
            print(f"{question['id']:<15}error: {error}")
            results[question["id"]] = {"type": question["type"], "error": str(error)}
            continue
        save(trace, folder / f"{question['id']}.json")
        results[question["id"]] = summarise(trace)
        print(line(trace))
    seconds = time.perf_counter() - started
    save({"mode": mode, "seconds": seconds, "cost": usage["cost"], "questions": results}, folder / "summary.json")

    print()
    print_scores(results)
    print(f"\n{len(questions)} questions in {seconds / 60:.1f} minutes, {usage['calls']} model calls, "
          f"{usage['prompt_tokens']:,} tokens in, {usage['completion_tokens']:,} out, ${usage['cost']:.4f}")
    changed = flips(previous, results)
    print(f"Changed since the last {mode} run: " + (", ".join(changed) if changed else "nothing"))
    print(f"Saved to {folder}")
