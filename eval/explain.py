"""Step 11: the explain view. Prints one trace in pipeline order, to see what happened to a question.

1. The question, the turns before it and its rewrite (step 13), and for an eval question where its answer is.
2. The chunk journey: one row per chunk, with its rank and score in keyword, vector, hybrid and reranked, and the
   marker it was shown to the writer under. ★ marks the chunks that hold the answer. When there were several
   searches (one per part of the question), each chunk's best rank in any of them.
3. Each search's top 10 in each stage, with the start of each chunk's text.
4. The prompt sent to the writer, its reply (and the retry, if there was one), the citations and the checker. For
   the agent (step 14): its instructions, then each step, with the tools it ran and what they returned.
5. The diagnosis, then the time, tokens and cost.
"""
import json

from answer.writer import is_refusal
from eval.diagnose import chunks_of, gold_chunks
from shapes import Chunk

STAGES = ("keyword", "vector", "hybrid", "reranked")
# Each stage scores on its own scale: BM25, cosine similarity, reciprocal rank fusion, the reranker's logit.
SCORE_FORMATS = {"keyword": "{:.2f}", "vector": "{:.3f}", "hybrid": "{:.4f}", "reranked": "{:.2f}"}


def place(trace: dict, stage: str, chunk_id: str) -> tuple[int, float] | None:
    """The chunk's best (rank, score) in one stage of any of the searches, or None when it isn't there."""
    places = [(hit["rank"], hit["score"]) for search in trace["searches"] for hit in search[stage]
              if hit["chunk_id"] == chunk_id]
    return min(places, default=None)


def journey(trace: dict) -> list[dict]:
    """One row per chunk worth following: the chunks that hold the answer, every chunk shown to the writer, the
    reranked top 10 and the top 5 of each other stage. Each row has the chunk's (rank, score) in every stage."""
    gold = gold_chunks(trace)
    picked = gold | set(trace["passages"].values())
    for search in trace["searches"]:
        picked |= {hit["chunk_id"] for hit in search["reranked"][:10]}
        for stage in ("keyword", "vector", "hybrid"):
            picked |= {hit["chunk_id"] for hit in search[stage][:5]}
    markers = {chunk_id: marker for marker, chunk_id in trace["passages"].items()}
    rows = []
    for chunk_id in picked:
        row = {"chunk_id": chunk_id, "gold": chunk_id in gold, "marker": markers.get(chunk_id, "")}
        for stage in STAGES:
            row[stage] = place(trace, stage, chunk_id)
        rows.append(row)

    def order(row: dict) -> tuple[int, int]:
        """Reranked order first. The chunks the reranker never saw go last, by their best keyword or vector rank."""
        reranked = row["reranked"][0] if row["reranked"] else 999
        elsewhere = min(row[stage][0] if row[stage] else 999 for stage in ("keyword", "vector"))
        return reranked, elsewhere
    return sorted(rows, key=order)


def where(chunk: Chunk, names: dict[str, str]) -> str:
    """Document, page, characters and the chunk's own heading (the last part of its heading path), on one line."""
    return f"{names[chunk.doc_id]} p{chunk.page} {chunk.start}-{chunk.end} {chunk.heading.split(' > ')[-1][:40]}"


def snippet(chunk: Chunk, length: int = 90) -> str:
    """The start of the chunk's text, on one line."""
    text = " ".join(chunk.text.split())
    return text if len(text) <= length else text[:length] + "…"


def title(text: str) -> None:
    print(f"\n── {text} " + "─" * max(0, 100 - len(text)))


def show_question(trace: dict) -> None:
    golden = trace.get("golden")
    for turn in (golden or {}).get("history", []):
        print(f"Earlier question: {turn['question']}\nEarlier answer: {turn['answer']}")
    print(f"{golden['id']} ({golden['type']}): {trace['question']}" if golden else f"Question: {trace['question']}")
    rewritten = trace.get("rewrite")
    if rewritten and rewritten["parts"] != [trace["question"]]:
        print(f"  rewritten: {rewritten['question']}")
        if len(rewritten["parts"]) > 1:
            print("  searched as: " + " | ".join(rewritten["parts"]))
    if rewritten and "failed" in rewritten:
        print(f"  the rewrite failed, so the question was searched as typed: {rewritten['failed']}")
    if not golden:
        return
    for answer, (_, start, end) in zip(golden["answers"], golden["ranges"]):
        what = f'"{answer["quote"][:100]}"' if "quote" in answer else f"worked out from the sheet {answer['sheet']}"
        print(f"  the answer is in {answer['document']}, characters {start} to {end}: {what}")
    if not golden["answers"]:
        print('  no document answers it: the right reply is "The documents don\'t say."')


def show_journey(trace: dict) -> None:
    chunks, names = chunks_of(trace), trace["documents"]
    best = f", best of {len(trace['searches'])} searches" if len(trace["searches"]) > 1 else ""
    title(f"Chunk journey: rank and score in each stage{best} (★ holds the answer, — not in that stage's top 50)")
    print(f"   {'keyword':<14}{'vector':<14}{'hybrid':<15}{'reranked':<14}{'shown':<7}chunk")
    for row in journey(trace):
        cells = []
        for stage in STAGES:
            if row[stage]:
                rank, score = row[stage]
                cells.append(f"{rank:<4}{SCORE_FORMATS[stage].format(score)}")
            else:
                cells.append("—")
        print(f"{'★' if row['gold'] else ' '}  {cells[0]:<14}{cells[1]:<14}{cells[2]:<15}{cells[3]:<14}"
              f"{row['marker']:<7}{where(chunks[row['chunk_id']], names)}")


def show_stages(trace: dict) -> None:
    chunks, names, gold = chunks_of(trace), trace["documents"], gold_chunks(trace)
    markers = {chunk_id: marker for marker, chunk_id in trace["passages"].items()}
    for number, search in enumerate(trace["searches"], start=1):
        print(f"\nSearch {number} of {len(trace['searches'])}: {search['query']}")
        for stage in STAGES:
            title(f"{stage} top 10")
            for hit in search[stage][:10]:
                chunk = chunks[hit["chunk_id"]]
                mark = ("★" if chunk.id in gold else " ") + f"{markers.get(chunk.id, ''):<3}"
                print(f"{mark} {hit['rank']:>2}  {SCORE_FORMATS[stage].format(hit['score']):>7}  {where(chunk, names)}")
                print(f"{'':<16}{snippet(chunk)}")


def show_agent(trace: dict) -> None:
    """The agent's instructions and question, then each of its model calls: the tools it asked for, with their
    arguments and a short result, or the text it answered with."""
    calls = [call for call in trace["calls"] if call["step"] == "agent"]
    title("The agent's instructions and question")
    for message in calls[0]["messages"][:2]:
        print(f"[{message['role']}]\n{message['content']}\n")
    title(f"Agent steps: {trace['agent']['steps']} with tools, stopped because {trace['agent']['stop']}")
    for number, call in enumerate(calls, start=1):
        print(f"{number}. {call['seconds']:.1f} s, {call['prompt_tokens']:,} tokens in, {call['completion_tokens']:,} out,"
              f" ${call['cost']:.4f}")
        if not call["reply"].get("tool_calls"):
            print("   answered: " + call["reply"]["content"].replace("\n", "\n   "))
        for step in trace["steps"]:
            if step["step"] == number:          # step n's tools were asked for by call n
                print(f"   {step['tool']}({json.dumps(step['arguments'], ensure_ascii=False)}) → {step['result']}")


def show_answer(trace: dict) -> None:
    """The writer's prompt and reply (or the agent's steps), the citations and the checker's verdicts."""
    chunks, names, gold = chunks_of(trace), trace["documents"], gold_chunks(trace)
    if "agent" in trace:
        show_agent(trace)
    else:
        writes = [call for call in trace["calls"] if call["step"] == "write"]
        title("The prompt sent to the writer")
        for message in writes[0]["messages"]:
            print(f"[{message['role']}]\n{message['content']}\n")
        title("The writer's reply")
        print(writes[0]["reply"])
        if len(writes) > 1:
            title("Its markers broke the rules, so the writer was asked once more")
            print(writes[1]["messages"][-1]["content"] + "\n\nReply:\n" + writes[1]["reply"])

    title("Citations")
    for marker, chunk_id in trace["citations"].items():
        chunk = chunks[chunk_id]
        print(f"[{marker}] {names[chunk.doc_id]}, page {chunk.page}, characters {chunk.start} to {chunk.end}"
              f" ({chunk.heading}){'  ★' if chunk_id in gold else ''}")
    for problem in trace["problems"]:
        print(f"citation problem: {problem}")
    if is_refusal(trace["answer"]):
        print("none: the writer refused")

    title("Checker")
    for verdict in trace["verdicts"]:
        print(f"{'supported' if verdict['supported'] else 'NOT SUPPORTED'} ({verdict['decided_by']}): "
              f"{verdict['sentence']}\n    {verdict['reason']}")


def mark(value: bool | None) -> str:
    """✓ or ✗, or — when a score doesn't apply."""
    if value is None:
        return "—"
    return "✓" if value else "✗"


def show_grade(trace: dict) -> None:
    """Step 12's grade: the reference answer, the grader's verdict on each key fact, and the four scores."""
    grade, golden = trace["grade"], trace["golden"]
    title("Grade")
    if golden["answers"]:
        print(f"reference: {golden['reference']}")
    for fact, verdict in zip(golden.get("key_facts", []), grade["facts"]):
        found = "found" if verdict["found"] else "MISSING"
        print(f"  {found}{', CONTRADICTED' if verdict['contradicted'] else ''}: {fact}")
    print(f"correct {mark(grade['correct'])}, grounded {mark(grade['grounded'])}, "
          f"citation exact {mark(grade['citation_exact'])}, refused {'yes' if grade['refused'] else 'no'}")
    print(f"grader: {grade['reason']}")


def show_diagnosis(diagnosis: dict) -> None:
    title("Diagnosis: ask in order, stop at the first no")
    for step in diagnosis["steps"]:
        print(f"{step['number']}. {step['result']:<7}{step['question']}\n{'':<10}{step['note']}")
    if diagnosis["stop"]:
        print(f"\nStopped at {diagnosis['stop']}: {diagnosis['cause']}")
    else:
        print("\nNothing failed.")


def show_cost(trace: dict) -> None:
    calls = trace["calls"]
    title("Time, tokens and cost")
    for call in calls:
        print(f"{call['step']:<7}{call['model']:<30}{call['seconds']:>6.1f} s{call['prompt_tokens']:>8,} in"
              f"{call['completion_tokens']:>7,} out  ${call['cost']:.4f}")
    print("  ".join(f"{stage} {seconds:.2f} s" for stage, seconds in trace["seconds"].items()))
    print(f"total {sum(trace['seconds'].values()):.1f} s, {len(calls)} model calls, "
          f"{sum(call['prompt_tokens'] for call in calls):,} tokens in, "
          f"{sum(call['completion_tokens'] for call in calls):,} out, ${sum(call['cost'] for call in calls):.4f}")


def show(trace: dict) -> None:
    """Print the whole trace, in pipeline order."""
    if "search" in trace:       # a trace saved before step 13 has one search, under "search"
        trace["searches"] = [{"query": trace["question"]} | trace.pop("search")]
    show_question(trace)
    show_journey(trace)
    show_stages(trace)
    show_answer(trace)
    if "grade" in trace:
        show_grade(trace)
    if "diagnosis" in trace:
        show_diagnosis(trace["diagnosis"])
    show_cost(trace)
