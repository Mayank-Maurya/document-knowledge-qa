"""Step 11: walk one traced answer back to the step that failed.

For an eval question, ask the plan's eight questions in order and stop at the first "no". Each "no" names the
step to fix. A question with several answer passages needs every one, so a partial result reads "1 of 2". A question
that was rewritten into parts (step 13) ran several searches: a chunk counts as found if any of them found it.

A worked-out answer (a count or a sum, step 15) has no quote, so the steps about chunks don't apply ("—"); instead,
step 5 asks whether a query on its sheets reached the writer, and a wrong answer blames the agent's SQL or the writer.
"""
from answer.tables import QUERY
from answer.writer import is_refusal
from eval.score import Range, computed, overlaps
from shapes import Chunk

# The eight questions, in order, each with the step to blame when its answer is "no".
QUESTIONS = [
    ("Is the fact in the source files at all?", "the writer should have refused (8)"),
    ("Is it in the parsed text?", "parser (1)"),
    ("Is it whole inside one chunk?", "chunker (2)"),
    ("Did keyword or vector search return that chunk in its top 50?", "search (3, 5)"),
    ("Did it survive fusion and reranking into the prompt?", "ranking (6, 7) or the context budget (8)"),
    ("It was in the prompt. Is the answer right?", "writer (8)"),
    ("Is the citation on the right passage?", "citations (9)"),
    ("Did the checker judge it correctly?", "checker (10)"),
]
# For a worked-out answer, the steps that fail mean something else.
COMPUTED_CAUSES = {5: "the tables tool (15): no query on the sheet reached the writer",
                   6: "the agent's SQL (15) or the writer (8): read the query and its result"}


def chunks_of(trace: dict) -> dict[str, Chunk]:
    """The chunks a trace keeps, as Chunk objects again."""
    return {chunk_id: Chunk(**fields) for chunk_id, fields in trace["chunks"].items()}


def gold_chunks(trace: dict) -> set[str]:
    """The ids of the chunks that share characters with the eval question's answer. Empty for any other question."""
    ranges = trace["golden"]["ranges"] if trace.get("golden") else []
    return {chunk.id for chunk in chunks_of(trace).values() if any(overlaps(chunk, answer) for answer in ranges)}


def cited_chunks(trace: dict, question: dict) -> list[str]:
    """The chunks the answer cites that can show its answer. For a worked-out answer only query results count: a row
    of the sheet doesn't show the count or the sum."""
    cited = list(trace["citations"].values())
    return [chunk_id for chunk_id in cited if QUERY in chunk_id] if computed(question) else cited


def ranges_found(ranges: list[Range], chunk_ids: list[str], chunks: dict[str, Chunk]) -> int:
    """How many of the answer's ranges at least one of these chunks overlaps."""
    return sum(any(overlaps(chunks[chunk_id], answer) for chunk_id in chunk_ids) for answer in ranges)


def gold_rank(trace: dict, stage: str, ranges: list[Range]) -> int | None:
    """The best rank, in one search stage of any of the searches, of a chunk that overlaps the answer. None when no
    such chunk is there."""
    chunks = chunks_of(trace)
    ranks = [hit["rank"] for search in trace["searches"] for hit in search[stage]
             if any(overlaps(chunks[hit["chunk_id"]], answer) for answer in ranges)]
    return min(ranks, default=None)


def result(found: int, total: int) -> str:
    """"yes" when every answer passage passes; otherwise "no", or "1 of 2" for a question with several passages."""
    if found == total:
        return "yes"
    return "no" if total == 1 else f"{found} of {total}"


def walk(trace: dict, question: dict, grade: dict | None):
    """Answer the eight questions in order, one (result, note) at a time. The result is "yes", "no", a partial
    "1 of 2", "?" when it can't be told without a grade (step 12), or "—" when it doesn't apply; "?" and "—" don't
    stop the walk."""
    ranges, chunks = question["ranges"], chunks_of(trace)
    refused = is_refusal(trace["answer"])
    if not ranges:
        # No document answers it, so the exact refusal is the only right reply.
        if refused:
            yield "yes", "no document answers it, and the writer refused"
        else:
            yield "no", "no document answers it, but the writer answered"
        return
    yield "yes", "it is an eval question with an answer"
    markers = [marker for marker, chunk_id in trace["passages"].items() if ranges_found(ranges, [chunk_id], chunks)]
    if computed(question):
        yield "yes", "it is worked out from whole sheets, which are in the parsed text"
        yield "—", "a worked-out answer has no quote for a chunk to hold"
        yield "—", "search returns passages, and no passage holds a worked-out answer"
        queries = [marker for marker, chunk_id in trace["passages"].items() if QUERY in chunk_id]
        found = ranges_found(ranges, [trace["passages"][marker] for marker in queries], chunks)
        yield result(found, len(ranges)), (f"query results shown as {', '.join(queries)}" if found
                                           else "no query on the sheet was shown")
    else:
        yield from searched_steps(trace, ranges, chunks, markers)
    yield from answered_steps(trace, ranges, chunks, markers, cited_chunks(trace, question), grade, refused)


def searched_steps(trace: dict, ranges: list[Range], chunks: dict[str, Chunk], markers: list[str]):
    """Steps 2 to 5 for a quoted answer: the parsed text, the chunk, the searches, the prompt."""
    yield "yes", "its quote was found in the parsed text"          # load_questions stops with an error otherwise

    whole = sum(any(chunk.doc_id == doc_id and chunk.start <= start and end <= chunk.end for chunk in chunks.values())
                for doc_id, start, end in ranges)
    if whole == len(ranges):
        yield "yes", "a chunk holds the whole quote"
    else:
        yield result(whole, len(ranges)), "a quote is split across chunks"

    searched = [hit["chunk_id"] for search in trace["searches"] for stage in ("keyword", "vector") for hit in search[stage]]
    if "agent" in trace:            # the agent also finds chunks by reading whole pages (step 14)
        searched += list(trace["passages"].values())
    keyword, vector = gold_rank(trace, "keyword", ranges), gold_rank(trace, "vector", ranges)
    note = f"best rank: keyword {keyword or '—'}, vector {vector or '—'}"
    yield result(ranges_found(ranges, searched, chunks), len(ranges)), note

    shown = list(trace["passages"].values())
    lost = []
    for number, answer in enumerate(ranges, start=1):
        if not ranges_found([answer], shown, chunks):
            rank = gold_rank(trace, "reranked", [answer])
            where = f"reranked to {rank}, not among the {len(shown)} shown" if rank else "not in the fused top 50"
            lost.append(where if len(ranges) == 1 else f"quote {number} {where}")
    yield result(len(ranges) - len(lost), len(ranges)), "; ".join(lost) or f"shown as {', '.join(markers)}"


def answered_steps(trace: dict, ranges: list[Range], chunks: dict[str, Chunk], markers: list[str], cited: list[str],
                   grade: dict | None, refused: bool):
    """Steps 6 to 8: the answer, its citations, the checker."""
    if grade:
        yield ("yes" if grade["correct"] else "no"), grade["reason"]
    elif refused:
        yield "no", "the writer refused, but the documents answer it"
    else:
        yield "?", "not graded: read the answer"

    note = f"the answer cites {', '.join(trace['citations']) or 'nothing'}; the answer is in {', '.join(markers)}"
    yield result(ranges_found(ranges, cited, chunks), len(ranges)), note

    flagged = [verdict["sentence"] for verdict in trace["verdicts"] if not verdict["supported"]]
    if not grade or grade["grounded"] is None:
        yield "?", f"the checker flagged {len(flagged)} of {len(trace['verdicts'])} sentences; not graded"
    elif grade["grounded"] and flagged:
        yield "no", f'false alarm: the answer is grounded, but the checker flagged "{flagged[0]}"'
    elif not grade["grounded"] and not flagged:
        yield "no", "missed: every sentence passed the checker, but the grader found one its passage doesn't back"
    else:
        yield "yes", f"the checker flagged {len(flagged)} of {len(trace['verdicts'])} sentences, as it should"


def diagnose(trace: dict, question: dict, grade: dict | None = None) -> dict:
    """Walk the eight questions and stop at the first "no". question is the eval question with its answer
    "ranges"; grade is step 12's grade, if there is one. Returns the steps walked, and where it stopped and why:
    {"steps": [{"number": 1, "question": ..., "result": "yes", "note": ...}, ...], "stop": 5, "cause": ...}."""
    steps = []
    for number, (answer, note) in enumerate(walk(trace, question, grade), start=1):
        text, cause = QUESTIONS[number - 1]
        steps.append({"number": number, "question": text, "result": answer, "note": note})
        if answer not in ("yes", "?", "—"):
            if computed(question):
                cause = COMPUTED_CAUSES.get(number, cause)
            elif number == 4 and trace.get("rewrite", {}).get("question", trace["question"]) != trace["question"]:
                cause += ", or the rewrite changed the question (13)"
            if number in (4, 5) and "agent" in trace and not computed(question):
                cause += ", or the agent searched for the wrong thing or stopped too early (14)"
            return {"steps": steps, "stop": number, "cause": cause}
    return {"steps": steps, "stop": None, "cause": "nothing failed"}
