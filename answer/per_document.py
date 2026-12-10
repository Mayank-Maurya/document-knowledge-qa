"""Step 16: every question for one document, answered as one typed, cited Cell per question.

The document is one in the store (step 21), found by its id, so it is never parsed or embedded again here. A short
document goes to the model whole, with all its questions, in one call. A long one is searched inside itself for each
question (the store's keyword and vector search, fused and reranked, filtered to its id), and each question is
answered from its best passages. Either way the model replies in a fixed JSON shape, and code checks each answer
before it becomes a value: the passages it cites were shown, their numbers match, and the judge (step 10) agrees they
back it. An answer that fails becomes "needs review" with no value, so a document that says nothing never turns into
"No" or 0.

    python -m eval.per_document_experiments OUT.json 1 2 3     # the step-16 experiment: three ways to fill a grid
"""
import httpx

from answer.ask import build_search
from answer.checker import judge, missing_numbers
from answer.model import JUDGE_MODEL, Model, call_model, first_json
from answer.writer import MAX_ANSWER_TOKENS, passage
from shapes import Cell, Chunk, Document, Hit
from store.db import load_chunks, load_documents

# Haiku 5.5: in the step-16 experiment it never gave a wrong value, like Sonnet 5.5, at a seventh of the cost.
CELL_MODEL = JUDGE_MODEL
# Measured on the step-16 experiment's prompts with Haiku 5.5's counts, 10 Dec 2026: 2.5 (3.2 on prose, 2.6 on lists
# full of numbers). The usual rule of 4 counted them as 40% fewer tokens than they were.
CHARS_PER_TOKEN = 2.5
PASSAGE_TOKENS = 4_000        # passages shown for one question when a long document is searched
NOT_ANSWERED = ("not found", "not applicable", "unclear")
TYPES = ("yes/no", "choice", "date", "amount", "text")

RULES = """You fill in answers about one document. You get numbered passages from it, [P1], [P2] and so on, and a list of questions, each with an id and the kind of answer it takes.

For each question give:
- "status": "answered" when the passages state the answer. Otherwise one of these, with no value:
  - "not found": the passages don't say. Never answer "No", zero or "none" because the passages are silent.
  - "not applicable": the passages show the question doesn't apply, such as a question about a right the document says doesn't exist.
  - "unclear": the passages say different things, or can be read more than one way.
- "value": the answer, in the kind the question takes:
  - yes/no: exactly "Yes" or "No";
  - choice: exactly one of the options listed;
  - date or amount: written the way the passage writes it, with its currency;
  - text: a few words, taken from the passage where possible.
- "condition": any condition or exception the passage attaches to the answer, such as "only with the other party's written consent"; "" when there is none.
- "passages": the markers of the passages that state the answer, such as ["P3"].

Use only the passages, never your own knowledge. Each party is the one the document names: "the tenant" is the party the document calls the Tenant.

Reply with JSON only, in this shape: {"answers": [{"id": "the question's id", "status": "answered", "value": "...", "condition": "", "passages": ["P1"]}]}"""


def answer_document(document_id: str, questions: list[dict], model: Model = call_model,
                    judge_model: Model = call_model) -> list[Cell]:
    """One Cell per question, in order, for the stored document with this id (a KeyError if there is none). Each
    question is {"id", "question", "type"}, plus "options" for a choice."""
    document, = load_documents([document_id])
    chunks = load_chunks([document_id])
    # Short or long, by the stored size as sent (every passage with its headings, more than the document's own text).
    # Longer than every question's passages put together, searching for each question sends fewer tokens.
    if sum(len(chunk.search_text) for chunk in chunks) / CHARS_PER_TOKEN <= len(questions) * PASSAGE_TOKENS:
        return answer_from(document, questions, chunks, model, judge_model)      # the whole document, one call
    return answer_by_search(document, questions, chunks, model, judge_model)


def answer_by_search(document: Document, questions: list[dict], chunks: list[Chunk], model: Model = call_model,
                     judge_model: Model = call_model) -> list[Cell]:
    """The long path: each question answered from its best passages, found by the store's search filtered to this one
    document, on the vectors saved when it was indexed. chunks are all of the document's."""
    search, by_id = build_search([document.id]), {chunk.id: chunk for chunk in chunks}
    return [cell for question in questions
            for cell in answer_from(document, [question], best(search(question["question"]), by_id), model, judge_model)]


def best(hits: list[Hit], by_id: dict[str, Chunk]) -> list[Chunk]:
    """The best passages, best first, until PASSAGE_TOKENS is used up."""
    shown, used = [], 0.0
    for hit in hits:
        used += len(by_id[hit.chunk_id].search_text) / CHARS_PER_TOKEN
        if used > PASSAGE_TOKENS:
            break
        shown.append(by_id[hit.chunk_id])
    return shown


def answer_from(document: Document, questions: list[dict], chunks: list[Chunk], model: Model = call_model,
                judge_model: Model = call_model) -> list[Cell]:
    """Answer the questions from these chunks of the document, in one call, and check each answer. A reply that can't
    be read at all raises, for the job runner (step 17) to retry; a bad answer to one question fails only its cell. A
    question with an unknown type, or a choice without options, raises before any call."""
    for question in questions:
        if question.get("type") not in TYPES:
            raise ValueError(f"{question.get('id')}: the type {question.get('type')!r} is not one of {', '.join(TYPES)}")
        if question["type"] == "choice" and not question.get("options"):
            raise ValueError(f"{question.get('id')}: a choice needs its options")
    names = {document.id: document.name}
    passages = "\n\n".join(passage(number, chunk, names) for number, chunk in enumerate(chunks, start=1))
    asked = "\n".join(f"- {question['id']} ({question['type']}"
                      + (f": {' | '.join(question['options'])}" if question["type"] == "choice" else "")
                      + f"): {question['question']}" for question in questions)
    reply = model(CELL_MODEL, [{"role": "system", "content": RULES},
                               {"role": "user", "content": f"Passages:\n\n{passages}\n\nQuestions:\n{asked}"}],
                  MAX_ANSWER_TOKENS)
    found = first_json(reply)
    by_question = {entry.get("id"): entry for entry in found["answers"] if isinstance(entry, dict)}
    return [cell(document, question, by_question.get(question["id"]), chunks, judge_model) for question in questions]


def cell(document: Document, question: dict, entry: dict | None, shown: list[Chunk], judge_model: Model) -> Cell:
    """The model's answer to one question as a Cell: a value only if it fits the question's type, cites a passage it
    was shown ([P1] is shown[0]), and that passage backs it."""
    def made(status: str, value: str | None = None, condition: str = "", citations: list = (), reason: str = "") -> Cell:
        return Cell(doc_id=document.id, question_id=question["id"], value=value, condition=condition,
                    answer_type=question["type"], status=status, citations=list(citations), reason=reason,
                    model=CELL_MODEL)

    if entry is None:
        return made("needs review", reason="the reply has no answer to this question")
    status, value, condition = entry.get("status"), entry.get("value"), str(entry.get("condition") or "").strip()
    if status in NOT_ANSWERED:
        return made(status)                       # a value written anyway is dropped
    if status != "answered" or not isinstance(value, str) or not value.strip():
        return made("needs review", reason=f"status {status!r} with value {value!r}")
    value = value.strip()
    options = {"yes/no": ["Yes", "No"], "choice": question.get("options")}.get(question["type"])
    if options:
        value = next((option for option in options if option.lower() == value.lower()), None) or value
        if value not in options:
            return made("needs review", reason=f'"{value}" is not one of: {", ".join(options)}')
    if question["type"] in ("date", "amount") and not any(character.isdigit() for character in value):
        return made("needs review", reason=f'"{value}" has no digit, so it is no {question["type"]}')

    numbers = [int(marker.strip("[]P")) for marker in entry.get("passages") or []
               if isinstance(marker, str) and marker.strip("[]P").isdigit()]
    cited = [shown[number - 1] for number in dict.fromkeys(numbers) if 1 <= number <= len(shown)]
    if not cited:
        return made("needs review", reason=f'"{value}" cites no passage it was shown: {entry.get("passages")}')
    text = "\n\n".join(chunk.search_text for chunk in cited)
    claim = f"{value}, {condition}" if condition else value
    missing = missing_numbers(claim, text)
    try:
        supported, why = (False, f"not in the passage: {', '.join(missing)}") if missing else judge(
            f'The answer to "{question["question"]}" is: {claim}', text, judge_model)
    # The judge's reply couldn't be read, ran out of tokens or never came: this cell fails, and the answers already
    # paid for in this document are kept.
    except (ValueError, KeyError, RuntimeError, httpx.HTTPError) as error:
        supported, why = False, f"the judge failed: {type(error).__name__}: {error}"
    if not supported:
        return made("needs review", reason=f'"{claim}": {why}')
    return made("answered", value, condition, [(chunk.start, chunk.end) for chunk in cited])
