"""Step 9: tie each sentence of the answer to the passages it says it came from, and refuse made-up markers."""
import re

from answer.model import WRITER_MODEL, Model, call_model
from answer.writer import CONTEXT_BUDGET, MAX_ANSWER_TOKENS, REFUSAL, build_prompt, write
from shapes import Answer, Chunk, Hit

MARKER = re.compile(r"\[P(\d+)\]")                     # "[P2]" -> "2"
# A sentence ends at the space or line break after ".", "!", "?" or a marker's "]", but not when another
# marker follows, so "... AZD 64,500 [P2]. Next" and "... AZD 64,500. [P2] Next" both split after "[P2]".
# shortcut: "e.g." or "No." also ends a sentence, which then lacks a marker and costs a retry; use a real
# sentence splitter if that shows up in answers.
SENTENCE_END = re.compile(r"(?<=[.!?\]])\s+(?!\[)")

RETRY = """Your answer broke the citation rules:
{problems}
Write the whole answer again, following every rule."""


def sentences(text: str) -> list[str]:
    """The answer cut into sentences, each keeping its markers."""
    return [sentence for sentence in SENTENCE_END.split(text.strip()) if sentence]


def marker_problems(text: str, shown: int) -> list[str]:
    """Everything wrong with the answer's markers: ids that were never shown, and sentences with no marker."""
    problems = []
    for sentence in sentences(text):
        numbers = [int(number) for number in MARKER.findall(sentence)]
        # A sentence saying what the documents don't say has no passage to point to.
        if not numbers and not sentence.startswith(REFUSAL[:-1]):
            problems.append(f'This sentence has no marker: "{sentence}"')
        problems += [f"[P{number}] was never shown: the passages were P1 to P{shown}."
                     for number in numbers if not 1 <= number <= shown]
    return problems


def write_cited(question: str, hits: list[Hit], by_id: dict[str, Chunk], names: dict[str, str],
                model: Model = call_model) -> Answer:
    """Write the answer, check its markers, ask once more if they are wrong, and map each marker to its chunk."""
    hits = hits[:CONTEXT_BUDGET]
    text = write(question, hits, by_id, names, model)
    problems = marker_problems(text, len(hits))
    if problems:
        # The same conversation again, plus the model's answer and what was wrong with it.
        messages = build_prompt(question, [by_id[hit.chunk_id] for hit in hits], names) + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": RETRY.format(problems="\n".join(f"- {problem}" for problem in problems))}]
        text = model(WRITER_MODEL, messages, MAX_ANSWER_TOKENS)
        problems = marker_problems(text, len(hits))
    # [P1] is the first passage shown, so marker n points at hit n - 1. Never-shown markers get no citation.
    used = sorted({int(number) for number in MARKER.findall(text) if 1 <= int(number) <= len(hits)})
    return Answer(text=text, citations={f"P{number}": hits[number - 1].chunk_id for number in used},
                  problems=problems, verdicts=[])
