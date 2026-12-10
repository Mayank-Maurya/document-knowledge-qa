"""Step 10: check that the passages a sentence cites really back it. Numbers in code first, then a judge model."""
import json
import re

from answer.citations import MARKER, sentences
from answer.model import JUDGE_MODEL, Model, call_model
from shapes import Answer, Chunk, Verdict

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")      # 64,500 or 4.80 or 2026, as in search/keyword.py
MAX_JUDGE_TOKENS = 2000       # Haiku 5.5 reasons before replying, and that counts too: 300 cut replies off

JUDGE_RULES = """You check one sentence from an answer against the passage it cites.

The sentence is supported only if the passage states everything the sentence claims, or it follows directly from the passage. It is not supported if it:
- changes a number, date or amount;
- gives a right or a duty to the wrong party;
- leaves out a condition or exception the passage attaches, such as "only if", "unless" or "subject to";
- mixes in a fact that belongs to something else;
- claims anything the passage doesn't say.
The wording may differ, and the passage may be in another language.

Reply with JSON only, in this shape: {"supported": true or false, "reason": "one short sentence"}"""


def normal(number: str) -> str:
    """One way to write a number: no thousands separators and no leading zeros, so "064,500" -> "64500"."""
    return number.replace(",", "").lstrip("0") or "0"


def missing_numbers(sentence: str, passage: str) -> list[str]:
    """The numbers, dates and amounts in the sentence that the passage never mentions."""
    in_passage = {normal(number) for number in NUMBER.findall(passage)}
    return [number for number in NUMBER.findall(sentence) if normal(number) not in in_passage]


def judge(sentence: str, passage: str, model: Model = call_model) -> tuple[bool, str]:
    """Ask the judge model whether the passage backs the sentence: (supported, reason)."""
    reply = model(JUDGE_MODEL, [{"role": "system", "content": JUDGE_RULES},
                                {"role": "user", "content": f"Passage:\n{passage}\n\nSentence:\n{sentence}"}],
                  MAX_JUDGE_TOKENS)
    # Read the first JSON object and ignore what comes after it: ``` fences, a note, or a second object (seen once
    # in about 150 calls, and taking everything up to the last "}" then failed). strict=False accepts a line break
    # inside the reason, which Haiku sometimes writes and strict JSON refuses.
    verdict, _ = json.JSONDecoder(strict=False).raw_decode(reply, reply.index("{"))
    # Only a real true counts: "false" in quotes is a non-empty string, and Python would take it as true.
    return verdict["supported"] is True, verdict["reason"]


def check(sentence: str, passage: str, model: Model = call_model) -> Verdict:
    """Supported or not, with a reason. A number the passage doesn't have fails at once; otherwise the judge decides."""
    claim = MARKER.sub("", sentence)              # "[P2]" is not a number the passage should contain
    missing = missing_numbers(claim, passage)
    if missing:
        return Verdict(sentence=sentence, supported=False, reason=f"not in the passage: {', '.join(missing)}")
    supported, reason = judge(claim, passage, model)
    return Verdict(sentence=sentence, supported=supported, reason=reason)


def check_answer(answer: Answer, by_id: dict[str, Chunk], model: Model = call_model) -> Answer:
    """Add a verdict for every sentence that cites a passage, checked against all the passages it cites together."""
    for sentence in sentences(answer.text):
        cited = [by_id[answer.citations[f"P{number}"]] for number in MARKER.findall(sentence)
                 if f"P{number}" in answer.citations]
        if cited:
            passage = "\n\n".join(chunk.search_text for chunk in cited)
            answer.verdicts.append(check(sentence, passage, model))
    return answer
