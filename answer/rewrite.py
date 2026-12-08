"""Step 13: turn what the person typed into what should be searched.

A follow-up ("And in the third year?") is rewritten into a question that stands on its own, using the conversation
so far, and a question that asks for separate facts is split into parts, each searched on its own.
"""
import json

from answer.model import JUDGE_MODEL, Model, call_model

REWRITE_MODEL = JUDGE_MODEL     # Haiku 5.5: a small job, and it runs on every question
MAX_REWRITE_TOKENS = 2000       # Haiku 5.5 reasons before replying, and that counts too (as in answer/checker.py)
# shortcut: only the last 3 turns are sent, so a follow-up about something said earlier can't be resolved; send a
# summary of the older turns if that shows up.
KEEP_TURNS = 3

RULES = """You prepare a question about a set of documents for searching them. You get the conversation so far, if there is one, and the newest question.

1. Rewrite the newest question so it stands on its own: replace words such as "it", "he", "that" or "and in the third year?" with what they refer to in the conversation. If it already stands on its own, keep it exactly as it is.
2. Keep its meaning, names, numbers and language. Don't answer it, add facts, or make it broader or narrower.
3. Split it into parts only when it asks for separate facts, such as "What is the VAT rate, and who signed the lease?". Each part must stand on its own. Otherwise give exactly one part: the rewritten question.

Reply with JSON only, in this shape: {"question": "the rewritten question", "parts": ["a part", "another part"]}"""


def rewrite(history: list[dict], question: str, model: Model = call_model) -> dict:
    """The question made standalone, and its parts: {"question": ..., "parts": [...]}. history is the earlier turns,
    oldest first, each {"question", "answer"}. If the reply can't be read, the question is used as it was, as its
    only part, and "failed" says why: a bad rewrite should cost a worse search, never the answer."""
    turns = "\n\n".join(f"Question: {turn['question']}\nAnswer: {turn['answer']}" for turn in history[-KEEP_TURNS:])
    prompt = (f"Conversation so far:\n\n{turns}" if turns else "No conversation so far.") + f"\n\nNewest question: {question}"
    try:
        reply = model(REWRITE_MODEL, [{"role": "system", "content": RULES}, {"role": "user", "content": prompt}],
                      MAX_REWRITE_TOKENS)
        # The first JSON object in the reply, read the way the checker reads its judge (answer/checker.py).
        result, _ = json.JSONDecoder().raw_decode(reply, reply.index("{"))
        standalone, parts = result["question"], result["parts"]
        if not isinstance(parts, list) or not all(isinstance(text, str) and text.strip() for text in [standalone, *parts]):
            raise ValueError("the question and every part must be text")
    # RuntimeError: call_model's cut-off reply. The others: no JSON, a missing key, or the wrong types.
    except (RuntimeError, ValueError, KeyError, TypeError) as error:
        return {"question": question, "parts": [question], "failed": f"{type(error).__name__}: {error}"}
    return {"question": standalone.strip(), "parts": [part.strip() for part in parts] or [standalone.strip()]}
