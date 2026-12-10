"""Step 8: build the prompt and have the model answer from the passages only."""
from answer.model import WRITER_MODEL, Model, call_model
from shapes import Chunk, Hit

CONTEXT_BUDGET = 5            # passages shown to the model: the best five after hybrid search and reranking
MAX_ANSWER_TOKENS = 8000      # a cap on one answer, hidden reasoning included: at most $0.08 with Sonnet 5.5
REFUSAL = "The documents don't say."

# The system message: standing rules that hold for every question.
INSTRUCTIONS = f"""You answer questions about a set of documents, using numbered passages from them: [P1], [P2] and so on.

Rules:
1. Use only the passages. Never add facts from your own knowledge, even when you are sure of them.
2. End every sentence with the marker of the passage it came from, just before the full stop: "The deposit is AZD 64,500 [P2]." A sentence that uses two passages gets both markers: "[P1][P3]."
3. Write numbers, amounts and dates the way the passage writes them, in digits or in words.
4. Keep every condition and exception the passage attaches to a fact, such as "only if" or "unless".
5. If the passages don't answer the question, reply with exactly this sentence and nothing else: {REFUSAL}
6. If they answer only part of it, answer that part, then say what is missing in a sentence that starts with "{REFUSAL[:-1]}".
7. Answer in English, in short plain sentences: no headings, lists or bold text."""


def passage(number: int, chunk: Chunk, names: dict[str, str]) -> str:
    """One passage as the model sees it: its marker, where it comes from (document and page), then its text, whose
    first line is its heading."""
    return f"[P{number}] {names[chunk.doc_id]}, page {chunk.page}\n{chunk.search_text}"


def build_prompt(question: str, chunks: list[Chunk], names: dict[str, str]) -> list[dict]:
    """The messages sent to the model: the rules, then the numbered passages, then the question last."""
    passages = "\n\n".join(passage(number, chunk, names) for number, chunk in enumerate(chunks, start=1))
    return [{"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": f"Passages:\n\n{passages}\n\nQuestion: {question}"}]


def write(question: str, hits: list[Hit], by_id: dict[str, Chunk], names: dict[str, str],
          model: Model = call_model) -> str:
    """The model's answer to the question, written from the first CONTEXT_BUDGET hits only."""
    chunks = [by_id[hit.chunk_id] for hit in hits[:CONTEXT_BUDGET]]
    return model(WRITER_MODEL, build_prompt(question, chunks, names), MAX_ANSWER_TOKENS)


def is_refusal(answer: str) -> bool:
    """True when the whole answer is the fixed refusal sentence (rule 5)."""
    return answer.strip() == REFUSAL
