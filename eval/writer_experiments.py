"""Step 8 experiments: the writer on its own, with search skipped.

    python -m eval.writer_experiments

(a) The writer gets the passages that hold the answer, picked from the golden set. Any wrong answer now
    is purely a writing problem.
(b) It gets passages that share the question's words but not its answer: keyword search's best hits with
    the right passages taken out. Does it refuse, or invent an answer?

Each answer is printed next to the golden quote, to be read by hand: grading answers is step 12.
"""
from answer.model import usage
from answer.writer import CONTEXT_BUDGET, is_refusal, write
from chunking.chunker import chunk_document
from eval.score import load_documents, load_questions, overlaps
from search.keyword import KeywordIndex
from shapes import Chunk, Hit

# Ten answerable questions, at least one of each type.
QUESTIONS = ["exact-01", "exact-06", "paraphrase-03", "paraphrase-06", "two-01", "two-04",
             "table-01", "table-03", "arabic-02", "arabic-07"]


def as_hits(chunks: list[Chunk]) -> list[Hit]:
    """Passages picked by hand, in the shape the writer takes."""
    return [Hit(chunk_id=chunk.id, score=0.0, rank=rank, found_by="by hand") for rank, chunk in enumerate(chunks, start=1)]


if __name__ == "__main__":
    documents = load_documents()
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    by_id, names = {chunk.id: chunk for chunk in chunks}, {document.id: document.name for document in documents}
    golden = {question["id"]: question for question in load_questions(documents)}
    keyword = KeywordIndex(chunks)

    refused = {"a": 0, "b": 0}
    for question_id in QUESTIONS:
        question = golden[question_id]
        right = [chunk for chunk in chunks if any(overlaps(chunk, answer) for answer in question["ranges"])]
        near_misses = [by_id[hit.chunk_id] for hit in keyword.search(question["question"], top_k=50)]
        wrong = [chunk for chunk in near_misses if chunk not in right][:CONTEXT_BUDGET]

        print(f"=== {question_id}: {question['question']}")
        for answer in question["answers"]:
            print(f"    golden: {answer['quote']}")
        for experiment, passages in (("a", right), ("b", wrong)):
            text = write(question["question"], as_hits(passages), by_id, names)
            refused[experiment] += is_refusal(text)
            print(f"({experiment}) {len(passages)} passages -> {text}\n")

    print(f"refusals: (a) right passages {refused['a']} of {len(QUESTIONS)}, "
          f"(b) wrong passages {refused['b']} of {len(QUESTIONS)}")
    print(f"{usage['calls']} calls, {usage['prompt_tokens']:,} tokens in, {usage['completion_tokens']:,} out, "
          f"${usage['cost']:.4f}")
