"""Step 13: a conversation in the terminal. Each question is rewritten with the turns before it, so a follow-up such
as "And in the third year?" is searched as a whole question.

    python -m answer.chat                          # the eval documents
    python -m answer.chat contract.docx nda.pdf    # your own files

An empty line or Ctrl-D ends it.
"""
import sys
from pathlib import Path
from typing import Callable

from answer.ask import EVAL_DOCUMENTS, ask, build_search, show
from answer.model import Model, call_model, usage
from chunking.chunker import chunk_document
from parsing.parser import Parser
from shapes import Chunk, Hit


def chat(search: Callable[..., list[Hit]], by_id: dict[str, Chunk], names: dict[str, str], model: Model = call_model,
         read: Callable[[str], str] = input) -> list[dict]:
    """Answer question after question, each with the turns before it, until an empty line or the end of the input.
    Returns the conversation: one {"question", "answer"} per turn."""
    history = []
    while True:
        try:
            question = read("\nQuestion: ").strip()
        except EOFError:
            break
        if not question:
            break
        trace = {}
        answer = ask(question, search, by_id, names, model, history, trace)
        rewritten = trace["rewrite"]
        if "failed" in rewritten:
            print(f"The rewrite failed, so the question was searched as typed: {rewritten['failed']}")
        elif rewritten["parts"] != [question]:
            print("Searched as: " + " | ".join(rewritten["parts"]))
        show(answer, by_id, names)
        print(f"\n{usage['calls']} model calls so far, ${usage['cost']:.4f}")
        # The standalone question, not the typed one, so a follow-up to a follow-up still knows what it is about.
        history.append({"question": rewritten["question"], "answer": answer.text})
    return history


if __name__ == "__main__":
    paths = [Path(path) for path in sys.argv[1:]] or sorted(EVAL_DOCUMENTS.iterdir())
    parser = Parser(ocr_lang=["eng"])
    documents = [parser.parse(path) for path in paths]
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    chat(build_search(chunks), {chunk.id: chunk for chunk in chunks}, {document.id: document.name for document in documents})
