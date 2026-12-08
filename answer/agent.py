"""Step 14: the agent loop, written out by hand. Instead of one search, the model gets tools and decides what to do
next: search again in other words, read whole pages, list the files, until it can answer.

The model runs nothing. It writes a request for a tool; this code runs the tool and sends the result back, and again,
until the model answers in text or a stopping rule makes it answer from what it has. The answer then goes through the
same marker check (step 9) and checker (step 10) as a one-search answer.

    python -m answer.ask --agent "Who takes over from the person who signed the office lease for the tenant?"

With spreadsheets among the files, it also gets the tables tool (step 15): SQL on every sheet.
"""
import json
from typing import Callable

from answer.checker import check_answer
from answer.citations import MARKER, cite
from answer.model import WRITER_MODEL, Model, ToolModel, call_model, call_with_tools, usage
from answer.tables import Tables
from answer.writer import CONTEXT_BUDGET, INSTRUCTIONS, MAX_ANSWER_TOKENS, passage
from shapes import Answer, Chunk, Document, Hit

MAX_STEPS = 8               # rounds of tool calls before the model must answer
# Tokens in and out over the whole loop: about $0.15 with Sonnet 5.5. The whole conversation is sent again at every
# step, so each step costs more than the one before.
TOKEN_BUDGET = 60_000
# shortcut: read returns at most 10 passages (about 10,000 characters) per call and says how many it left out; let it
# page through a long document if answers need more.
MAX_READ = 10

RULES = INSTRUCTIONS + """

You don't see any passages yet: find them with the tools.
- search(query): the best passages for a query. Search for one fact at a time, in words a document would use. If a search misses, try other words.
- read(document, pages): every passage on those pages of a document, for the text around a passage you found.
- list_documents(): the documents, their pages, and the sheet on each page of a spreadsheet.
Each passage comes with a marker such as [P3], numbered across the whole conversation: cite those. When one fact tells you what to look for next, search for that. Answer as soon as the passages answer the question."""

TABLE_RULES = """
For a spreadsheet, use query_table(sql) to count, add up, filter or join its rows: never count or add up rows by reading them. A query's result is a passage with its own marker: cite it."""

FINISH = "You have no tool steps left. Answer now from the passages you have, following every rule."


def tool(name: str, description: str, **parameters: dict) -> dict:
    """One tool definition, in the OpenAI shape OpenRouter accepts. Every parameter is required."""
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": parameters, "required": list(parameters)}}}


TOOLS = [tool("search", "The best passages for a query, from all the documents.",
              query={"type": "string", "description": "what to look for, in words a document would use"}),
         tool("read", "Every passage on some pages of one document, in order.",
              document={"type": "string", "description": "the document's name, as list_documents gives it"},
              pages={"type": "array", "items": {"type": "integer"}, "description": "page numbers, from 1"}),
         tool("list_documents", "The documents' names and pages, and the sheet on each page of a spreadsheet.")]


def query_tool(tables: Tables) -> dict:
    """The tables tool (step 15). Its description holds every table's columns and first rows, to write SQL from."""
    return tool("query_table", "Run one read-only SQL SELECT (DuckDB) on these spreadsheet tables. Include _row when "
                "you list rows, so the answer can point to them. A mistake comes back as the result: fix the query and "
                "try again.\n\n" + tables.describe(), sql={"type": "string", "description": "one SELECT statement"})


def list_documents(documents: list[Document]) -> str:
    """One line per document: its name, its pages and, for a spreadsheet, the sheet on each page."""
    lines = []
    for document in documents:
        line = f"{document.name}: {len(document.page_starts)} page{'s' if len(document.page_starts) > 1 else ''}"
        sheets = [f"page {document.page_at(start)} is {name}" for name, (start, _) in document.sheets().items()]
        lines.append(line + (", one sheet per page: " + ", ".join(sheets) if sheets else ""))
    return "\n".join(lines)


def read(name: str, pages: list, documents: list[Document], chunks: list[Chunk]) -> list[Chunk] | str:
    """The chunks on those pages of the named document, in order. A str says what was wrong, for the model to fix."""
    document = next((document for document in documents if document.name == name), None)
    if not document:
        return f"No document is named {name!r}. The documents are: {', '.join(d.name for d in documents)}."
    last = len(document.page_starts)
    if not pages or not all(isinstance(page, int) and 1 <= page <= last for page in pages):
        return f"{name} has pages 1 to {last}: ask for some of those."
    return [chunk for chunk in chunks if chunk.doc_id == document.id and chunk.page in pages]


def answer(question: str, search: Callable[..., list[Hit]], documents: list[Document], by_id: dict[str, Chunk],
           history: list[dict] = (), tables: Tables | None = None, model: ToolModel = call_with_tools,
           judge: Model = call_model, trace: dict | None = None) -> Answer:
    """Let the model search, read and list until it answers, then check the markers and every cited sentence.
    history is the earlier turns of a conversation; tables the spreadsheets' sheets, which add the tables tool. A query
    result is added to by_id as a chunk, so its citation is mapped and checked like any other. Given a trace, each tool
    call goes in trace["steps"], each search in trace["searches"], every passage shown in trace["passages"], and the
    step count and stop reason in trace["agent"]."""
    names = {document.id: document.name for document in documents}
    with_tables = bool(tables and tables.tables)
    tools = TOOLS + [query_tool(tables)] if with_tables else TOOLS
    shown = []          # chunk ids in the order the model first saw them: [P1] is shown[0]

    def show(chunks: list[Chunk]) -> tuple[str, str]:
        """The passages as the model sees them, each under its marker, and a short note of the markers. A passage
        already shown keeps its first marker and isn't sent again."""
        texts, markers = [], []
        for chunk in chunks:
            if chunk.id in shown:
                marker = f"P{shown.index(chunk.id) + 1}"
                markers.append(f"{marker} again")
                texts.append(f"[{marker}] was shown above.")
            else:
                shown.append(chunk.id)
                markers.append(f"P{len(shown)}")
                texts.append(passage(len(shown), chunk, names))
        return "\n\n".join(texts) or "Nothing found.", ", ".join(markers) or "nothing"

    def use(name: str, arguments: dict) -> tuple[str, str]:
        """Run one tool: (what the model gets back, a short note for the trace). Mistakes go back to the model."""
        if name == "search" and isinstance(arguments.get("query"), str):
            return show([by_id[hit.chunk_id] for hit in search(arguments["query"], trace)[:CONTEXT_BUDGET]])
        if name == "read":
            found = read(arguments.get("document"), arguments.get("pages"), documents, list(by_id.values()))
            if isinstance(found, str):
                return found, found
            text, note = show(found[:MAX_READ])
            if len(found) > MAX_READ:
                left = f"{len(found) - MAX_READ} more passages on these pages were left out: read fewer pages at a time."
                if len(set(arguments["pages"])) == 1:        # one page can't be split further
                    left = f"{len(found) - MAX_READ} more passages on this page were left out: search for those you need."
                return f"{text}\n\n{left}", f"{note}; {left}"
            return text, note
        if name == "list_documents":
            return list_documents(documents), f"{len(documents)} documents"
        if name == "query_table" and with_tables and isinstance(arguments.get("sql"), str):
            found = tables.query(arguments["sql"])
            if isinstance(found, str):
                return found, found
            by_id[found.id] = found
            text, note = show([found])
            rows = sum(line.startswith("|") for line in found.text.splitlines()) - 2      # less the header and its rule
            return text, f"{note}: {rows} row{'s' if rows != 1 else ''}"
        mistake = f"{name} is not a tool, or its arguments are wrong: {json.dumps(arguments)}"
        return mistake, mistake

    def without_tools(model_name: str, messages: list[dict], max_tokens: int) -> str:
        """The same model given no tools, so it can only answer in text."""
        return model(model_name, messages, max_tokens, [])["content"]

    earlier = "".join(f"Earlier question: {turn['question']}\nEarlier answer: {MARKER.sub('', turn['answer'])}\n\n"
                      for turn in history)
    messages = [{"role": "system", "content": RULES + (TABLE_RULES if with_tables else "")},
                {"role": "user", "content": f"{earlier}Question: {question}"}]
    started = usage["prompt_tokens"] + usage["completion_tokens"]
    steps, stop = 0, "it answered"
    reply = model(WRITER_MODEL, messages, MAX_ANSWER_TOKENS, tools)
    while reply.get("tool_calls"):
        steps += 1
        messages.append(reply)
        for call in reply["tool_calls"]:
            name = call["function"]["name"]
            try:
                arguments = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError as error:
                arguments = call["function"]["arguments"]
                result = note = f"The arguments aren't valid JSON: {error}"
            else:
                result, note = use(name, arguments if isinstance(arguments, dict) else {})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            if trace is not None:
                trace.setdefault("steps", []).append({"step": steps, "tool": name, "arguments": arguments, "result": note})
        spent = usage["prompt_tokens"] + usage["completion_tokens"] - started
        if steps == MAX_STEPS or spent > TOKEN_BUDGET:
            if steps == MAX_STEPS:
                stop = f"it reached the limit of {MAX_STEPS} steps"
            else:
                stop = f"it used {spent:,} tokens, over the budget of {TOKEN_BUDGET:,}"
            messages.append({"role": "user", "content": FINISH})
            reply = {"role": "assistant", "content": without_tools(WRITER_MODEL, messages, MAX_ANSWER_TOKENS)}
            break
        reply = model(WRITER_MODEL, messages, MAX_ANSWER_TOKENS, tools)

    if trace is not None:
        trace["passages"] = {f"P{number}": chunk_id for number, chunk_id in enumerate(shown, start=1)}
        trace["agent"] = {"steps": steps, "stop": stop}
    return check_answer(cite(reply["content"], messages, shown, without_tools), by_id, judge)
