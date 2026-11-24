import re
import sys
from pathlib import Path

from parsing.parser import Parser
from shapes import Chunk, Document

BLOCK = re.compile(r"[^\n]+(?:\n[^\n]+)*")        # lines with no blank line between them
HEADING = re.compile(r"(#{1,6}) (.+)")             # "## 2. Termination"
TABLE_RULE = re.compile(r"\|(\s*:?-+:?\s*\|)+")    # "| - | - |", the line under a table's header
IMAGE = "<!-- image -->"


def chunk_document(document: Document, max_size: int = 1000) -> list[Chunk]:
    """Cut a parsed document along its headings, paragraphs and table rows."""
    chunks = []
    headings = []     # (level, title) of the headings above, e.g. [(1, "Services Agreement"), (2, "2. Termination")]
    group = []        # (start, end) of paragraphs waiting to become one chunk

    for block in BLOCK.finditer(document.text):
        text = block.group()
        start, end = block.span()
        heading = HEADING.fullmatch(text)
        is_table = text.startswith("|")

        if group and (heading or is_table or not fits(document, group, start, end, max_size)):
            chunks += paragraph_chunks(document, group, headings, max_size)
            group = []

        if heading:
            level = len(heading.group(1))
            headings = [(above, title) for above, title in headings if above < level]
            headings.append((level, heading.group(2).strip()))
        elif is_table:
            chunks += table_chunks(document, start, end, headings, max_size)
        elif text.strip() != IMAGE:
            group.append((start, end))

    chunks += paragraph_chunks(document, group, headings, max_size)

    for number, chunk in enumerate(chunks):
        chunk.id = f"{document.id}-{number:04d}"
    return chunks


def fits(document: Document, group: list[tuple[int, int]], start: int, end: int, max_size: int) -> bool:
    """Can this paragraph join the group: same page, and still within max_size?"""
    group_start = group[0][0]
    return document.page_at(start) == document.page_at(group_start) and end - group_start <= max_size


def make_chunk(document: Document, start: int, end: int, headings: list[tuple[int, str]],
               table_header: str = "") -> Chunk:
    return Chunk(
        id="",
        doc_id=document.id,
        start=start,
        end=end,
        page=document.page_at(start),
        heading=" > ".join(title for _, title in headings),
        table_header=table_header,
        text=document.text[start:end],
    )


def paragraph_chunks(document: Document, group: list[tuple[int, int]], headings: list[tuple[int, str]],
                     max_size: int) -> list[Chunk]:
    if not group:
        return []
    pieces = split_long(document.text, group[0][0], group[-1][1], max_size)
    return [make_chunk(document, start, end, headings) for start, end in pieces]


def split_long(text: str, start: int, end: int, max_size: int) -> list[tuple[int, int]]:
    """Cut start..end into pieces of at most max_size, at a line break or space where possible."""
    pieces = []
    while end - start > max_size:
        cut = text.rfind("\n", start, start + max_size)
        if cut <= start:
            cut = text.rfind(" ", start, start + max_size)
        if cut <= start:
            cut = start + max_size
        pieces.append((start, cut))
        start = cut
        while start < end and text[start] in " \n":
            start += 1
    if start < end:
        pieces.append((start, end))
    return pieces


def table_chunks(document: Document, start: int, end: int, headings: list[tuple[int, str]],
                 max_size: int) -> list[Chunk]:
    """Groups of whole rows, each chunk carrying the table's header row."""
    lines = document.text[start:end].split("\n")
    header_lines = 2 if len(lines) > 1 and TABLE_RULE.fullmatch(lines[1]) else 0
    if header_lines == len(lines):
        return [make_chunk(document, start, end, headings)]

    table_header = "\n".join(lines[:header_lines])
    chunks = []
    position = start + sum(len(line) + 1 for line in lines[:header_lines])
    rows_start = position
    for line in lines[header_lines:]:
        line_end = position + len(line)
        if line_end - rows_start > max_size and position > rows_start:
            chunks.append(make_chunk(document, rows_start, position - 1, headings, table_header))
            rows_start = position
        position = line_end + 1
    chunks.append(make_chunk(document, rows_start, end, headings, table_header))
    return chunks


if __name__ == "__main__":
    document = Parser(ocr_lang=["eng"]).parse(Path(sys.argv[1]))
    chunks = chunk_document(document)

    print(f"{document.name}: {len(document.text):,} characters -> {len(chunks)} chunks\n")
    for chunk in chunks[:5]:
        print(f"--- {chunk.id} | page {chunk.page} | characters {chunk.start} to {chunk.end} ---")
        print(chunk.search_text[:400])
        print()

    for chunk in chunks:
        assert chunk.text == document.text[chunk.start:chunk.end]
    print("self-check passed: every chunk's text is an exact slice of the document")