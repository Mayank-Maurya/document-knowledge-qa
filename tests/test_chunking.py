from chunking.chunker import chunk_document
from shapes import Document


def make_document(text: str, page_starts: list[int] | None = None) -> Document:
    return Document(id="doc1", name="test.md", text=text, page_starts=page_starts or [0])


def chunk_with(text: str, page_starts: list[int] | None = None, max_size: int = 1000):
    document = make_document(text, page_starts)
    return document, chunk_document(document, max_size=max_size)


GUIDE = """# Tax guide

## Registration

Register within three months.

Late registration costs AED 10,000.

## Rates

| Band | Rate |
| - | - |
| Up to 375,000 | 0% |
| Above 375,000 | 9% |

## Penalties

Penalties apply from day one.
"""


def test_every_chunk_is_an_exact_slice_of_the_document():
    document, chunks = chunk_with(GUIDE)
    assert chunks
    for chunk in chunks:
        assert chunk.text == document.text[chunk.start:chunk.end]


def test_chunks_carry_their_heading_path():
    _, chunks = chunk_with(GUIDE)
    headings = {chunk.text.split("\n")[0]: chunk.heading for chunk in chunks}
    assert headings["Register within three months."] == "Tax guide > Registration"
    assert headings["Penalties apply from day one."] == "Tax guide > Penalties"


def test_paragraphs_in_one_section_share_a_chunk():
    _, chunks = chunk_with(GUIDE)
    registration = [c for c in chunks if c.heading == "Tax guide > Registration"]
    assert len(registration) == 1
    assert "three months" in registration[0].text and "AED 10,000" in registration[0].text


def test_a_new_heading_starts_a_new_chunk():
    _, chunks = chunk_with(GUIDE)
    assert not any("three months" in c.text and "day one" in c.text for c in chunks)


def test_a_deeper_heading_replaces_only_its_own_level():
    _, chunks = chunk_with("# A\n\n## B\n\n### C\n\nText one.\n\n## D\n\nText two.\n")
    assert [c.heading for c in chunks] == ["A > B > C", "A > D"]


def test_headings_that_skip_a_level_replace_each_other():
    _, chunks = chunk_with("## Sheet: Rates\n\nText one.\n\n## Sheet: Customers\n\nText two.\n")
    assert [c.heading for c in chunks] == ["Sheet: Rates", "Sheet: Customers"]


def test_table_chunks_carry_the_header_but_keep_exact_text():
    _, chunks = chunk_with(GUIDE)
    rates = [c for c in chunks if c.heading == "Tax guide > Rates"]
    assert len(rates) == 1
    assert rates[0].table_header == "| Band | Rate |\n| - | - |"
    assert rates[0].text == "| Up to 375,000 | 0% |\n| Above 375,000 | 9% |"
    assert rates[0].search_text.startswith("Tax guide > Rates\n| Band | Rate |")


def test_a_long_table_is_split_into_whole_rows_each_with_the_header():
    rows = "\n".join(f"| ROW-{i:03d} | some value |" for i in range(1, 101))
    _, chunks = chunk_with(f"| Row | Value |\n| - | - |\n{rows}\n", max_size=300)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.table_header == "| Row | Value |\n| - | - |"
        assert len(chunk.text) <= 300
        assert all(line.startswith("| ROW-") and line.endswith("|") for line in chunk.text.split("\n"))
    every_row = "\n".join(chunk.text for chunk in chunks)
    assert all(every_row.count(f"ROW-{i:03d}") == 1 for i in range(1, 101))


def test_a_long_paragraph_is_split_between_words():
    words = " ".join(f"word{i}" for i in range(400))
    document, chunks = chunk_with(words, max_size=200)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 200
        assert not chunk.text.startswith(" ") and not chunk.text.endswith(" ")
    assert " ".join(chunk.text for chunk in chunks) == words


def test_a_chunk_never_crosses_a_page():
    text = "Page one text.\n\nPage two text.\n"
    _, chunks = chunk_with(text, page_starts=[0, text.index("Page two")])
    assert [(c.page, c.text) for c in chunks] == [(1, "Page one text."), (2, "Page two text.")]


def test_image_placeholders_are_skipped():
    _, chunks = chunk_with("Before.\n\n<!-- image -->\n\nAfter.\n", max_size=8)
    assert all("image" not in chunk.text for chunk in chunks)


def test_a_table_with_only_a_header_is_kept():
    _, chunks = chunk_with("| Only | Header |\n| - | - |\n")
    assert len(chunks) == 1
    assert "Only" in chunks[0].text


def test_ids_are_numbered_in_order():
    _, chunks = chunk_with(GUIDE)
    assert [c.id for c in chunks] == [f"doc1-{n:04d}" for n in range(len(chunks))]