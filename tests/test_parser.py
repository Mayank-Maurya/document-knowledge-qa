"""Checks the parser on made-up files of every type (built by tests/make_test_files.py).

Each file contains text we know, so each test checks that the right text came out,
on the right page, and that broken files fail loudly instead of returning nothing.
"""
import re
from pathlib import Path

import pytest
from docling.exceptions import ConversionError

from parsing.parser import Parser

FILES = Path(__file__).parent / "files"


@pytest.fixture(scope="module")
def parser():
    # Building the parser is slow, so every test in this file shares one. Slow CI runners need more than
    # the default 120 s for the fifty-page PDF.
    return Parser(ocr_lang=["eng"], document_timeout=600)


def parse(parser, name):
    return parser.parse(FILES / name)


def on_one_line(document, *parts):
    """True if some line of the text contains every one of the parts."""
    return any(all(part in line for part in parts) for line in document.text.splitlines())


def page_of(document, phrase):
    return document.page_at(document.text.index(phrase))


# PDFs

def test_text_pdf_keeps_every_page_in_order(parser):
    document = parse(parser, "text_multipage.pdf")
    assert len(document.page_starts) == 3
    assert "PAGE1-PARA1" in document.text
    assert "PAGE3-PARA5" in document.text
    assert page_of(document, "PAGE3-PARA1") == 3
    assert "Chapter 2: Registration rules" in document.text


def test_pdf_table_keeps_rows_together(parser):
    document = parse(parser, "table.pdf")
    assert on_one_line(document, "Above 375,000", "9%")
    assert "MERGED-NOTE" in document.text


def test_table_over_several_pages_has_no_missing_or_repeated_rows(parser):
    document = parse(parser, "long_table.pdf")
    for i in range(1, 151):
        assert document.text.count(f"ROW-{i:03d}") == 1, f"ROW-{i:03d}"


def test_two_columns_are_read_left_column_first(parser):
    document = parse(parser, "two_columns.pdf")
    positions = [document.text.find(f"S{i:02d}") for i in range(1, 41)]
    assert -1 not in positions
    assert positions == sorted(positions)


def test_fifty_page_pdf(parser):
    document = parse(parser, "fifty_pages.pdf")
    assert len(document.page_starts) == 50
    assert page_of(document, "BIG-50-8") == 50


def test_locked_pdf_fails_loudly(parser):
    with pytest.raises(ConversionError):
        parse(parser, "encrypted.pdf")


def test_broken_file_fails_loudly(parser):
    with pytest.raises(ConversionError):
        parse(parser, "broken.pdf")


# Scans (OCR)

@pytest.mark.parametrize("name", ["scan.pdf", "scan.png", "scan_tilted.png"])
def test_scanned_page_is_read_with_ocr(parser, name):
    document = parse(parser, name)
    assert "penalty for late registration" in document.text


def test_pdf_with_a_text_page_and_a_scanned_page(parser):
    document = parse(parser, "mixed.pdf")
    assert len(document.page_starts) == 2
    assert page_of(document, "MIXED-PAGE-1") == 1
    assert page_of(document, "filing deadline") == 2


# Excel

def test_excel_sheets_become_named_pages(parser):
    document = parse(parser, "workbook.xlsx")
    assert len(document.page_starts) == 3
    assert page_of(document, "## Sheet: Rates") == 1
    assert page_of(document, "## Sheet: Customers") == 2
    assert page_of(document, "## Sheet: Formulas") == 3
    assert "XLS-TITLE" in document.text
    assert "ID-0001" in document.text
    assert "ID-2000" in document.text


def test_empty_sheet_keeps_its_page_and_name(parser):
    document = parse(parser, "edge.xlsx")
    assert len(document.page_starts) == 4
    assert page_of(document, "## Sheet: EmptySheet") == 2
    assert page_of(document, "## Sheet: Third") == 3


def test_saved_formula_result_is_shown(parser):
    document = parse(parser, "edge_cached.xlsx")
    assert re.search(r"\|\s*30\s*\|", document.text)


# PowerPoint and Word

def test_powerpoint_slides_tables_and_notes(parser):
    document = parse(parser, "deck.pptx")
    assert len(document.page_starts) == 3
    assert on_one_line(document, "Above 375,000", "9%")
    assert page_of(document, "SPEAKER-NOTE") == 3


def test_word_numbering_tracked_change_header_and_footer(parser):
    document = parse(parser, "everything.docx")
    assert "1.2." in document.text
    assert "(b)" in document.text
    assert "60 days" in document.text
    assert "30 days" not in document.text
    assert "Confidential draft" in document.text
    assert "Firm name" in document.text


def test_arabic_word_file(parser):
    document = parse(parser, "arabic.docx")
    assert "ضريبة الشركات" in document.text
    assert "تسعة بالمئة" in document.text
    assert on_one_line(document, "أعلى من 375,000", "9%")


# Other text formats

def test_csv(parser):
    document = parse(parser, "rates.csv")
    assert "CSV-ROW" in document.text
    assert "Above 375000" in document.text


def test_html(parser):
    document = parse(parser, "page.html")
    assert "HTML-TITLE" in document.text
    assert on_one_line(document, "Above 375,000", "9%")


def test_markdown(parser):
    document = parse(parser, "notes.md")
    assert "MD-TITLE" in document.text
    assert "second point" in document.text


def test_plain_text(parser):
    document = parse(parser, "notes.txt")
    assert "TXT-CONTENT" in document.text
