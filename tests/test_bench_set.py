"""Checks the held-back benchmark set in bench/ (step 23), offline: no model is called.

Every file a question names exists, every quote is in the parser's text of its document exactly once (so the
scorer can find it), every worked-out answer matches the value worked out again from its workbook, and every
not-found question really names no file.
"""
import hashlib
import json
import os
import re
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import pytest
from openpyxl import load_workbook

from parsing.parser import Parser

ROOT = Path(__file__).parent.parent
DOCUMENTS = ROOT / "bench" / "documents"
QUESTIONS = json.loads((ROOT / "bench" / "questions.json").read_text())
LEDGER, TIME, ASSETS = "billing_ledger_2026.xlsx", "timesheets_2026_q3.xlsx", "fixed_asset_register_dunmore.xlsx"


@pytest.fixture(scope="module")
def parsed(pytestconfig):
    """The parser's text of every document a quote comes from. Parsing them takes minutes (one PDF has 186 pages), so
    the text is kept in pytest's cache, keyed by the file, the parser's code and the Docling versions."""
    parser, texts = None, {}
    same_parser = (ROOT / "parsing" / "parser.py").read_bytes() + "".join(
        version(package) for package in ("docling", "docling-core", "docling-parse")).encode()
    for name in sorted({answer["document"] for question in QUESTIONS for answer in question["answers"] if "quote" in answer}):
        path = DOCUMENTS / name
        key = "bench_set/" + hashlib.sha256(path.read_bytes() + same_parser).hexdigest()
        texts[name] = pytestconfig.cache.get(key, None)
        if texts[name] is None:
            parser = parser or Parser(ocr_lang=["eng"], document_timeout=600)
            texts[name] = parser.parse(path).text
            pytestconfig.cache.set(key, texts[name])
    return texts


def sheet(name: str, sheet_name: str) -> list[dict]:
    """A sheet of a benchmark workbook, read with openpyxl alone: one dict per row, keyed by the header."""
    rows = list(load_workbook(DOCUMENTS / name, read_only=True)[sheet_name].iter_rows(values_only=True))
    return [dict(zip(rows[0], row)) for row in rows[1:]]


def test_question_ids_are_unique():
    assert [id for id, count in Counter(question["id"] for question in QUESTIONS).items() if count > 1] == []


def test_every_file_named_exists_and_files_lists_the_answer_documents():
    for question in QUESTIONS:
        documents = {answer["document"] for answer in question["answers"]}
        assert sorted(documents) == question["files"], question["id"]
        for name in documents:
            assert (DOCUMENTS / name).is_file(), (question["id"], name)
        for answer in question["answers"]:
            if "sheet" in answer:
                assert answer["sheet"] in load_workbook(DOCUMENTS / answer["document"], read_only=True).sheetnames


def test_not_found_questions_name_no_answer_and_no_file():
    not_found = [question for question in QUESTIONS if question["type"] == "not_found"]
    assert len(not_found) >= 6
    for question in not_found:
        assert question["answers"] == [] and question["files"] == [], question["id"]


# shortcut: CI's runner has two CPU cores and no GPU, so Docling's layout and table models run about 10 times slower
# there than on a Mac: it got through 126 of the long PDF's 186 pages in 10 minutes. So this one check runs only
# locally, where the parsed text is cached; give it its own CI job with a cached parse if the bench set or the parser
# start changing often.
@pytest.mark.skipif(os.environ.get("CI") == "true", reason="parsing the bench set takes CI over 10 minutes")
def test_every_quote_is_in_the_parsed_text_exactly_once(parsed):
    for question in QUESTIONS:
        for answer in question["answers"]:
            if "quote" in answer:
                found = parsed[answer["document"]].count(answer["quote"])
                assert found == 1, (question["id"], answer["document"], found, answer["quote"])


def test_every_table_math_value_is_worked_out_from_the_workbook():
    clients, invoices = sheet(LEDGER, "Clients"), sheet(LEDGER, "Invoices")
    staff, entries = sheet(TIME, "Staff"), sheet(TIME, "Time entries")
    assets = sheet(ASSETS, "Register")
    sector = {client["Client ID"]: client["Sector"] for client in clients}
    corran = next(client["Client ID"] for client in clients if client["Client name"] == "Corran Shipping Ltd")
    overdue = [invoice for invoice in invoices if invoice["Status"] == "Overdue"]
    partners = {person["Staff ID"]: person["Name"] for person in staff if person["Grade"] == "Partner"}
    non_billable = Counter()
    for entry in entries:
        if entry["Billable"] == "No" and entry["Staff ID"] in partners:
            non_billable[partners[entry["Staff ID"]]] += entry["Hours"]
    (top, hours), (_, runner_up) = non_billable.most_common(2)
    assert hours > runner_up, "a tie would make math-05 ambiguous"
    expected = {
        "math-01": [f"VKR {sum(i['Net (VKR)'] for i in invoices if i['Client ID'] == corran):,}"],
        "math-02": [str(len(overdue)), f"VKR {sum(i['Total (VKR)'] for i in overdue):,.2f}"],
        "math-03": [f"VKR {sum(i['Net (VKR)'] for i in invoices if sector[i['Client ID']] == 'Health care' and '2026-04' <= i['Issue date'][:7] <= '2026-06'):,}"],
        "math-04": [f"{sum(e['Hours'] for e in entries if e['Client'] == 'Tamsin Robotics Ltd' and e['Date'].startswith('2026-08') and e['Billable'] == 'Yes'):g}"],
        "math-05": [top, f"{hours:g}"],
        "math-06": [f"VKR {sum(a['Cost (VKR)'] for a in assets if a['Category'] == 'Vehicles' and a['Site'] == 'Kharun Bay plant' and a['Status'] == 'In use'):,}"]}
    math = [question for question in QUESTIONS if question["type"] == "table_math"]
    assert sorted(question["id"] for question in math) == sorted(expected)
    for question in math:
        # Whole words only, so "31" doesn't match "131": in the key facts, and in the reference answer.
        for text in (" | ".join(question["key_facts"]), question["reference"]):
            missing = [value for value in expected[question["id"]] if not re.search(rf"\b{re.escape(value)}\b", text)]
            assert not missing, (question["id"], missing, text)
        assert all("sheet" in answer and "quote" not in answer for answer in question["answers"]), question["id"]
