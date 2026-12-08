import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import pytest
from openpyxl import Workbook, load_workbook

import answer.agent as agent
import answer.tables
from answer.tables import MAX_CHARACTERS, MAX_ROWS, Tables
from shapes import Chunk, Document, Hit

EVAL = Path(__file__).parent.parent / "eval"
QUESTIONS = {question["id"]: question for question in json.loads((EVAL / "questions.json").read_text())}

# The parsed text of the workbook below: one page per sheet, each headed the way the parser heads it.
CLIENTS = "## Sheet: Clients\n\n| Client ID | Partner |\n| - | - |\n| C1 | Osei |\n\n"
INVOICES = "## Sheet: Invoices 2026\n\n| Invoice | Client ID | Net (AZD) |\n| - | - | - |\n| I1 | C1 | 100 |\n\n"
BOOK = Document(id="book", name="book.xlsx", text=CLIENTS + INVOICES, page_starts=[0, len(CLIENTS)])
RATES = Document(id="rates", name="rates.csv", text="| Service | Rate |\n| - | - |\n| Audit | 900 |\n", page_starts=[0])


@pytest.fixture
def tables(tmp_path) -> Tables:
    workbook = Workbook()
    clients = workbook.active
    clients.title = "Clients"
    for row in [["Client ID", "Partner"], ["C1", "Osei"], ["C2", "Varga"]]:
        clients.append(row)
    clients["A5"], clients["B5"] = "C3", "Osei"                     # row 4 left empty
    invoices = workbook.create_sheet("Invoices 2026")
    invoices.append(["Invoice", "Client ID", "Net (AZD)", "VAT (AZD)", "Hours"])
    for number in range(1, 61):
        invoices.append([f"I{number}", f"C{number % 3 + 1}", 100 * number, 0.1 * number, "n/a" if number == 7 else number])
    workbook.save(tmp_path / "book.xlsx")
    (tmp_path / "rates.csv").write_text("Service,Rate\nAudit,900\nPayroll,45.5\n")
    (tmp_path / "notes.md").write_text("not a spreadsheet")
    return Tables([tmp_path / "book.xlsx", tmp_path / "rates.csv", tmp_path / "notes.md"], [BOOK, RATES])


def test_each_sheet_is_a_table_with_plain_names_its_row_numbers_and_typed_columns(tables):
    assert list(tables.tables) == ["clients", "invoices_2026", "rates"]
    columns = tables.database.execute("DESCRIBE invoices_2026").fetchall()
    assert [(name, kind) for name, kind, *_ in columns] == [
        ("_row", "INTEGER"), ("invoice", "VARCHAR"), ("client_id", "VARCHAR"), ("net_azd", "BIGINT"),
        ("vat_azd", "DOUBLE"), ("hours", "VARCHAR")]                       # one "n/a" makes hours text
    # the empty row is skipped, but every row keeps its number in the sheet
    assert tables.database.execute("SELECT _row, client_id FROM clients").fetchall() == [(2, "C1"), (3, "C2"), (5, "C3")]
    assert tables.database.execute("SELECT service, rate FROM rates").fetchall() == [("Audit", 900.0), ("Payroll", 45.5)]


def test_the_description_gives_each_tables_file_sheet_columns_headers_and_first_rows(tables):
    described = tables.describe()
    assert "Table invoices_2026: book.xlsx, sheet Invoices 2026, 60 rows" in described
    assert ('Columns: _row INTEGER (the row number in the sheet), invoice VARCHAR, client_id VARCHAR ("Client ID"), '
            'net_azd BIGINT ("Net (AZD)"), vat_azd DOUBLE ("VAT (AZD)"), hours VARCHAR') in described
    assert "| 2 | I1 | C2 | 100 | 0.1 | 1 |\n| 3 | I2 | C3 | 200 | 0.2 | 2 |\n| 4 | I3 | C1 | 300 | 0.3 | 3 |" in described
    assert "| 5 | I4 |" not in described                                      # three sample rows only
    assert "Table rates: rates.csv, sheet rates, 2 rows" in described


def test_a_query_result_is_a_passage_on_the_sheets_it_reads(tables):
    count = tables.query("SELECT count(*) AS invoices, sum(vat_azd) AS vat FROM invoices_2026 WHERE client_id = 'C1'")
    assert isinstance(count, Chunk)
    assert (count.doc_id, count.start, count.end, count.page) == ("book", len(CLIENTS), len(BOOK.text), 2)
    assert count.heading == "Query on Invoices 2026"
    assert count.text == ("SQL: SELECT count(*) AS invoices, sum(vat_azd) AS vat FROM invoices_2026 WHERE client_id = "
                          "'C1'\n\n| invoices | vat |\n| - | - |\n| 20 | 63 |")      # 0.3 + 0.6 + ...: 63, not 62.99999...
    joined = tables.query("SELECT c.partner, count(*) FROM invoices_2026 i JOIN clients c ON i.client_id = c.client_id "
                          "GROUP BY c.partner ORDER BY c.partner")
    assert (joined.start, joined.end, joined.heading) == (0, len(BOOK.text), "Query on Clients and Invoices 2026")
    assert "| Osei | 40 |\n| Varga | 20 |" in joined.text
    assert tables.query("SELECT * FROM rates").start == 0 and tables.query("SELECT * FROM rates").end == len(RATES.text)
    assert tables.query("SELECT 1 FROM clients").id == tables.query("SELECT 1 FROM clients").id != joined.id


def test_numbers_are_shown_the_way_a_person_writes_them(tables):
    noisy = tables.query("SELECT vat_azd * 3 AS a, vat_azd * 10 AS b, net_azd::DECIMAL(10, 2) AS c FROM invoices_2026 "
                         "WHERE _row = 2")
    assert noisy.text.endswith("| 0.3 | 1 | 100 |")            # not 0.30000000000000004, 1.0 or 100.00


def test_a_long_result_is_cut_with_a_note(tables):
    listing = tables.query("SELECT _row, invoice FROM invoices_2026")
    assert f"| {MAX_ROWS + 1} | I{MAX_ROWS} |" in listing.text and f"| I{MAX_ROWS + 1} |" not in listing.text
    assert listing.text.endswith(f"Only the first {MAX_ROWS} rows are shown: count or add up rows in SQL instead of "
                                 "listing them.")


@pytest.mark.parametrize("sql", ["DROP TABLE clients", "INSERT INTO clients VALUES (9, 'C9', 'X')",
                                 "SET enable_external_access = true", "PRAGMA version",
                                 "SELECT 1 FROM clients; DROP TABLE clients"])
def test_only_one_select_is_run(tables, sql):
    assert tables.query(sql).startswith("Send exactly one SELECT statement")
    assert tables.database.execute("SELECT count(*) FROM clients").fetchone() == (3,)


def test_a_query_that_runs_too_long_is_stopped_and_the_database_still_works(tables, monkeypatch):
    monkeypatch.setattr(answer.tables, "QUERY_SECONDS", 0.5)
    started = time.perf_counter()
    assert tables.query("SELECT count(*) FROM clients, range(200000000000)").startswith("The query failed: INTERRUPT")
    assert time.perf_counter() - started < 5
    assert tables.query("SELECT count(*) FROM clients").text.endswith("| 3 |")


def test_a_huge_result_is_cut_with_a_note(tables):
    huge = tables.query("SELECT repeat('x', 5000000) AS big FROM clients")
    assert len(huge.text) < MAX_CHARACTERS + 100
    assert huge.text.endswith(f"The result was cut at {MAX_CHARACTERS:,} characters: ask for fewer or shorter values.")


def test_sql_may_use_at_most_1_gb_of_memory(tables):
    setting = "SELECT value FROM duckdb_settings() WHERE name = 'memory_limit'"
    limited = duckdb.connect()
    limited.execute("SET memory_limit = '1GB'")
    assert tables.database.execute(setting).fetchone() == limited.execute(setting).fetchone()
    with pytest.raises(duckdb.Error, match="locked"):
        tables.database.execute("SET memory_limit = '50GB'")


def test_sql_cannot_read_files_or_turn_file_access_back_on(tables, tmp_path):
    assert tables.query(f"SELECT * FROM read_csv('{tmp_path / 'rates.csv'}')").startswith("The query failed")
    with pytest.raises(duckdb.Error, match="locked"):
        tables.database.execute("SET enable_external_access = true")


def test_table_names_match_in_any_case(tables):
    assert tables.query("SELECT count(*) FROM Clients").text.endswith("| 3 |")


def test_sheets_named_like_sql_words_or_with_clashing_names_still_load(tmp_path):
    workbook = Workbook()
    workbook.active.title = "Order"
    for sheet in [workbook.active] + [workbook.create_sheet(title) for title in ("Data 2026", "Data-2026", "Data_2026")]:
        sheet.append(["Item"])
        sheet.append([sheet.title])
    workbook.save(tmp_path / "odd.xlsx")
    tables = Tables([tmp_path / "odd.xlsx"], [Document(id="odd", name="odd.xlsx", text="x", page_starts=[0])])
    assert list(tables.tables) == ["order", "data_2026", "data_2026_2", "data_2026_3"]
    assert "Table order: odd.xlsx, sheet Order, 1 rows" in tables.describe()
    assert tables.query('SELECT item FROM "Order"').text.endswith("| Order |")
    assert tables.query("SELECT item FROM data_2026_3").text.endswith("| Data_2026 |")


def test_mistakes_come_back_as_text_for_the_model_to_fix(tables):
    assert tables.query("SELECT nope FROM clients").startswith("The query failed: Binder Error")
    assert tables.query("SELECT 1 + 1") == "The query reads none of the tables: clients, invoices_2026, rates."


def tool_call(name: str, **arguments) -> dict:
    return {"id": f"call-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def test_the_agent_gets_the_tables_tool_and_cites_a_query_result_like_any_passage(tables):
    sent = []
    replies = [{"role": "assistant", "content": None, "tool_calls": [
                   tool_call("query_table", sql="SELECT count(*) AS invoices FROM invoices_2026 WHERE client_id = 'C1'")]},
               {"role": "assistant", "content": "Client C1 has 25 invoices [P1]."}]

    def model(model_name: str, messages: list[dict], max_tokens: int, tools: list[dict]) -> dict:
        sent.append((list(messages), tools))
        return replies.pop(0)

    def no_judge(model_name: str, messages: list[dict], max_tokens: int) -> str:
        raise AssertionError("the number check should decide")
    by_id, trace = {}, {}
    result = agent.answer("How many invoices does C1 have?", lambda query, trace=None: [], [BOOK, RATES], by_id,
                          tables=tables, model=model, judge=no_judge, trace=trace)
    (first_messages, tools), (second_messages, _) = sent
    query_tool = next(tool for tool in tools if tool["function"]["name"] == "query_table")
    assert tables.describe() in query_tool["function"]["description"]
    assert "query_table" in first_messages[0]["content"]
    shown = second_messages[-1]["content"]
    assert shown.startswith("[P1] book.xlsx, page 2\nQuery on Invoices 2026\nSQL: SELECT count(*)")
    chunk_id = result.citations["P1"]
    assert "-sql-" in chunk_id and by_id[chunk_id].text.endswith("| 20 |")
    assert trace["steps"][0]["result"] == "P1: 1 row"
    verdict, = result.verdicts                    # the checker checks the answer's numbers against the query's result
    assert not verdict.supported and verdict.reason == "not in the passage: 25"


def test_without_spreadsheets_there_is_no_tables_tool():
    sent = []

    def model(model_name: str, messages: list[dict], max_tokens: int, tools: list[dict]) -> dict:
        sent.append(tools)
        return {"role": "assistant", "content": "The documents don't say."}
    agent.answer("q", lambda query, trace=None: [], [RATES], {}, model=model)
    assert [tool["function"]["name"] for tool in sent[0]] == ["search", "read", "list_documents"]


def ledger(sheet: str) -> list[dict]:
    """A sheet of the eval spreadsheet, read with openpyxl alone: one dict per row, keyed by the header."""
    rows = list(load_workbook(EVAL / "documents" / "client_ledger.xlsx", read_only=True)[sheet].iter_rows(values_only=True))
    return [dict(zip(rows[0], row)) for row in rows[1:]]


def test_every_table_math_key_fact_holds_the_value_worked_out_from_the_spreadsheet():
    clients, invoices = ledger("Clients"), ledger("Invoices")
    sector = {client["Client ID"]: client["Sector"] for client in clients}
    by_service = defaultdict(int)
    for invoice in invoices:
        by_service[invoice["Service"]] += invoice["Net (AZD)"]
    top_service = max(by_service, key=by_service.get)
    unpaid_vat = round(sum(invoice["VAT (AZD)"] for invoice in invoices if invoice["Status"] == "Unpaid"), 2)
    expected = {
        "math-01": [str(sum(invoice["Status"] == "Overdue" for invoice in invoices))],
        "math-02": [f"AZD {sum(i['Net (AZD)'] for i in invoices if i['Issue date'].startswith('2026-03')):,}"],
        "math-03": [str(sum(client["Partner"] == "M. Osei" for client in clients))],
        "math-04": [f"AZD {unpaid_vat:,.2f}".removesuffix(".00")],
        "math-05": [top_service, f"AZD {by_service[top_service]:,}"],
        "math-06": [f"{count} in {city}" for city, count in Counter(client["City"] for client in clients).items()],
        "math-07": [f"AZD {sum(i['Net (AZD)'] for i in invoices if sector[i['Client ID']] == 'Health care'):,}"],
        "math-08": [str(len({i["Client ID"] for i in invoices if i["Service"] == "Tax health check"}))]}
    math = [question for question in QUESTIONS.values() if question["type"] == "table_math"]
    assert sorted(question["id"] for question in math) == sorted(expected)
    for question in math:
        # Whole words only, so "37" doesn't match "137": in the key facts, and in the reference answer.
        for text in (" | ".join(question["key_facts"]), question["reference"]):
            missing = [value for value in expected[question["id"]] if not re.search(rf"\b{re.escape(value)}\b", text)]
            assert not missing, (question["id"], missing, text)
        assert all("sheet" in answer and "quote" not in answer for answer in question["answers"]), question["id"]
