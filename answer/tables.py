"""Step 15: the tables tool. Every sheet of every spreadsheet goes into one in-memory DuckDB database, one table per
sheet, so the agent (step 14) can count, sum, filter and join rows with SQL instead of reading them.

A query's result becomes a passage like any other, under the next [P] marker: the file and sheet, the SQL, and the
rows it returned. So the answer cites it, and the checker (step 10) checks the answer's numbers against it.

    python -m answer.tables "SELECT status, count(*) FROM invoices GROUP BY status"    # the eval spreadsheet
"""
import csv
import hashlib
import re
import sys
import threading
from decimal import Decimal
from pathlib import Path

import duckdb
from openpyxl import load_workbook

from shapes import Chunk, Document

SPREADSHEETS = {".xlsx", ".csv"}
MAX_ROWS = 50             # rows of a result the model gets: enough for a listing, too few to read a whole sheet
SAMPLE_ROWS = 3           # rows shown with each table's columns, so the model sees what the values look like
QUERY = "-sql-"           # in the id of every query result's passage
QUERY_SECONDS = 10        # a query still running after this is stopped, so a runaway join can't hang the agent
MAX_CHARACTERS = 10_000   # a result's text is cut here: a huge cell, or string_agg over every row, can't flood the prompt


def snake(text: str, fallback: str) -> str:
    """"Net (AZD)" -> "net_azd": lowercase letters, digits and underscores, so SQL needs no quotes around it."""
    name = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return name if name and not name[0].isdigit() else f"{fallback}_{name}".strip("_")


def number(text: str) -> int | float | str | None:
    """A CSV cell as the number it holds, or as text: "4000" -> 4000, "92.25" -> 92.25, "" -> None."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text or None


def sheets_of(path: Path) -> dict[str, list[tuple]]:
    """Each sheet's rows, the header first, as Python values. A CSV file is one sheet, named after the file."""
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as file:
            return {path.stem: [tuple(number(cell) for cell in row) for row in csv.reader(file)]}
    workbook = load_workbook(path, read_only=True, data_only=True)       # data_only: a formula's value, not the formula
    return {sheet.title: list(sheet.iter_rows(values_only=True)) for sheet in workbook.worksheets}


def column_type(values: list) -> str:
    """BIGINT if every value is a whole number, DOUBLE if every value is a number, otherwise VARCHAR (text)."""
    values = [value for value in values if value is not None]
    if values and all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return "BIGINT"
    if values and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
        return "DOUBLE"
    return "VARCHAR"


def cell(value) -> str:
    """A value as text: a whole number without ".0", and others rounded to 4 decimals, so 0.1 + 0.2 shows as 0.3."""
    if isinstance(value, (float, Decimal)):
        value = round(float(value), 4)
        return str(int(value)) if value.is_integer() else str(value)
    return "" if value is None else str(value)


def markdown(columns: list[str], rows: list[tuple]) -> str:
    """Rows as a Markdown table, the way the parser writes tables."""
    lines = [columns, ["-"] * len(columns)] + [[cell(value) for value in row] for row in rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


class Tables:
    """The sheets of the spreadsheets among some files, one DuckDB table each, in memory and read-only to SQL."""

    def __init__(self, paths: list[Path], documents: list[Document]):
        """paths are the files; documents the same files parsed (step 1), to say where each sheet is in its text."""
        self.database = duckdb.connect(":memory:")
        self.tables = {}        # table name -> {"document", "sheet", "columns": [(name, type, header)], "rows"}
        by_name = {document.name: document for document in documents}
        for path in paths:
            if path.suffix.lower() in SPREADSHEETS:
                for sheet, rows in sheets_of(path).items():
                    self.load(by_name[path.name], sheet, rows)
        # Loaded: now no SQL may read or write a file or use more than 1 GB (DuckDB's default is most of the machine's
        # memory), and the lock stops SQL from changing either back.
        self.database.execute("SET memory_limit = '1GB'")
        self.database.execute("SET enable_external_access = false")
        self.database.execute("SET lock_configuration = true")

    def load(self, document: Document, sheet: str, rows: list[tuple]) -> None:
        """One sheet into one table: the first row with anything in it is the header. Each row keeps its row number
        in the sheet as _row, so an answer can point to it."""
        numbered = [(number, row) for number, row in enumerate(rows, start=1)
                    if any(value not in (None, "") for value in row)]
        if not numbered:
            return
        (_, header), body = numbered[0], numbered[1:]
        names = []
        for position, text in enumerate(header, start=1):
            name = snake(text or "", "column") or f"column_{position}"
            names.append(name if name not in names else f"{name}_{position}")
        cells = [[row[i] if i < len(row) else None for i in range(len(names))] for _, row in body]
        types = [column_type([values[i] for values in cells]) for i in range(len(names))]
        cells = [[str(value) if kind == "VARCHAR" and value is not None else value for value, kind in zip(values, types)]
                 for values in cells]
        table = base = snake(sheet, "sheet")
        number = 2
        while table in self.tables:            # "Data 2026" and "Data-2026", or two files with a "Sheet1"
            table, number = f"{base}_{number}", number + 1
        # Names in quotes, so a sheet or column called "Order" or "Group" works too.
        self.database.execute(f'CREATE TABLE "{table}" (_row INTEGER, '
                              + ", ".join(f'"{name}" {kind}' for name, kind in zip(names, types)) + ")")
        self.database.executemany(f'INSERT INTO "{table}" VALUES ({", ".join(["?"] * (len(names) + 1))})',
                                  [[number, *values] for (number, _), values in zip(body, cells)])
        self.tables[table] = {"document": document, "sheet": sheet, "rows": len(body),
                              "columns": list(zip(names, types, [str(text or "") for text in header]))}

    def describe(self) -> str:
        """For each table: its file and sheet, its columns (with the sheet's own header where it differs) and a few
        rows, for the model to write SQL from."""
        parts = []
        for table, about in self.tables.items():
            columns = ", ".join(f"{name} {kind}" + (f' ("{header}")' if header.lower() != name else "")
                                for name, kind, header in about["columns"])
            sample = self.database.execute(f'SELECT * FROM "{table}" LIMIT {SAMPLE_ROWS}')
            parts.append(f"Table {table}: {about['document'].name}, sheet {about['sheet']}, {about['rows']} rows\n"
                         f"Columns: _row INTEGER (the row number in the sheet), {columns}\n"
                         + markdown([column[0] for column in sample.description], sample.fetchall()))
        return "\n\n".join(parts)

    def query(self, sql: str) -> Chunk | str:
        """Run one SELECT and return its result as a passage: the file and sheet, the SQL, and at most MAX_ROWS rows.
        Anything else, or a query that fails or runs too long, returns a str saying what was wrong, for the model to fix
        its query."""
        timer = threading.Timer(QUERY_SECONDS, self.database.interrupt)
        try:
            statements = self.database.extract_statements(sql)      # DuckDB's own parser, not a pattern
            if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                return "Send exactly one SELECT statement, and nothing else."
            # SQL names are the same in any case: "FROM Clients" reads clients.
            named = {name.lower() for name in self.database.get_table_names(sql)}
            used = [table for table in self.tables if table in named]
            if not used:
                return f"The query reads none of the tables: {', '.join(self.tables)}."
            timer.start()
            result = self.database.execute(sql)
            rows = result.fetchmany(MAX_ROWS + 1)
        except duckdb.Error as error:               # a query the timer interrupted is one too
            return f"The query failed: {error}"
        finally:
            timer.cancel()
        columns = [column[0] for column in result.description]
        text, notes = f"SQL: {sql}\n\n{markdown(columns, rows[:MAX_ROWS])}", []
        if len(text) > MAX_CHARACTERS:
            text = text[:MAX_CHARACTERS] + " …"
            notes.append(f"The result was cut at {MAX_CHARACTERS:,} characters: ask for fewer or shorter values.")
        if len(rows) > MAX_ROWS:
            notes.append(f"Only the first {MAX_ROWS} rows are shown: count or add up rows in SQL instead of listing them.")
        text += "".join(f"\n\n{note}" for note in notes)
        # The passage's place in the text is the sheets it reads. shortcut: a count or a sum cites the whole sheet and
        # the query, not each row it added up, and a query across two files points to the first file's sheets only;
        # cite each row a listing shows, by its _row, if answers need finer citations.
        document = self.tables[used[0]]["document"]
        spans = [self.span(table) for table in used if self.tables[table]["document"] is document]
        start, end = min(span[0] for span in spans), max(span[1] for span in spans)
        sheets = " and ".join(self.tables[table]["sheet"] for table in used)
        return Chunk(id=f"{document.id}{QUERY}{hashlib.sha256(sql.encode()).hexdigest()[:8]}", doc_id=document.id,
                     start=start, end=end, page=document.page_at(start), heading=f"Query on {sheets}",
                     table_header="", text=text)

    def span(self, table: str) -> tuple[int, int]:
        """Where the table's sheet is in its document's parsed text: the sheet's page, or the whole text of a CSV."""
        about = self.tables[table]
        return about["document"].sheets().get(about["sheet"], (0, len(about["document"].text)))


if __name__ == "__main__":
    from store.db import source_files
    from store.index import load_files

    paths = [Path(path) for path in sys.argv[2:]] or [Path(__file__).parent.parent / "eval" / "documents" / "client_ledger.xlsx"]
    documents, _ = load_files(paths)
    tables = Tables(source_files([document.id for document in documents]), documents)
    print(tables.describe() + "\n")
    found = tables.query(sys.argv[1])
    print(found if isinstance(found, str) else f"{found.heading}, characters {found.start} to {found.end}\n{found.text}")
