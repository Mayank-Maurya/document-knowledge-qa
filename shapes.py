import re
from bisect import bisect_right
from dataclasses import dataclass

SHEET = re.compile(r"## Sheet: (.+)")       # the parser starts each sheet's page with this heading
# Measured on the step-16 experiment's prompts with Haiku 5.5's counts, 10 Dec 2026: 2.5 (3.2 on prose, 2.6 on lists
# full of numbers). The usual rule of 4 counted them as 40% fewer tokens than they were.
CHARS_PER_TOKEN = 2.5

@dataclass
class Document:
    id: str
    name: str
    text: str
    page_starts: list[int]

    def page_at(self, position: int) -> int:
        """"Return the page number that holds this character position."""
        return bisect_right(self.page_starts, position)

    def sheets(self) -> dict[str, tuple[int, int]]:
        """For a spreadsheet, each sheet's name and its characters (start, end): one page each. Empty otherwise."""
        ends = self.page_starts[1:] + [len(self.text)]
        return {match.group(1): (start, end) for start, end in zip(self.page_starts, ends)
                if (match := SHEET.match(self.text, start))}

@dataclass
class Chunk:
    id: str
    doc_id: str
    start: int
    end: int
    page: int
    heading: str
    table_header: str
    text: str

    @property
    def search_text(self) -> str:
        """What gets searched: the heading and table header give the exact text its context."""
        return "\n".join(part for part in (self.heading, self.table_header, self.text) if part)

@dataclass
class Hit:
    chunk_id: str
    score: float
    rank: int
    found_by: str

@dataclass
class Verdict:
    sentence: str                 # one sentence of an answer, with its markers
    supported: bool               # do the passages it cites really say this?
    reason: str

@dataclass
class Answer:
    text: str                     # the model's answer, markers included: "The deposit is AZD 64,500 [P2]."
    citations: dict[str, str]     # each marker the answer uses -> the id of the chunk shown under it, {"P2": "ab12-0007"}
    problems: list[str]           # what was still wrong with the markers after the one retry; empty when valid
    verdicts: list[Verdict]       # one per cited sentence, filled in by the checker (step 10)

@dataclass
class Cell:
    doc_id: str
    question_id: str
    value: str | None             # the answer, in the question's type; None unless answered: silence is never "No" or 0
    condition: str                # what the passage attaches to the answer, "only with the Landlord's consent"; or ""
    answer_type: str              # the question's type: yes/no, choice, date, amount or text
    status: str                   # answered, not found, not applicable, unclear, or needs review (it failed a check)
    citations: list[tuple[int, int]]   # (start, end) in the document's text of each passage the answer cites
    reason: str                   # for needs review: what was wrong with the answer; otherwise ""
    model: str                    # the model that answered
    # Step 17 adds prompt_version and source_hash, step 18 confidence.
