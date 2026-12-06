from bisect import bisect_right
from dataclasses import dataclass

@dataclass
class Document:
    id: str
    name: str
    text: str
    page_starts: list[int]

    def page_at(self, position: int) -> int:
        """"Return the page number that holds this character position."""
        return bisect_right(self.page_starts, position)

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
