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
