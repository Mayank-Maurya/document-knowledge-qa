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