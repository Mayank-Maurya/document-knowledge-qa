import hashlib
import sys
from pathlib import Path
import pypdfium2 as pdfium

from shapes import Document

def parse_pdf(path: Path) -> Document:
    file_bytes = path.read_bytes()
    document_id = hashlib.sha256(file_bytes).hexdigest()[:16]

    parts = []
    page_starts = []
    position = 0

    with pdfium.PdfDocument(path) as pdf:
        for page in pdf:
            textpage = page.get_textpage()
            page_text = textpage.get_text_bounded()
            textpage.close()
            page.close()

            # pdfium ends each line with "\r\n (windows style); we will use plain "\n"
            page_text = page_text.replace("\r\n", "\n") + "\n"

            page_starts.append(position)
            parts.append(page_text)
            position += len(page_text)

    return Document(
        id=document_id,
        name=path.name,
        text="".join(parts),
        page_starts=page_starts,
    )

# if __name__ == "__main__":
#     document = parse_pdf(Path(sys.argv[1]))

#     print(f"{document.name}: {len(document.page_starts)} pages, " f"{len(document.text):,} characters, id {document.id}")
#     page_ends = document.page_starts[1:] + [len(document.text)]
#     for number, (start, end) in enumerate(zip(document.page_starts, page_ends), start=1):
#         print(f"\n--- page {number} (characters {start} to {end}) ---")
#         print(document.text[start:end][:1000])

#     assert document.page_at(0) == 1
#     assert document.page_at(len(document.text) - 1) == len(document.page_starts)
#     print("\nself-check passed")
    