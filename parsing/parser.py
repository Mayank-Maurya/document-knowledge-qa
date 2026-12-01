import sys
from docling.datamodel.base_models import ConversionStatus
from pathlib import Path
from shapes import Document
from parsing.common import file_id
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TesseractCliOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption, ImageFormatOption
from docling_core.types.doc import ContentLayer, DoclingDocument, GroupLabel

LAYERS = { ContentLayer.BODY, ContentLayer.FURNITURE, ContentLayer.NOTES }

class Parser:
    """Turn any file Docling can read into document."""
    def __init__(self, ocr_lang: list[str], document_timeout: float = 120):
        """document_timeout: seconds before Docling gives up on one file, so a huge PDF can't hang the parser."""
        pdf_options = PdfPipelineOptions(
            do_ocr=True,
            do_table_structure=True,
            document_timeout=document_timeout,
            ocr_options=TesseractCliOcrOptions(lang=ocr_lang)
        )
        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=pdf_options)
            }
        )

    def _markdown(self, docling_document: DoclingDocument, page_number: int | None = None) -> str:
        """Markdown for one page, or for the whole document when page_number is None."""
        return docling_document.export_to_markdown(
            page_no=page_number,
            included_content_layers=LAYERS,
            compact_tables=True,
            traverse_pictures=True,
        )

    def _sheet_names(self, docling_document: DoclingDocument) -> dict[int, str]:
        """For a spreadsheet, the sheet name of each page. Empty for every other kind of file."""
        sheets = [group.name for group in docling_document.groups if group.label == GroupLabel.SHEET]
        if len(sheets) != len(docling_document.pages):
            return {}
        return dict(zip(sorted(docling_document.pages), sheets))

    def parse(self, path: Path) -> Document:
        result = self.converter.convert(path)
        if result.status != ConversionStatus.SUCCESS:
            raise RuntimeError(f"{path.name}: {result.status.value}, {result.errors}")
        docling_document = result.document

        if docling_document.pages:
            sheet_names = self._sheet_names(docling_document)
            parts = []
            page_starts = []
            position = 0
            for page_number in sorted(docling_document.pages):
                page_text = self._markdown(docling_document, page_number) + "\n\n"
                if page_number in sheet_names:
                    page_text = f"## Sheet: {sheet_names[page_number]}\n\n" + page_text
                page_starts.append(position)
                parts.append(page_text)
                position += len(page_text)
            text = "".join(parts)
        else:
            text = self._markdown(docling_document)
            page_starts = [0]
        
        return Document(
            id=file_id(path=path),
            text=text,
            page_starts=page_starts,
            name=path.name
        )

if __name__ == "__main__":
    parser = Parser(ocr_lang=["eng"])
    document = parser.parse(Path(sys.argv[1]))

    print(f"{document.name}: {len(document.page_starts)} pages, "
          f"{len(document.text):,} characters, id {document.id}")

    page_ends = document.page_starts[1:] + [len(document.text)]
    for number, (start, end) in enumerate(zip(document.page_starts, page_ends), start=1):
        print(f"\n--- page {number} (characters {start} to {end}) ---")
        print(document.text[start:end][:500])

    assert document.page_at(0) == 1
    assert document.page_at(len(document.text) - 1) == len(document.page_starts)
    print("\nself-check passed")