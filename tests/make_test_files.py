"""Builds the made-up test files in tests/files/, each with content the tests know.

The files are committed, so you only need this to change or rebuild them. It needs a few
extra packages that the app itself doesn't, so run it like this from the repo folder:

    uv run --no-project --python 3.13 --with reportlab --with pillow --with openpyxl \
        --with python-pptx --with python-docx python tests/make_test_files.py

The scanned pages are drawn with macOS's Arial font, so run it on a Mac.
"""
import re
import zipfile
from pathlib import Path

import docx
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import (BaseDocTemplate, Frame, PageBreak, PageTemplate, Paragraph,
                                SimpleDocTemplate, Table, TableStyle)

OUT = Path(__file__).parent / "files"
OUT.mkdir(exist_ok=True)
styles = getSampleStyleSheet()
grid = [("GRID", (0, 0), (-1, -1), 0.5, colors.black), ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]
width, height = A4

# Ordinary text PDF, 3 pages.
story = []
for p in range(1, 4):
    story.append(Paragraph(f"Chapter {p}: Registration rules", styles["Heading1"]))
    for i in range(1, 6):
        story.append(Paragraph(f"PAGE{p}-PARA{i}. A resident person must register for corporate tax "
                               "within three months of incorporation. " * 2, styles["BodyText"]))
    if p < 3:
        story.append(PageBreak())
SimpleDocTemplate(str(OUT / "text_multipage.pdf"), pagesize=A4).build(story)

# PDF with a table, including a cell merged across three columns.
rows = [["Band", "Rate", "Note"],
        ["Up to 375,000", "0%", "Small business relief"],
        ["Above 375,000", "9%", "Standard rate"],
        ["Qualifying free zone income", "0%", "Conditions apply"],
        ["MERGED-NOTE spans all three columns", "", ""]]
table = Table(rows)
table.setStyle(TableStyle(grid + [("SPAN", (0, 4), (2, 4))]))
SimpleDocTemplate(str(OUT / "table.pdf"), pagesize=A4).build(
    [Paragraph("Corporate tax rates", styles["Heading1"]), table])

# PDF with a 150-row table that runs over several pages (header repeated on each page).
long_rows = [["Row", "Customer", "TRN status"]] + [
    [f"ROW-{i:03d}", f"Customer {i}", "Missing" if i % 7 == 0 else "On file"] for i in range(1, 151)]
long_table = Table(long_rows, repeatRows=1)
long_table.setStyle(TableStyle(grid))
SimpleDocTemplate(str(OUT / "long_table.pdf"), pagesize=A4).build(
    [Paragraph("Customer TRN list", styles["Heading1"]), long_table])

# Two-column PDF: sentences S01..S40 flow down the left column, then the right one.
frames = [Frame(2 * cm, 2 * cm, (width - 5 * cm) / 2, height - 4 * cm, id="left"),
          Frame(3 * cm + (width - 5 * cm) / 2, 2 * cm, (width - 5 * cm) / 2, height - 4 * cm, id="right")]
two_columns = BaseDocTemplate(str(OUT / "two_columns.pdf"), pagesize=A4)
two_columns.addPageTemplates([PageTemplate(id="two", frames=frames)])
two_columns.build([Paragraph(f"S{i:02d}. The tax authority may audit returns for five years after filing.",
                             styles["BodyText"]) for i in range(1, 41)])

# Scanned page: text drawn into a picture with no text layer, as a PNG, an image-only PDF
# and a slightly tilted PNG.
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 48)
scan_lines = ["SCAN TEST NOTICE",
              "The filing deadline is nine months after the end of the tax period.",
              "The penalty for late registration is AED 10,000.",
              "Keep records for seven years."]
image = Image.new("RGB", (2480, 3508), "white")
draw = ImageDraw.Draw(image)
for n, line in enumerate(scan_lines):
    draw.text((200, 300 + n * 120), line, fill="black", font=font)
image.save(OUT / "scan.png")
image.save(OUT / "scan.pdf", resolution=300)
image.rotate(2, expand=True, fillcolor="white").save(OUT / "scan_tilted.png")

# Mixed PDF: page 1 has real text, page 2 is a scanned picture.
c = canvas.Canvas(str(OUT / "mixed.pdf"), pagesize=A4)
c.setFont("Helvetica", 12)
c.drawString(2 * cm, height - 3 * cm, "MIXED-PAGE-1 This page has a real text layer.")
c.showPage()
c.drawImage(str(OUT / "scan.png"), 0, 0, width=width, height=height)
c.showPage()
c.save()

# A password-protected PDF and a broken file: both must fail with an error.
c = canvas.Canvas(str(OUT / "encrypted.pdf"), pagesize=A4, encrypt="secret")
c.drawString(2 * cm, height - 3 * cm, "LOCKED text")
c.save()
(OUT / "broken.pdf").write_bytes(b"this is not really a pdf")

# 50-page PDF.
story = []
for p in range(1, 51):
    story.append(Paragraph(f"Section {p}", styles["Heading2"]))
    story += [Paragraph(f"BIG-{p:02d}-{i}. Input tax may be recovered on business expenses. " * 3,
                        styles["BodyText"]) for i in range(1, 9)]
    story.append(PageBreak())
SimpleDocTemplate(str(OUT / "fifty_pages.pdf"), pagesize=A4).build(story)

# Excel: a merged title, a 2,000-row sheet and a formula.
wb = Workbook()
ws = wb.active
ws.title = "Rates"
ws["A1"] = "XLS-TITLE Corporate tax rates 2026"
ws.merge_cells("A1:C1")
for row in [["Band", "Rate", "Note"], ["Up to 375,000", "0%", "Relief"], ["Above 375,000", "9%", "Standard"]]:
    ws.append(row)
customers = wb.create_sheet("Customers")
customers.append(["ID", "Name", "Emirate", "Invoices", "TRN"])
for i in range(1, 2001):
    customers.append([f"ID-{i:04d}", f"Customer {i}", "Dubai", i % 50, "Missing" if i % 9 == 0 else "On file"])
formulas = wb.create_sheet("Formulas")
formulas["A1"], formulas["A2"], formulas["A3"] = 10, 20, "=A1+A2"
wb.save(OUT / "workbook.xlsx")

# Excel edge cases: an empty sheet in the middle, and a formula whose result is saved in the
# file the way Excel saves it (openpyxl can't calculate, so the 30 is written in by hand).
wb = Workbook()
first = wb.active
first.title = "First"
first.append(["A-ONLY", 1])
wb.create_sheet("EmptySheet")
wb.create_sheet("Third").append(["C-ONLY", 3])
calc = wb.create_sheet("Calc")
calc["A1"], calc["A2"], calc["A3"] = 10, 20, "=A1+A2"
wb.save(OUT / "edge.xlsx")
with zipfile.ZipFile(OUT / "edge.xlsx") as zin, \
        zipfile.ZipFile(OUT / "edge_cached.xlsx", "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "xl/worksheets/sheet4.xml":
            data = re.sub(rb'(<c r="A3"[^>]*>)<f>A1\+A2</f><v\s*/?>(</v>)?', rb"\1<f>A1+A2</f><v>30</v>", data)
        zout.writestr(item, data)

# PowerPoint: bullets, a table and speaker notes.
prs = Presentation()
slide = prs.slides.add_slide(prs.slide_layouts[1])
slide.shapes.title.text = "SLIDE-1 Corporate tax"
slide.placeholders[1].text = "Rate is 9% above 375,000"
slide = prs.slides.add_slide(prs.slide_layouts[5])
slide.shapes.title.text = "SLIDE-2 Rates table"
rates = slide.shapes.add_table(3, 2, Inches(1), Inches(2), Inches(6), Inches(1.5)).table
for r, (band, rate) in enumerate([("Band", "Rate"), ("Up to 375,000", "0%"), ("Above 375,000", "9%")]):
    rates.cell(r, 0).text, rates.cell(r, 1).text = band, rate
slide = prs.slides.add_slide(prs.slide_layouts[1])
slide.shapes.title.text = "SLIDE-3 Free zones"
slide.placeholders[1].text = "Qualifying income is taxed at 0%"
slide.notes_slide.notes_text_frame.text = "SPEAKER-NOTE check the free zone conditions"
prs.save(OUT / "deck.pptx")

# Word with the hard parts: legal numbering, a tracked change, a header and footer, merged cells.
d = docx.Document()
d.sections[0].header.paragraphs[0].text = "HEADER: Confidential draft"
d.sections[0].footer.paragraphs[0].text = "FOOTER: Firm name"
numbering = d.part.numbering_part.element
numbering.insert(0, parse_xml(f'''<w:abstractNum {nsdecls("w")} w:abstractNumId="90">
  <w:multiLevelType w:val="multilevel"/>
  <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/></w:lvl>
  <w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1.%2"/></w:lvl>
  <w:lvl w:ilvl="2"><w:start w:val="1"/><w:numFmt w:val="lowerLetter"/><w:lvlText w:val="(%3)"/></w:lvl>
</w:abstractNum>'''))
numbering.append(parse_xml(f'<w:num {nsdecls("w")} w:numId="90"><w:abstractNumId w:val="90"/></w:num>'))


def numbered(text, level):
    paragraph = d.add_paragraph(text)
    paragraph._p.get_or_add_pPr().append(parse_xml(
        f'<w:numPr {nsdecls("w")}><w:ilvl w:val="{level}"/><w:numId w:val="90"/></w:numPr>'))
    return paragraph


d.add_heading("Services Agreement", level=1)
numbered("Definitions", 0)
numbered("Agreement means this contract.", 1)
numbered("Party means either signatory.", 1)
numbered("including its successors;", 2)
numbered("including its assigns.", 2)
numbered("Termination", 0)
changed = numbered("The notice period is ", 1)
changed._p.append(parse_xml(f'<w:del {nsdecls("w")} w:id="1" w:author="A" w:date="2026-11-01T00:00:00Z">'
                            '<w:r><w:delText>30</w:delText></w:r></w:del>'))
changed._p.append(parse_xml(f'<w:ins {nsdecls("w")} w:id="2" w:author="A" w:date="2026-11-01T00:00:00Z">'
                            '<w:r><w:t>60</w:t></w:r></w:ins>'))
changed.add_run(" days.")
word_table = d.add_table(rows=4, cols=3)
for r, row in enumerate([["Type", "Band", "Rate"], ["", "Up to 375,000", "0%"],
                         ["", "Above 375,000", "9%"], ["Note", "", ""]]):
    for col, value in enumerate(row):
        word_table.cell(r, col).text = value
word_table.cell(1, 0).merge(word_table.cell(2, 0)).text = "Resident"
word_table.cell(3, 1).merge(word_table.cell(3, 2)).text = "Rates apply per year"
d.save(OUT / "everything.docx")

# Word in Arabic.
d = docx.Document()
d.add_heading("ضريبة الشركات", level=1)
d.add_paragraph("تخضع الشركات لضريبة بنسبة تسعة بالمئة.")
arabic_table = d.add_table(rows=2, cols=2)
arabic_table.cell(0, 0).text, arabic_table.cell(0, 1).text = "الشريحة", "النسبة"
arabic_table.cell(1, 0).text, arabic_table.cell(1, 1).text = "أعلى من 375,000", "9%"
d.save(OUT / "arabic.docx")

# CSV, HTML, Markdown and plain text.
(OUT / "rates.csv").write_text("Band,Rate\nCSV-ROW Up to 375000,0%\nAbove 375000,9%\n")
(OUT / "page.html").write_text(
    "<html><body><nav>Home | About</nav><h1>HTML-TITLE Tax guide</h1>"
    "<p>Registration is required within three months.</p>"
    "<table><tr><th>Band</th><th>Rate</th></tr><tr><td>Above 375,000</td><td>9%</td></tr></table>"
    "<footer>HTML-FOOTER copyright</footer></body></html>")
(OUT / "notes.md").write_text("# MD-TITLE Notes\n\n- first point\n- second point\n\n| A | B |\n|---|---|\n| 1 | 2 |\n")
(OUT / "notes.txt").write_text("TXT-CONTENT plain text file\n")

print(f"Built {len(list(OUT.iterdir()))} files in {OUT}")
