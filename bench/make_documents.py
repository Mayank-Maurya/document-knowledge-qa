"""Builds the made-up Word, PDF and Excel files in bench/documents/, the held-back benchmark set (step 23).

Everything built here is invented: the country (Valdoria) and its tax rules, the firm Halden Rowe LLP, its clients
and the people. It is a different world from eval/documents/, so nothing here was seen while the system was tuned.
The public documents in bench/documents/ are downloaded, not built: bench/sources.json says where each came from.

The files are committed, so you only need this to change or rebuild them. Run it from the repo folder; with these
versions a rebuild gives the same bytes:

    uv run --no-project --python 3.13 --with reportlab==5.1.3 --with openpyxl==3.1.5 --with python-docx==1.2.0 \
        python bench/make_documents.py

If you change a document, run tests/test_bench_set.py: it checks every quote and every worked-out answer.
"""
import random
import re
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from xml.sax.saxutils import escape

import docx
from docx.oxml import OxmlElement
from openpyxl import Workbook
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

OUT = Path(__file__).parent / "documents"
FIXED = datetime(2026, 12, 1)        # every file's created/modified time, so a rebuild gives the same bytes
rl_config.invariant = 1              # reportlab: no build date or random id in the PDF
styles = getSampleStyleSheet()


def blocks(text: str) -> list[tuple[str, object]]:
    """Read the small Markdown used below: '#' headings, '- ' bullets, '|' table rows, other lines are paragraphs."""
    result = []
    for line in text.strip().splitlines():
        if line.startswith("|"):
            row = [cell.strip() for cell in line.strip("|").split("|")]
            if result and result[-1][0] == "table":
                result[-1][1].append(row)
            else:
                result.append(("table", [row]))
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            result.append((f"heading{level}", line.lstrip("# ")))
        elif line.startswith("- "):
            result.append(("bullet", line[2:]))
        elif line.strip():
            result.append(("paragraph", line))
    return result


def fix_zip(path: Path) -> None:
    """Rewrite a .docx or .xlsx with fixed times: both libraries stamp each entry with the time of saving,
    and openpyxl also stamps the workbook's modified time."""
    with zipfile.ZipFile(path) as archive:
        entries = [(info.filename, archive.read(info)) for info in archive.infolist()]
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries:
            if name == "docProps/core.xml":
                data = re.sub(rb"(<dcterms:modified[^>]*>)[^<]*", rb"\g<1>" + FIXED.strftime("%Y-%m-%dT%H:%M:%SZ").encode(), data)
            archive.writestr(zipfile.ZipInfo(name, FIXED.timetuple()[:6]), data, zipfile.ZIP_DEFLATED)


def write_docx(name: str, text: str, rtl: bool = False) -> None:
    d = docx.Document()
    for kind, value in blocks(text):
        if kind.startswith("heading"):
            paragraph = d.add_heading(value, level=int(kind[-1]))
        elif kind == "bullet":
            paragraph = d.add_paragraph(value, style="List Bullet")
        elif kind == "table":
            table = d.add_table(rows=len(value), cols=len(value[0]))
            table.style = "Table Grid"
            for r, row in enumerate(value):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = cell
            continue
        else:
            paragraph = d.add_paragraph(value)
        if rtl:  # an Arabic paragraph reads right to left
            paragraph._p.get_or_add_pPr().append(OxmlElement("w:bidi"))
    props = d.core_properties
    props.author = props.last_modified_by = "Halden Rowe LLP"
    props.comments = ""
    props.created = props.modified = FIXED
    d.save(OUT / name)
    fix_zip(OUT / name)


def write_pdf(name: str, text: str) -> None:
    story = []
    for kind, value in blocks(text):
        if kind.startswith("heading"):
            story.append(Paragraph(escape(value), styles[f"Heading{kind[-1]}"]))
        elif kind == "bullet":
            story.append(Paragraph("• " + escape(value), styles["BodyText"]))
        elif kind == "table":
            # Cells are Paragraphs so long text wraps inside the cell instead of running off the page.
            cells = [[Paragraph(escape(cell), styles["BodyText"]) for cell in row] for row in value]
            table = Table(cells, colWidths=[450 / len(value[0])] * len(value[0]), repeatRows=1)
            table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                                       ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                                       ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story.append(table)
        else:
            story.append(Paragraph(escape(value), styles["BodyText"]))
    SimpleDocTemplate(str(OUT / name), pagesize=A4).build(story)


def save_workbook(wb: Workbook, name: str) -> None:
    wb.properties.creator = wb.properties.lastModifiedBy = "Halden Rowe LLP"
    wb.properties.created = FIXED
    wb.save(OUT / name)
    fix_zip(OUT / name)


FIRM = "Halden Rowe LLP, Chartered Accountants and Tax Advisers, 14 Quayside Row, Port Elsin, Valdoria."

# Engagement letters: two tax letters on the same template for different clients, and the same audit letter for two years.

write_pdf("engagement_letter_corran_shipping_2026.pdf", f"""
# Engagement Letter: Tax Compliance Services 2026
{FIRM}
Our reference: HR/ENG/2026/014. Date: 6 January 2026.
To: The Board of Directors, Corran Shipping Ltd, Berth 9 Office Building, North Quay, Port Elsin.
Dear Directors,
This letter sets out the terms on which Halden Rowe LLP ("we") will provide tax services to Corran Shipping Ltd ("you"). It replaces our letter of 9 January 2025.
## 1. Scope of services
We will provide the following services:
- preparing and filing your corporate tax return for the year ended 31 December 2025;
- preparing and filing your VAT returns for the four quarters of 2026;
- preparing transfer pricing documentation (a local file) for 2025 covering your transactions with Corran Holdings BV;
- answering routine questions from the Valdorian Revenue Service (VRS) on the returns we file.
Advice on any other matter, including tax audits and disputes with the VRS, is outside this engagement and will be agreed separately.
## 2. Your responsibilities
You are responsible for the completeness and accuracy of the information you give us, and for keeping proper accounting records. You will give us the trial balance and supporting schedules for the year within 60 days of the year end, and the sales and purchase records for each VAT quarter within 10 days of the end of the quarter.
## 3. Our team
Karim Belhaj, Tax Partner, will be responsible for this engagement. Tobias Wren, Senior Manager, will manage the work day to day.
## 4. Fees
| Service | Fee (VKR) |
| Corporate tax return 2025 | 18,500 |
| VAT returns 2026 | 3,200 per quarter |
| Transfer pricing local file 2025 | 26,000 |
Our fees exclude VAT, which will be added at the standard rate of 8%. Work outside the scope of this letter will be charged at our hourly rates in force at the time.
## 5. Billing and payment
We will bill 40% of the corporate tax and transfer pricing fees when you sign this letter and the balance when the return and the local file are filed. VAT return fees are billed when each return is filed. Our invoices are payable within 30 days of the invoice date.
## 6. Limitation of liability
Our total liability to you for all claims arising from this engagement is limited to three times the total fees paid under this letter, except where the loss is caused by our fraud or wilful default.
## 7. Termination
Either party may end this engagement by giving 60 days' written notice. Fees for work done up to the end of the notice period remain payable.
## 8. Governing law
This letter is governed by the laws of Valdoria, and the courts of Port Elsin have exclusive jurisdiction.
Yours faithfully, Karim Belhaj, Partner, for and on behalf of Halden Rowe LLP.
Agreed and accepted for Corran Shipping Ltd: Annika Brevik, Finance Director, 13 January 2026.
""")

write_pdf("engagement_letter_velvetleaf_2026.pdf", f"""
# Engagement Letter: VAT Services 2026
{FIRM}
Our reference: HR/ENG/2026/022. Date: 20 January 2026.
To: The Chief Executive, Velvetleaf Pharmacies LLC, 3 Linden Arcade, Ravenmoor.
Dear Mr Petrakis,
This letter sets out the terms on which Halden Rowe LLP ("we") will provide VAT services to Velvetleaf Pharmacies LLC ("you").
## 1. Scope of services
We will provide the following services:
- a VAT health check of your sales and purchases for 2024 and 2025, with a written report of our findings;
- preparing and filing your monthly VAT returns for January to December 2026;
- registering your new subsidiary, Velvetleaf Wellness LLC, for VAT.
Correcting past returns, voluntary disclosures and any dispute with the Valdorian Revenue Service (VRS) are outside this engagement and will be agreed separately.
## 2. Your responsibilities
You are responsible for the completeness and accuracy of the information you give us. You will give us the sales and purchase records of all branches for each month within 8 days of the end of the month.
## 3. Our team
Karim Belhaj, Tax Partner, will be responsible for this engagement. Priyanka Dutt, Manager, will manage the work day to day.
## 4. Fees
| Service | Fee (VKR) |
| VAT health check 2024 and 2025 | 14,000 |
| Monthly VAT returns 2026 | 2,100 per month |
| VAT registration of Velvetleaf Wellness LLC | 3,800 |
Our fees exclude VAT, which will be added at the standard rate of 8%.
## 5. Billing and payment
The health check fee is billed in full when we deliver our report. Return fees are billed monthly, and the registration fee when the registration certificate is issued. Our invoices are payable within 21 days of the invoice date.
## 6. Limitation of liability
Our total liability to you for all claims arising from this engagement is limited to two times the total fees paid under this letter, except where the loss is caused by our fraud or wilful default.
## 7. Termination
Either party may end this engagement by giving 30 days' written notice. Fees for work done up to the end of the notice period remain payable.
## 8. Governing law
This letter is governed by the laws of Valdoria, and the courts of Port Elsin have exclusive jurisdiction.
Yours sincerely, Karim Belhaj, Partner, for and on behalf of Halden Rowe LLP.
Agreed and accepted for Velvetleaf Pharmacies LLC: Rowan Petrakis, Chief Executive, 24 January 2026.
""")


def audit_letter(year: int, reference: str, dated: str, fee: str, manager: str, fee_note: str) -> str:
    return f"""
# Audit Engagement Letter: Financial Year {year}
{FIRM}
Our reference: {reference}. Date: {dated}.
To: The Audit Committee, Dunmore Cement Industries PJSC, Plant Road, Kharun Bay.
Dear Members of the Audit Committee,
Following our appointment as auditor by the shareholders, this letter confirms the terms of our audit of the financial statements of Dunmore Cement Industries PJSC (the "Company") for the year ending 31 December {year}.
## 1. Objective of the audit
We will audit the financial statements, prepared under International Financial Reporting Standards, to obtain reasonable assurance that they are free from material misstatement, whether due to fraud or error, and issue a report that includes our opinion.
## 2. Responsibilities of management
Management is responsible for preparing financial statements that give a true and fair view, for internal control, and for giving us access to all records, information and people we need.
## 3. Timetable
- Interim fieldwork: November {year}.
- Observation of the year-end stock count at the Kharun Bay plant: 31 December {year}.
- Year-end fieldwork: February {year + 1}.
- We aim to sign our audit report by 31 March {year + 1}.
## 4. Our team
Lucia Ferro, Audit Partner, will be responsible for the audit. {manager}, Audit Manager, will manage the fieldwork.
## 5. Fees
Our fee for the audit of the {year} financial statements is VKR {fee}, excluding VAT. Out-of-pocket expenses are charged at cost and capped at 5% of the fee. {fee_note}
We will bill 30% of the fee at the start of interim fieldwork, 50% at the start of year-end fieldwork and 20% when we sign our report. Our invoices are payable within 30 days.
## 6. Limitation of liability
Our total liability for all claims arising from this audit is limited to VKR 5,000,000, except where the loss is caused by our fraud or wilful default.
## 7. Other services
We will not provide any service that could threaten our independence. Any tax or advisory work for the Company needs the prior approval of the Audit Committee.
Yours faithfully, Lucia Ferro, Partner, for and on behalf of Halden Rowe LLP.
Agreed for the Company: Ines Brandvold, Chair of the Audit Committee.
"""


write_docx("audit_engagement_letter_dunmore_fy2025.docx", audit_letter(
    2025, "HR/AUD/2025/031", "14 October 2025", "210,000", "Aisha Mensah",
    "The fee assumes that the Company's records are ready for audit on the dates above."))
write_docx("audit_engagement_letter_dunmore_fy2026.docx", audit_letter(
    2026, "HR/AUD/2026/029", "12 October 2026", "236,000", "Joel Nakamura",
    "The fee reflects the additional work on the Kiln Line 3 upgrade and on the planned acquisition."))

# Two warehouse leases from the same landlord, on the same template, with different terms.

write_pdf("lease_corran_shipping_unit_w7.pdf", """
# Lease of Warehouse Unit W-7, Westerholm Logistics Park
Lease reference WLP/L/2025/007. This lease is made on 3 March 2025 between Westerholm Logistics Park Ltd, of Gate House, Westerholm Logistics Park, Westerholm, Valdoria (the "Landlord"), and Corran Shipping Ltd, of Berth 9 Office Building, North Quay, Port Elsin (the "Tenant").
## 1. Premises
Warehouse Unit W-7, a dry goods warehouse with a gross internal area of 4,800 square metres, twelve loading docks and a yard of 1,500 square metres.
## 2. Term
Five years, from 1 April 2025 to 31 March 2030.
## 3. Rent
The rent for the first lease year is VKR 1,152,000, which is VKR 240 per square metre, payable quarterly in advance on 1 April, 1 July, 1 October and 1 January. The rent increases by 3% on each anniversary of the start date.
## 4. Service charge
The Tenant shall pay a service charge of VKR 18 per square metre per year for security, estate roads, landscaping and common lighting.
## 5. Security deposit
On signing, the Tenant shall pay a security deposit of VKR 288,000, equal to three months' rent for the first lease year.
## 6. Break option
The Tenant may end this lease on 31 March 2028, at the end of the third lease year, by giving the Landlord at least nine months' written notice, provided that all rent due has been paid.
## 7. Use
The premises may be used only for the storage and distribution of general cargo. Dangerous goods may be stored only with the Landlord's written consent and the licences the law requires.
## 8. Repairs
The Tenant shall keep the inside of the premises, the loading dock doors and its own equipment in good repair. The Landlord is responsible for the structure, the roof and the yard surface.
## 9. Insurance
The Landlord insures the building. The Tenant insures its goods and equipment and holds public liability cover of at least VKR 10,000,000.
## 10. Assignment
The Tenant may not assign this lease or sublet the premises without the Landlord's written consent, which will not be unreasonably withheld.
Signed for the Landlord: Petra Holmquist, Leasing Director. Signed for the Tenant: Annika Brevik, Finance Director.
""")

write_pdf("lease_silverfin_seafood_unit_w12.pdf", """
# Lease of Cold Store Unit W-12, Westerholm Logistics Park
Lease reference WLP/L/2025/012. This lease is made on 18 July 2025 between Westerholm Logistics Park Ltd, of Gate House, Westerholm Logistics Park, Westerholm, Valdoria (the "Landlord"), and Silverfin Seafood Trading LLC, of 7 Fish Market Road, Port Elsin (the "Tenant").
## 1. Premises
Cold Store Unit W-12, a temperature-controlled warehouse with a gross internal area of 2,600 square metres, six loading docks and a yard of 800 square metres.
## 2. Term
Seven years, from 1 September 2025 to 31 August 2032.
## 3. Rent
The rent for the first lease year is VKR 754,000, which is VKR 290 per square metre, payable monthly in advance on the first day of each month. The rent increases by 4% on every second anniversary of the start date.
## 4. Service charge
The Tenant shall pay a service charge of VKR 22 per square metre per year for security, estate roads, landscaping, common lighting and the standby generator.
## 5. Security deposit
On signing, the Tenant shall pay a security deposit of VKR 377,000, equal to six months' rent for the first lease year.
## 6. Length of commitment
The Tenant has no right to end this lease before 31 August 2032. The Landlord may end it before then only if the Tenant fails to pay rent for two months or seriously breaches this lease and does not put the breach right within 30 days of written notice.
## 7. Refrigeration plant
The Tenant shall install, maintain and insure the refrigeration plant at its own cost, keep the service records, and remove the plant at the end of the lease unless the Landlord agrees to buy it at book value.
## 8. Use
The premises may be used only for the storage and distribution of chilled and frozen food.
## 9. Repairs
The Tenant shall keep the inside of the premises, the insulated panels and the loading dock doors in good repair. The Landlord is responsible for the structure and the roof.
## 10. Assignment
The Tenant may not assign this lease or sublet the premises without the Landlord's written consent.
Signed for the Landlord: Petra Holmquist, Leasing Director. Signed for the Tenant: Hamid Okeke, Managing Director.
""")

write_docx("facility_agreement_orchid_lane.docx", """
# Term Loan Facility Agreement
Facility reference CB/TL/2026/118. Dated 2 June 2026.
This agreement is made between Orchid Lane Hospitality Group Ltd, of 1 Promenade Square, Tessaly (the "Borrower"), and Corvane Bank plc, of 40 Exchange Street, Port Elsin (the "Lender").
## 1. The facility
The Lender makes available to the Borrower a term loan facility in an amount of VKR 42,000,000.
## 2. Purpose
The Borrower shall use the loan only to part-finance the acquisition of the entire issued share capital of Pellmore Leisure Ltd (the "Acquisition") and to pay the costs of the Acquisition.
## 3. Drawdown
The loan may be drawn in a single amount on any business day up to and including 30 September 2026. Any amount not drawn by then is cancelled.
## 4. Interest
Interest accrues at three-month VIBOR (the Valdorian Interbank Offered Rate) plus a margin of 2.75% a year, and is payable at the end of each three-month interest period. If the leverage ratio shown in a compliance certificate is below 2.5 times, the margin falls to 2.25% a year from the next interest period.
## 5. Repayment
The Borrower shall repay the loan in 24 equal quarterly instalments, the first falling due twelve months after the drawdown date. The final repayment date is seven years after the drawdown date.
## 6. Fees
The Borrower shall pay an arrangement fee of 0.8% of the facility amount on signing, and a commitment fee of 0.5% a year on the undrawn amount until the drawdown date.
## 7. Financial covenants
The Borrower shall ensure that, on each test date (30 June and 31 December each year, starting on 31 December 2026):
- Leverage: the ratio of Net Debt to EBITDA for the last twelve months does not exceed 3.5 times;
- Debt service cover: Cash Flow Available for Debt Service for the last twelve months is at least 1.25 times Debt Service for the same period.
The Borrower shall deliver a compliance certificate signed by its Chief Financial Officer within 60 days of each test date.
## 8. Security
The loan is secured by a first-ranking mortgage over the hotel properties owned by the Borrower's group and a pledge over all the shares of Pellmore Leisure Ltd.
## 9. Events of default
Events of default include non-payment, breach of a financial covenant, insolvency, and a change of control of the Borrower. On an event of default the Lender may cancel the facility and demand immediate repayment.
## 10. Governing law
This agreement is governed by the laws of Valdoria.
Signed for Corvane Bank plc: Edmund Faraday, Director, Corporate Banking. Signed for the Borrower: Yusuf Brennan, Chief Executive, and Grace Tamura, Chief Financial Officer.
""")

write_docx("consultancy_agreement_tamsin_robotics.docx", """
# Consultancy Agreement
This agreement is dated 9 February 2026 and is made between Tamsin Robotics Ltd, of Unit 4, Westerholm Science Park, Westerholm (the "Company"), and Dr Elif Sandoval, trading as Sandoval Safety Engineering, of 22 Orchard Rise, Ravenmoor (the "Consultant").
## 1. Services
The Consultant will lead the functional safety assessment of the Company's TR-40 warehouse robot against the Valdorian machinery safety standard VMS 2041, and prepare the technical file needed for certification.
## 2. Term
This agreement starts on 16 February 2026 and ends when the safety certificate is issued or on 31 December 2026, whichever is earlier.
## 3. Fees
The Company shall pay the Consultant VKR 1,850 for each day worked, invoiced monthly in arrears with a timesheet. Total fees under this agreement shall not exceed VKR 111,000 (sixty days) without the Company's prior written approval. Travel within Valdoria is included in the day rate.
## 4. Payment
The Company shall pay each valid invoice within 30 days of receiving it.
## 5. Status
The Consultant is an independent contractor and not an employee of the Company, and is responsible for the Consultant's own taxes and social contributions.
## 6. Intellectual property
All reports, test plans, drawings, calculations and other work product created by the Consultant under this agreement belong to the Company from the moment they are created. The Consultant keeps ownership of the methods, tools and know-how the Consultant had before this agreement.
## 7. Confidentiality
The Consultant shall keep the Company's information confidential during this agreement and for five years after it ends.
## 8. Non-solicitation
For twelve months after this agreement ends, the Consultant shall not solicit any employee of the Company to leave the Company.
## 9. Termination
Either party may end this agreement by giving fourteen days' written notice.
Signed for the Company: Mira Castellanos, Chief Executive. Signed by the Consultant: Dr Elif Sandoval.
""")

# Two versions of the same policy: version 4.0 replaced version 3.0 on 1 July 2026, with new numbers.


def travel_policy(version: str, effective: str, numbers: dict, replaces: str) -> str:
    return f"""
# Travel and Expenses Policy
Halden Rowe LLP. Version {version}. Effective {effective}. Owner: Nora Feldkamp, Finance Director.
{replaces}
## 1. Scope
This policy applies to all partners and staff of Halden Rowe LLP who travel or spend money on the firm's behalf.
## 2. Approval
Travel for client work must be approved in advance by the engagement manager. Travel outside Valdoria must also be approved by a partner.
## 3. Air travel
Flights are booked in economy class. Business class is allowed for flights scheduled to last more than {numbers['flight']} hours.
## 4. Hotels
The maximum room rate is VKR {numbers['hotel']} per night in Valdoria and VKR {numbers['hotel_abroad']} per night abroad, excluding taxes. Bookings are made through the firm's travel desk.
## 5. Meals
When travelling overnight, staff receive a daily meal allowance of VKR {numbers['meals']}. No receipts are needed for the allowance.
## 6. Use of own car
Business journeys in a private car are reimbursed at a mileage allowance of VKR {numbers['mileage']} per kilometre. The normal journey between home and the office is not a business journey.
## 7. Client entertainment
Client entertainment needs the engagement partner's approval and may cost up to VKR {numbers['entertainment']} per guest.
## 8. Claims
Claims must be submitted within {numbers['claim_days']} days of the expense, with receipts for every item over VKR {numbers['receipts']}. Late claims may be refused.
## 9. Not reimbursed
Fines, personal phone calls, minibar items, and travel costs of family members are not reimbursed.
"""


write_docx("travel_expenses_policy_v3_2024.docx", travel_policy(
    "3.0", "1 March 2024",
    {"flight": "six", "hotel": "950", "hotel_abroad": "1,200", "meals": "220", "mileage": "0.90",
     "entertainment": "400", "claim_days": "30", "receipts": "100"},
    "This version replaces version 2.2 of 1 January 2022."))
write_docx("travel_expenses_policy_v4_2026.docx", travel_policy(
    "4.0", "1 July 2026",
    {"flight": "eight", "hotel": "1,100", "hotel_abroad": "1,400", "meals": "260", "mileage": "1.05",
     "entertainment": "450", "claim_days": "45", "receipts": "75"},
    "This version replaces version 3.0 of 1 March 2024 for all expenses incurred from 1 July 2026."))

write_pdf("records_retention_policy.pdf", """
# Records Retention and Destruction Policy
Halden Rowe LLP. Version 2.1, approved by the Management Board on 8 April 2025. Owner: Hana Kovac, Compliance Manager.
## 1. Purpose
This policy sets how long the firm keeps its records and how it destroys them, so that we meet our legal and professional duties without keeping personal data longer than we need.
## 2. Retention periods
| Record | Keep for | Counted from |
| Client tax files and returns | 10 years | the end of the tax year concerned |
| Audit working papers | 8 years | the date of the audit report |
| Engagement letters and fee correspondence | 8 years | the end of the engagement |
| Client due diligence records | 7 years | the end of the client relationship |
| Payroll and personnel files | 6 years | the date the person leaves |
| Internal email | 5 years | the date sent |
## 3. Legal hold
When a claim, an investigation or a tax audit is expected, the Compliance Manager issues a legal hold notice. No record covered by a legal hold may be destroyed until the hold is lifted in writing, whatever its retention period.
## 4. Destruction
Paper records are destroyed by certified shredding through Ashgrove Secure Shred Ltd, which issues a certificate of destruction for each collection. Electronic records are deleted from all systems, including backups, within 90 days of the end of their retention period.
## 5. Storage
Closed paper files are kept in the firm's off-site archive in Westerholm. Files may be taken out of the archive only with the engagement partner's approval and must be returned within 30 days.
""")

write_pdf("aml_due_diligence_policy.pdf", """
# Anti-Money Laundering and Client Due Diligence Policy
Halden Rowe LLP. Version 5.0, effective 1 January 2026. Money Laundering Reporting Officer (MLRO): Owen Achterberg, Advisory Partner.
## 1. Purpose
This policy sets out how the firm meets its duties under the Valdorian Anti-Money Laundering Law, so that our services are not used to launder money or finance terrorism.
## 2. Identifying the client
Before any work starts, we identify the client and verify its identity from reliable documents. For a company, we also identify every beneficial owner who owns or controls 20% or more of its shares or voting rights, and the people who manage it.
## 3. Risk rating
Every client is rated low, medium or high risk when it is taken on, based on its sector, its countries of operation, its ownership structure and the services we provide. The engagement partner approves the rating.
## 4. Ongoing monitoring
We review the due diligence of each client at least every 12 months for high-risk clients, every 24 months for medium-risk clients and every 36 months for low-risk clients, counted from the date of the last completed review. A review is also needed when the client's ownership or business changes.
## 5. Enhanced due diligence
Enhanced due diligence is required for politically exposed persons, for clients connected with high-risk countries, and for complex ownership structures. It includes establishing the source of wealth and the source of funds, and needs the approval of a partner other than the engagement partner.
## 6. Cash
We do not accept payment of our fees in cash above VKR 5,000 per invoice.
## 7. Reporting suspicion
Any partner or employee who knows or suspects money laundering must report it to the MLRO at once, using the internal report form. The MLRO decides within two working days whether to file a suspicious transaction report with the Valdorian Financial Intelligence Unit. Nobody may tell the client that a report has been made or is being considered.
## 8. Training
All staff complete anti-money laundering training within 30 days of joining and every year after that.
""")

write_docx("fees_billing_policy.docx", """
# Fees, Billing and Collection Policy
Halden Rowe LLP. Version 2.0, effective 1 January 2026. Owner: Nora Feldkamp, Finance Director.
## 1. Billing
Work in progress on open engagements is billed at the end of each month unless the engagement letter sets a different billing plan. Fixed fees are billed as the engagement letter says.
## 2. Payment terms
Our standard terms are payment within 30 days of the invoice date, unless the engagement letter agrees different terms.
## 3. Late payment
Interest of 1% a month may be charged on any invoice still unpaid 60 days after the invoice date. The engagement partner decides whether to charge it.
## 4. Collection steps
- 31 days after the invoice date: the finance team sends a reminder.
- 45 days: the engagement manager calls the client.
- 60 days: the engagement partner calls the client.
- 90 days: after written warning, work on non-statutory matters stops until the account is settled.
## 5. Write-offs
The engagement partner may write off up to VKR 5,000 per engagement per year. Larger write-offs need the approval of the Managing Partner, and write-offs above VKR 25,000 need the approval of the Management Board.
## 6. Disputes
A client's complaint about an invoice is logged by the finance team and answered by the engagement partner within ten working days.
""")

# Board minutes: two meetings of the same client's board, where a budget changes between them, and another client's board.

write_docx("board_minutes_dunmore_2026-03-18.docx", """
# Minutes of a Meeting of the Board of Directors
Dunmore Cement Industries PJSC. Meeting held on 18 March 2026 at 09:30 at the head office, Plant Road, Kharun Bay.
## Present
- Constance Oyelaran, Chair
- Farid Haddadin, Chief Executive
- Mei-Lin Arkwright, Director
- Joaquim Paredes, Director
- Ines Brandvold, Independent Director
In attendance: Marta Solberg, Chief Financial Officer; Theo Vance, Company Secretary, who took the minutes; Lucia Ferro of Halden Rowe LLP, for item 3 only.
## 1. Quorum
The Chair confirmed that all five directors were present and the meeting was quorate. No director declared an interest.
## 2. Minutes of the previous meeting
The minutes of the meeting held on 9 December 2025 were approved and signed by the Chair.
## 3. Financial statements for 2025
The CFO presented the financial statements for the year ended 31 December 2025, showing revenue of VKR 612.4 million and profit after tax of VKR 48.9 million. The auditor, Halden Rowe LLP, confirmed that it expected to issue an unqualified opinion. Resolution DC-2026-03-01: the board approved the financial statements and authorised the Chair and the Chief Executive to sign them.
## 4. Final dividend
Resolution DC-2026-03-02: the board recommended a final dividend for 2025 of VKR 0.42 per share, VKR 21.0 million in total on the 50 million shares in issue, payable on 30 April 2026 to shareholders on the register on 15 April 2026, subject to approval at the annual general meeting.
## 5. Kiln Line 3 upgrade
The Chief Executive presented the plan to replace the preheater tower and the clinker cooler of Kiln Line 3 at the Kharun Bay plant, which is expected to cut the line's fuel use by about 12%. Resolution DC-2026-03-03: the board approved a capital budget of VKR 38.0 million for the upgrade, with the works to run from June 2026 to February 2027.
## 6. Auditor for 2026
Resolution DC-2026-03-04: the board resolved to recommend to the annual general meeting that Halden Rowe LLP be reappointed as auditor for 2026, with the fee to be agreed by the Audit Committee.
## 7. Risk register
The board reviewed the risk register. The two highest risks remain the price of petroleum coke and the renewal of the plant's emissions permit in 2027.
## 8. Next meeting
The next meeting will be held on 22 September 2026. The meeting closed at 11:40.
Signed: Constance Oyelaran, Chair. Theo Vance, Company Secretary.
""")

write_docx("board_minutes_dunmore_2026-09-22.docx", """
# Minutes of a Meeting of the Board of Directors
Dunmore Cement Industries PJSC. Meeting held on 22 September 2026 at 09:30 at the head office, Plant Road, Kharun Bay.
## Present
- Constance Oyelaran, Chair
- Farid Haddadin, Chief Executive
- Mei-Lin Arkwright, Director
- Ines Brandvold, Independent Director
In attendance: Marta Solberg, Chief Financial Officer; Theo Vance, Company Secretary, who took the minutes. Apologies: Joaquim Paredes, Director.
## 1. Quorum
The Chair confirmed that four of the five directors were present and the meeting was quorate.
## 2. Minutes of the previous meeting
The minutes of the meeting held on 18 March 2026 were approved and signed by the Chair.
## 3. Half-year results
The CFO presented the results for the six months to 30 June 2026: revenue of VKR 318.7 million and profit after tax of VKR 27.3 million.
## 4. Interim dividend
Resolution DC-2026-09-01: the board declared an interim dividend of VKR 0.18 per share, VKR 9.0 million in total, payable on 20 October 2026.
## 5. Kiln Line 3 upgrade
The CFO reported that steel and refractory prices had risen since the spring and that the cooler supplier had changed its design. Resolution DC-2026-09-02: the board approved a revised capital budget of VKR 44.5 million for the Kiln Line 3 upgrade, replacing the budget approved in March. Completion is now expected in April 2027.
## 6. Proposed acquisition of Basalt Ridge Aggregates Ltd
The Chief Executive presented the financial due diligence report prepared by Halden Rowe LLP and the draft heads of terms. Resolution DC-2026-09-03: the board approved signing heads of terms to buy the entire share capital of Basalt Ridge Aggregates Ltd for VKR 96 million on a cash-free, debt-free basis, plus an earn-out of up to VKR 12 million payable if the business's EBITDA for 2027 exceeds VKR 12.5 million. The Chief Executive and the CFO were authorised to negotiate the share purchase agreement.
## 7. Chief Financial Officer
The Chair reported that Marta Solberg had resigned as Chief Financial Officer with effect from 31 December 2026. Resolution DC-2026-09-04: the board appointed Callum Reyes, currently Group Financial Controller, as Chief Financial Officer from 1 January 2027.
## 8. Next meeting
The next meeting will be held on 8 December 2026. The meeting closed at 12:05.
Signed: Constance Oyelaran, Chair. Theo Vance, Company Secretary.
""")

write_pdf("board_minutes_orchid_lane_2026-05-14.pdf", """
# Minutes of a Meeting of the Board of Directors
Orchid Lane Hospitality Group Ltd. Meeting held on 14 May 2026 at 15:00 at 1 Promenade Square, Tessaly.
## Present
- Helena Marchetti, Chair
- Yusuf Brennan, Chief Executive
- Darius Penhallow, Director
- Sunniva Aldana, Independent Director
In attendance: Grace Tamura, Chief Financial Officer; Pieter Lomax, Company Secretary, who took the minutes.
## 1. Quorum
The Chair confirmed that all four directors were present and the meeting was quorate.
## 2. Acquisition of the Harrow Point Hotel
The Chief Executive presented the proposal to buy the Harrow Point Hotel, a 186-room beach hotel at Harrow Point, Tessaly. The hotel is owned and run by Pellmore Leisure Ltd, and the group would buy all the shares of Pellmore Leisure Ltd from its current owners for VKR 58,000,000, subject to completion accounts. Resolution OL-2026-05-02: the board approved the acquisition on the terms presented.
## 3. Financing of the acquisition
The CFO reported that Corvane Bank plc had offered a seven-year term loan of VKR 42,000,000 for the purchase, and that the balance of the price would be paid from the group's cash. Resolution OL-2026-05-03: the board accepted the bank's offer and authorised the Chief Executive and the CFO to sign the facility agreement.
## 4. Audit management letter
The board noted the management letter from Halden Rowe LLP on the audit of 2025 and asked the CFO to close all high-priority points by 30 September 2026.
## 5. Next meeting
The next meeting will be held on 10 September 2026. The meeting closed at 16:50.
Signed: Helena Marchetti, Chair. Pieter Lomax, Company Secretary.
""")

# Memos and client reports.

write_docx("memo_corran_transfer_pricing.docx", """
# Memo: Corran Shipping, Management Fees Paid to Corran Holdings BV
To: Karim Belhaj, Tax Partner. From: Tobias Wren, Senior Manager. Date: 9 June 2026.
## Background
Corran Shipping Ltd pays its parent company, Corran Holdings BV of Nordmark, a management fee for group IT, finance and fleet planning services. For 2025 the fee was VKR 14.2 million, calculated as the parent's costs plus a mark-up of 12%.
## Benchmarking
We tested the fee with the transactional net margin method against eleven comparable independent service companies. Their net cost plus mark-ups have an interquartile range of 4.1% to 7.9%, with a median of 5.6%.
## Conclusion
The 12% mark-up is above the arm's length range. If the Valdorian Revenue Service adjusted the mark-up to the median, the deductible fee for 2025 would fall by about VKR 811,000, and the extra corporate tax would be about VKR 121,700, before penalties and interest.
## Recommendation
We recommend that the client signs a revised intercompany agreement setting the mark-up at 5.6% from 1 July 2026, and that the local file for 2025 explains the position. We should discuss with the client whether to adjust the 2025 return voluntarily.
""")

write_pdf("memo_tamsin_rd_relief_2025.pdf", """
# Memo: Research and Development Relief for 2025
To: Mira Castellanos, Chief Executive, Tamsin Robotics Ltd. From: Karim Belhaj, Halden Rowe LLP. Date: 24 March 2026.
## 1. The relief
Under the Valdorian Corporate Tax Law, a company may deduct 150% of its qualifying research and development spending, instead of 100%, when it calculates its taxable income.
## 2. What qualifies
Qualifying spending is the cost of staff directly working on research and development, consumable materials used up in it, software licences used for it, and 65% of payments to subcontractors who carry out part of it. Capital expenditure, rent and the cost of registering patents do not qualify.
## 3. Your 2025 claim
| Cost | Qualifying amount (VKR) |
| Engineering staff | 2,450,000 |
| Consumables | 310,000 |
| Software licences | 120,000 |
| Subcontractors (65% of VKR 492,308) | 320,000 |
| Total qualifying spending | 3,200,000 |
## 4. Value of the relief
The extra deduction is 50% of VKR 3,200,000, or VKR 1,600,000, worth VKR 240,000 at the corporate tax rate of 15%. Because Tamsin made a tax loss in 2025, the extra deduction increases the loss carried forward to later years rather than giving a cash refund now.
## 5. Deadline
The claim is made in the 2025 corporate tax return, which is due by 30 June 2026. A claim can be amended within twelve months after that deadline.
""")

write_pdf("vat_health_check_velvetleaf.pdf", """
# VAT Health Check Report
Velvetleaf Pharmacies LLC. Prepared by Halden Rowe LLP. Date of report: 15 March 2026. Period covered: 1 January 2024 to 31 December 2025.
## 1. Summary
We reviewed a sample of 400 sales and purchase invoices across the head office and the 18 branches, and the VAT returns for the 24 months of the period. We found 37 errors. Most of them come from the VAT rate applied to sales of vitamins and food supplements.
## 2. Results by area
| Area | Invoices tested | Errors | Main issue |
| Sales: prescription medicines | 120 | 2 | Wrong customer details on invoices |
| Sales: vitamins and supplements | 80 | 22 | Zero rate applied where the standard rate is due |
| Sales: cosmetics and toiletries | 60 | 3 | Discounts not reflected in the VAT charged |
| Purchases: stock | 90 | 6 | Input VAT claimed on invoices without the supplier's tax number |
| Purchases: overheads | 50 | 4 | VAT recovered on staff entertainment |
## 3. Controls
The till system sets the VAT rate from the product category. Supplements were set up in the same category as medicines when the system was installed in 2023, and nobody has reviewed the categories since.
## 4. Next steps
We will set out the amounts involved and the options for correcting past returns in a separate memo. Prepared by Priyanka Dutt, Manager.
""")

write_docx("memo_velvetleaf_vat_supplements.docx", """
# Memo: Velvetleaf Pharmacies, VAT on Vitamins and Supplements
To: Karim Belhaj, Tax Partner. From: Priyanka Dutt, Manager. Date: 2 April 2026.
## Background
Our health check report of 15 March 2026 showed that the client has been zero-rating its sales of vitamins and food supplements since January 2024.
## The law
Under the Valdorian VAT Law, only medicines on the national formulary are zero-rated. Vitamins and supplements that are not on the formulary are standard-rated at 8%.
## Estimated exposure
The client's sales of vitamins and supplements in 2024 and 2025 were VKR 3,900,000. We estimate the VAT under-declared at VKR 312,000.
## Penalties
If the client makes a voluntary disclosure before the Valdorian Revenue Service opens an audit, the penalty is 5% of the tax. If the Service finds the error first, the penalty is 30%.
## Recommendation
The client should file a voluntary disclosure by 30 April 2026 and correct the product categories in its till system from 1 May 2026. This work is outside our engagement letter and needs a separate fee quote.
""")

write_docx("memo_hourly_rates_2026.docx", """
# Memo: Hourly Rates from 1 January 2026
To: All partners and staff. From: Imogen Thorne, Managing Partner. Date: 1 December 2025.
The Management Board has approved the standard hourly rates below for all time-based work from 1 January 2026. Fixed fees already agreed in engagement letters are not affected.
| Grade | 2025 rate (VKR) | 2026 rate (VKR) |
| Partner | 1,050 | 1,150 |
| Director | 840 | 900 |
| Senior Manager | 680 | 720 |
| Manager | 560 | 590 |
| Senior | 400 | 420 |
| Associate | 270 | 290 |
| Trainee | 180 | 195 |
Engagement partners may agree a discount of up to 10% for a client without further approval.
""")


def tax_computation(year: int, prepared: str, rows: list[tuple[str, str]], deadline: str) -> str:
    table = "\n".join(f"| {item} | {amount} |" for item, amount in rows)
    return f"""
# Corporate Tax Computation: Year Ended 31 December {year}
Client: Dunmore Cement Industries PJSC, tax registration number 310-4471-902. Prepared by Halden Rowe LLP on {prepared}.
## Computation
| Item | VKR |
{table}
## Notes
- Depreciation in the financial statements is not deductible; tax depreciation allowances are given instead, as shown in the tax fixed asset schedule.
- Only 50% of client entertainment is deductible.
- Dividends received from Valdorian companies are exempt.
- The return and the balance of tax are due by {deadline}.
"""


write_pdf("tax_computation_dunmore_fy2024.pdf", tax_computation(2024, "19 June 2025", [
    ("Profit before tax per financial statements", "41,860,000"), ("Add: accounting depreciation", "22,140,000"),
    ("Add: 50% of client entertainment", "310,000"), ("Add: fines and penalties", "120,000"),
    ("Add: donations to unapproved bodies", "75,000"), ("Less: tax depreciation allowances", "(25,400,000)"),
    ("Less: exempt dividend income", "(1,900,000)"), ("Taxable income", "37,205,000"),
    ("Corporate tax at 15%", "5,580,750"), ("Less: instalments paid during the year", "(4,800,000)"),
    ("Balance payable", "780,750")], "30 June 2025"))
write_pdf("tax_computation_dunmore_fy2025.pdf", tax_computation(2025, "12 June 2026", [
    ("Profit before tax per financial statements", "57,640,000"), ("Add: accounting depreciation", "23,480,000"),
    ("Add: 50% of client entertainment", "285,000"), ("Add: fines and penalties", "40,000"),
    ("Add: donations to unapproved bodies", "60,000"), ("Less: tax depreciation allowances", "(27,950,000)"),
    ("Less: exempt dividend income", "(2,100,000)"), ("Taxable income", "51,455,000"),
    ("Corporate tax at 15%", "7,718,250"), ("Less: instalments paid during the year", "(6,900,000)"),
    ("Balance payable", "818,250")], "30 June 2026"))

write_pdf("management_letter_orchid_lane_fy2025.pdf", """
# Management Letter: Audit of the Year Ended 31 December 2025
From Halden Rowe LLP to the Audit Committee, Orchid Lane Hospitality Group Ltd. Date: 28 April 2026.
During our audit we found the matters below. They did not change our audit opinion, but we recommend that management deals with them. Each finding shows its priority, our recommendation, management's response and the agreed target date.
## Finding 1: Revenue cut-off at the Seabright Hotel (priority: high)
Room revenue for guests staying over 31 December was recorded in full on check-in, so revenue for 2025 was overstated by VKR 412,000 before our adjustment. Recommendation: recognise room revenue night by night. Management response: agreed; the hotel system will be changed. Target date: 30 June 2026.
## Finding 2: Bank reconciliations (priority: high)
Bank reconciliations for the group's four operating accounts were prepared but were not reviewed by anyone other than the preparer for July, August and September 2025. Recommendation: the Financial Controller should review and sign each reconciliation within ten working days of the month end. Management response: agreed; the Financial Controller has signed every reconciliation since January 2026. Target date: 31 May 2026.
## Finding 3: Fixed asset register (priority: medium)
The fixed asset register was not reconciled to the general ledger during the year. At year end the two differed by VKR 96,500. Recommendation: reconcile the register to the ledger every quarter. Management response: agreed. Target date: 30 September 2026.
## Finding 4: Changes to supplier bank details (priority: medium)
Changes to supplier bank details were made by an accounts payable clerk without a call-back to the supplier on a known phone number. Recommendation: confirm every change by calling the supplier, and have a second person approve it. Management response: agreed. Target date: 31 May 2026.
## Finding 5: Access of leavers to the hotel system (priority: low)
Six user accounts of staff who had left were still active at year end. Recommendation: HR should notify IT of every leaver on the last working day. Management response: agreed. Target date: 30 June 2026.
Yours faithfully, Lucia Ferro, Partner, for and on behalf of Halden Rowe LLP.
""")

write_pdf("due_diligence_basalt_ridge.pdf", """
# Financial Due Diligence Report: Project Granite
Prepared for the Board of Directors of Dunmore Cement Industries PJSC by Halden Rowe LLP. Date: 2 September 2026. Strictly private and confidential.
## 1. The target
Basalt Ridge Aggregates Ltd runs a limestone and basalt quarry at Fenwick Hill, 40 km from Kharun Bay, and two crushing plants. Its quarry licence was renewed in 2019 for ten years and expires on 31 October 2029. The renewal process starts two years before expiry and includes an environmental impact assessment.
## 2. Earnings
| VKR million | 2023 | 2024 | 2025 |
| Revenue | 52.4 | 58.9 | 63.1 |
| Reported EBITDA | 8.7 | 10.2 | 11.3 |
| Normalisation adjustments | (0.4) | (0.6) | (0.9) |
| Normalised EBITDA | 8.3 | 9.6 | 10.4 |
The adjustments remove a one-off insurance gain in 2025 and bring the owner's salary up to a market rate for a managing director.
## 3. Net debt
Net debt at 30 June 2026 was VKR 14.8 million, including VKR 3.1 million of equipment leases.
## 4. Working capital
Working capital averaged VKR 6.2 million over the twelve months to 30 June 2026. We suggest this amount as the normal level of working capital in the purchase agreement.
## 5. Key risks
- The quarry licence renewal: without it the business cannot extract after 2029.
- The site restoration provision appears to be understated by about VKR 2.3 million.
- Customer concentration: the three largest customers bought 61% of output in 2025.
""")

write_docx("partners_meeting_2026-11-04.docx", """
# Partners' Meeting: Minutes
Halden Rowe LLP. Meeting held on 4 November 2026 at 16:00 in the boardroom, 14 Quayside Row, Port Elsin.
Present: Imogen Thorne, Managing Partner (chair); Karim Belhaj; Lucia Ferro; Owen Achterberg. In attendance: Nora Feldkamp, Finance Director.
## 1. Results to 31 October
Fee income for the ten months to 31 October 2026 was VKR 21.6 million, 4% ahead of budget. Lock-up (work in progress plus debtors) stood at 96 days against a target of 80 days. Partners agreed to chase all debts over 90 days before the year end.
## 2. Write-offs
The meeting approved writing off VKR 7,800 of time on the Velvetleaf Wellness LLC VAT registration, where the work took longer than planned because of delays at the Revenue Service.
## 3. Tessaly office
The partners approved opening a two-room office in Tessaly from March 2027, led by Lucia Ferro, with a budget of VKR 350,000 for the first year.
## 4. Training
All staff must complete the annual anti-money laundering refresher by 15 December 2026.
## 5. Rates for 2027
Hourly rates for 2027 will be decided at the December meeting.
""")

# Arabic documents: Word handles the Arabic shaping, so these are .docx, not PDF.

write_docx("engagement_letter_sarab_palms_ar.docx", """
# رسالة تكليف: خدمات الامتثال الضريبي لعام 2026
هالدن رو إل إل بي، محاسبون قانونيون ومستشارون ضريبيون، 14 كوايسايد رو، بورت إلسن، فالدوريا.
المرجع: HR/ENG/2026/031. التاريخ: 3 فبراير 2026.
إلى: السيد عادل الكرمي، الشريك المدير، شركة نخيل السراب للتمور ذ.م.م، المنطقة الصناعية، خليج خارون.
تحية طيبة وبعد،
تحدد هذه الرسالة الشروط التي تقدم بموجبها شركة هالدن رو إل إل بي خدماتها الضريبية إلى شركتكم.
## نطاق الخدمات
- إعداد وتقديم إقرارات ضريبة القيمة المضافة الربع سنوية عن عام 2026.
- إعداد وتقديم إقرار ضريبة الشركات عن السنة المنتهية في 31 ديسمبر 2025.
- الرد على استفسارات مصلحة الإيرادات الفالدورية المتعلقة بالإقرارات التي نقدمها.
ولا يشمل هذا التكليف تمثيل الشركة في أي تدقيق ضريبي أو نزاع مع المصلحة، ويتفق على ذلك بشكل منفصل.
## الأتعاب
تبلغ أتعابنا عن جميع الخدمات المذكورة أعلاه 42,000 كرونة فالدورية، غير شاملة ضريبة القيمة المضافة، وتدفع على أربعة أقساط ربع سنوية متساوية قيمة كل منها 10,500 كرونة فالدورية، يستحق أولها عند توقيع هذه الرسالة.
## مسؤولياتكم
تلتزم الشركة بتزويدنا بسجلات المبيعات والمشتريات لكل ربع خلال خمسة عشر يوماً من نهاية الربع، وتتحمل مسؤولية صحة هذه السجلات واكتمالها.
## فريق العمل
يتولى الشريك كريم بلحاج مسؤولية هذا التكليف، وتتولى المديرة بريانكا دوت إدارة العمل اليومي.
## مدة التكليف وإنهاؤه
يسري هذا التكليف حتى 31 مارس 2027، ويجوز لأي من الطرفين إنهاؤه بإشعار كتابي مدته ستون يوماً.
## حدود المسؤولية
لا تتجاوز مسؤوليتنا الإجمالية عن أي مطالبة تنشأ عن هذا التكليف ضعفي الأتعاب المدفوعة بموجب هذه الرسالة، إلا في حالات الاحتيال أو التقصير المتعمد.
وتفضلوا بقبول فائق الاحترام، كريم بلحاج، الشريك، عن هالدن رو إل إل بي.
""", rtl=True)

write_docx("partners_resolution_sarab_palms_ar.docx", """
# محضر اجتماع الجمعية العمومية للشركاء
شركة نخيل السراب للتمور ذ.م.م. عقد الاجتماع في 26 أبريل 2026 في مقر الشركة بالمنطقة الصناعية في خليج خارون.
## الحضور
حضر الاجتماع جميع الشركاء: عادل الكرمي (55% من الحصص)، ونور الهدى السعدي (30% من الحصص)، وسامي بركات (15% من الحصص)، وبذلك يكون النصاب مكتملاً.
## القرار الأول: زيادة رأس المال
قرر الشركاء بالإجماع زيادة رأس مال الشركة من 5,000,000 كرونة فالدورية إلى 8,000,000 كرونة فالدورية، عن طريق تحويل 1,800,000 كرونة فالدورية من الأرباح المحتجزة، ومساهمة نقدية من الشركاء قدرها 1,200,000 كرونة فالدورية بنسبة حصصهم.
## القرار الثاني: تعيين المدير العام
قرر الشركاء تعيين السيدة سلمى الدباغ مديراً عاماً للشركة لمدة ثلاث سنوات اعتباراً من 1 مايو 2026، على أن يتنحى السيد عادل الكرمي عن الإدارة اليومية ويبقى شريكاً.
## القرار الثالث: صلاحيات التوقيع
يحق للمدير العام التوقيع منفرداً على العقود والشيكات والتحويلات المصرفية التي لا تتجاوز قيمتها 250,000 كرونة فالدورية للمعاملة الواحدة، وما زاد على ذلك يتطلب توقيعها مع توقيع أحد الشريكين عادل الكرمي أو نور الهدى السعدي.
## القرار الرابع: الحساب المصرفي
قرر الشركاء فتح حساب جارٍ باسم الشركة لدى بنك كورفان، وتفويض المدير العام بإتمام إجراءات فتحه.
وقع المحضر جميع الشركاء الحاضرين.
""", rtl=True)

# Spreadsheets. Rows are made up from a fixed seed, so a rebuild gives the same rows.
rng = random.Random(2026)
PARTNERS = ["Imogen Thorne", "Karim Belhaj", "Lucia Ferro", "Owen Achterberg"]
AS_AT = date(2026, 11, 30)          # the ledger is up to date to the end of November

NAMED_CLIENTS = [
    ("CL-101", "Corran Shipping Ltd", "Transport", "Port Elsin", "Karim Belhaj", "Medium", "2025-06-18"),
    ("CL-102", "Velvetleaf Pharmacies LLC", "Health care", "Ravenmoor", "Karim Belhaj", "Low", "2024-03-05"),
    ("CL-103", "Dunmore Cement Industries PJSC", "Manufacturing", "Kharun Bay", "Lucia Ferro", "Medium", "2025-10-02"),
    ("CL-104", "Silverfin Seafood Trading LLC", "Food", "Port Elsin", "Owen Achterberg", "Medium", "2025-01-27"),
    ("CL-105", "Orchid Lane Hospitality Group Ltd", "Hospitality", "Tessaly", "Lucia Ferro", "High", "2026-02-16"),
    ("CL-106", "Tamsin Robotics Ltd", "Technology", "Westerholm", "Karim Belhaj", "Medium", "2025-02-11"),
    ("CL-107", "Sarab Palms Dates Co. LLC", "Food", "Kharun Bay", "Karim Belhaj", "High", "2026-01-20"),
]
NAME_WORDS = ["Alder", "Calloway", "Eastwick", "Foxglove", "Greystone", "Hollins", "Ivybridge", "Kingsmere",
              "Larkspur", "Millbrook", "Northcott", "Oakhurst", "Pennant", "Quarrington", "Redfern", "Stonehaven",
              "Thistledown", "Wyncliffe"]
BUSINESSES = {"Dental Clinics": "Health care", "Medical Labs": "Health care", "Freight": "Transport",
              "Builders": "Construction", "Software": "Technology", "Bakeries": "Food", "Textiles": "Retail",
              "Hotels": "Hospitality", "Engineering": "Manufacturing", "Motors": "Retail"}
CITIES = ["Port Elsin", "Ravenmoor", "Kharun Bay", "Tessaly", "Westerholm"]

clients = list(NAMED_CLIENTS)
for n, (word, business) in enumerate(rng.sample([(w, b) for w in NAME_WORDS for b in BUSINESSES], 33), start=108):
    review = date(2023, 6, 1) + timedelta(days=rng.randrange(0, 1250))
    clients.append((f"CL-{n}", f"{word} {business} {rng.choice(['LLC', 'Ltd'])}", BUSINESSES[business],
                    rng.choice(CITIES), rng.choice(PARTNERS), rng.choices(["Low", "Medium", "High"], [50, 35, 15])[0],
                    review.isoformat()))

SERVICES = [("Corporate tax return", 18500), ("VAT return", 2100), ("Audit (stage bill)", 63000),
            ("Transfer pricing documentation", 26000), ("Payroll services", 1450), ("Bookkeeping", 3900),
            ("Tax health check", 14000), ("Advisory (time-based)", None)]
issued = []
for month in range(1, 12):
    for _ in range(30):
        service, fee = rng.choice(SERVICES)
        net = rng.randrange(4, 61) * rng.choice([590, 720, 1150]) if fee is None else fee * rng.choice([1, 1, 1, 2])
        issued.append((date(2026, month, rng.randrange(1, 29)), rng.choice(clients)[0], service, net))
issued.sort()

wb = Workbook()
sheet = wb.active
sheet.title = "Clients"
sheet.append(["Client ID", "Client name", "Sector", "City", "Partner", "AML risk", "Last CDD review"])
for client in clients:
    sheet.append(list(client))
sheet = wb.create_sheet("Invoices")
sheet.append(["Invoice", "Client ID", "Issue date", "Service", "Net (VKR)", "VAT (VKR)", "Total (VKR)", "Status",
              "Paid on"])
for n, (issue, client_id, service, net) in enumerate(issued, start=1):
    vat = round(net * 0.08, 2)
    if issue + timedelta(days=30) < AS_AT:
        status = rng.choices(["Paid", "Overdue"], [80, 20])[0]
    else:
        status = rng.choices(["Paid", "Unpaid"], [35, 65])[0]
    paid = min(issue + timedelta(days=rng.randrange(5, 56)), AS_AT).isoformat() if status == "Paid" else ""
    sheet.append([f"HR-26-{n:04d}", client_id, issue.isoformat(), service, net, vat, net + vat, status, paid])
save_workbook(wb, "billing_ledger_2026.xlsx")

STAFF = [("S01", "Imogen Thorne", "Partner", "Advisory"), ("S02", "Karim Belhaj", "Partner", "Tax"),
         ("S03", "Lucia Ferro", "Partner", "Audit"), ("S04", "Owen Achterberg", "Partner", "Advisory"),
         ("S05", "Tobias Wren", "Senior Manager", "Tax"), ("S06", "Aisha Mensah", "Manager", "Audit"),
         ("S07", "Priyanka Dutt", "Manager", "Tax"), ("S08", "Joel Nakamura", "Manager", "Audit"),
         ("S09", "Felix Oduya", "Senior", "Tax"), ("S10", "Hana Kovac", "Manager", "Risk and Compliance"),
         ("S11", "Ruth Abernathy", "Senior", "Audit"), ("S12", "Mateo Lindgren", "Senior", "Advisory"),
         ("S13", "Zara Whitlock", "Associate", "Tax"), ("S14", "Ibrahim Saleh", "Associate", "Audit"),
         ("S15", "Chloe Varela", "Associate", "Audit"), ("S16", "Devon Ashby", "Associate", "Tax"),
         ("S17", "Leila Haddou", "Trainee", "Audit"), ("S18", "Sam Okoro", "Trainee", "Tax")]
WORK = {"Tax": ([c for c in clients if c[0] in ("CL-101", "CL-102", "CL-106", "CL-107")] + clients[7:17],
                ["Tax return preparation", "VAT return", "Tax research", "Client meeting", "Review"]),
        "Audit": ([c for c in clients if c[0] in ("CL-103", "CL-105")] + clients[17:25],
                  ["Interim fieldwork", "Planning", "Testing", "Review", "Client meeting"]),
        "Advisory": ([c for c in clients if c[0] in ("CL-103", "CL-104", "CL-106")] + clients[25:30],
                     ["Due diligence", "Valuation", "Client meeting", "Report writing"]),
        "Risk and Compliance": ([], [])}
INTERNAL = ["Training", "Business development", "Firm administration", "Recruitment"]
entries = []
for staff_id, _, grade, department in STAFF:
    clients_of, tasks = WORK[department]
    internal_share = {"Partner": 0.45, "Trainee": 0.35}.get(grade, 0.2) if clients_of else 1.0
    for week in range(13):
        monday = date(2026, 6, 29) + timedelta(weeks=week)
        for day in sorted(rng.sample(range(5), rng.randrange(2, 5))):
            when = monday + timedelta(days=day)
            if not date(2026, 7, 1) <= when <= date(2026, 9, 30):
                continue
            hours = rng.randrange(2, 16) / 2
            if rng.random() < internal_share:
                entries.append((when, staff_id, "INT", "Internal", rng.choice(INTERNAL), hours, "No"))
            else:
                client = rng.choice(clients_of)
                entries.append((when, staff_id, client[0], client[1], rng.choice(tasks), hours, "Yes"))
entries.sort()

wb = Workbook()
sheet = wb.active
sheet.title = "Staff"
sheet.append(["Staff ID", "Name", "Grade", "Department"])
for person in STAFF:
    sheet.append(list(person))
sheet = wb.create_sheet("Time entries")
sheet.append(["Date", "Staff ID", "Client ID", "Client", "Task", "Hours", "Billable"])
for when, *rest in entries:
    sheet.append([when.isoformat(), *rest])
save_workbook(wb, "timesheets_2026_q3.xlsx")

ASSET_TYPES = {  # category: (descriptions, cost range in VKR, useful life in years)
    "Plant and machinery": (["Ball mill drive", "Raw meal vertical mill", "Packing machine", "Bag filter",
                             "Belt conveyor", "Crusher jaw assembly", "Kiln burner", "Compressor"],
                            (180_000, 4_800_000), 15),
    "Vehicles": (["Tipper truck 40t", "Bulk cement tanker", "Pickup 4x4", "Forklift 5t", "Wheel loader",
                  "Staff minibus"], (95_000, 1_400_000), 6),
    "IT equipment": (["Laptop", "Server", "Network switch", "Plant control workstation", "Printer"],
                     (4_000, 160_000), 4),
    "Furniture and fittings": (["Office desks", "Meeting room furniture", "Canteen fit-out", "Filing cabinets"],
                               (6_000, 220_000), 8),
    "Buildings": (["Workshop extension", "Warehouse", "Laboratory building", "Office block refurbishment"],
                  (900_000, 9_500_000), 30)}
SITES = ["Kharun Bay plant", "Kharun Bay plant", "Port Elsin depot", "Head office"]

wb = Workbook()
sheet = wb.active
sheet.title = "Register"
sheet.append(["Asset ID", "Description", "Category", "Site", "Acquired", "Cost (VKR)", "Useful life (years)",
              "Accumulated depreciation 31 Dec 2025 (VKR)", "Status"])
for n in range(1, 161):
    category = rng.choices(list(ASSET_TYPES), [40, 30, 35, 20, 10])[0]
    descriptions, (low, high), life = ASSET_TYPES[category]
    acquired = date(2012, 1, 1) + timedelta(days=rng.randrange(0, 5100))
    cost = rng.randrange(low // 500, high // 500) * 500
    years_used = (date(2025, 12, 31) - acquired).days / 365.25
    depreciation = min(cost, round(cost * years_used / life))
    site = "Head office" if category == "IT equipment" and rng.random() < 0.5 else rng.choice(SITES)
    status = "Disposed" if rng.random() < 0.1 else "In use"
    sheet.append([f"DC-FA-{n:04d}", rng.choice(descriptions), category, site, acquired.isoformat(), cost, life,
                  depreciation, status])
save_workbook(wb, "fixed_asset_register_dunmore.xlsx")

print(f"Built the made-up files in {OUT}")
