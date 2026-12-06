"""Builds the made-up Word, PDF and Excel files in eval/documents/ that the golden questions ask about.

Everything here is invented: the country (Azuria), its tax rules, the companies and the people.
The Markdown documents in eval/documents/ are written by hand; this script builds the others.
The files are committed, so you only need this to change or rebuild them. Run it from the repo folder:

    uv run --no-project --python 3.13 --with reportlab --with openpyxl --with python-docx \
        python eval/make_documents.py

If you change a document, check that every quote in eval/questions.json is still found:
python -m eval.score stops with an error when one isn't.
"""
import random
from pathlib import Path
from xml.sax.saxutils import escape

import docx
from openpyxl import Workbook
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

OUT = Path(__file__).parent / "documents"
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


def write_docx(name: str, text: str) -> None:
    d = docx.Document()
    for kind, value in blocks(text):
        if kind.startswith("heading"):
            d.add_heading(value, level=int(kind[-1]))
        elif kind == "bullet":
            d.add_paragraph(value, style="List Bullet")
        elif kind == "table":
            table = d.add_table(rows=len(value), cols=len(value[0]))
            table.style = "Table Grid"
            for r, row in enumerate(value):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = cell
        else:
            d.add_paragraph(value)
    d.save(OUT / name)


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


write_docx("vat_guide.docx", """
# Value Added Tax: A Guide for Registered Businesses
Azurian Revenue Authority. Edition 5, March 2026. This guide covers VAT registration, invoices, returns and the recovery of VAT on business costs.
## 1. How VAT works
VAT is charged at the standard rate of 5% on most supplies of goods and services made in Azuria, and on most imports. A registered business adds VAT to its sales (output tax), deducts the VAT it paid on business purchases (input tax), and pays the difference to the Authority. When input tax is higher than output tax, the excess is refunded or carried forward, at the business's choice.
## 2. When a business must register
A business must register for VAT when the value of its taxable supplies and imports in the previous twelve months was more than AZD 375,000, or when it expects that value to be passed in the next thirty days. The application must be submitted within thirty days of the date on which the business became required to register.
A business may register voluntarily when its supplies, imports or taxable expenses are more than AZD 187,500. A non-resident business that makes taxable supplies in Azuria must register from its first supply, whatever the value, unless the customer accounts for the VAT under the reverse charge.
## 3. Zero-rated supplies
Zero-rated supplies are taxable at 0%. No VAT is charged to the customer, but the supplier can still recover the input tax on its related costs. The main zero-rated supplies are:
- exports of goods and services to customers outside Azuria;
- international transport of passengers and goods, and services directly connected with it;
- the first sale or lease of a residential building within three years of its completion;
- school and university education provided by licensed institutions, with related books and uniforms;
- preventive and basic health care services and listed medicines;
- investment gold, silver and platinum of 99% purity or more;
- crude oil and natural gas.
## 4. Exempt supplies
Exempt supplies carry no VAT, and the supplier cannot recover the input tax on the costs of making them. The exempt categories are:
- financial services paid for by an implicit margin, such as interest on loans and the spread on currency exchange, while services paid by an explicit fee are standard rated;
- the lease or sale of residential buildings, other than a zero-rated first supply;
- bare land without any buildings or utilities;
- local passenger transport by bus, metro, taxi and ferry.
## 5. Tax invoices
A registered supplier must issue a tax invoice within fourteen days of the date of supply. A full tax invoice must show:
- the words "Tax Invoice" in a prominent place;
- the supplier's name, address and tax registration number;
- the customer's name, address and tax registration number, if the customer is registered;
- a unique sequential invoice number and the date of issue;
- the date of supply, if different from the date of issue;
- a description, quantity and unit price of the goods or services;
- the rate of VAT and the amount of VAT payable, shown in AZD.
A simplified tax invoice, without the customer details, may be issued when the customer is not registered or when the total value is AZD 10,000 or less.
## 6. Returns and payment
Most businesses file VAT returns every quarter. Businesses with annual taxable supplies above AZD 150 million file monthly. The return must be submitted, and the tax paid, no later than the 28th day after the end of the tax period. A nil return is still required for a period with no supplies.
## 7. Recovering input tax
Input tax can be recovered only when the business holds a valid tax invoice or import document, uses the goods or services for making taxable supplies, and pays the supplier, or intends to pay, within six months of the agreed payment date. If payment is not made within that time, the input tax already recovered must be repaid.
Input tax cannot be recovered on:
- entertainment provided to people who are not employees, such as clients and guests;
- motor vehicles that are available for private use by an employee;
- goods and services used by employees for personal purposes, unless the employer is required by law to provide them.
## 8. Imports and the reverse charge
A registered business that imports goods does not pay VAT in cash at customs. Instead it reports the import VAT as output tax in its return and recovers it as input tax in the same return, so there is usually no cash cost. Services bought from suppliers outside Azuria are treated the same way.
## 9. Bad debts
A supplier can reduce its output tax for a debt the customer has not paid if six months have passed since the payment was due, the debt has been written off in the supplier's accounts, and the customer has been sent a written notice of the amount written off.
## 10. Record keeping
Registered businesses must keep their VAT records, including invoices, import documents and accounting records, for at least five years after the end of the tax period. Records about real estate must be kept for fifteen years.
## 11. Refunds for tourists
Visitors from abroad can claim back the VAT on goods bought from retailers that take part in the tourist refund scheme. The purchase must be at least AZD 250 at one retailer, and the goods must leave Azuria with the visitor within ninety days of purchase. A fee of AZD 4.80 per tax-free tag is deducted from each refund. Services, such as hotel stays and restaurant meals, are not covered.
""")

write_docx("employment_contract.docx", """
# Employment Contract
This contract is made on 12 January 2026 between Saltmarsh Analytics FZ-LLC, licence number FZ-30418, of Office 1702, Innovation Tower, Capital District, Azuria (the "Employer"), and Daniel Okafor, holder of passport number P7741920 (the "Employee").
## 1. Position and duties
The Employee is employed as Senior Data Engineer in the Data Platform team, reporting to the Head of Engineering. The Employee shall perform the duties described in the job description attached as Schedule 1 and any other reasonable duties the Employer assigns that fit the Employee's skills.
## 2. Start date and place of work
Employment starts on 1 March 2026. The Employee will work from the Employer's office in Innovation Tower and may work remotely for up to two days a week with the manager's approval. Travel abroad may be required for client projects.
## 3. Probation
The first six months of employment are a probation period. During probation either party may end the contract by giving fourteen days' written notice. The Employer may extend probation once, by up to three months, by telling the Employee in writing before it ends.
## 4. Working hours
Normal working hours are forty hours a week, from Monday to Friday, between 8:30 and 17:30 with a one-hour lunch break. During the holy month the working day is reduced by two hours. As a senior employee, the Employee is not entitled to overtime pay, but may take time off in lieu for weekend work approved in advance.
## 5. Basic salary
The Employer shall pay the Employee a basic salary of AZD 32,000 per month, paid into the Employee's bank account on or before the 25th day of each month. The basic salary will be reviewed each January, and any increase is at the Employer's discretion.
## 6. Annual bonus
The Employee is eligible for a discretionary annual bonus of up to 15% of annual basic salary, based on company and individual performance. No bonus is payable if the Employee has given or received notice on the payment date.
## 7. Allowances and benefits
In addition to the basic salary, the Employer shall pay a housing allowance of AZD 8,000 per month and a transport allowance of AZD 1,500 per month. The Employer provides private health insurance for the Employee, the Employee's spouse and up to three children, and one return economy flight ticket to the Employee's home country each year.
## 8. Annual leave
The Employee is entitled to thirty working days of paid annual leave in each calendar year, in addition to public holidays. Leave dates must be agreed with the manager. Up to ten unused days may be carried into the next year; any other unused leave is lost unless the Employer asked the Employee not to take it.
## 9. Sick leave
After probation the Employee is entitled to up to ninety days of sick leave each year, supported by a medical certificate: the first fifteen days on full pay, the next thirty days on half pay, and the remaining days unpaid.
## 10. Other leave
The Employee is entitled to five working days of parental leave on full pay after the birth of a child, five days of bereavement leave on the death of a spouse, and three days on the death of a parent, child or sibling.
## 11. Confidentiality
During employment and at any time afterwards, the Employee shall not disclose or misuse any confidential information of the Employer or its clients, including source code, data models, client data and pricing. On leaving, the Employee shall return all company property and delete any company information held on personal devices.
## 12. Intellectual property
All software, documents, inventions and other work created by the Employee in the course of employment belong to the Employer. The Employee shall sign any document needed to register or protect those rights.
## 13. Notice of termination
After probation either party may terminate this contract by giving sixty days' written notice. The Employer may pay basic salary instead of all or part of the notice period, or ask the Employee not to attend work during it.
## 14. Dismissal without notice
The Employer may dismiss the Employee without notice and without end of service gratuity for gross misconduct, including fraud, serious breach of confidentiality, violence at work, or being absent without a valid reason for more than seven consecutive days.
## 15. End of service gratuity
On leaving after at least one year of continuous service, the Employee is entitled to an end of service gratuity based on the last basic salary: twenty-one days' basic salary for each of the first five years of service, and thirty days' basic salary for each further year. The total gratuity may not exceed two years' basic salary.
## 16. Restriction after employment
For twelve months after employment ends, the Employee shall not work for, or provide services to, a competitor of the Employer in Azuria, and shall not approach any client of the Employer with whom the Employee worked in the last year of employment.
## 17. Governing law
This contract is governed by the employment laws of Azuria and the regulations of the Capital District Free Zone. Disputes shall first be raised with the Free Zone Authority's employment office before any court claim is filed.
Signed for the Employer: Rana Haddad, Head of People. Signed by the Employee: Daniel Okafor.
""")

write_docx("board_minutes.docx", """
# Minutes of a Meeting of the Board of Directors
Qamar Lantern Trading LLC. Meeting held on 14 September 2026 at 10:00 in the boardroom, Level 9, Harbour Gate Building, Capital District, and by video link.
## Present
- Faisal Al Suwaidi, Chair
- Meera Pillai, Director
- Jonathan Reeve, Director (by video link)
- Salma Haddad, Independent Director
In attendance: Priya Raman, Chief Financial Officer; Omar Nasser, Company Secretary, who took the minutes. Apologies: Kenji Watanabe, Director.
## 1. Quorum and declarations of interest
The Chair confirmed that four of the five directors were present, so the meeting was quorate. Meera Pillai declared an interest in item 6 because her brother is a partner at the proposed contractor, and she did not vote on that item.
## 2. Minutes of the previous meeting
The minutes of the meeting held on 15 June 2026 were approved as a true record and signed by the Chair.
## 3. Financial statements for 2025
The CFO presented the audited financial statements for the year ended 31 December 2025. The auditor issued an unqualified opinion. Resolution BR-2026-09-01: the board approved the financial statements and authorised the Chair to sign them.
## 4. Dividend
The board considered the cash position and the forecast for the next twelve months. Resolution BR-2026-09-02: the board approved a final dividend of AZD 1,200,000 for 2025, to be paid to shareholders on 15 October 2026. Jonathan Reeve abstained, saying he would prefer to keep the cash for the move in item 5.
## 5. New office lease
The CFO reported on the negotiations for new premises. Resolution BR-2026-09-03: the board approved entering into a five-year lease of Unit 1204, Tower B, Marina Business Park, with Harbourline Properties LLC, on the terms presented, and authorised the CFO to sign it. The move is planned for January 2027.
## 6. Office fit-out contract
Resolution BR-2026-09-04: the board approved awarding the fit-out of the new office to Cobalt Interiors LLC for a fixed price of AZD 640,000, with completion required before the lease start date. Meera Pillai did not vote.
## 7. Auditor for 2026
The audit committee recommended a change of auditor at the end of the current firm's five-year term. Resolution BR-2026-09-05: the board approved the appointment of Ledgerline Audit Partners as external auditor for the financial year 2026, at a fee of AZD 185,000, subject to approval by the shareholders.
## 8. Information technology budget
Resolution BR-2026-09-06: the board approved an information technology budget of AZD 450,000 for 2027, mainly for a new accounting system and the replacement of laptops.
## 9. Changes in management
The Chair announced that Priya Raman has resigned as Chief Financial Officer with effect from 31 October 2026, to take up a role abroad, and thanked her for six years of service. Resolution BR-2026-09-07: the board appointed Ahmed Karimi, currently Financial Controller, as interim Chief Financial Officer from 1 November 2026 until a permanent appointment is made.
## 10. Corporate tax
The CFO confirmed that the company's corporate tax return for 2025 will be filed before the deadline of 30 September 2026 and that the expected tax is AZD 214,000. The board asked for a review of whether the company should form a tax group with its subsidiary, Qamar Lantern Logistics LLC.
## 11. Next meeting
The next meeting will be held on 7 December 2026 at 10:00. No other business was raised and the meeting closed at 12:15.
Signed: Faisal Al Suwaidi, Chair. Omar Nasser, Company Secretary.
""")

write_docx("arabic_tax_registration.docx", """
# دليل التسجيل في ضريبة الشركات
هيئة الإيرادات الأزورية. الإصدار الثاني، فبراير 2026. يشرح هذا الدليل خطوات تسجيل الشركات في ضريبة الشركات وتحديث بياناتها وإلغاء تسجيلها.
## من يجب عليه التسجيل
يجب على كل شركة خاضعة للضريبة أن تسجل لدى الهيئة وتحصل على رقم تسجيل ضريبي، حتى لو كانت تتوقع ألا تدفع أي ضريبة. ويجب على الشخص الطبيعي الذي يمارس نشاطاً تجارياً أن يسجل إذا تجاوزت إيرادات نشاطه الحد المحدد في القانون.
## المستندات المطلوبة
يقدم طلب التسجيل إلكترونياً عبر بوابة الهيئة، ويجب أن ترفق به المستندات التالية:
- نسخة سارية من الرخصة التجارية.
- نسخة من جواز سفر المدير المفوض بالتوقيع وبطاقة هويته.
- عقد التأسيس أو النظام الأساسي للشركة.
- ما يثبت صلاحية الشخص الذي يقدم الطلب نيابة عن الشركة، مثل التوكيل.
- عنوان الشركة المسجل وبيانات الاتصال بها.
## الرسوم ومدة المراجعة
التسجيل في ضريبة الشركات مجاني، ولا تفرض الهيئة أي رسوم على تقديم الطلب أو على إصدار شهادة التسجيل. تراجع الهيئة الطلب خلال عشرين يوم عمل من تاريخ استلامه مكتملاً، ويجوز لها أن تطلب معلومات إضافية، وعندها تبدأ المدة من جديد من تاريخ استلام هذه المعلومات.
## رقم التسجيل الضريبي
عند الموافقة على الطلب تصدر الهيئة للشركة رقم تسجيل ضريبي مكوناً من خمسة عشر رقماً، وشهادة تسجيل إلكترونية. ويجب ذكر هذا الرقم في الإقرارات الضريبية وفي جميع المراسلات مع الهيئة.
## المجموعة الضريبية
يجوز لشركة أم وشركاتها التابعة المقيمة أن تطلب معاملتها كمجموعة ضريبية واحدة تقدم إقراراً واحداً. ويشترط لذلك أن تملك الشركة الأم خمسة وتسعين بالمئة على الأقل من رأس مال كل شركة تابعة ومن حقوق التصويت فيها، وأن تكون لجميع الشركات السنة المالية نفسها، وألا تكون أي منها شخصاً مؤهلاً في منطقة حرة أو جهة معفاة.
## تعديل البيانات
يجب على الشركة إبلاغ الهيئة بأي تغيير في اسمها أو عنوانها المسجل أو نشاطها أو ملكيتها خلال عشرين يوماً من تاريخ التغيير، وذلك من خلال تعديل البيانات في البوابة الإلكترونية.
## إلغاء التسجيل
يجب على الشركة التي توقفت عن ممارسة أعمالها، أو التي تمت تصفيتها أو حلها، أن تقدم طلب إلغاء التسجيل خلال ثلاثة أشهر من تاريخ التوقف. ولا توافق الهيئة على إلغاء التسجيل إلا بعد تقديم جميع الإقرارات الضريبية المستحقة وسداد جميع الضرائب والغرامات حتى تاريخ التوقف.
## التواصل مع الهيئة
| القناة | التفاصيل |
| مركز الاتصال | الرقم 800 2727، من الأحد إلى الخميس من الساعة 7:30 صباحاً حتى الساعة 3:30 مساءً |
| البريد الإلكتروني | info@ara.example |
| مراكز خدمة العملاء | العاصمة والمدينة الشمالية، من الأحد إلى الخميس من الساعة 8:00 صباحاً حتى الساعة 2:00 ظهراً |
""")

write_pdf("office_lease.pdf", """
# Lease of Commercial Office Premises
Lease number HL-2026-0381. This lease is made on 1 October 2026 between Harbourline Properties LLC (the "Landlord") and Qamar Lantern Trading LLC (the "Tenant").
## 1. The premises
The Landlord lets to the Tenant Unit 1204 on the twelfth floor of Tower B, Marina Business Park, Capital District, with a net lettable area of 2,150 square feet (the "Premises"), together with the right to use four car parking spaces in the basement of Tower B.
## 2. Term
The lease is for five years, starting on 1 January 2027 and ending on 31 December 2031 (the "Term").
## 3. Rent
The Tenant shall pay the annual rent shown in the schedule below, in four equal instalments in advance on the first day of each quarter. Rent increases by 3% at the start of each lease year.
| Lease year | Period | Annual rent (AZD) | Quarterly instalment (AZD) |
| 1 | 1 January 2027 to 31 December 2027 | 258,000 | 64,500 |
| 2 | 1 January 2028 to 31 December 2028 | 265,740 | 66,435 |
| 3 | 1 January 2029 to 31 December 2029 | 273,712 | 68,428 |
| 4 | 1 January 2030 to 31 December 2030 | 281,924 | 70,481 |
| 5 | 1 January 2031 to 31 December 2031 | 290,381 | 72,595.25 |
## 4. Fit-out period
The Tenant may occupy the Premises from 1 November 2026 to fit them out. No rent or service charge is payable for the fit-out period from 1 November 2026 to 31 December 2026.
## 5. Service charge
In addition to rent, the Tenant shall pay a service charge for the maintenance, security, cleaning and air conditioning of the common parts of Tower B, at AZD 18 per square foot per year for the first lease year. After that it is adjusted each year to actual cost, but by no more than 5% a year. The service charge is paid quarterly with the rent.
## 6. Security deposit
On signing, the Tenant shall pay a security deposit of AZD 64,500, equal to three months' rent for the first lease year. The Landlord shall return the deposit, without interest, within thirty days after the end of the lease, less any amounts owed by the Tenant for unpaid rent, service charge or damage beyond fair wear and tear.
## 7. Use
The Tenant shall use the Premises only as offices for its trading business and not for storage of goods, retail sales or residential purposes.
## 8. Maintenance and repairs
The Landlord is responsible for the structure, roof, lifts, central air conditioning plant and the common parts. The Tenant is responsible for the interior of the Premises, including internal walls, flooring, lighting and its own fit-out, and shall keep them in good repair.
## 9. Alterations
The Tenant shall not make structural alterations. Non-structural alterations need the Landlord's prior written consent, which shall not be unreasonably withheld, and must be carried out by contractors approved by the Landlord.
## 10. Insurance
The Landlord insures the building. The Tenant shall insure its fit-out, contents and third party liability for at least AZD 5 million per event, and send the Landlord a copy of the policy each year.
## 11. Assignment and subletting
The Tenant may not assign this lease or sublet all or part of the Premises without the Landlord's prior written consent. The Tenant may share the Premises with a company in its own group after notifying the Landlord in writing.
## 12. Early termination by the Tenant
The Tenant may end this lease on 31 December 2029, at the end of the third lease year, by giving the Landlord at least six months' written notice. If the Tenant does so, it shall pay the Landlord a termination fee equal to two months' rent at the rate then payable.
## 13. Late payment
If any rent or service charge is unpaid fourteen days after its due date, the Tenant shall pay a late payment charge of 1% of the unpaid amount for each month or part of a month it remains unpaid. If rent is unpaid for more than sixty days, the Landlord may end the lease.
## 14. Renewal
The Tenant may renew the lease once for a further three years by giving written notice at least nine months before the end of the Term. Rent for the renewal term will be agreed at the market rate, but shall not increase by more than 10% over the rent for the last lease year.
## 15. Handing back the premises
At the end of the lease the Tenant shall remove its fit-out, repair any damage caused by the removal and return the Premises in the condition they were in at the start, fair wear and tear excepted, unless the Landlord agrees in writing to keep any part of the fit-out.
## 16. Governing law
This lease is governed by the laws of Azuria. The rent disputes committee of the Capital District has jurisdiction over any dispute about this lease.
Signed for the Landlord: Ravi Menon, Leasing Director. Signed for the Tenant: Priya Raman, Chief Financial Officer.
""")

write_pdf("penalties_schedule.pdf", """
# Schedule of Administrative Penalties
Azurian Revenue Authority. Cabinet Decision No. 12 of 2026, effective 1 June 2026. This schedule lists the fixed penalties for breaches of the tax procedures, corporate tax and VAT laws. Where a penalty increases for a repeated breach, the repeat must occur within 24 months of the first breach.
## Part A: Registration and records
| Code | Breach | Penalty |
| A1 | Failure to register for corporate tax within the time limit | AZD 10,000 |
| A2 | Failure to register for VAT within the time limit | AZD 20,000 |
| A3 | Failure to apply for deregistration within the time limit | AZD 1,000 for each month of delay, up to AZD 10,000 |
| A4 | Failure to keep the required records and documents | AZD 10,000 for the first breach and AZD 20,000 for each repeated breach |
| A5 | Failure to tell the Authority about a change in registration details | AZD 5,000 for the first breach and AZD 15,000 for each repeated breach |
## Part B: Returns and payment
| Code | Breach | Penalty |
| B1 | Late filing of a corporate tax return | AZD 500 for each month or part month in the first twelve months, then AZD 1,000 for each month or part month after that |
| B2 | Late filing of a VAT return | AZD 1,000 for the first breach and AZD 2,000 for each repeated breach |
| B3 | Late payment of tax due | 14% a year of the unpaid tax, calculated monthly from the day after the due date |
| B4 | Incorrect return corrected by voluntary disclosure before an audit is notified | 1% of the tax difference for each month since the return was due, up to 50% |
| B5 | Incorrect return found by the Authority in an audit | 15% of the tax difference, plus 1% for each month since the return was due |
## Part C: Invoices and prices
| Code | Breach | Penalty |
| C1 | Failure to issue a tax invoice or tax credit note | AZD 5,000 for each missing document |
| C2 | Failure to show prices inclusive of VAT | AZD 15,000 |
| C3 | Failure to show the tax registration number on a tax invoice | AZD 2,500 per invoice |
## Part D: Audits
| Code | Breach | Penalty |
| D1 | Failure to give the Authority's auditors access to premises or records | AZD 20,000 |
| D2 | Failure to submit requested information within the deadline set by the Authority | AZD 7,500 |
## Reduction and waiver
A business may ask the Authority to reduce or waive a penalty within forty days of being notified of it. The Authority considers the reasons given, the taxpayer's history of compliance, and whether the breach was corrected before the Authority found it. A first penalty for late registration may be waived if the business files its first return on time.
""")

# Spreadsheet: a client list, an invoice register and a fee table. Rows are made up from a fixed seed.
rng = random.Random(7)
FIRST = ["Amber", "Basalt", "Cinder", "Dune", "Ember", "Fennel", "Garnet", "Harbor", "Indigo", "Juniper",
         "Kestrel", "Lumen", "Mosaic", "Nimbus", "Onyx", "Pebble", "Quill", "Russet", "Sable", "Tamarind"]
SECOND = ["Textiles", "Logistics", "Bakeries", "Clinics", "Motors", "Software", "Interiors", "Marine",
          "Printing", "Pharmacy"]
CITIES = ["Capital District", "Northern City", "Port Sarim", "Al Wadi", "Eastbay"]
SECTORS = {"Textiles": "Retail", "Logistics": "Transport", "Bakeries": "Food", "Clinics": "Health care",
           "Motors": "Automotive", "Software": "Technology", "Interiors": "Construction", "Marine": "Transport",
           "Printing": "Media", "Pharmacy": "Health care"}
FEES = [("Corporate tax return", 650, 8500), ("VAT return (quarterly)", 450, 2200),
        ("Transfer pricing documentation", 900, 35000), ("Tax health check", 750, 12000),
        ("VAT registration", 400, 3500), ("Voluntary disclosure", 850, 9000),
        ("Bookkeeping (monthly)", 300, 4000), ("Payroll (per employee per month)", 0, 45)]
PARTNERS = ["L. Farouk", "M. Osei", "S. Varga"]

wb = Workbook()
clients = wb.active
clients.title = "Clients"
clients.append(["Client ID", "Client name", "City", "Sector", "TRN", "Partner", "Client since"])
client_ids = []
for n, (first, second) in enumerate(rng.sample([(f, s) for f in FIRST for s in SECOND], 40), start=1):
    client_ids.append(f"CL-{n:04d}")
    clients.append([client_ids[-1], f"{first} {second} LLC", rng.choice(CITIES), SECTORS[second],
                    f"100{rng.randrange(10**11, 10**12)}", rng.choice(PARTNERS), rng.randrange(2015, 2026)])

invoices = wb.create_sheet("Invoices")
invoices.append(["Invoice", "Client ID", "Issue date", "Service", "Net (AZD)", "VAT (AZD)", "Status"])
for n in range(1, 181):
    service, rate, fixed = rng.choice(FEES)
    net = fixed * rng.randrange(10, 120) if service.startswith("Payroll") else fixed * rng.choice([1, 1, 1, 2, 3])
    invoices.append([f"INV-2026-{n:04d}", rng.choice(client_ids), f"2026-{1 + (n - 1) // 20:02d}-{rng.randrange(1, 29):02d}",
                     service, net, round(net * 0.05, 2), rng.choice(["Paid", "Paid", "Paid", "Unpaid", "Overdue"])])

fees = wb.create_sheet("Fee rates")
fees.append(["Service", "Hourly rate (AZD)", "Fixed fee from (AZD)"])
for service, rate, fixed in FEES:
    fees.append([service, rate or "Not charged hourly", fixed])
wb.save(OUT / "client_ledger.xlsx")

print(f"Built {len(list(OUT.iterdir()))} files in {OUT}")
