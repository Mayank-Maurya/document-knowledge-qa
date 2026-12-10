"""Made-up leases for the step-16 experiment, built in memory, with every answer known by construction.

Everything here is invented: the country (Norvale) and its currency (NVD), the companies and the buildings. Ten
leases share one template, and what changes is chosen so every kind of cell turns up:
- a security deposit in 7 leases; 3 never mention one (not found);
- subletting allowed with consent in 4, forbidden in 3, never mentioned in 3 (not found);
- a tenant's break option in 5; the other 5 say there is none, so its notice question doesn't apply;
- one lease gives two different rent frequencies (unclear);
- a draft date on the cover and a signing date at the end, neither of them the start of the term;
- the landlord's right to end the lease for unpaid rent, which is not the tenant's right to end it.
Each lease ends in a long schedule of condition, so the short ones run to about 16,000 to 21,000 tokens (at the
measured 2.5 characters per token) and searching inside them has something to leave out. Lease 10 is a whole
estate's, about 150,000 tokens sent, so answer_document searches it.

    python -m eval.make_leases          # prints each lease's size and its expected answers
"""
import random
import re
from datetime import date, timedelta

from answer.per_document import CHARS_PER_TOKEN
from shapes import Document

QUESTIONS = [
    {"id": "rent", "question": "What is the annual rent the tenant must pay?", "type": "amount"},
    {"id": "rent_frequency", "question": "How often must the tenant pay the rent?", "type": "choice",
     "options": ["monthly", "quarterly", "yearly"]},
    {"id": "start", "question": "On what date does the lease term start?", "type": "date"},
    {"id": "end", "question": "On what date does the lease term end?", "type": "date"},
    {"id": "deposit", "question": "How much security deposit must the tenant pay?", "type": "amount"},
    {"id": "sublet", "question": "May the tenant sublet the premises?", "type": "yes/no"},
    {"id": "break", "question": "May the tenant end the lease before the term ends?", "type": "yes/no"},
    {"id": "break_notice", "question": "How much notice must the tenant give to end the lease before the term ends?",
     "type": "text"},
    {"id": "insurer", "question": "Who must insure the building?", "type": "choice",
     "options": ["the landlord", "the tenant"]},
    {"id": "use", "question": "What may the tenant use the premises for?", "type": "text"},
]

LANDLORDS = ["Harwick Estates Ltd", "Bellmoor Property Holdings Ltd", "Quayside Realty Ltd", "Ashgrove Land Ltd",
             "Torrent Bay Investments Ltd", "Kestrel Point Properties Ltd", "Millrace Holdings Ltd",
             "Saltmarsh Estates Ltd", "Penrose Hill Realty Ltd", "Northgate Campus Ltd"]
TENANTS = ["Pellucid Software Ltd", "Marrow & Finch Restaurants Ltd", "Brightwater Logistics Ltd",
           "Larchfield Medical Ltd", "Copperleaf Furniture Ltd", "Tidewalk Fitness Ltd", "Oriel Dental Ltd",
           "Hearthstone Bakeries Ltd", "Inkwell Print Ltd", "Glasshouse Analytics Ltd"]
PREMISES = ["Unit 4, Harbour Row, Port Ellery", "Ground floor, 12 Mill Lane, Westhaven", "Warehouse 7, Dockside Park, Port Ellery",
            "First floor, 3 Chapel Street, Ambermouth", "Unit 2, Riverside Retail Park, Westhaven",
            "Basement, 40 Tanner Street, Ambermouth", "Suite 5, Orchard House, Kingsferry",
            "Unit 9, Market Yard, Kingsferry", "Workshop 3, Foundry Lane, Port Ellery",
            "Northgate Campus, Blocks A to H, Westhaven"]
# What the lease says the premises may be used for, and the word an answer must contain.
USES = [("offices", "office"), ("a restaurant", "restaurant"), ("the storage and distribution of goods", "storage"),
        ("a medical clinic", "clinic"), ("a retail shop selling furniture", "furniture"),
        ("a fitness studio", "fitness"), ("a dental surgery", "dental"), ("a bakery with a café", "bakery"),
        ("a print and design workshop", "print"), ("offices and research laboratories", "laborator")]
WITH_DEPOSIT = {0, 1, 3, 4, 6, 7, 9}
SUBLET = {0: "Yes", 3: "Yes", 6: "Yes", 9: "Yes", 1: "No", 4: "No", 7: "No"}      # the others never mention it
WITH_BREAK = {0, 2, 4, 6, 8}
UNCLEAR_FREQUENCY = 7         # its particulars say monthly, its rent clause says quarterly
LONG_LEASE = 9

BOILERPLATE = {
    "Definitions": """In this Lease the following words have these meanings. "Building" means the building of which the Premises form part, including its structure, roof, foundations and Common Parts. "Common Parts" means the entrances, corridors, stairs, lifts, toilets, car park and other parts of the Building that the Landlord provides for the shared use of its occupiers. "Insured Risks" means fire, lightning, explosion, storm, flood, earthquake, subsidence, impact, riot, malicious damage, burst pipes and any other risk the Landlord reasonably adds. "Premises" means the property described in the Particulars, including the internal plaster, floor screed, ceiling tiles, doors, windows and the Landlord's fixtures. "Quarter Days" means 1 January, 1 April, 1 July and 1 October. "Service Charge" means the Tenant's fair share of the cost of the Services. "Services" means the cleaning, lighting, heating, security and upkeep of the Common Parts. "Term" means the term of this Lease set out in clause 2.

Words in the singular include the plural. A reference to a clause is to a clause of this Lease. Headings do not affect the meaning of this Lease. An obligation on the Tenant not to do something includes an obligation not to allow anyone else to do it.""",
    "Repair": """The Tenant shall keep the Premises clean, tidy and in good and substantial repair and condition, and shall make good any damage to the Building caused by the Tenant or anyone at the Premises with its permission. The Tenant is not liable to repair damage caused by an Insured Risk, unless the insurance money is withheld because of something the Tenant did.

The Tenant shall decorate the inside of the Premises in the last year of the Term, in colours the Landlord approves. At the end of the Term the Tenant shall give the Premises back to the Landlord in the repair and condition this clause requires, with every sign and alteration removed if the Landlord asks, and shall make good any damage the removal causes. The schedule of condition records the state of the Premises at the start of the Term, and the Tenant need not put the Premises into a better state than it records.""",
    "Alterations": """The Tenant must not make any external or structural alteration to the Premises, and must not join the Premises to any neighbouring property. The Tenant may make internal, non-structural alterations, including putting up and taking down demountable partitions, if it gives the Landlord drawings of the work at least ten working days before the work starts. The Tenant shall carry out any alteration in a good and workmanlike manner, with good quality materials, and in line with every planning permission, building regulation and the reasonable requirements of the Landlord's surveyor.""",
    "Service charge": """The Landlord shall provide the Services in an efficient and economical way. The Tenant shall pay the Service Charge on the same days as the Rent. Before the start of each service charge year, which runs from 1 January to 31 December, the Landlord shall send the Tenant an estimate of the Service Charge for that year. Within four months after the end of each year the Landlord shall send the Tenant a statement of the actual cost of the Services, certified by an accountant. Any overpayment shall be credited to the Tenant, and the Tenant shall pay any underpayment within 21 days of receiving the statement.""",
    "Rates and utilities": """The Tenant shall pay all rates, taxes and charges assessed on the Premises or on their owner or occupier, other than tax on the Landlord's rental income or on a disposal of the Landlord's interest. The Tenant shall pay for all gas, electricity, water and telecommunications used at the Premises, and for the meters that record them.""",
    "Compliance with laws": """The Tenant shall comply with every law that applies to the Premises or their use, and shall give the Landlord a copy of any notice, order or proposal about the Premises from a public authority within five working days after receiving it. The Tenant shall keep in place a fire risk assessment for the Premises and carry out the fire safety measures it recommends.""",
    "Quiet enjoyment": """As long as the Tenant pays the Rent and keeps its obligations, the Tenant may occupy and use the Premises during the Term without any interruption by the Landlord or anyone claiming through the Landlord.""",
    "Forfeiture": """If any Rent is unpaid 21 days after it is due, whether formally demanded or not, or if the Tenant breaks any of its obligations in this Lease, or if the Tenant becomes insolvent, the Landlord may re-enter the Premises, and this Lease shall then end. Ending this Lease in this way does not affect any right the Landlord has for an earlier breach.""",
    "Notices": """Any notice under this Lease must be in writing and is properly given if it is delivered by hand, or sent by recorded delivery, to the address of the party set out in the Particulars, or to any other address in Norvale that the party has given for this purpose. A notice sent by recorded delivery is treated as received on the second working day after posting. A notice sent by email is not valid.""",
    "Governing law": """This Lease and any dispute arising out of it are governed by the law of Norvale, and the courts of Norvale have exclusive jurisdiction.""",
}
FREQUENCY = {"monthly": "monthly in advance on the first day of each month",
             "quarterly": "by equal payments quarterly in advance on the Quarter Days",
             "yearly": "yearly in advance on each anniversary of the start of the Term"}


def written(day: date) -> str:
    """A date the way the leases write it: 1 March 2026."""
    return f"{day.day} {day:%B %Y}"


def room(rng: random.Random, block: str, floor: int, number: int) -> str:
    """One line of a schedule of condition."""
    kind = rng.choice(["office", "meeting room", "store", "kitchen", "toilet", "corridor", "plant room", "reception"])
    return (f"Room {block}{floor}.{number:02d} ({kind}, floor {floor}): walls "
            + rng.choice(["painted white, clean", "painted white, scuffed near the door", "painted grey, marked in places",
                          "papered, peeling at one corner"])
            + "; floor " + rng.choice(["carpet tiles, grey, worn by the door", "carpet tiles, blue, good",
                                        "vinyl, cracked near the sink", "timber boards, scratched", "concrete, sealed"])
            + "; ceiling " + rng.choice(["suspended tiles, complete", "suspended tiles, two stained",
                                          "plastered, small crack", "open, services exposed"])
            + f"; {rng.randint(0, 6)} double sockets, " + rng.choice(["all working", "one not working", "none tested"])
            + "; " + rng.choice(["blinds complete", "no windows", "one window pane cracked", "window handles stiff"]) + ".")


def lease(n: int) -> tuple[Document, dict]:
    """Lease n (0 to 9) and its expected answers: a value, or "not found", "not applicable" or "unclear"."""
    rng = random.Random(1600 + n)
    start = date(2025 + rng.randint(0, 2), rng.choice([1, 3, 4, 6, 7, 9, 10]), 1)
    years = rng.choice([3, 5, 10])
    end = date(start.year + years, start.month, 1) - timedelta(days=1)
    rent = rng.randrange(60, 900) * 1000
    frequency = rng.choice(list(FREQUENCY))
    if n == UNCLEAR_FREQUENCY:
        frequency = "quarterly"
    deposit = rent // 4
    notice = rng.choice([3, 6, 9, 12])
    landlord_insures = rng.random() < 0.5
    use, use_word = USES[n]

    clauses = {"Definitions": BOILERPLATE["Definitions"],
               "Term": f"The Term starts on {written(start)} and ends on {written(end)}.",
               "Rent": f"The Tenant shall pay the Landlord rent of NVD {rent:,} a year (the \"Rent\"), payable "
                       f"{FREQUENCY[frequency]}, without any deduction or set-off."}
    if n in WITH_DEPOSIT:
        clauses["Security deposit"] = (f"On signing this Lease the Tenant shall pay the Landlord a security deposit of "
                                       f"NVD {deposit:,}. The Landlord shall return the deposit, less any sum the Tenant "
                                       f"owes under this Lease, within two months after the end of the Term.")
    clauses["Use"] = f"The Tenant shall use the Premises only for {use}, and for no other purpose."
    clauses["Repair"] = BOILERPLATE["Repair"]
    clauses["Alterations"] = BOILERPLATE["Alterations"]
    if SUBLET.get(n) == "Yes":
        clauses["Alienation"] = ("The Tenant may sublet the whole or part of the Premises, but only with the Landlord's "
                                 "prior written consent, which the Landlord shall not unreasonably withhold.")
    elif SUBLET.get(n) == "No":
        clauses["Alienation"] = ("The Tenant must not sublet, share or part with possession of the whole or any part of "
                                 "the Premises.")
    insurer = "Landlord" if landlord_insures else "Tenant"
    clauses["Insurance"] = (f"The {insurer} shall insure the Building against the Insured Risks for its full rebuilding "
                            f"cost, with a reputable insurer, and shall produce the policy to the other party on request.")
    for name in ("Service charge", "Rates and utilities", "Compliance with laws"):
        clauses[name] = BOILERPLATE[name]
    if n in WITH_BREAK:
        break_day = date(start.year + years // 2 + 1, start.month, 1)
        clauses["Tenant's option to end this Lease early"] = (
            f"The Tenant may end this Lease on {written(break_day)} by giving the Landlord at least {notice} months' "
            f"written notice, as long as the Tenant has paid all the Rent due by that date.")
    else:
        clauses["No early ending"] = "The Tenant has no right to end this Lease before the end of the Term."
    for name in ("Quiet enjoyment", "Forfeiture", "Notices", "Governing law"):
        clauses[name] = BOILERPLATE[name]

    particulars_frequency = "monthly" if n == UNCLEAR_FREQUENCY else frequency
    draft_day = start - timedelta(days=rng.randint(40, 90))
    signed_day = start - timedelta(days=rng.randint(5, 30))
    rooms = 1700 if n == LONG_LEASE else rng.randint(150, 250)      # 3 to 4 times the passage budget, or 20 times
    blocks = "ABCDEFGH" if n == LONG_LEASE else "A"
    schedule = "\n\n".join(room(rng, blocks[number % len(blocks)], 1 + number // 40 % 5, number % 40 + 1)
                           for number in range(rooms))
    text = (f"# Lease of {PREMISES[n]}\n\nDraft for signature, prepared on {written(draft_day)}.\n\n"
            f"## Particulars\n\nLandlord: {LANDLORDS[n]}, whose office is at 1 Quay Street, Port Ellery (the \"Landlord\").\n\n"
            f"Tenant: {TENANTS[n]}, whose office is at {PREMISES[n]} (the \"Tenant\").\n\n"
            f"Premises: {PREMISES[n]}.\n\nRent: NVD {rent:,} a year, payable {particulars_frequency}.\n\n"
            + "".join(f"## {number}. {name}\n\n{body}\n\n" for number, (name, body) in enumerate(clauses.items(), start=1))
            + f"## Schedule: schedule of condition\n\nThe parties inspected the Premises together before the start of "
              f"the Term and recorded their condition as follows.\n\n{schedule}\n\n"
            + f"## Signatures\n\nSigned for the Landlord by a director of {LANDLORDS[n]}, and for the Tenant by a "
              f"director of {TENANTS[n]}, on {written(signed_day)}.\n")

    expected = {"rent": f"NVD {rent:,}", "rent_frequency": "unclear" if n == UNCLEAR_FREQUENCY else frequency,
                "start": written(start), "end": written(end),
                "deposit": f"NVD {deposit:,}" if n in WITH_DEPOSIT else "not found",
                "sublet": SUBLET.get(n, "not found"), "break": "Yes" if n in WITH_BREAK else "No",
                "break_notice": f"{notice} month" if n in WITH_BREAK else "not applicable",
                "insurer": f"the {insurer.lower()}", "use": use_word}
    # Self-check: every stated value is in the text, as the answer key says it.
    for question, value in expected.items():
        if value not in ("not found", "not applicable", "unclear", "Yes", "No") and question != "rent_frequency":
            assert value.replace(" month", " months'") in text or value.title() in text or value in text, (n, question)
    # A new page about every 3,000 characters, at a paragraph break.
    page_starts = [0]
    for match in re.finditer(r"\n\n", text):
        if match.end() - page_starts[-1] > 3000:
            page_starts.append(match.end())
    return Document(id=f"lease-{n + 1:02d}", name=f"lease_{n + 1:02d}.md", text=text, page_starts=page_starts), expected


def leases() -> list[tuple[Document, dict]]:
    return [lease(n) for n in range(10)]


if __name__ == "__main__":
    for document, expected in leases():
        print(f"{document.name}: {len(document.text):,} characters, {len(document.page_starts)} pages, "
              f"about {len(document.text) / CHARS_PER_TOKEN:,.0f} tokens")
        print("    " + "; ".join(f"{question}: {value}" for question, value in expected.items()))
