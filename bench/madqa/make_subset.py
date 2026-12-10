"""Builds the MADQA subset in bench/madqa/: 50 Financial, Financial/Tax and Government/Regulatory documents chosen by
their real page count, and every train+dev question whose evidence is all in them.

    python -I bench/madqa/make_subset.py TRAIN.parquet DEV.parquet DOCUMENT_URLS.parquet CACHE_FOLDER

MADQA is OxRML/MADQA on Hugging Face. Its test answers are hidden, so only train and dev questions are used.
DocumentCloud blocks automated downloads, so each PDF is the Internet Archive's copy of its DocumentCloud URL. Every
candidate is downloaded once into CACHE_FOLDER, with its archive lookup, so a second run makes no requests for them and
picks the same set. Run it with -I: the PDFs are untrusted.
"""
import hashlib
import json
import random
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import duckdb
import pypdfium2 as pdfium

HERE = Path(__file__).parent
DOMAINS = {"Financial", "Financial/Tax", "Government/Regulatory"}
GROUPS = [("short", 10, 3, 7), ("medium", 20, 15, 20), ("long", 15, 30, 50), ("very long", 5, 100, 300)]
PREFER_UNDER = 200      # the parser's 120 s per-file limit: a 186-page PDF took 83 s
MAX_QUESTIONS, SEED = 200, 23
AGENT = "Mozilla/5.0 (compatible; pdf-fetch/1.0)"
LICENCE = ("Questions, answers and evidence pages: OxRML/MADQA, CC BY-NC 4.0 (non-commercial use only). "
           "PDFs: public documents hosted on DocumentCloud, downloaded from the Internet Archive's copies.")


def get(url: str) -> bytes:
    """One polite request: a second's pause first, and 429s, 5xxs and dropped connections retried with backoff."""
    for attempt in range(6):
        time.sleep(1)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=300) as r:
                return r.read()
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(10 * 2 ** attempt)
    raise RuntimeError(f"gave up on {url}")


def fetch(url: str, path: Path) -> str:
    """Download the archive's raw copy of url to path. Returns the archive URL; raises ValueError if there is none."""
    reply = json.loads(get("https://archive.org/wayback/available?" + urllib.parse.urlencode({"url": url.split("://")[1]})))
    closest = reply.get("archived_snapshots", {}).get("closest") or {}
    if closest.get("status") != "200":
        raise ValueError(f"no archive copy ({closest.get('status', 'none')})")
    archive_url = f"https://web.archive.org/web/{closest['timestamp']}id_/{url}"     # id_: the bytes as captured
    data = get(archive_url)
    if not data.startswith(b"%PDF"):
        raise ValueError("archive copy is not a PDF")
    path.write_bytes(data)
    return archive_url


def inspect(path: Path) -> tuple[int, int]:
    """(pages, pages with a text layer): a page has one if pdfium finds at least 10 words on it."""
    pdf = pdfium.PdfDocument(path)
    try:
        return len(pdf), sum(len(pdf[i].get_textpage().get_text_bounded().split()) >= 10 for i in range(len(pdf)))
    finally:
        pdf.close()


def hop(evidence: list[dict]) -> str:
    if len({item["document"] for item in evidence}) > 1:
        return "cross_document"
    return "cross_page" if len({item["page"] for item in evidence}) > 1 else "single_page"


def choose(documents: dict[str, dict]) -> dict[str, str]:
    """{document: group}. Each group takes, from the documents in no other group's range, those nearest its range (so
    it widens only as far as it must), then those under PREFER_UNDER pages, then the most asked about, then by name."""
    chosen = {}
    for group, want, low, high in GROUPS:
        others = [(l, h) for g, _, l, h in GROUPS if g != group]
        free = [name for name, doc in documents.items()
                if name not in chosen and not any(l <= doc["pages"] <= h for l, h in others)]
        key = lambda name: (max(low - documents[name]["pages"], documents[name]["pages"] - high, 0),
                            documents[name]["pages"] > PREFER_UNDER, -documents[name]["questions"], name)
        chosen |= {name: group for name in sorted(free, key=key)[:want]}
    return chosen


def main(train: str, dev: str, urls_path: str, cache: str) -> None:
    con = duckdb.connect()
    rows = con.execute("select id, question, answer_variants, evidence, document_category, domain "
                       "from read_parquet(?) order by split_part(id, '/', 1) desc, split_part(id, '/', 2)::int",
                       [[train, dev]]).fetchall()
    urls = dict(con.execute("select document, url from read_parquet(?)", [urls_path]).fetchall())
    documents = {}
    for _, _, _, evidence, category, domain in rows:
        for name in {item["document"] for item in evidence}:
            doc = documents.setdefault(name, {"domain": domain, "category": category, "questions": 0, "last_page": 0,
                                              "candidate": False})
            doc["questions"] += 1
            doc["last_page"] = max([doc["last_page"]] + [item["page"] for item in evidence if item["document"] == name])
            doc["candidate"] |= domain in DOMAINS
    candidates = {name: doc for name, doc in documents.items()
                  if doc["candidate"] and doc["last_page"] <= GROUPS[-1][3]}    # last_page is a floor on the pages

    cache, problems = Path(cache), {}
    (cache / "pdfs").mkdir(parents=True, exist_ok=True)
    lookups = json.loads((cache / "archive.json").read_text()) if (cache / "archive.json").exists() else {}
    for number, name in enumerate(sorted(candidates), 1):
        path = cache / "pdfs" / name
        if name in lookups and lookups[name] is None:      # no usable copy last time: delete the entry to ask again
            problems[name] = "no archive copy"
            continue
        if not path.exists():
            try:
                lookups[name] = fetch(urls[name], path)
            except (ValueError, RuntimeError, urllib.error.HTTPError) as error:
                problems[name] = str(error)
                print(f"{number:>3}/{len(candidates)} {name}: {error}", flush=True)
                if isinstance(error, ValueError):
                    lookups[name] = None
                    (cache / "archive.json").write_text(json.dumps(lookups, indent=2, sort_keys=True))
                continue
            (cache / "archive.json").write_text(json.dumps(lookups, indent=2, sort_keys=True))
            print(f"{number:>3}/{len(candidates)} {name}: {path.stat().st_size:,} bytes", flush=True)
        try:
            candidates[name]["pages"], candidates[name]["text_pages"] = inspect(path)
        except pdfium.PdfiumError as error:
            problems[name] = f"pdfium can't read it: {error}"
            continue
        if candidates[name]["pages"] < candidates[name]["last_page"]:
            problems[name] = f"{candidates[name]['pages']} pages, but MADQA cites page {candidates[name]['last_page']}"
    chosen = choose({name: doc for name, doc in candidates.items()
                     if name not in problems and doc.get("pages", 10**6) <= GROUPS[-1][3]})

    folder = HERE / "documents"
    folder.mkdir(exist_ok=True)
    for stray in set(path.name for path in folder.glob("*.pdf")) - set(chosen):
        (folder / stray).unlink()
    sources = []
    for name in sorted(chosen):
        shutil.copyfile(cache / "pdfs" / name, folder / name)
        doc, data = candidates[name], (folder / name).read_bytes()
        share = doc["text_pages"] / doc["pages"]
        sources.append({"file": name, "id": name.removesuffix(".pdf"), "domain": doc["domain"],
                        "category": doc["category"], "pages": doc["pages"], "group": chosen[name],
                        "text_layer": "text" if share >= 0.9 else "scan" if share <= 0.1 else "mixed",
                        "text_pages": doc["text_pages"], "url": urls[name], "archive_url": lookups[name],
                        "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    (HERE / "sources.json").write_text(json.dumps({"licence": LICENCE, "documents": sources}, indent=2) + "\n")

    questions = []
    for id, question, variants, evidence, _, _ in rows:
        files = sorted({item["document"] for item in evidence})
        if set(files) <= set(chosen):
            split, number = id.split("/")
            questions.append({"id": f"madqa-{split}-{number}", "type": hop(evidence), "question": question,
                              "files": files, "reference": "; ".join(variants[0]), "key_facts": variants[0],
                              "answer_variants": variants, "evidence": evidence, "madqa_id": id, "split": split})
    if len(questions) > MAX_QUESTIONS:      # keep every cross-document question, sample the rest
        cross = [q for q in questions if q["type"] == "cross_document"]
        rest = random.Random(SEED).sample([q for q in questions if q["type"] != "cross_document"],
                                          MAX_QUESTIONS - len(cross))
        questions = [q for q in questions if q in cross or q in rest]
    (HERE / "questions.json").write_text(json.dumps(questions, indent=2, ensure_ascii=False) + "\n")

    # Self-checks: the spec's group sizes, and every question's files and pages are in the documents written.
    assert [list(chosen.values()).count(group) for group, *_ in GROUPS] == [want for _, want, *_ in GROUPS]
    pages = {source["file"]: source["pages"] for source in sources}
    assert sorted(path.name for path in folder.glob("*")) == sorted(chosen)
    assert all(item["page"] <= pages[item["document"]] for q in questions for item in q["evidence"])
    for group, _, low, high in GROUPS:
        counts = sorted(pages[name] for name in chosen if chosen[name] == group)
        print(f"{group:<10} {len(counts)} documents, {counts[0]}-{counts[-1]} pages (spec {low}-{high})")
    missing = [name for name, problem in problems.items() if problem.startswith("no archive copy")]
    print(f"{len(questions)} questions; {len(missing)} of {len(candidates)} candidates have no archive copy; "
          f"other problems: {json.dumps({k: v for k, v in problems.items() if k not in missing}, indent=2)}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
