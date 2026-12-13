#!/usr/bin/env python3
"""check_dois.py - verifies every DOI in refs_keyed.json against Crossref (needs internet).
   python check_dois.py            -> prints OK / TITLE MISMATCH / NOT FOUND and writes doi_check_report.csv
   python check_dois.py --list     -> only lists the DOIs (no network)
A TITLE MISMATCH means the DOI resolves to a different paper: fix that reference by hand.
References without a DOI (a few conference papers and law-review articles) must be checked manually."""
import csv, difflib, json, re, sys, time, urllib.parse, urllib.request

refs = json.load(open("refs_keyed.json", encoding="utf-8"))
rows = []
for key, text in refs.items():
    m = re.search(r"https://doi\.org/(\S+)$", text)
    t = re.search(r'"([^"]+)"', text)
    rows.append((key, m.group(1) if m else "", t.group(1) if t else ""))
if "--list" in sys.argv:
    for k, d, _ in rows: print(k, d or "(no DOI)")
    sys.exit()
out = []
for key, doi, title in rows:
    if not doi:
        out.append((key, "", "NO DOI - CHECK MANUALLY", "")); print(key, "NO DOI"); continue
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "doi-check/1.0 (mailto:author@example.org)"})
        data = json.load(urllib.request.urlopen(req, timeout=20))["message"]
        found = (data.get("title") or [""])[0]
        sim = difflib.SequenceMatcher(None, title.lower(), found.lower()).ratio()
        status = "OK" if sim > 0.75 else "TITLE MISMATCH"
        out.append((key, doi, status, found)); print(f"{key:14s} {status:15s} {found[:70]}")
    except Exception as e:
        out.append((key, doi, "NOT FOUND / ERROR", str(e))); print(f"{key:14s} NOT FOUND / ERROR  {e}")
    time.sleep(0.3)
with open("doi_check_report.csv", "w", newline="", encoding="utf-8") as fh:
    csv.writer(fh).writerows([("key", "doi", "status", "crossref_title")] + out)
print("report written to doi_check_report.csv")
