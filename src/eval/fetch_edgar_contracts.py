"""Download recent contracts from SEC EDGAR, for testing on documents CUAD does not contain.

CUAD was built from EDGAR filings up to about 2020, so the contracts it holds are in
the model's own distribution. Exhibits filed since then are not: they are the same kind
of document, drafted later, by other firms. Nothing here has an answer key - this
checks that the app behaves sensibly on unseen contracts, not that it is correct.

The SEC asks every automated request to declare a contact address and to stay under
10 requests a second (https://www.sec.gov/os/webmaster-faq#developers), so the
user agent is yours to set:

    SEC_USER_AGENT="Jatin Pal your-email@example.com" python -m src.eval.fetch_edgar_contracts

Options: --query "supply agreement" --limit 5
"""

import argparse
import html
import os
import re
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "data", "edgar_documents")

SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data"

# The SEC's own rate limit is 10 requests a second; stay well under it
DELAY_SECONDS = 0.3

TAG = re.compile(r"<[^>]+>")
BLOCK_END = re.compile(r"</(p|div|tr|h[1-6]|li|table)>", re.I)


def fetch(url, user_agent):
    request = urllib.request.Request(url, headers={
        "User-Agent": user_agent,
        "Accept-Encoding": "gzip, deflate",
        "Host": urllib.parse.urlparse(url).netloc,
    })

    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read()

    if response.headers.get("Content-Encoding") == "gzip":
        import gzip
        raw = gzip.decompress(raw)

    return raw.decode("utf-8", "replace")


def search_exhibits(query, user_agent, limit):
    """Exhibit documents whose text matches the query, newest filings first."""
    params = urllib.parse.urlencode({"q": f'"{query}"', "forms": "8-K,10-K,10-Q,S-1"})
    payload = fetch(f"{SEARCH_URL}?{params}", user_agent)

    import json
    hits = json.loads(payload)["hits"]["hits"]

    found = []
    for hit in hits:
        accession, _, filename = hit["_id"].partition(":")

        # Exhibit 10 is where material contracts are filed
        if "ex10" not in filename.lower().replace("-", "").replace("_", ""):
            continue

        cik = hit["_source"]["ciks"][0].lstrip("0")
        company = (hit["_source"].get("display_names") or ["unknown"])[0]
        url = f"{ARCHIVE_URL}/{cik}/{accession.replace('-', '')}/{filename}"

        found.append({"url": url, "company": company, "filename": filename})

        if len(found) == limit:
            break

    return found


def to_text(markup):
    """EDGAR exhibits are HTML; the app wants plain text with paragraph breaks."""
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", markup, flags=re.S | re.I)
    text = BLOCK_END.sub("\n\n", text)
    text = TAG.sub(" ", text)
    text = html.unescape(text).replace("\xa0", " ")

    # Collapse runs of spaces inside a paragraph, keep the paragraph breaks
    paragraphs = [" ".join(block.split()) for block in text.split("\n\n")]

    return "\n\n".join(p for p in paragraphs if p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="distribution agreement",
                        help="phrase the exhibit must contain")
    parser.add_argument("--limit", type=int, default=4, help="how many exhibits to download")
    args = parser.parse_args()

    user_agent = os.environ.get("SEC_USER_AGENT")
    if not user_agent:
        sys.exit('Set SEC_USER_AGENT first, for example:\n'
                 '  SEC_USER_AGENT="Your Name your-email@example.com" '
                 'python -m src.eval.fetch_edgar_contracts')

    os.makedirs(OUT_DIR, exist_ok=True)

    print(f'Searching EDGAR for exhibits containing "{args.query}"...')
    exhibits = search_exhibits(args.query, user_agent, args.limit)

    if not exhibits:
        sys.exit("No exhibit 10 documents matched. Try another --query.")

    for exhibit in exhibits:
        time.sleep(DELAY_SECONDS)

        try:
            text = to_text(fetch(exhibit["url"], user_agent))
        except Exception as error:
            print(f"  skipped {exhibit['filename']}: {error}")
            continue

        if len(text) < 2000:
            print(f"  skipped {exhibit['filename']}: only {len(text)} characters of text")
            continue

        name = re.sub(r"[^A-Za-z0-9]+", "-", exhibit["company"].split("(")[0]).strip("-").lower()
        path = os.path.join(OUT_DIR, f"{name[:40]}-{exhibit['filename'].rsplit('.', 1)[0]}.txt")

        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

        print(f"  {len(text):7,} chars  {os.path.basename(path)}")
        print(f"               {exhibit['url']}")

    print(f"\nSaved to {OUT_DIR}")
    print("These have no answer key. Upload one in the app and check that the clause types "
          "it finds match what the contract's own headings say.")


if __name__ == "__main__":
    main()
