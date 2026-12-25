#!/usr/bin/env python3
"""Build the bsearch benchmark corpus and query set from enwik8.

Downloads enwik8.zip (100 MB Wikipedia XML) into bench/out/ on first use,
splits it into one document per <page> (title + plain text body), writes
bench/out/corpus.jsonl, and generates 1,000 deterministic queries in
bench/out/queries.json:

  * 400 single-term queries (200 medium-frequency, 200 common terms)
  * 300 two-term AND queries (two terms from the same document)
  * 200 three-term AND queries
  * 100 quoted phrase queries (2-3 consecutive words from a document)

Nothing here is committed: bench/out/ is gitignored.
"""
import argparse
import html
import json
import os
import random
import re
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
ENWIK8_URL = "https://data.deepai.org/enwik8.zip"
TOKEN_RE = re.compile(r"[a-z0-9]+")
TAG_RE = re.compile(r"<[^>]+>")
PAGE_RE = re.compile(r"<page>(.*?)</page>", re.DOTALL)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.DOTALL)
TEXT_RE = re.compile(r"<text[^>]*>(.*?)</text>", re.DOTALL)


def download(path):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"downloading {ENWIK8_URL} ...", file=sys.stderr)
    tmp = path + ".part"
    with urllib.request.urlopen(ENWIK8_URL, timeout=300) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, path)


def clean_text(raw):
    text = html.unescape(raw)
    text = TAG_RE.sub(" ", text)
    return text


def parse_pages(xml_text):
    docs = []
    for m in PAGE_RE.finditer(xml_text):
        block = m.group(1)
        tm = TITLE_RE.search(block)
        xm = TEXT_RE.search(block)
        if not tm or not xm:
            continue
        title = html.unescape(tm.group(1)).strip()
        body = clean_text(xm.group(1))
        if not body.strip():
            continue
        if body.lstrip().lower().startswith("#redirect"):
            continue
        docs.append((title, body))
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--max-docs", type=int, default=0, help="0 = all pages")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    zip_path = os.path.join(OUT, "enwik8.zip")
    download(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        xml_bytes = z.read("enwik8")
    xml_text = xml_bytes.decode("utf-8", "replace")
    docs = parse_pages(xml_text)
    if args.max_docs > 0:
        docs = docs[: args.max_docs]

    corpus_path = os.path.join(OUT, "corpus.jsonl")
    df = {}
    doc_tokens = []
    total_bytes = 0
    with open(corpus_path, "w", encoding="utf-8", newline="\n") as f:
        for i, (title, body) in enumerate(docs):
            rec = {"id": i, "title": title, "body": body}
            line = json.dumps(rec, ensure_ascii=False)
            f.write(line + "\n")
            total_bytes += len(line.encode("utf-8"))
            toks = TOKEN_RE.findall((title + " " + body).lower())
            doc_tokens.append(toks)
            for t in set(toks):
                df[t] = df.get(t, 0) + 1

    rng = random.Random(args.seed)
    vocab = sorted(df)
    medium = [w for w in vocab if 20 <= df[w] <= 200]
    common = [w for w in vocab if 200 < df[w] <= 5000]
    usable = [w for w in vocab if df[w] >= 20]
    usable_set = set(usable)
    print(f"docs={len(docs)} bytes={total_bytes} vocab={len(vocab)} medium={len(medium)} common={len(common)}", file=sys.stderr)

    n_single = int(args.queries * 0.4)
    n_two = int(args.queries * 0.3)
    n_three = int(args.queries * 0.2)
    n_phrase = args.queries - n_single - n_two - n_three
    queries = []
    for i in range(n_single):
        pool = medium if i % 2 == 0 else common
        queries.append(rng.choice(pool))
    for _ in range(n_two):
        for _try in range(50):
            toks = doc_tokens[rng.randrange(len(doc_tokens))]
            cand = [t for t in set(toks) if t in usable_set]
            if len(cand) >= 2:
                a, b = rng.sample(cand, 2)
                queries.append(f"{a} {b}")
                break
    for _ in range(n_three):
        for _try in range(50):
            toks = doc_tokens[rng.randrange(len(doc_tokens))]
            cand = [t for t in set(toks) if t in usable_set]
            if len(cand) >= 3:
                a, b, c = rng.sample(cand, 3)
                queries.append(f"{a} {b} {c}")
                break
    for _ in range(n_phrase):
        for _try in range(50):
            toks = doc_tokens[rng.randrange(len(doc_tokens))]
            if len(toks) < 4:
                continue
            pos = rng.randrange(len(toks) - 3)
            n = 2 if rng.random() < 0.5 else 3
            seq = toks[pos : pos + n]
            if all(t in usable_set for t in seq):
                queries.append('"' + " ".join(seq) + '"')
                break
    queries = queries[: args.queries]
    with open(os.path.join(OUT, "queries.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(queries, f, ensure_ascii=False, indent=0)
        f.write("\n")
    print(f"queries={len(queries)} -> {os.path.join(OUT, 'queries.json')}", file=sys.stderr)


if __name__ == "__main__":
    main()
