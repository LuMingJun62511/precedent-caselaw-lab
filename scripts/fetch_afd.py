# -*- coding: utf-8 -*-
"""Download & extract the Wikipedia Articles-for-Deletion corpus (ConvoKit version, ~400 MB zip).

Source: https://convokit.cornell.edu/documentation/wiki-articles-for-deletion-corpus.html
 (~383,918 debates, ~3.30M utterances, 2005-2018; votes with labels, outcome + rationale, citations)

After this script finishes:
    pip install convokit
    python - <<'PY'
    from convokit import Corpus
    corpus = Corpus(filename="data/afd/wiki-articles-for-deletion-corpus")
    print(corpus.print_summary_stats())
    # conversations: meta['outcome_label'], ['outcome_rationale']
    # utterances: meta['type'] in {nomination, vote, non-voting comment}, meta['label'], meta['citations']
    PY

Set AFD_SKIP_DOWNLOAD=1 if you only want extraction.
"""
import os, sys, time, zipfile, shutil
import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data", "afd")
os.makedirs(OUT, exist_ok=True)
ZIPNAME = "wiki-articles-for-deletion-corpus.zip"
URL = "https://zissou.infosci.cornell.edu/convokit/datasets/wiki-articles-for-deletion-corpus/" + ZIPNAME
dst = os.path.join(OUT, ZIPNAME)

if not os.environ.get("AFD_SKIP_DOWNLOAD"):
    if os.path.exists(dst) and os.path.getsize(dst) > 390_000_000:
        print("skip (exists):", dst)
    else:
        t0 = time.time()
        r = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=120, stream=True)
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done = 0
        with open(dst + ".part", "wb") as fp:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    fp.write(chunk); done += len(chunk)
                    if total and done % (50 << 20) < (1 << 20):
                        print(f"  {done/1e6:.0f}/{total/1e6:.0f} MB ({time.time()-t0:.0f}s)")
        os.replace(dst + ".part", dst)
        print("downloaded", dst, os.path.getsize(dst))

print("extracting ...")
with zipfile.ZipFile(dst) as z:
    z.extractall(OUT)
print("extracted to", OUT)
for name in os.listdir(OUT):
    p = os.path.join(OUT, name)
    if os.path.isdir(p):
        print("  dir:", name, "->", sorted(os.listdir(p))[:12])
