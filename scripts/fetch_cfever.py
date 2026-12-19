# -*- coding: utf-8 -*-
"""Download CFEVER (AAAI 2024) jsonl splits from GitHub into data/cfever/.

CFEVER: Chinese Fact Extraction and VERification dataset (30,012 claims).
Fields: id, label (supports / refutes / NOT ENOUGH INFO), claim, evidence, domain.
NOTE: the jsonl files only store evidence *locations* [page_id, line_no, title, ...];
sentence text requires the processed wiki-pages from the official README (Google Drive).
"""
import os, sys, time
import requests

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data", "cfever")
os.makedirs(OUT, exist_ok=True)
FILES = ["train.jsonl", "dev.jsonl", "test.jsonl"]
URL = "https://raw.githubusercontent.com/IKMLab/CFEVER-data/main/data/{f}"

for f in FILES:
    dst = os.path.join(OUT, f)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print("skip (exists):", dst, os.path.getsize(dst))
        continue
    t0 = time.time()
    r = requests.get(URL.format(f=f), headers={"User-Agent": "Mozilla/5.0"}, timeout=120, stream=True)
    r.raise_for_status()
    n = 0
    with open(dst + ".part", "wb") as fp:
        for chunk in r.iter_content(1 << 16):
            if chunk:
                fp.write(chunk); n += len(chunk)
    os.replace(dst + ".part", dst)
    print(f"saved {dst} ({n} bytes, {time.time()-t0:.1f}s)")
print("done. data dir:", OUT)
