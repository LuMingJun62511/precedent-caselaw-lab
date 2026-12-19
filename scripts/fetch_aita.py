# -*- coding: utf-8 -*-
"""Stream a subset of a public AITA dataset from hf-mirror (no full 680MB download).
Saves N rows to a local CSV for offline experiments."""
import csv, io, sys, time, os
import requests, urllib3

urllib3.disable_warnings()
URL = "https://hf-mirror.com/datasets/OsamaBsher/AITA-Reddit-Dataset/resolve/main/cleaned_dataset.csv"
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data", "aita_subset.csv")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 25000

os.makedirs(os.path.dirname(OUT), exist_ok=True)
t0 = time.time()
r = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, verify=False, timeout=120, stream=True)
r.raise_for_status()
r.raw.decode_content = True
text = io.TextIOWrapper(r.raw, encoding="utf-8", errors="replace", newline="")
reader = csv.reader(text)
header = next(reader)
print("header:", header)
n = 0
max_fields = len(header)
from collections import Counter
vc = Counter()
with open(OUT, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    for row in reader:
        if len(row) < 4:
            continue
        if len(row) > max_fields:
            row = row[:max_fields]
            continue
        row = row + [""] * (max_fields - len(row))
        w.writerow(row)
        vc[row[3]] += 1
        n += 1
        if n >= N:
            break
r.close()
print("saved", n, "rows to", OUT, "in", round(time.time() - t0, 1), "s")
print("verdict counts:", dict(vc))
