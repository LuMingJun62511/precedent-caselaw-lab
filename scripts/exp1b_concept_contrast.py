# -*- coding: utf-8 -*-
"""Exp1b: contrast 'data searches data' quality for
 (a) a lexical/topical concept (posts about a wedding) vs
 (b) a judgment concept (crowd verdict = asshole, from Exp1).
Pure TF-IDF cosine retrieval, no LLM."""
import os, re, json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results"); os.makedirs(RES, exist_ok=True)
rng = np.random.RandomState(7)
df = pd.read_csv(os.path.join(BASE, "data", "aita_subset.csv"))
df["post"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).str.slice(0, 4000)
vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_features=100000,
                      sublinear_tf=True, dtype=np.float32)
X = vec.fit_transform(df.post.values)

CONCEPTS = {
    "wedding(topic)": re.compile(r"\bwedding|bride|groom|bridesmaid|bachelorette\b", re.I),
    "mother_in_law(topic)": re.compile(r"\bmother[- ]in[- ]law|\bmil\b", re.I),
    "inheritance(topic)": re.compile(r"\binheritance|\bwill\b|\bestate\b|\binherit\b", re.I),
}
out = {}
for name, rx in CONCEPTS.items():
    gold = np.array([bool(rx.search(t)) for t in df.post.values])
    pos = np.where(gold)[0]
    if len(pos) < 20:
        print(name, "too few", len(pos)); continue
    seeds = rng.choice(pos, 5, replace=False)
    pool_mask = np.ones(len(df), bool); pool_mask[seeds] = False
    pool = np.where(pool_mask)[0]
    S = (X[seeds] @ X[pool].T).toarray()
    K = 30
    pur = []
    for i in range(5):
        top = np.argpartition(-S[i], K)[:K]
        pur.append(float(gold[pool[top]].mean()))
    base = float(gold[pool].mean())
    out[name] = {"n_gold": int(gold.sum()), "base_rate": base, "purity@30": float(np.mean(pur)), "lift": float(np.mean(pur) / base)}
    print(name, "base=%.3f purity@30=%.3f lift=%.1f" % (base, np.mean(pur), np.mean(pur) / base))

with open(os.path.join(RES, "exp1b_concept_contrast.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
