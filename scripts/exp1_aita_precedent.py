# -*- coding: utf-8 -*-
"""
Exp1 (offline emulation, no LLM endpoint needed):
On public AITA data (r/AmItheAsshole), simulate the "precedent-based small-claims" loop:

  business gives m precedents per class + a vague concept
    -> system retrieves similar cases ("data searches data")
    -> induces a factor-based rule -> predicts held-out cases
    -> "add a factor to rule X" and "business forces a crude edict" mechanics.

Test set is class-balanced (500 per class) so accuracy = balanced accuracy.
Labels: verdict in {nta, yta, esh, nah}; binary asshole = yta or esh.
This is a TF-IDF retrieval/rule-induction baseline only; it does NOT call a strong LLM.
"""
import os, re, json, time
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)
SEED = 42
rng = np.random.RandomState(SEED)
t0 = time.time()

# ---------------- data ----------------
df = pd.read_csv(os.path.join(BASE, "data", "aita_subset.csv"))
df["post"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).str.slice(0, 4000)
df = df[df["verdict"].isin(["nta", "yta", "esh", "nah"])].reset_index(drop=True)
V4 = ["nta", "yta", "esh", "nah"]
df["y4"] = df["verdict"].map({v: i for i, v in enumerate(V4)})
df["y2"] = df["verdict"].isin(["yta", "esh"]).astype(int)
N = len(df)
y4 = df.y4.values
y2 = df.y2.values
print(f"[data] n={N} verdicts={dict(Counter(df.verdict))} ({time.time()-t0:.1f}s)")

# splits: balanced test 500/class | seed_pool 4000 | sup_train 20000 | lake = rest
idx = np.arange(N)
test_parts = [rng.choice(np.where(y4 == c)[0], 500, replace=False) for c in range(4)]
test_idx = np.concatenate(test_parts); rng.shuffle(test_idx)
remaining = np.setdiff1d(idx, test_idx)
rest, seed_pool = train_test_split(remaining, test_size=4000, stratify=y4[remaining], random_state=SEED)
rest, sup_idx = train_test_split(rest, test_size=20000, stratify=y4[rest], random_state=SEED)
lake_idx = rest
print(f"[split] lake={len(lake_idx)} seed_pool={len(seed_pool)} sup_train={len(sup_idx)} test={len(test_idx)}")

# ---------------- vectorizer ----------------
vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3,
                      max_features=100000, sublinear_tf=True, dtype=np.float32)
Xall = vec.fit_transform(df.post.values)
print(f"[vec] shape={Xall.shape} ({time.time()-t0:.1f}s)")
terms = np.array(vec.get_feature_names_out())
X_test, X_seed_pool, X_lake, X_sup = Xall[test_idx], Xall[seed_pool], Xall[lake_idx], Xall[sup_idx]


def metrics(y_true, y_pred, n_classes):
    avg = "binary" if n_classes == 2 else "macro"
    return dict(acc=float(accuracy_score(y_true, y_pred)), f1=float(f1_score(y_true, y_pred, average=avg)))


def knn_scores(Xq, Xs, ys, n_classes):
    S = (Xq @ Xs.T).toarray()
    scores = np.zeros((S.shape[0], n_classes), dtype=np.float64)
    for c in range(n_classes):
        m = ys == c
        if m.any():
            scores[:, c] = S[:, m].sum(axis=1)
    return scores


def induce_rule(Xs, ys, n_classes, K=25):
    factors = {}
    for c in range(n_classes):
        mu_p = np.asarray(Xs[ys == c].mean(axis=0)).ravel()
        mu_n = np.asarray(Xs[ys != c].mean(axis=0)).ravel()
        d = mu_p - mu_n
        top = np.argsort(-d)
        factors[c] = [(int(t), float(d[t])) for t in top[:K] if d[t] > 0]
    return factors


def apply_rule(Xq, factors, n_classes):
    Xq = Xq.tocsr()
    scores = np.zeros((Xq.shape[0], n_classes), dtype=np.float32)
    for c, fl in factors.items():
        if not fl:
            continue
        ids = [t for t, _ in fl]
        w = np.array([w for _, w in fl], dtype=np.float32)
        scores[:, c] = Xq[:, ids].dot(w)
    return scores


results = {"n": N, "verdict_counts": {k: int(v) for k, v in Counter(df.verdict).items()},
           "splits": {"lake": len(lake_idx), "seed_pool": len(seed_pool),
                      "sup_train": len(sup_idx), "test_balanced_500_per_class": len(test_idx)},
           "few_precedent": {}, "supervised": {}, "retrieval": {}, "add_factor": {}, "forced_edict": {}}

# ---------------- supervised reference points ----------------
for task, ycol, ncls in [("4class", "y4", 4), ("binary_asshole", "y2", 2)]:
    y = df[ycol].values
    y_te = y[test_idx]
    d = {}
    maj = Counter(y[sup_idx]).most_common(1)[0][0]
    d["majority"] = metrics(y_te, np.full_like(y_te, maj), ncls)
    # "small model" proxy: 2k stratified labels, balanced class weights
    tr, _ = train_test_split(np.arange(len(sup_idx)), train_size=2000, stratify=y[sup_idx], random_state=SEED)
    clf_s = LogisticRegression(C=4.0, max_iter=1000, solver="liblinear", class_weight="balanced")
    clf_s.fit(X_sup[tr], y[sup_idx][tr])
    d["small_model_2k_balanced"] = metrics(y_te, clf_s.predict(X_test), ncls)
    # upper bound: 20k labels, balanced class weights
    clf = LogisticRegression(C=4.0, max_iter=1000, solver="liblinear", class_weight="balanced")
    clf.fit(X_sup, y[sup_idx])
    d["supervised_20k_balanced"] = metrics(y_te, clf.predict(X_test), ncls)
    results["supervised"][task] = d
    print(f"[supervised {task}]", {k: round(v["acc"], 3) for k, v in d.items()}, "| f1", {k: round(v["f1"], 3) for k, v in d.items()})

# ---------------- 1) few-precedent experiments ----------------
MS = [2, 3, 5, 10, 20]
RDRAWS = 5
for task, ycol, ncls in [("4class", "y4", 4), ("binary_asshole", "y2", 2)]:
    y = df[ycol].values
    y_te = y[test_idx]; y_sp = y[seed_pool]
    out = {}
    for m in MS:
        accs = {"knn": [], "rule": []}; f1s = {"knn": [], "rule": []}
        for r in range(RDRAWS):
            seeds = []
            for c in range(ncls):
                cand = np.where(y_sp == c)[0]
                seeds.extend(rng.choice(cand, size=m, replace=False).tolist())
            seeds = np.array(seeds); Xs = X_seed_pool[seeds]; ys = y_sp[seeds]
            pred = knn_scores(X_test, Xs, ys, ncls).argmax(1)
            mm = metrics(y_te, pred, ncls); accs["knn"].append(mm["acc"]); f1s["knn"].append(mm["f1"])
            fac = induce_rule(Xs, ys, ncls, K=25)
            pred_r = apply_rule(X_test, fac, ncls).argmax(1)
            mm = metrics(y_te, pred_r, ncls); accs["rule"].append(mm["acc"]); f1s["rule"].append(mm["f1"])
        out[str(m)] = {k: {"acc_mean": float(np.mean(accs[k])), "acc_std": float(np.std(accs[k])),
                           "f1_mean": float(np.mean(f1s[k])), "f1_std": float(np.std(f1s[k]))}
                       for k in ["knn", "rule"]}
        print(f"[{task}] m={m}: knn acc={out[str(m)]['knn']['acc_mean']:.3f}±{out[str(m)]['knn']['acc_std']:.3f} f1={out[str(m)]['knn']['f1_mean']:.3f} | "
              f"rule acc={out[str(m)]['rule']['acc_mean']:.3f}±{out[str(m)]['rule']['acc_std']:.3f} f1={out[str(m)]['rule']['f1_mean']:.3f}")
    results["few_precedent"][task] = out

# ---------------- 2) retrieval ("data searches data") ----------------
m = 5
ret = {}; seed_draw = {}
for task, ycol, ncls in [("4class", "y4", 4), ("binary_asshole", "y2", 2)]:
    y = df[ycol].values; y_sp = y[seed_pool]; y_lake = y[lake_idx]
    seeds = []
    for c in range(ncls):
        cand = np.where(y_sp == c)[0]
        seeds.extend(rng.choice(cand, size=m, replace=False).tolist())
    seeds = np.array(seeds); ys = y_sp[seeds]
    seed_draw[task] = (seeds, ys)
    S = (X_seed_pool[seeds] @ X_lake.T).toarray()
    K = 30
    per_class = {}
    for c in range(ncls):
        base = float((y_lake == c).mean())
        purities = []
        for si in np.where(ys == c)[0]:
            top = np.argpartition(-S[si], K)[:K]
            purities.append(float((y_lake[top] == c).mean()))
        per_class[str(c)] = {"base_rate": base, "purity@30_mean": float(np.mean(purities)),
                             "lift": float(np.mean(purities) / base) if base > 0 else None}
    ret[task] = per_class
    names = V4 if task == "4class" else ["not_asshole", "asshole"]
    print(f"[retrieval {task}]", {names[int(k)]: (round(v['purity@30_mean'], 3), round(v['base_rate'], 3)) for k, v in per_class.items()})
results["retrieval"] = ret

# ---------------- 3) example factor cards (m=5 per class) ----------------
card_lines = ["# Exp1 示例“因素卡”（由先例诱导，无 LLM）", "",
              "说明：因素 = 先例 vs 其他类先例的 TF-IDF 均值差 top 词/二元组，权重为差值；仅离线模拟，不含语义归并。", ""]
for task, ycol, ncls in [("4class", "y4", 4), ("binary_asshole", "y2", 2)]:
    seeds, ys = seed_draw[task]; Xs = X_seed_pool[seeds]
    fac = induce_rule(Xs, ys, ncls, K=15)
    names = V4 if task == "4class" else ["not_asshole", "asshole"]
    card_lines.append(f"## {task}（每类 {m} 条先例）")
    for c in range(ncls):
        fl = fac[c][:12]
        card_lines.append(f"- **{names[c]}** 因素: " + ", ".join(f"{terms[t]}({w:.2f})" for t, w in fl))
    card_lines.append("")
    card_lines.append(f"先例样例（{task}）:")
    for c in range(ncls):
        ids = [s for s, yv in zip(seeds, ys) if yv == c][:2]
        for s in ids:
            card_lines.append(f"  - [{names[c]}] {df.title.values[seed_pool[s]][:100]}")
    card_lines.append("")
with open(os.path.join(RES, "exp1_factor_cards.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(card_lines))

# ---------------- 4) "add a factor to rule X" for yta (vs non-yta, balanced 500/500) ----------------
y_te4 = y4[test_idx]
pos_te = test_idx[y_te4 == 1]
neg_pool = test_idx[y_te4 != 1]
neg_te = rng.choice(neg_pool, 500, replace=False)
sub_idx = np.concatenate([pos_te, neg_te]); ysub = (y4[sub_idx] == 1).astype(int)
X_sub = Xall[sub_idx]
sp_yta = np.where(y4[seed_pool] == 1)[0]; sp_non = np.where(y4[seed_pool] != 1)[0]
seeds = np.concatenate([rng.choice(sp_yta, 5, replace=False), rng.choice(sp_non, 5, replace=False)])
Xs = X_seed_pool[seeds]; ys = (y4[seed_pool][seeds] == 1).astype(int)
fac = induce_rule(Xs, ys, 2, K=15)
pred_base = apply_rule(X_sub, fac, 2).argmax(1)
base_m = dict(precision=float(precision_score(ysub, pred_base, zero_division=0)),
              recall=float(recall_score(ysub, pred_base, zero_division=0)),
              f1=float(f1_score(ysub, pred_base, zero_division=0)))
dev_sel = rng.choice(len(lake_idx), 2500, replace=False)
X_dev = X_lake[dev_sel]; y_dev = (y4[lake_idx][dev_sel] == 1).astype(int)
pred_dev = apply_rule(X_dev, fac, 2).argmax(1)
fn_mask = (y_dev == 1) & (pred_dev == 0); tn_mask = (y_dev == 0) & (pred_dev == 0)
mu_fn = np.asarray(X_dev[fn_mask].mean(axis=0)).ravel(); mu_tn = np.asarray(X_dev[tn_mask].mean(axis=0)).ravel()
d_add = mu_fn - mu_tn; cand = np.argsort(-d_add)
existing = {i for i, _ in fac[1]}
add_ids = [int(t) for t in cand if d_add[t] > 0 and t not in existing][:5]
fac2 = {0: list(fac[0]), 1: list(fac[1]) + [(t, float(d_add[t])) for t in add_ids]}
pred_add = apply_rule(X_sub, fac2, 2).argmax(1)
add_m = dict(precision=float(precision_score(ysub, pred_add, zero_division=0)),
             recall=float(recall_score(ysub, pred_add, zero_division=0)),
             f1=float(f1_score(ysub, pred_add, zero_division=0)))
results["add_factor"] = {"target": "yta vs non-yta (500/500)", "base": base_m, "after_add": add_m,
                         "added_terms": [str(terms[t]) for t in add_ids],
                         "n_fn_in_dev": int(fn_mask.sum()), "n_tn_in_dev": int(tn_mask.sum())}
print("[add-factor] base", {k: round(v, 3) for k, v in base_m.items()}, "after", {k: round(v, 3) for k, v in add_m.items()}, "added", [str(terms[t]) for t in add_ids])

# ---------------- 5) forced edict simulation (binary asshole) ----------------
fam_re = re.compile(r"\b(sister|brother|mother|father|mom|dad|husband|wife|in-laws?|aunt|uncle|cousin|mil|fil|sil|bil|sibling|parents?)\b", re.I)
txt_te = df.post.values[test_idx]; y_te2 = y2[test_idx]
fam_flag = np.array([bool(fam_re.search(t)) for t in txt_te])
seeds, ys = seed_draw["binary_asshole"]; Xs = X_seed_pool[seeds]
fac_b = induce_rule(Xs, ys, 2, K=25)
sys_pred = apply_rule(X_test, fac_b, 2).argmax(1)
forced = fam_flag.astype(int); flip = forced != sys_pred
results["forced_edict"] = {
    "edict": "提到家人称谓（sister/brother/mother/father/spouse/in-laws...）即判 asshole",
    "test_note": "balanced test: 1000 asshole + 1000 not (base rate 50%)",
    "coverage_on_test": float(fam_flag.mean()),
    "n_flagged": int(fam_flag.sum()),
    "precision_vs_crowd": float((y_te2[fam_flag] == 1).mean()) if fam_flag.any() else None,
    "recall_vs_crowd": float(((y_te2 == 1) & fam_flag).sum() / max((y_te2 == 1).sum(), 1)),
    "agreement_with_crowd": float((forced == y_te2).mean()),
    "system_rule_agreement_with_crowd": float((sys_pred == y_te2).mean()),
    "system_rule_f1": float(f1_score(y_te2, sys_pred)),
    "conflicts_with_crowd": int(((forced == 1) & (y_te2 == 0)).sum()),
    "n_flips_vs_system_rule": int(flip.sum()),
    "flips_where_forced_matches_crowd": int((flip & (forced == y_te2)).sum()),
    "flips_where_forced_wrong": int((flip & (forced != y_te2)).sum()),
    "precedents_contradicting_edict": int(sum(1 for s in np.where(ys == 0)[0] if fam_re.search(df.post.values[seed_pool[seeds[s]]]))),
}
print("[forced-edict]", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in results["forced_edict"].items() if k != "edict"})

results["elapsed_s"] = round(time.time() - t0, 1)
with open(os.path.join(RES, "exp1_results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("done in", results["elapsed_s"], "s")
