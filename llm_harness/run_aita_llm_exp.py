# -*- coding: utf-8 -*-
"""
LLM experiment A (AITA): does a strong model, given m precedents per class + label definitions,
adjudicate held-out cases better than the TF-IDF baselines in scripts/exp1_aita_precedent.py?

Modes:
  precedent  : give m precedents per class + label definitions
  zero_shot  : give label definitions only (ablation)
  both       : run both conditions on the same test cases

Run (from repo root):
  export LLM_BASE_URL=https://your-gateway/v1
  export LLM_API_KEY=...
  export LLM_MODEL=your-strong-model
  python llm_harness/run_aita_llm_exp.py --data data/aita_subset.csv --n-test 100 --m 3 --mode both --out results/llm_aita_m3.jsonl

Prompt dry-run (no API calls):
  python llm_harness/run_aita_llm_exp.py --data data/sample_aita_200.csv --n-test 8 --m 2 --mode precedent --dry-run
"""
import os, sys, json, time, argparse, random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_client import LLMClient, extract_json, LLMError

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LABELS_4 = [
    ("nta", "Not the asshole：发帖人没有做错，问题在对方或情境。"),
    ("yta", "You're the asshole：发帖人做错了，应受指责。"),
    ("esh", "Everyone sucks here：双方都做了错事。"),
    ("nah", "No assholes here：没人做错，只是误解/意外/没有混蛋。"),
]
LABELS_2 = [
    ("not_asshole", "发帖人不是 asshole（对应 nta 或 nah）。"),
    ("asshole", "发帖人是 asshole 或双方都有错（对应 yta 或 esh）。"),
]

SYS_PROMPT = (
    "你是“判例法案卷制”系统中的法官助理。你不是凭个人好恶判案，而是依据给定的成文规则（标签定义）"
    "与先例（历史裁定），对新的案卷作出裁决。\n"
    "工作要求：\n"
    "1) 先抽取与裁决相关的考量因素（factors），每个因素必须给出案卷原文中的依据短语，不许编造。\n"
    "2) 如果有先例，把本案与每条先例比较：事实实质相似则遵循（follow），有实质差异则区分（distinguish），"
    "简述理由；先例之间若冲突，优先遵循事实更接近的一条。\n"
    "3) 如果规则和先例都无法覆盖、证据不足，输出 verdict=\"insufficient\"（流局），不要硬判。\n"
    "4) 只输出一个 JSON 对象，不要输出 markdown 代码块或任何多余文字。"
)


def short(t, n):
    t = " ".join(str(t).split())
    return t if len(t) <= n else t[:n] + " …"


def build_prompt(case, precedents, labels, use_precedents):
    rule_txt = "\n".join(f"- {k}: {v}" for k, v in labels)
    parts = [f"【成文规则（标签定义）】\n{rule_txt}"]
    if use_precedents and precedents:
        lines = ["【先例（业务/社区已裁定的历史案件，编号 + 事实摘要 + 裁决）】"]
        for p in precedents:
            lines.append(f"P{p['pid']} [{p['label']}] 标题：{short(p['title'], 160)}｜事实：{short(p['text'], 700)}")
        parts.append("\n".join(lines))
        schema = ('{"verdict": "<' + "|".join(k for k, _ in labels) + '|insufficient>", '
                  '"confidence": 0-100 的整数, '
                  '"factors": [{"name": "因素名", "evidence": "原文依据短语"}], '
                  '"precedent_check": [{"precedent_id": "P1", "relation": "follow|distinguish", "note": "一句理由"}], '
                  '"rationale": "2-4 句裁决理由"}')
    else:
        schema = ('{"verdict": "<' + "|".join(k for k, _ in labels) + '|insufficient>", '
                  '"confidence": 0-100 的整数, '
                  '"factors": [{"name": "因素名", "evidence": "原文依据短语"}], '
                  '"precedent_check": [], '
                  '"rationale": "2-4 句裁决理由"}')
    parts.append(f"【待判案卷】\n标题：{short(case['title'], 160)}｜内容：{short(case['text'], 1600)}")
    parts.append("请输出 JSON：" + schema)
    return [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": "\n\n".join(parts)}]


def norm_verdict(v, task):
    if v is None:
        return None
    s = str(v).strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("insufficient", "流局", "undetermined", "unknown", "cannot_determine", "no_verdict", "abstain"):
        return "insufficient"
    if task == "4class":
        m = {"yta": "yta", "nta": "nta", "esh": "esh", "nah": "nah",
             "you're_the_asshole": "yta", "not_the_asshole": "nta", "everyone_sucks": "esh", "no_assholes_here": "nah"}
        return m.get(s)
    m = {"asshole": "asshole", "not_asshole": "not_asshole",
         "yta": "asshole", "esh": "asshole", "nta": "not_asshole", "nah": "not_asshole"}
    return m.get(s)


def run_call(client, prompt, case, true_label, task, cond, idx, temperature):
    rec = {"idx": idx, "id": case.get("id"), "condition": cond, "true": true_label}
    try:
        text, usage = client.chat(prompt, temperature=temperature)
        rec["raw"] = text
        rec["usage"] = usage
        parsed = extract_json(text)
        if parsed is None:
            rec["parsed"] = None
            rec["pred"] = None
            rec["error"] = "json_parse_failed"
            return rec
        rec["parsed"] = parsed
        rec["pred"] = norm_verdict(parsed.get("verdict"), task)
        try:
            rec["confidence"] = float(parsed.get("confidence"))
        except Exception:
            rec["confidence"] = None
    except Exception as e:
        rec["error"] = repr(e)[:300]
        rec["pred"] = None
    return rec


def summarize(records, labels, task):
    y_true, y_pred, conf = [], [], []
    n = len(records)
    failed = sum(1 for r in records if r.get("parsed") is None)
    abstain = sum(1 for r in records if r.get("pred") == "insufficient")
    answered = [r for r in records if r.get("pred") not in (None, "insufficient")]
    for r in records:
        if r.get("pred") not in (None, "insufficient"):
            y_true.append(r["true"]); y_pred.append(r["pred"])
            if r.get("confidence") is not None:
                conf.append((r["confidence"], r["true"] == r["pred"]))
    res = {
        "n": n, "parse_fail": failed, "parse_fail_rate": failed / max(n, 1),
        "answered": len(answered), "coverage": len(answered) / max(n, 1),
        "abstain_insufficient": abstain, "abstain_rate": abstain / max(n, 1),
        "accuracy_answered": float(accuracy_score(y_true, y_pred)) if y_true else None,
        "macro_f1_answered": float(f1_score(y_true, y_pred, average="macro")) if y_true else None,
        "strict_accuracy": (sum(1 for a, b in zip(y_true, y_pred) if a == b) / n) if n else None,
        "true_dist": dict(Counter(r["true"] for r in records)),
        "pred_dist_answered": dict(Counter(y_pred)),
    }
    if conf:
        hi = [c for c in conf if c[0] >= 70]
        lo = [c for c in conf if c[0] < 70]
        res["conf_mean"] = float(np.mean([c[0] for c in conf]))
        res["acc_conf_ge70"] = float(np.mean([c[1] for c in hi])) if hi else None
        res["acc_conf_lt70"] = float(np.mean([c[1] for c in lo])) if lo else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE, "data", "aita_subset.csv"))
    ap.add_argument("--task", choices=["4class", "binary"], default="4class")
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--m", type=int, default=3, help="precedents per class")
    ap.add_argument("--mode", choices=["both", "precedent", "zero_shot"], default="both")
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL"))
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-precedents", type=int, default=0,
                    help="if >0, cap total precedents by taking m per class only for the first N classes (debug)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    df["post"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).str.slice(0, 4000)
    df = df[df["verdict"].isin(["nta", "yta", "esh", "nah"])].reset_index(drop=True)
    df["y4"] = df["verdict"]
    df["y2"] = np.where(df["verdict"].isin(["yta", "esh"]), "asshole", "not_asshole")
    ycol = "y4" if args.task == "4class" else "y2"
    labels = LABELS_4 if args.task == "4class" else LABELS_2
    label_keys = [k for k, _ in labels]
    rng = np.random.RandomState(args.seed)
    y = df[ycol].values

    n_per = max(1, args.n_test // len(labels))
    test_parts = []
    for k in label_keys:
        ids = np.where(y == k)[0]
        if len(ids) == 0:
            continue
        test_parts.append(rng.choice(ids, size=min(n_per, len(ids)), replace=False))
    test_idx = np.concatenate(test_parts); rng.shuffle(test_idx)
    rest = np.setdiff1d(np.arange(len(df)), test_idx)

    # precedents (same for all conditions)
    precedents = []
    pid = 0
    for k in label_keys:
        cand = np.intersect1d(rest, np.where(y == k)[0])
        if len(cand) == 0:
            continue
        for j in rng.choice(cand, size=min(args.m, len(cand)), replace=False):
            pid += 1
            precedents.append({"pid": pid, "label": k, "title": df.title.values[j], "text": df.post.values[j]})

    conditions = ["precedent", "zero_shot"] if args.mode == "both" else [args.mode]
    cases = []
    for cond in conditions:
        use_prec = cond == "precedent"
        for i, ti in enumerate(test_idx):
            case = {"id": df.id.values[ti] if "id" in df.columns else str(ti),
                    "title": df.title.values[ti], "text": df.post.values[ti], "true": y[ti]}
            prompt = build_prompt(case, precedents, labels, use_prec)
            cases.append((cond, i, case, prompt))

    print(f"[setup] data={args.data} rows={len(df)} task={args.task} test={len(test_idx)} "
          f"precedents={len(precedents)} conditions={conditions}")
    if args.dry_run:
        cond, i, case, prompt = cases[0]
        print("=== condition:", cond, "| true:", case["true"], "===")
        for m in prompt:
            print("\n[" + m["role"] + "]\n" + m["content"])
        print("\n[dry-run] no API call made. cases planned:", len(cases))
        return

    out = args.out or os.path.join(BASE, "results", f"llm_aita_{args.task}_m{args.m}_{args.mode}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    client = LLMClient(base_url=args.base_url, model=args.model)

    def work(item):
        cond, i, case, prompt = item
        return run_call(client, prompt, case, case["true"], args.task, cond, i, args.temperature)

    t0 = time.time()
    records = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(work, it) for it in cases]
        for k, fu in enumerate(as_completed(futs), 1):
            records.append(fu.result())
            if k % 20 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} calls done ({time.time()-t0:.0f}s)")
    records.sort(key=lambda r: (r["condition"], r["idx"]))
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"args": vars(args), "precedents": [{"pid": p["pid"], "label": p["label"], "title": short(p["title"], 120)} for p in precedents],
               "conditions": {}}
    for cond in conditions:
        recs = [r for r in records if r["condition"] == cond]
        summary["conditions"][cond] = summarize(recs, label_keys, args.task)
    with open(out.rsplit(".jsonl", 1)[0] + ".summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary["conditions"], ensure_ascii=False, indent=2))
    print("saved:", out)


if __name__ == "__main__":
    main()
