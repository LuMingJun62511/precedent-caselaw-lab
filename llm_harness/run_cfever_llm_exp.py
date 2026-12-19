# -*- coding: utf-8 -*-
"""
LLM experiment B (CFEVER, Chinese claim verification) - tests the "claim verification" module.

NOTE: CFEVER jsonl files only contain evidence *locations* (not sentence text); unless you
attach sentence text from the wiki-pages database, this script runs claim-only verification:
the model must judge supports / refutes / NOT ENOUGH INFO from its own knowledge, and is told
to answer NOT ENOUGH INFO when unsure (calibration / abstention check).

Run:
  export LLM_BASE_URL=https://your-gateway/v1 LLM_API_KEY=... LLM_MODEL=...
  python scripts/fetch_cfever.py
  python llm_harness/run_cfever_llm_exp.py --data data/cfever/dev.jsonl --n 100 --out results/llm_cfever_dev_n100.jsonl
Dry run: add --dry-run
"""
import os, sys, json, time, argparse, random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_client import LLMClient, extract_json

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANON = {"supports": "supports", "refutes": "refutes", "not enough info": "NOT ENOUGH INFO",
         "nei": "NOT ENOUGH INFO", "not_enough_info": "NOT ENOUGH INFO"}
SYS = ("你是中文事实核查员。给定一条中文主张（claim），请判断其真伪：\n"
       "- supports：主张有可靠事实支持；\n"
       "- refutes：主张与事实不符；\n"
       "- NOT ENOUGH INFO：信息不足，无法确认或否认。\n"
       "注意：没有检索工具时，不确定就选 NOT ENOUGH INFO，不要硬猜。\n"
       "只输出 JSON：{\"verdict\": \"supports|refutes|NOT ENOUGH INFO\", \"confidence\": 0-100 的整数, \"rationale\": \"1-3 句中文理由\"}")


def norm(v):
    if v is None:
        return None
    s = str(v).strip().lower().replace("_", " ")
    s2 = s.replace("not enough info", "NOT ENOUGH INFO")
    return CANON.get(s2) or CANON.get(s) or CANON.get(s.replace(" ", "_")) or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE, "data", "cfever", "dev.jsonl"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--mode", choices=["balanced", "first"], default="balanced")
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL"))
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = []
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rng = np.random.RandomState(args.seed)
    if args.mode == "balanced" and args.n < len(rows):
        n_per = max(1, args.n // 3)
        sel = []
        for lab in ["supports", "refutes", "NOT ENOUGH INFO"]:
            cand = [i for i, r in enumerate(rows) if r["label"] == lab]
            sel.extend(rng.choice(cand, size=min(n_per, len(cand)), replace=False).tolist())
        rows = [rows[i] for i in sel]
    else:
        rows = rows[: args.n]

    prompts = [[{"role": "system", "content": SYS},
                {"role": "user", "content": "【主张】" + r["claim"] + "\n请输出 JSON。"}] for r in rows]
    print(f"[setup] data={args.data} total={len(rows)} labels={dict(Counter(r['label'] for r in rows))}")
    if args.dry_run:
        for m in prompts[0]:
            print("\n[" + m["role"] + "]\n" + m["content"])
        print("\n[dry-run] no API call made.")
        return

    out = args.out or os.path.join(BASE, "results", f"llm_cfever_n{len(rows)}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    client = LLMClient(base_url=args.base_url, model=args.model)

    def work(i):
        r = rows[i]
        rec = {"idx": i, "id": r.get("id"), "true": norm(r["label"]), "claim": r["claim"], "domain": r.get("domain")}
        try:
            text, usage = client.chat(prompts[i], temperature=args.temperature)
            rec["raw"] = text; rec["usage"] = usage
            p = extract_json(text)
            rec["parsed"] = p
            rec["pred"] = norm(p.get("verdict")) if p else None
            try:
                rec["confidence"] = float(p.get("confidence")) if p else None
            except Exception:
                rec["confidence"] = None
        except Exception as e:
            rec["error"] = repr(e)[:300]; rec["pred"] = None; rec["parsed"] = None
        return rec

    t0 = time.time(); records = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(work, i) for i in range(len(rows))]
        for k, fu in enumerate(as_completed(futs), 1):
            records.append(fu.result())
            if k % 20 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} calls ({time.time()-t0:.0f}s)")
    records.sort(key=lambda r: r["idx"])
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from sklearn.metrics import accuracy_score, f1_score
    n = len(records)
    failed = sum(1 for r in records if r.get("parsed") is None)
    ans = [r for r in records if r.get("pred") is not None]
    yt = [r["true"] for r in ans]; yp = [r["pred"] for r in ans]
    summary = {"n": n, "parse_fail": failed, "answered": len(ans),
               "accuracy": float(accuracy_score(yt, yp)) if ans else None,
               "macro_f1": float(f1_score(yt, yp, average="macro")) if ans else None,
               "pred_dist": dict(Counter(yp)), "true_dist": dict(Counter(r["true"] for r in records))}
    with open(out.rsplit(".jsonl", 1)[0] + ".summary.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "summary": summary}, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2)); print("saved:", out)


if __name__ == "__main__":
    main()
