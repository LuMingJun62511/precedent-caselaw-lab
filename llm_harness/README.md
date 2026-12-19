# llm_harness：用公司强模型复跑 v1.0 实验

本目录是给**有可用强模型端点**的环境用的最小 harness（本仓库开发机上没有可用端点，只验证过 `--dry-run` 的 prompt 生成；真实调用需要你配置环境变量）。

## 1. 环境变量（OpenAI 兼容 `/v1/chat/completions`）

```bash
# Linux / macOS
export LLM_BASE_URL="https://your-internal-gateway/v1"
export LLM_API_KEY="..."
export LLM_MODEL="your-strong-model"

# Windows PowerShell
$env:LLM_BASE_URL="https://your-internal-gateway/v1"
$env:LLM_API_KEY="..."
$env:LLM_MODEL="your-strong-model"
```

- 任何 OpenAI 兼容接口都行（自建 vLLM/SGLang、公司网关、云厂商）。也支持 `--base-url`、`--model` 参数覆盖。
- 若网关用的是 `OPENAI_API_KEY`，脚本会自动回退读取。
- 代码只用 `requests`，不依赖 `openai` 包。

## 2. 实验 A：AITA 先例裁决（对应 H1）

```bash
# 先看 prompt（不花钱、不联网）
python llm_harness/run_aita_llm_exp.py --data data/sample_aita_200.csv --n-test 8 --m 2 --mode precedent --dry-run

# 正式跑（建议先用小样本确认接口/额度：--n-test 20 --m 2 --workers 2）
python llm_harness/run_aita_llm_exp.py --data data/aita_subset.csv --n-test 100 --m 3 --mode both --workers 4
```

- 输入：平衡测试集（`--n-test`，按类均分）+ 每类 `--m` 条先例（与测试不重叠）。
- 条件：`--mode precedent`（给 m 条先例/类）、`zero_shot`（只给标签定义）、`both`（同测试对比，推荐）。
- 任务：`--task 4class`（nta/yta/esh/nah）或 `binary`（asshole = yta+esh）。
- 模型输出 JSON：`verdict`、`confidence`、`factors`（含原文依据）、`precedent_check`（follow/distinguish）、`rationale`；允许输出 `insufficient`（流局）。
- 输出：`results/llm_aita_<task>_m<M>_<mode>.jsonl`（逐条原始回复）+ `.summary.json`（指标）。
- 指标：覆盖率（非流局/总）、作答准确率、macro-F1、流局率、解析失败率、置信度≥70 与 <70 的准确率。
- 对照：`docs/05_实验1_报告.md` 的 TF-IDF 基线（4 类 0.26–0.31；二值 0.50–0.52；20k 监督上界 0.332/0.578）。

## 3. 实验 B：CFEVER 中文主张核验（证据核验模块）

```bash
python scripts/fetch_cfever.py
python llm_harness/run_cfever_llm_exp.py --data data/cfever/dev.jsonl --n 100 --mode balanced --dry-run
python llm_harness/run_cfever_llm_exp.py --data data/cfever/dev.jsonl --n 100 --mode balanced --workers 4
```

- 注意：CFEVER 的 jsonl 不含证据句文本，这里默认是 **claim-only** 核验（考模型知识 + 弃权校准），prompt 明确要求不确定时选 `NOT ENOUGH INFO`。
- 如按 CFEVER 官方 README 下载了 `wiki-pages`（Google Drive），可把证据句拼进 prompt，升级为“主张+证据 → 核验”。

## 4. 成本与限流建议

- AITA `n-test 100 × both × m=3`：约 200 次短-中长上下文调用（每次 ~1–3k tokens）；先跑 `--n-test 20` 估一次费用。
- 并发：`--workers 4` 起步；若网关限流就降到 1–2。失败自动重试 4 次（指数退避）。
- 每次结果文件独立保存，建议带上 `--out results/llm_aita_m3_run1.jsonl` 以便对比。

## 5. 合规提醒

- 该 harness 只面向**公开数据集**（AITA / CFEVER）。
- 公司真实舆情数据、订单、业务敕令不要通过外部 API 发送；需要时把 prompt 数据源替换为内网脱敏数据与私有化模型部署。
- 代码/数据留在本机或公司仓库；`results/llm_*.jsonl` 已在 `.gitignore` 中排除。
