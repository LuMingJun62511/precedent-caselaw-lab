# precedent-caselaw-lab（判例法案卷制 v1.0）

面向“舆情内容分类模型维护”的一套**判例法案卷制**设计（机密内参系统）与配套的公开数据实验脚手架。

- v1.0 设计：把业务的“新增要求 / 拆类 / 硬推逻辑”当作**判例/敕令**，强模型 agent 周常抽样读案（先例 → 因素 → 拟判 → 要旨），只给维护者 ≤5 张待判卡；业务上门时出“回应包”，让线上真实数据当裁判。
- 本仓库包含：**落版设计文档** + **公开数据下载与离线基线**（已跑通 AITA）+ **强模型 harness 骨架**（用公司资源跑）。
- 不包含任何公司真实数据。

## 目录结构

```
precedent-caselaw-lab/
├─ README.md
├─ requirements.txt
├─ docs/
│  ├─ 01_判例法案卷制_v1.0_落版.md          # v1.0 正式设计（五本账 / 周循环 / 上门应诉 / 防腐坏 / 假设 H1–H5）
│  ├─ 02_评审协议_节点与回溯.md              # 需求节点 R、设计节点 D、示例 E1–E9、回溯规则
│  ├─ 03_设想整理_强模型抽样审帖.md          # 背景、痛点、双速设想、四个输出方向
│  ├─ 04_数据集使用说明.md                  # AITA / AfD / CFEVER 怎么用来试 v1.0
│  └─ 05_实验1_报告.md                      # 实验 1 结果（AITA 离线基线）
├─ scripts/
│  ├─ fetch_aita.py                        # 从 hf-mirror 流式抓 AITA 子集（默认 80k）
│  ├─ exp1_aita_precedent.py               # 实验 1：先例 kNN、因素规则、检索纯度、加点料、强推敕令
│  ├─ exp1b_concept_contrast.py            # 话题类 vs 判断类概念的“数据搜数据”对照
│  ├─ fetch_cfever.py                      # 抓 CFEVER（中文主张核验）jsonl
│  └─ fetch_afd.py                         # 抓 Wikipedia AfD ConvoKit 语料（~400 MB）
├─ llm_harness/
│  ├─ README.md                            # 环境变量、运行参数、成本与合规
│  ├─ llm_client.py                        # 最小 OpenAI 兼容客户端 + JSON 提取
│  ├─ run_aita_llm_exp.py                  # 强模型版：先例裁决（precedent / zero_shot / both）
│  └─ run_cfever_llm_exp.py                # 强模型版：中文主张核验（claim-only）
├─ data/
│  ├─ README.md
│  └─ sample_aita_200.csv                  # 200 条冒烟测试样本（每类 50）
└─ results/
   ├─ exp1_results.json
   ├─ exp1b_concept_contrast.json
   └─ exp1_factor_cards.md
```

## 快速开始

```bash
pip install -r requirements.txt

# 1) 离线基线（不需要任何 API）
python scripts/fetch_aita.py 80000        # ~8s, ~187MB -> data/aita_subset.csv
python scripts/exp1_aita_precedent.py     # ~1 min, CPU
python scripts/exp1b_concept_contrast.py  # ~40s

# 2) 中文主张核验数据
python scripts/fetch_cfever.py            # ~7MB -> data/cfever/
#    查看 prompt（不调用 API）
python llm_harness/run_cfever_llm_exp.py --dry-run

# 3) 用公司强模型跑（OpenAI 兼容 /v1/chat/completions）
export LLM_BASE_URL="https://your-gateway/v1"
export LLM_API_KEY="..."
export LLM_MODEL="your-strong-model"
python llm_harness/run_aita_llm_exp.py --data data/sample_aita_200.csv --n-test 8 --m 2 --mode precedent --dry-run
python llm_harness/run_aita_llm_exp.py --data data/aita_subset.csv --n-test 100 --m 3 --mode both --workers 4
python llm_harness/run_cfever_llm_exp.py --data data/cfever/dev.jsonl --n 100 --mode balanced --workers 4
```

## 实验 1 结果速览（AITA 80k，平衡测试集 2,000，离线 TF-IDF，无 LLM）

| 项 | 结果 |
|---|---|
| 监督参照（20k 标注 + LogReg, balanced） | 4 类 acc/macro-F1 = 0.332 / 0.257；二值 = 0.578 / 0.470 |
| 每类 2–20 条先例：kNN / 因素规则 | 二值 0.50–0.52（≈随机）；4 类 0.26–0.31；**纯词面 H1 不成立** |
| “数据搜数据” top-30 同类纯度 | asshole 0.313 vs 基率 0.253（×1.24）；esh 0.060 vs 0.030；**话题类对照**：婚礼 ×6.4、婆媳 ×19.1 |
| 给规则加点料（yta vs 非 yta） | F1 0.216 → 0.413（R 0.138 → 0.358，P 0.496 → 0.489） |
| 强推敕令（家人称谓→asshole） | 覆盖 49.1%，precision 47.6%（≈50% 基率），冲突 515，翻转 850（对 403 / 错 447） |

结论：判断类概念不能靠词面相似/词频；强模型做“抽因素、适用/区分、反方检验”是系统必需件。完整表格与局限见 `docs/05_实验1_报告.md`。

## 数据集与对应的 v1.0 实验

| 数据集 | 语言 | 拿来试什么 | 状态 |
|---|---|---|---|
| AITA（`OsamaBsher/AITA-Reddit-Dataset`） | 英文 | 先例→因素→拟判（H1）、数据搜数据（H2）、加点料（H3）、强推敕令账本（H4） | 离线基线已跑通；LLM harness 就绪（dry-run 通过） |
| Wikipedia AfD（ConvoKit） | 英文 | 真众裁：逐票投票、结果+理由、引用方针；结果预测/立场/冲突 | 下载脚本 `scripts/fetch_afd.py` + 文档，未下载 |
| CFEVER（AAAI 2024） | 中文（繁体） | 主张—证据核验（supports/refutes/NEI）；claim-only harness | 下载已跑通；LLM harness 就绪 |
| CHEF / COMMUNITYNOTES / 黑猫投诉 / ECOD / 阿里纠纷 | 中/英 | 备选（见 `docs/04_...md`） | 仅列参考 |

## 用公司资源跑之前

1. **入口**：`llm_harness/` 只需要一个 OpenAI 兼容 base URL + API key + 模型名（可用内网 vLLM/SGLang/网关）。真实调用未在本仓库开发机验证（无可用端点），只验证了 `--dry-run` 的 prompt 构造与 JSON 解析。
2. **先小后大**：先 `--n-test 20 --m 2 --workers 2` 看额度和解析失败率，再放到 100–200。
3. **对照**：AITA 的 `results/llm_aita_*.summary.json` 直接和 `docs/05_实验1_报告.md` 的 TF-IDF 基线比；建议至少跑 `precedent` 与 `zero_shot` 两组消融，看“先例”到底带来多少增益。
4. **合规**：本仓库只处理公开数据；公司真实舆情贴文/订单/业务敕令不要发外部 API，改用内网模型与脱敏数据。
5. **大文件**：`data/aita_subset.csv`、`data/cfever/`、`data/afd/`、`results/llm_*.jsonl` 均在 `.gitignore` 中，不入库。

## 文档索引

- 设计：`docs/01_判例法案卷制_v1.0_落版.md`
- 评审与回溯协议：`docs/02_评审协议_节点与回溯.md`
- 背景与设想：`docs/03_设想整理_强模型抽样审帖.md`
- 数据集怎么用：`docs/04_数据集使用说明.md`
- 实验 1 报告：`docs/05_实验1_报告.md`
- 强模型 harness：`llm_harness/README.md`
