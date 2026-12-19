# data/

原始大数据**不入库**，用脚本现抓（见各脚本头部与 `docs/04_数据集使用说明.md`）。

| 文件 | 是否入库 | 说明 |
|---|---|---|
| `sample_aita_200.csv` | 是（约 0.5 MB） | 从 80k AITA 子集中按类各抽 50 条（共 200），用于冒烟测试与 `--dry-run` |
| `aita_subset.csv` | 否（约 187 MB） | `python scripts/fetch_aita.py 80000` 生成 |
| `cfever/{train,dev,test}.jsonl` | 否（约 7 MB） | `python scripts/fetch_cfever.py` 生成 |
| `afd/wiki-articles-for-deletion-corpus/` | 否（约 400 MB zip） | `python scripts/fetch_afd.py` 生成（另需 `pip install convokit` 解析） |

AITA 来源：HuggingFace `OsamaBsher/AITA-Reddit-Dataset`（经 `hf-mirror.com` 流式读取）。
CFEVER 来源：GitHub `IKMLab/CFEVER-data`（AAAI 2024，见 `docs/04_...md`）。
AfD 来源：Cornell ConvoKit `wiki-articles-for-deletion-corpus`（原始 GPL-3.0）。

仅用于研究；原始数据许可/条款归各来源所有。
