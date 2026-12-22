# Hybrid Retrieval 基线与评估

> 评估日期：2026-12-22
>
> 对应代码：`scripts/compare_retrievers.py`
>
> 当前状态：固定基线；候选深度与 Tokenizer 调优结果见[对照实验](retrieval-tuning.md)

## 目的

在不调用 Chat 模型的情况下，只比较检索层：

```text
Dense Top-5
BM25 Top-5
Dense + BM25 → RRF Top-5
```

这样可以把检索质量和生成质量分开。问题答错时，首先应知道目标资料是否已经被召回，而不是先调整 Prompt。

## 固定配置

| 项目 | 值 |
| --- | --- |
| Collection | Qdrant 当前选中的最新 Embedding Manifest 对应 Collection |
| Chunk 数 | 46 |
| 评估问题 | `q01`—`q15`，共 15 条可回答问题 |
| 证据粒度 | `expected_doc_ids` 文档级标注 |
| Tokenizer | `jieba.lcut_for_search()` |
| BM25 | `BM25Okapi(k1=1.5, b=0.75)` |
| 每路候选深度 | 20 |
| RRF | `rank_constant=60` |
| 最终截断 | Top-5 |

一次问题的 Dense 与 BM25 使用相同的景点、类别过滤条件。Dense 候选在 Dense 基线和 RRF 中复用，因此每个可回答问题只调用一次 Query Embedding。

## 指标

- **Hit@5**：前五条证据是否至少来自一个期望文档；
- **Recall@5**：期望文档中出现在前五条的比例；
- **MRR@5**：第一个期望文档排名的倒数，未命中为 0。

这些指标是文档级检索指标，不等于答案正确率。`q11`—`q15` 是多证据问题，Recall@5 用于观察多个期望文档是否都被覆盖。

## 基线结果

| 方案 | Hit@5 | Recall@5 | MRR@5 |
| --- | ---: | ---: | ---: |
| Dense | 0.933 | 0.883 | 0.933 |
| BM25 | 1.000 | 0.967 | 0.967 |
| Hybrid | 1.000 | 0.983 | 0.967 |

## 结果解释

1. 在当前 46 个 Chunk 和 15 条可回答问题上，BM25 的精确词项匹配强于 Dense 基线。
2. Hybrid 保持了 BM25 的 Hit@5 和 MRR@5，并进一步提高 Recall@5，说明 RRF 至少帮助了部分多证据问题的覆盖。
3. Hybrid 的 MRR@5 没有高于 BM25，因此不能声称融合在所有指标上都优于单一路。后续调优需要检查逐题回退。
4. 这不是通用结论。结果依赖当前中文资料、Chunk、问题标注、Tokenizer、候选深度和 RRF 参数。
5. `q16`—`q20` 是不可回答问题，没有期望文档，不能用普通 Hit@5/Recall@5 衡量。拒答、引用和时效性仍需通过完整端到端评估检查。

## 复现

```bash
uv run python scripts/compare_retrievers.py
```

脚本会为 15 条可回答问题各调用一次 Query Embedding，不调用 Chat 模型。运行前需要可用的 `.env` 和最新有效 Build Manifest。

## 下一步

调优必须一次只改一个因素：

1. 固定 Tokenizer 和 `rank_constant=60`，比较 `candidate_k=5、10、20、30、46`；
2. 固定候选深度和 RRF 参数，比较 `jieba.lcut()`、`jieba.lcut_for_search()` 和字符 n-gram；
3. 每次保存逐题结果，而不只记录平均值；
4. 检索调优后再用同一批 20 条问题检查生成、引用和拒答是否回退。
