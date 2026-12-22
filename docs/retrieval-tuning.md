# Hybrid Retrieval 候选深度与 Tokenizer 对照实验

> 实验日期：2026-12-22
>
> 实验分支：`experiment/candidate-depth-tokenizer`
>
> 索引版本：`20261218T062203Z-67d6c250`
>
> 当前状态：已完成对照实验；默认检索配置保持不变

## 目的

本轮只比较检索层，不调用 Chat 模型，也不重建 Qdrant Collection。
实验分成两组单因素对照，每次只改变一个变量：

1. 固定 Tokenizer 与 RRF 参数，比较 Dense 和 BM25 在融合前的候选深度；
2. 固定候选深度与 RRF 参数，比较 BM25 的中文 Tokenizer。

## 共同控制条件

| 项目 | 值 |
| --- | --- |
| 语料 | 46 个 Chunk |
| 问题 | `q01`—`q15`，共 15 条可回答问题 |
| Embedding | 当前 Build Manifest 对应的 Qdrant Collection |
| 证据粒度 | `expected_doc_ids` 文档级标注 |
| BM25 | `BM25Okapi(k1=1.5, b=0.75)` |
| RRF | `rank_constant=60` |
| 最终结果 | Top-5 |

评估指标为文档级 `Hit@5`、`Recall@5` 和 `MRR@5`。它们衡量期望证据是否进入
Top-5，不代表最终生成答案的正确率。

## 实验一：候选深度

固定 Tokenizer 为 `jieba.lcut_for_search()`，只改变 Dense 与 BM25 在进入 RRF
前各自返回的候选数量：

```text
candidate_k = 5、10、20、30、46
```

对照基线为 `candidate_k=20`。

| candidate_k | Hit@5 | Recall@5 | MRR@5 |
| ---: | ---: | ---: | ---: |
| 5 | 1.000 | 0.983 | 0.956 |
| 10 | 1.000 | 0.983 | 0.967 |
| 20 | 1.000 | 0.983 | 0.967 |
| 30 | 1.000 | 0.983 | 0.967 |
| 46 | 1.000 | 0.983 | 0.967 |

结果解释：

1. `candidate_k=5` 时，`q04` 的第一条相关证据由第 2 名降到第 3 名，是 MRR
   回落的唯一原因。
2. `candidate_k=10` 与 `20` 的平均指标相同，但 `q01`、`q13` 的 Top-5 顺序或
   组合不同，不能据此认为检索结果完全一致。
3. `candidate_k=20、30、46` 的最终 Top-5 完全相同，本轮没有证据支持继续增大
   候选深度。
4. 所有候选深度都只需 15 次 Query Embedding；深度主要影响本地候选计算量，
   不增加模型调用次数。

## 实验二：Tokenizer

固定 `candidate_k=20` 和 `rank_constant=60`，只改变 BM25 的分词方式：

| 名称 | 分词方式 |
| --- | --- |
| `jieba_exact` | 规范化后使用 `jieba.lcut()` 精确模式 |
| `jieba_search` | 规范化后使用 `jieba.lcut_for_search()` 搜索模式 |
| `char_bigram` | 规范化后按连续字母数字片段切分字符二元组 |

对照基线为当前系统使用的 `jieba_search`。Dense 候选保持不变，只重新构建内存中的
BM25 索引。

| Tokenizer | BM25 Hit@5 | BM25 Recall@5 | BM25 MRR@5 | Hybrid Hit@5 | Hybrid Recall@5 | Hybrid MRR@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `jieba_exact` | 1.000 | 0.950 | 0.967 | 1.000 | 0.983 | 0.967 |
| `jieba_search` | 1.000 | 0.967 | 0.967 | 1.000 | 0.983 | 0.967 |
| `char_bigram` | 1.000 | 0.933 | 0.933 | 1.000 | 0.983 | 0.967 |

结果解释：

1. BM25 单路以搜索模式最好。差异主要集中在跨景点的多证据题 `q14`：
   `jieba_search` 的 Recall@5 为 `1.00`，`jieba_exact` 为 `0.75`，
   `char_bigram` 为 `0.50`。
2. 三种 Tokenizer 的 Hybrid 平均指标相同，但相对搜索模式，精确模式与字符
   bigram 均有 7 条问题的 Top-5 组合或顺序发生变化。RRF 掩盖了 BM25 单路的
   一部分差异，不能据此认定三种分词方式等价。
3. 字符 bigram 产生 1587 个词表项，平均每 Chunk 100.3 个词项；搜索模式分别为
   735 和 61.3 个。搜索模式在效果和索引规模上更平衡。

## 结论与边界

本轮质量结果支持继续保留 `jieba.lcut_for_search()` 和 `candidate_k=20` 作为
默认基线。`candidate_k=10` 可以作为后续确认的成本选项，但当前证据不足以直接
切换默认配置。

实验只覆盖 15 条可回答问题、46 个 Chunk 和单个索引版本，不能据此得出通用结论。
本轮不修改检索配置，也不修改代码。

原始逐题结果由临时实验程序写入本地忽略目录：

```text
.qdrant/evaluations/retrieval_tuning_20261218T062203Z-67d6c250_20261222T033134Z.json
```

该文件记录了每个配置的逐题指标和 Top-5 Chunk ID，不纳入版本控制。
