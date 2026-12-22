# Query Rewrite 与多路查询实验

> 实验日期：2026-12-22
>
> 对应分支：`learn/query-rewrite`
>
> 索引版本：`20261218T062203Z-67d6c250`
>
> 当前决策：保留可开关能力，默认关闭；先继续学习整体 RAG 链路

## 实现

新增两个可注入组件：

- `ChatQueryPlanner`：调用 Chat 模型，生成 0 至 2 条额外检索查询；
- `MultiQueryRetriever`：始终保留原始问题，分别检索后通过 RRF 合并结果。

Pipeline 的完整顺序为：

```text
HybridRetriever
→ MultiQueryRetriever
→ RerankingRetriever（可选）
→ Context
```

Query Rewrite 默认关闭：

```dotenv
QUERY_REWRITE_ENABLED=false
QUERY_REWRITE_MAX_QUERIES=2
QUERY_REWRITE_PER_QUERY_K=5
```

Planner 调用或 JSON 解析失败时，`MultiQueryRetriever` 会退回只检索原始问题。

## 实验设置

两次端到端评估均使用同一 Prompt、索引和 20 条问题，并显式关闭 Reranker：

| 运行 | Query Rewrite | Reranker |
| --- | --- | --- |
| 对照 | `false` | `false` |
| 实验 | `true` | `false` |

两次运行的技术错误均为 0，无效引用编号均为 0。

| 指标 | Query Rewrite 关闭 | Query Rewrite 开启 |
| --- | ---: | ---: |
| 可回答问题正确 | 14/15 | 14/15 |
| 回答由 Context 支撑 | 19/20 | 18/20 |
| 引用直接支持结论 | 15 条 | 14 条 |
| 拒答行为正确 | 19/20 | 20/20 |

## 查询追踪结果

报告保存了每题原始问题、Planner 查询、每条子查询结果和 RRF 合并结果。

Planner 没有改写 `q01`—`q10`、`q16`—`q20`，只为复杂的 `q11`—`q15`
生成了两条子查询。因此：

- 简单问题没有被无差别改写；
- `q16` 虽从错误推断变为正确拒答，但它实际没有被改写，该项变化不能归因于
  Query Rewrite。

### `q14`：正确证据已召回，但被外层 RRF 淘汰

Planner 生成了合理的故宫和天坛子查询。故宫子查询第 3 名已经包含：

```text
forbidden-city-history / 从皇宫到公共博物馆
```

但无直接关系的“颐和园文化：紫禁城之外的政治空间”同时出现在故宫和天坛
子查询中，被外层 RRF 累加分数后进入融合第 3 名。正确历史 Chunk 只在一条
子查询中出现一次，最终落到融合第 7 名，没有进入 Top-5。

模型仍依据概述 Chunk 声称故宫用于“皇室居住和统治”，形成无证据补写和引用错配。

### `q15`：同样丢失关键 Chunk，但被另一段资料掩盖

“三大区域”子查询前 3 名已经完整召回昆明湖、宫殿区和万寿山，但独立的
“宫殿区”Chunk 同样在融合后落到第 7 名。最终回答使用另一段同时概括宫殿、
山体和湖泊的文化资料，因此本轮仍然答对。

这说明问题不是 Planner 没有拆好，而是当前外层 RRF：

```text
同一 Chunk 在多个子查询出现 → 分数累加
只在单个子查询出现一次的正确证据 → 被挤出 Top-5
```

## 结论

当前 Query Rewrite 没有证明整体收益，回答正确数未提高，Grounding 和语义引用
略有下降。因此默认关闭，不在本轮继续针对该局部调优。

后续若重新研究，应先保持最终 Top-5，并比较：

1. 同一 Chunk 只取各子查询中的最佳名次，不累加出现次数；
2. 为原始问题和子查询设置不同权重；
3. 扩大融合阶段的中间候选池，再进行 Rerank 或多样性筛选；
4. 保留最终 Top-5，避免直接把更多噪声交给生成模型。

原始报告保留在本地忽略目录：

```text
.qdrant/evaluations/rag_20261222T093814Z-c52c8fd8.json
.qdrant/evaluations/rag_20261222T095249Z-645f64ee.json
```
