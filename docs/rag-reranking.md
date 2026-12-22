# 端到端回归与 Reranker 对照实验

> 实验日期：2026-12-22
>
> 对应分支：`learn/end-to-end-rag-regression`
>
> 索引版本：`20261218T062203Z-67d6c250`
>
> 当前决策：Reranker 保留为可开关能力，默认关闭

## 目的

在保持同一批 20 条问题、同一个索引和 Hybrid Retrieval 配置不变的前提下，
分别观察：

1. 精简 Prompt 的证据边界是否改善回答、引用和拒答；
2. Reranker 是否改善同一批候选的排序；
3. Prompt 与 Reranker 组合后，端到端质量是否稳定。

本轮不修改 Chunk、Embedding 模型、BM25、RRF 参数或测试问题。

## 检索层对照

每条可回答问题只查询一次 Hybrid Top-20，同一批候选分别采用：

- RRF 原始 Top-5；
- Reranker 重排后的 Top-5。

模型为 `BAAI/bge-reranker-v2-m3`，候选深度为 20。

| 方案 | Hit@5 | Recall@5 | MRR@5 |
| --- | ---: | ---: | ---: |
| RRF | 1.000 | 0.983 | 0.967 |
| Reranker | 1.000 | 0.983 | 1.000 |

15 条问题中有 13 条的 Top-5 组合或顺序发生了变化，但指标提升只来自 `q04`：
首条相关证据从第 2 名升到第 1 名。Hit@5 和 Recall@5 没有变化。

本轮 Rerank 请求平均增加约 256 ms 延迟。`q14` 中真正包含“皇帝居住和处理政务”
的 Chunk 已在 Hybrid 第 6 名，但 Reranker 没有把它排入 Top-5，反而让天坛资料
占据 5 条中的 4 条。平均唯一文档数由 RRF 的 2.33 降到 Reranker 的 2.20。

## Prompt-only 端到端结果

`RERANK_ENABLED=false` 时，使用精简 Prompt 运行 20 条问题：

| 项目 | 结果 |
| --- | --- |
| 执行错误 | 0/20 |
| 无效引用编号 | 0/20 |
| 回答由 Context 支撑 | 20/20 |
| 拒答行为正确 | 20/20 |
| 引用直接支持结论 | 17 条为真，3 条无引用，0 条错误 |

这版 Prompt 修复了 `q08` 的时效提醒、`q16` 对具体日期的过度推断和 `q20`
对知识库范围的夸大。唯一未完成的是 `q14`：模型没有编造，但检索 Context 缺少
说明故宫核心皇宫功能的证据，因此回答不完整。

## Prompt + Reranker 端到端结果

`RERANK_ENABLED=true` 时，同一批 20 条问题结果如下：

| 项目 | 结果 |
| --- | --- |
| 执行错误 | 0/20 |
| 无效引用编号 | 0/20 |
| 回答由 Context 支撑 | 18/20 |
| 拒答行为正确 | 19/20 |
| 引用直接支持结论 | 14 条为真，4 条无引用，2 条错误 |

正面变化是 `q11`、`q15` 获得了更完整的证据。但组合配置出现两项问题：

- `q14` 再次写出 Context 没有支持的“皇室居住和行使统治”；
- `q16` 把淡季一般入院时间推断成 2027 年春节当天 8:30 开放，未正确拒答。

单次生成不能证明所有差异都由 Reranker 直接造成，但可以确定当前组合配置没有
通过端到端回归，不能据此替换稳定基线。

## 决策

1. 保留 Reranker 接口、HTTP 客户端和可开关能力，便于后续实验。
2. `RERANK_ENABLED` 默认保持 `false`，生产式默认链路继续使用 Hybrid + RRF。
3. 不调整 Chunk。`q14` 的目标 Chunk 已在 Top-20 中，问题属于排序和跨文档
   覆盖，不是切分错误。
4. Reranker 后续若继续实验，应比较“与 RRF 融合”或“保留 Top-10 后做多样性
   约束”，不再直接把 Reranker Top-5 当作唯一结果。

## 配置

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `RERANK_ENABLED` | `false` | Reranker 总开关 |
| `RERANK_ENDPOINT` | `SILICONFLOW_BASE_URL + /rerank` | 完整重排接口地址 |
| `RERANK_API_KEY` | `SILICONFLOW_API_KEY` | 重排服务密钥 |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | 重排模型 |
| `RERANK_CANDIDATE_K` | `20` | 重排前的候选数量 |
| `RERANK_TIMEOUT_SECONDS` | `30` | HTTP 超时时间 |

原始逐题结果保留在本地忽略目录，不纳入版本控制：

```text
.qdrant/evaluations/reranker_comparison_20261222T073723Z.json
.qdrant/evaluations/rag_20261222T053956Z-b1681fe5.json
.qdrant/evaluations/rag_20261222T075258Z-9193c220.json
```
