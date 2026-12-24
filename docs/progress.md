# RAG 学习进度与后续路线

> 更新时间：2026-12-24
>
> 学习目标：快速建立 RAG 的完整心智模型，并能用实验判断不同技术为什么有效。
>
> 架构依据：[架构基线](architecture.md)

## 当前阶段

已完成 Dense RAG 最小闭环，并完成 Hybrid Retrieval 基线：

```text
Catalog
→ Loader
→ Splitter
→ Qwen Embedding
→ Qdrant
→ Dense Retrieval + Metadata Filter ─┐
→ jieba + BM25 + Metadata Filter ────┴→ RRF
→ Context Builder
→ Prompt
→ Qwen/DeepSeek 兼容对话模型
→ Answer + Citation / Refusal
→ CLI
```

已经实现并验证：

- Catalog 作为业务 Metadata 的唯一权威来源；
- Markdown 与纯文本适配、Token 预算切分和 Chunk Metadata 继承；
- Qwen Embedding 与本地 Qdrant 持久化；
- 版本化 Collection、Build Manifest 和索引配置一致性校验；
- Dense Retrieval、景点与类别过滤；
- `jieba` 中文分词与 `rank-bm25` 词法检索，只使用本地内存索引；
- Dense 与 BM25 共享同一个 Qdrant 客户端和同一份 Collection 快照；
- RRF 按各路排名融合、按 `chunk_id` 去重，不直接相加异构原始分数；
- `HybridRetriever` 每路默认召回 20 条，`rank_constant=60`，最终返回 Top-5；
- `RagPipeline` 默认使用 `HybridRetriever`，同时保留注入纯 Dense Retriever 的对照能力；
- Context 去重、长度预算和引用编号；
- 基于证据的 Prompt、回答生成、引用映射和拒答；
- 正常事实问答、无答案拒答、时效信息回答已跑通；
- 20 条端到端问题已生成首份运行报告，技术错误为 0。

15 条可回答问题上的文档级检索基线见 [Hybrid Retrieval 基线与评估](retrieval-baseline.md)：

| 方案 | Hit@5 | Recall@5 | MRR@5 |
| --- | ---: | ---: | ---: |
| Dense | 0.933 | 0.883 | 0.933 |
| BM25 | 1.000 | 0.967 | 0.967 |
| Hybrid | 1.000 | 0.983 | 0.967 |

这组结果说明在当前语料上 BM25 的精确词项覆盖很强，Hybrid 进一步覆盖了多证据问题；它还不是完整的生成质量结论。

## 下一阶段课程

| 状态 | 课程 | 核心目标 |
| --- | --- | --- |
| 已完成 | Dense RAG 最小闭环 | 能解释并运行完整离线与在线链路 |
| 已完成基线 | BM25 + Hybrid Retrieval | 能解释互补性，并实现 BM25、Metadata 过滤、RRF 和同题评估 |
| 已完成 | Hybrid Retrieval 对照调优 | 比较候选深度和 Tokenizer，保留搜索模式与候选深度 20 |
| 已完成 | 端到端回归与 Prompt 边界 | 同一批 20 题检查回答、证据、引用和拒答 |
| 已完成对照（默认关闭） | Reranker | 实现可开关精排；检索 MRR 改善，但组合端到端尚未通过回归 |
| 已完成可行性验证（默认关闭） | Query Rewrite 与多路查询 | Planner 能拆分复合问题，但多路 RRF 融合会放大重复的通用 Chunk，暂缓调优 |
| 已完成对照（默认关闭） | Parent-Child Retrieval | 用小 Chunk 检索、用大章节提供完整上下文；验证聚合、去重和引用映射 |
| 已完成 | Ragas 与 RAG 评估 | 实现四项指标、标准 Dataset/Experiment 流程，并完成双评委敏感性实验 |
| 已完成 | Advanced Retrieval 总结 | 汇总 Dense、BM25、Hybrid、RRF、Reranker、Parent-Child、Query Rewrite 的边界、实验结论与面试讲解 |
| 已完成 | LangChain 原生 RAG 与 LangSmith | 在独立项目 `apps/langx_app/` 使用官方组件完成索引、Retriever、LCEL 与 Tracing |
| 进行中 | LangGraph | 同一项目中 `graph.py` 已跑通固定状态图；下一步加入证据判断、条件分支、重试和拒答 |
| 待学习 | LlamaIndex 对照实现 | 使用同一批资料实现独立最小版本，对比 Node、Index 和 Query Engine |
| 待学习 | 增量索引与可观测性 | 用内容哈希更新文档，并记录 Trace、延迟和成本 |

## 框架学习顺序

### 优先深入

- **LangChain**：已在 `apps/langx_app` 使用官方 VectorStore、Retriever、LCEL、Callbacks 和 LangSmith。
- **LangGraph**：与 LangChain 同处 `apps/langx_app`，`graph.py` 和 `chain.py` 是同级的两个入口。
- **LlamaIndex**：在 LangChain 与 LangGraph 之后，用同一知识库实现独立对照版本，重点理解 Node、Index 和 Query Engine。
- **Ragas**：用于系统评估 RAG，不替代主 Pipeline。

### 按需学习

- **LangGraph 高级能力**：Checkpoint、中断恢复、人工节点和并行汇合按实际需要逐步加入。
- **LangSmith / Langfuse / Phoenix**：需要调试 Prompt、检索结果、延迟和成本时使用。
- **Haystack**：作为 Pipeline 风格的第三套框架概览。
- **Dify / FastGPT / RAGFlow**：用于体验低代码知识库产品，不作为掌握底层原理的主路径。

### 暂不分散精力

- 多 Agent 框架；
- 多向量数据库横向比较；
- 分布式向量集群；
- 复杂 GraphRAG；
- 生产级审计、权限和成本体系。

## 暂缓的工程加固

以下问题已经识别，但不阻塞当前快速学习主线：

- 修复个别未来日期问题被模型过度推断的拒答规则；
- 完成 20 条问题的人工评分和错误归因；
- 增加自然语言 `QueryPlanner`，让用户无需传 `--attraction`、`--category`；
- Query Rewrite 多路融合调优：当前外层 RRF 会把在多个子查询中重复出现的
  通用 Chunk 累积到高分，使只在单条子查询中出现的正确证据被挤出 Top-5。
  2026-12-22 实验追踪中，`q14` 的“从皇宫到公共博物馆”和 `q15` 的“宫殿区”
  分别位于融合结果第 7 名；Query Rewrite 保持默认关闭，整体链路学习完成后再
  比较 max-RRF、加权 RRF、扩大中间候选池后 Rerank 或多样性筛选；
- 修正测试中过度严格的文档级证据标注；
- 用 Qwen 实际 Tokenizer 校准切分预算；
- 增加生成、引用和 Pipeline 的自动化回归测试。

推荐学习路线：

```text
Parent-Child Retrieval（已完成对照，默认关闭）
→ Ragas 与 RAG 评估（已完成）
→ Advanced Retrieval 总结（已完成）
→ LangChain 原生 RAG 与 LangSmith（已完成）
→ LangGraph 状态工作流（进行中）
→ LlamaIndex 对照实现
→ 增量索引与可观测性
```

Advanced Retrieval 总结放在 Ragas 之后，用于把已经学过的 Dense、BM25、
Hybrid、RRF、Reranker、Parent-Child、Query Rewrite 统一回看，不要求为了
学习而把所有方案同时组合进项目。

后续框架实现路线：

```text
Langx 独立项目 apps/langx_app：
  chain.py（LangChain LCEL）
  graph.py（LangGraph 状态工作流）
→ LlamaIndex 独立对照实现
```

新实现从官方组件开始，不把旧手写 Retriever 包成 Adapter。后续 BM25、
RRF、MultiQuery、Parent-Child 与 Rerank 编排优先使用
`BM25Retriever`、`EnsembleRetriever`、`MultiQueryRetriever`、
`ParentDocumentRetriever`、`ContextualCompressionRetriever` 等成熟封装；
旧实现继续作为可对比基线。

## 每课学习方法

每学习一项新技术，都按同一闭环进行：

```text
理解原理
→ 修改当前项目的一个最小环节
→ 用同一批 20 条问题比较
→ 记录结果变化
→ 判断该技术解决什么问题、在什么代价下有效
```

目标不是收集框架名称，而是能够回答：

```text
为什么需要它？
它改变了 RAG 链路的哪一层？
增加什么成本？
什么测试能证明它真的有效？
```
