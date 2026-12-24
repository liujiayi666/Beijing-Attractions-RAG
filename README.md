# Beijing Attractions RAG

面向故宫、天坛、颐和园的静态知识库 RAG 学习项目。

## 文档

- [架构基线](docs/architecture.md)
- [学习进度与后续路线](docs/progress.md)
- [RAG 学习复盘与面试总结](docs/learning-review.md)
- [Hybrid Retrieval 基线与评估](docs/retrieval-baseline.md)
- [候选深度与 Tokenizer 对照实验](docs/retrieval-tuning.md)
- [端到端回归与 Reranker 对照实验](docs/rag-reranking.md)
- [Query Rewrite 与多路查询实验](docs/query-rewrite.md)
- [Parent-Child Retrieval 实验](docs/parent-child-retrieval.md)
- [Ragas 离线评估](docs/ragas-evaluation.md)
- [Advanced Retrieval 技术总结与面试讲解](docs/advanced-retrieval-summary.md)
- [知识库内容规范](docs/knowledge-base.md)
- [MVP 测试基线](tests/README.md)

## 当前范围

当前已完成 Dense RAG 最小闭环，并将默认检索链路切换为 Dense + BM25 + RRF 的 Hybrid Retrieval。系统覆盖 Catalog、入库切分、Embedding、Qdrant、Metadata Filter、混合检索、可选 Query Rewrite、可选 Parent-Child、可选 Reranker、Context、生成、引用、拒答和 CLI；这些增强检索能力默认关闭。评估侧支持人工评审、确定性检索指标和可选 Ragas 离线自动评估。
