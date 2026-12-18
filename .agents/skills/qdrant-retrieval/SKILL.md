---
name: qdrant-retrieval
description: 实现和讲解 Embedding、Qdrant 向量集合、向量写入及 Dense Retrieval。用户讨论 Embedding 模型、向量维度、Collection、Point、Payload、距离度量、Top-K 或相似度检索时使用。
---

# Qdrant Retrieval

## 目标

帮助用户理解并实现最小 Dense Retrieval 链路：将文档 Chunk 转成向量，保存到 Qdrant，再把用户问题转成向量并检索相关 Chunk。

## 核心概念必须讲清楚

- **Embedding 模型/API**：把文本编码为数值向量；不是 Qdrant 本身。
- **Vector**：Embedding 模型输出的数值数组。
- **Qdrant**：向量数据库，负责保存向量及相关数据，并执行近邻搜索。
- **Collection**：用于组织一组向量数据的集合。
- **Point**：Qdrant 中的一条记录，通常包含 ID、向量和 Payload。
- **Payload**：与向量关联的元数据或原文信息，例如景点名称、Chunk 文本、来源和类别。
- **Dense Retrieval**：将 Query 编码为稠密向量，再按向量相似度/距离检索近邻。
- **Top-K**：返回排名靠前的 K 条结果，不代表它们一定足够相关。

## 最小实现顺序

1. 选定一个 Embedding 模型/API，确认输入方式、输出维度、限制和费用。
2. 对一条示例文本生成 Embedding，打印向量维度和少量数值。
3. 创建 Qdrant Collection，配置与 Embedding 输出一致的向量维度和距离度量。
4. 将 Chunk 写入 Point：ID、Vector、Payload。
5. 查询时使用同一个兼容的 Embedding 模型生成 Query Vector。
6. 在正确的 Collection 中执行相似度检索。
7. 打印 Top-K 的分数、正文和元数据，人工判断相关性。
8. 将检索到的 Chunk 作为上下文交给 LLM，形成最小 RAG 问答。

## 关键约束与易错点

- Collection 的向量维度必须与写入向量维度一致。
- 查询向量必须与文档向量处于兼容的向量空间；通常应使用同一模型及一致的预处理方式。
- 更换 Embedding 模型时，通常需要重新生成文档向量并重建或迁移 Collection，不能只替换查询侧模型。
- 距离度量要与模型及使用场景匹配。解释 Cosine、Dot Product、Euclidean 时，不要把分数方向和范围混为一谈；具体分数含义以所选距离配置为准。
- Top-K 只是数量参数，不是检索质量保证。
- Payload 不应只存一个难以追溯的文本字段；至少考虑原文、景点标识、来源和必要的分类元数据。
- 需要区分 Qdrant 本地/内存模式与独立服务模式；根据用户当前学习环境选择最简单可运行方案。
- 不要在没有依据时声称某个 Embedding API 永久免费或具有固定免费额度；费用和额度需以官方当前说明为准。
- 不要默认引入 Hybrid Search、Sparse Vector、Reranker、量化或分布式集群。先完成 Dense Retrieval 最小闭环。

## 教学顺序

1. 为什么需要 Embedding 模型，普通字符串匹配有什么局限。
2. Embedding 输出究竟是什么，向量维度代表什么、不代表什么。
3. 为什么向量数据库与 Embedding 模型是两个不同组件。
4. Collection、Point、Vector、Payload 的关系。
5. 写入与查询为什么必须使用兼容的向量空间。
6. Top-K 和距离度量如何影响结果。
7. 如何检查检索结果是否真正回答了问题。

先通过一个很小的例子讲明白数据结构，再介绍 Qdrant Python Client 的 API。涉及具体方法时，先检查安装版本和官方文档，避免使用过期参数。

## 调试清单

出现检索结果不正确时，依次检查：

- 文档 Chunk 是否合理，内容是否真的包含答案。
- 文档向量和查询向量是否由兼容模型生成。
- 向量维度是否一致。
- Collection 名称和向量配置是否正确。
- 写入是否成功，Point 数量是否符合预期。
- 查询是否使用了正确的 Collection 和过滤条件。
- Top-K 是否过小。
- Payload 中的文本和元数据是否正确。
- 相似度结果是否只是词面/主题相似，而不是包含所需事实。

## 完成标准

用户能够独立说明 Embedding 与 Qdrant 的职责边界，解释 Collection/Point/Vector/Payload 的关系，并能从头完成一次写入和 Dense Retrieval 查询。
