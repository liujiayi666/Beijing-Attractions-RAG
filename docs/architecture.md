# 北京景点知识库 RAG 架构基线

> 版本：0.2
>
> 状态：Dense + Hybrid Retrieval 基线
>
> 更新日期：2026-12-22

## 1. 目标

本系统把经过确认的景点资料转换为可检索、可引用、可拒答的知识库，并通过一套最小可运行的 RAG Pipeline 学习完整链路。

当前实现范围：

```text
Catalog → 原始内容 → 格式适配 → 标准化 Document → Chunk
→ Embedding → Qdrant → Dense Retrieval ─┐
→ jieba + BM25 → Metadata Filter ───────┴→ RRF
→ Context Builder → Generation → Citation / Refusal → CLI
```

## 2. 架构原则

1. **Catalog 是业务 Metadata 的唯一权威来源**，原始内容文件只保存内容。
2. **逻辑身份、内容快照和派生数据分离**，一次内容更新产生新的 Revision。
3. **系统生成的事实不让人手工维护**，例如内容哈希、实际处理时间和索引时间。
4. **内容变化与事实验证分离**，重新索引成功不代表答案仍然真实或及时。
5. **格式适配与 RAG 核心流程分离**，Markdown、纯文本、PDF 只影响上游解析与切分策略。
6. **业务分类不写进通用加载器**，分类体系由 Catalog 数据定义，不通过修改处理代码来新增类别。
7. **版本属于明确边界**，Catalog Schema、文档 Revision、解析器、切分器和模型分别版本化。
8. **派生数据可重建**，Chunk、向量和索引内容能够追溯到来源 Revision 与处理配置。

## 3. 系统分层

### 3.1 控制面：Catalog

Catalog 定义“这份逻辑文档是什么”，保存：

- 稳定 `doc_id`；
- 内容位置和媒体类型；
- 标题、来源和业务分类；
- 业务验证日期与复核策略；
- 可选的所有权、访问权限和适用范围。

当前以仓库内 YAML 落地，后续可以由数据库、CMS 或元数据服务提供，上层领域模型保持稳定。

### 3.2 数据面：内容与派生数据

```text
原始内容字节
    ↓ 读取
内容快照 Revision
    ↓ 格式适配
规范化 Document
    ↓ 切分
Chunks
    ↓
Embedding / Qdrant 数据
```

这些内容都由 Catalog 与原始内容派生，不应反向修改 Catalog。

### 3.3 构建面：Build Manifest

构建清单由索引程序自动生成，记录：

- 本次使用的 `doc_id` 与内容哈希；
- Catalog Schema、Parser、Splitter 和 Embedding 配置版本；
- 成功的文档与 Chunk 数量；
- `indexed_at` 和目标 Collection；
- 失败项。

构建清单只有在真正写入索引时才产生，不能与手工维护的 Catalog 混为一谈。

### 3.4 在线面：Retrieval 与 Generation

```text
Query
    ├→ Query Embedding → Qdrant Dense Retrieval + Metadata Filter ─┐
    └→ jieba 分词 → BM25 + Metadata Filter ───────────────────────┤
                                                                  ↓
                                                                 RRF
                                                                  ↓
Context Builder
    ↓
LLM Generation → 有依据的 Answer + Citation / Refusal
```

检索器只负责找证据，生成器只处理已检索证据。Dense 与 BM25 共享同一个已发布 Collection 的 Payload 快照；本地 Qdrant 模式复用一个客户端。RRF 只使用各路排名，不直接比较余弦相似度与 BM25 原始分数。最终引用由程序根据 Metadata 生成。

## 4. 核心对象与职责

| 对象 | 含义 | 所有者 |
| --- | --- | --- |
| Catalog Entry | 一篇逻辑文档的稳定身份、来源与业务规则 | 人工或上游业务系统 |
| Content Artifact | 存放在文件、对象存储或 CMS 中的原始内容 | 内容来源系统 |
| Revision | 某个内容哈希对应的一次不可变内容快照 | 入库系统 |
| Normalized Document | 适配器提取正文并附加来源信息后的 LangChain `Document` | 入库系统派生 |
| Chunk | 从 Document 切出的检索单元，仍然是 LangChain `Document` | 切分器派生 |
| Embedding | Chunk 或 Query 的向量表示 | Embedding 模型生成 |
| Index Record | Qdrant 中的向量、payload 和点 ID | 索引程序派生 |
| Build Manifest | 一次索引构建的输入、配置与结果记录 | 索引程序生成 |
| Test Case | 问题、预期行为、答案要点与预期证据 | 评估数据集 |

## 5. Metadata 所有权

### 5.1 Catalog 维护的业务 Metadata

| 字段 | 说明 |
| --- | --- |
| `doc_id` | 稳定逻辑身份，不随标题或文件路径变化 |
| `title` | 面向用户和引用列表的标题 |
| `content_uri` | 原始内容位置，路径变化不代表文档身份变化 |
| `media_type` | 用于选择格式适配器，例如 `text/markdown` |
| `source` | 资料原始来源地址 |
| `attraction` | 可选业务过滤字段 |
| `category` | 可选业务过滤字段 |
| `last_verified_at` | 业务或编辑流程确认内容仍然有效的时间 |
| `review_after` | 可选的建议复核日期 |

业务分类的合法值由 Catalog 中的 `taxonomy` 声明。没有业务分类的通用长文本可以使用空值，不需要伪造分类。

### 5.2 系统自动生成的 Metadata

| 字段 | 说明 |
| --- | --- |
| `content_sha256` | 原始内容快照的哈希，用于检测内容变化 |
| `revision_id` | 稳定 Revision 标识，后续由构建状态持久化 |
| `indexed_at` | 内容成功写入索引的系统时间 |
| `parser_version` | 解析器版本 |
| `splitter_version` | 切分策略版本 |
| `embedding_model` | 向量化模型及版本 |

时间语义必须分开：

- `source_modified_at`：上游系统声明的内容修改时间，有可信来源时才记录；
- `indexed_at`：系统处理并索引成功的时间；
- `last_verified_at`：有人或业务流程确认事实正确的时间。

替换内容后，哈希变化可以被系统自动发现，但系统不能自动把 `last_verified_at` 更新为当前时间。

### 5.3 Chunk Metadata

每个 Chunk 继承来源文档 Metadata，并补充：

| 字段 | 说明 |
| --- | --- |
| `chunk_id` | 基于文档身份、位置和内容计算的稳定检索单元标识 |
| `h1`、`h2` | Markdown 章节路径 |
| `section_index` | 原文档中的逻辑章节序号 |
| `part_index` | 超长章节递归切分后的片段序号 |
| `token_count` | 最终 Chunk 文本的 Embedding Token 数 |

## 6. 格式与切分扩展边界

### 6.1 格式适配器

适配器只负责把某一种原始内容变成正文文本，并报告解析信息：

```text
Markdown → Markdown Adapter → str
Plain Text → Plain Text Adapter → str
PDF → PDF Adapter → 每页文本 + page_number
```

Adapter 不理解业务分类，也不选择 Embedding 模型。

### 6.2 切分策略

切分策略根据内容和结构选择：

- Markdown：先按标题形成逻辑章节，再对超长章节递归按 Token 切分；
- Plain Text：直接按段落、换行、中文标点递归切分；
- PDF：保留页码，再按版面或段落结构切分；
- 表格：优先按行或结构化记录切分，不能简单按字符截断。

切分参数必须使用与目标 Embedding 模型一致的 Tokenizer，并通过测试问题集调整。字符数只用于诊断，不代表模型 Token。

## 7. 版本策略

1. **Catalog Schema 版本**在 Catalog 边界校验。兼容新增可选字段不改变下游处理代码；破坏性变更通过专门的迁移层转换为统一内部模型。
2. **文档 Revision**由内容哈希确定，不把“新版 Catalog Schema”误认为“新版文档内容”。
3. **Parser、Splitter、Embedding 配置**由构建清单记录，保证索引结果可解释和可重现。
4. **构建版本**只指向一次完整的索引过程，不能用 Catalog 版本代替。

## 8. 更新与失败边界

更新流程应为：

```text
发现内容哈希变化
    ↓
生成新 Revision 和 detected_changed_at
    ↓
格式解析、安全审查、切分和向量化
    ↓
写入新的 Index Record
    ↓
成功后记录 indexed_at
```

失败时应保留旧的成功索引，不把半成品设为已发布版本。动态信息发生内容变化后可以标记为“需要复核”，但 `last_verified_at` 只能由验证流程更新。

## 9. 当前 MVP 映射

| 架构位置 | 当前实现 |
| --- | --- |
| Control → Catalog | `catalog/catalog.yaml` |
| Data → Raw Content | `knowledge_base/` 下 12 份纯 Markdown 正文 |
| Data → Adapter | `src/rag/ingestion/adapters/` |
| Data → Loader | `src/rag/ingestion/loader.py` |
| Data → Splitter | `src/rag/ingestion/splitter.py` |
| Evaluation → Test Cases | `tests/question_bank.yaml` |
| Data → Embedding / Index | `src/rag/embeddings.py`、`src/rag/indexing.py` |
| Data → Build Manifest | `.qdrant/manifests/`，由 `indexing.py` 生成 |
| Online → Dense Retriever | `src/rag/retrieval/retriever.py` |
| Online → BM25 Retriever | `src/rag/retrieval/bm25.py` |
| Online → Fusion | `src/rag/retrieval/fusion.py` |
| Online → Hybrid Retriever | `src/rag/retrieval/hybrid.py` |
| Online → Context / Generation | `src/rag/generation/` |
| Online → Pipeline / CLI | `src/rag/pipeline.py`、`src/rag/cli.py` |
| Evaluation → Retrieval Baseline | `scripts/compare_retrievers.py` |

当前 MVP 使用本地文件、YAML Catalog、本地 Qdrant 持久化、内存 BM25 索引和 Python Pipeline；企业部署可以把相同边界替换为元数据数据库、对象存储、远程 Qdrant 和服务化任务系统，而不改变 Chunk、Retrieval、Generation 的职责。
