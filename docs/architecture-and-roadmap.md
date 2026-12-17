# 北京景点知识库 RAG：架构设计与 MVP 路线

> 文档状态：MVP 设计与实施基线  
> 目标：用一套最小但完整的 RAG Pipeline，掌握文档入库、向量检索、基于资料生成、来源追踪和无答案拒答。

## 1. 项目目标与边界

### 1.1 MVP 业务范围

- 3 个北京景点：故宫、天坛、颐和园。
- 12 份 Markdown 文档：每个景点 4 份。
- 4 类知识内容：建议从历史沿革、主要建筑或景点、文化活动、游览服务中组织，最终以知识库实际文档为准。
- 4 种问答场景：
  1. 单点事实问答；
  2. 带景点或类别条件的问答；
  3. 综合多段资料或比较多个景点的问答；
  4. 资料不足或超出知识库范围的无答案问答。

### 1.2 MVP 技术范围

- LangChain Loader / Splitter；
- Embedding API；
- Qdrant；
- Dense Retrieval；
- Metadata Filter；
- LLM Generation；
- Citation。

### 1.3 工程要求

- 设计文档和 Chunk 的 Metadata；
- 保存原始文档来源和文档更新时间；
- 事实性回答必须能追溯到检索到的资料；
- 资料不足时明确拒答，不依靠模型记忆补全；
- 准备 20 条有预期答案和证据标注的测试问题。

### 1.4 第一版明确不做

- 不使用 LangGraph；
- 不实现 BM25 或 Hybrid Retrieval；
- 不加入 Reranker；
- 不接入 Ragas；
- 不实现增量索引，先保证全量重建稳定可靠。

## 2. 架构设计

### 2.1 目标目录

```plaintext
Beijing-Attractions-RAG/       # 独立 RAG 学习项目
    ├── knowledge_base/
    │   ├── forbidden_city/
    │   ├── temple_of_heaven/
    │   └── summer_palace/
    │
    ├── src/
    │   └── rag/
    │       ├── ingestion/
    │       ├── retrieval/
    │       ├── generation/
    │       └── pipeline.py
    │
    ├── scripts/
    │   └── build_index.py
    │
    ├── tests/
    ├── main.py
    ├── pyproject.toml
    └── README.md
```

`src/rag/` 是本项目的目标源码结构。当前仓库由初始化模板生成的包名为 `src/beijing_attractions_rag/`，开始实现时应迁移到 `src/rag/`，并同步修改包入口，避免同时维护两套源码目录。

### 2.2 目录与模块职责

| 路径 | 职责 |
| --- | --- |
| `knowledge_base/` | 保存按景点组织的原始 Markdown 文档，不存放生成的向量或索引文件 |
| `src/rag/ingestion/` | 加载文档、切分 Chunk、补充 Metadata、向量化并将数据写入 Qdrant |
| `src/rag/retrieval/` | 将问题向量化，执行 Dense Retrieval 和 Metadata Filter，返回相关 Chunk |
| `src/rag/generation/` | 构造上下文和 Prompt，调用 LLM，生成带引用的回答或拒答 |
| `src/rag/pipeline.py` | 编排在线问答流程，是检索与生成之间的组合层 |
| `scripts/build_index.py` | 提供构建索引的命令行入口，编排离线入库流程 |
| `tests/` | 存放单元测试、集成测试和 20 条端到端测试问题 |
| `main.py` | 提供交互式或单次问答入口，不承载核心业务逻辑 |

模块依赖遵循单向原则：

- `pipeline.py` 调用 `retrieval` 和 `generation`；
- `retrieval` 不调用 LLM，只负责找到证据；
- `generation` 只处理已经检索到的资料，不直接查询 Qdrant；
- `main.py` 和 `scripts/build_index.py` 只负责入口与参数处理，核心逻辑放在 `src/rag/`；
- 文档来源、Metadata 和引用格式保持同一种数据约定，避免检索结果进入生成层时丢失来源。

### 2.3 离线入库链路

```text
knowledge_base/
    -> Loader 加载 Markdown
    -> Splitter 切分 Chunk
    -> 附加文档与 Chunk Metadata
    -> Embedding API 生成向量
    -> Qdrant 保存向量和 payload
```

`scripts/build_index.py` 负责触发上述流程。MVP 可以每次全量重建索引，但需要输出文档数、Chunk 数和失败项，便于确认入库结果。

### 2.4 在线问答链路

```text
用户问题（可带景点或类别筛选）
    -> pipeline
    -> 问题向量化
    -> Qdrant Dense Retrieval + Metadata Filter
    -> 组装检索资料和来源信息
    -> Prompt + LLM
    -> 有依据的回答与 Citation / 无依据时拒答
```

`pipeline.py` 负责串联这条链路。`main.py` 只接收问题与筛选条件并展示结果。

### 2.5 Metadata 约定

文档级 Metadata：

| 字段 | 用途 |
| --- | --- |
| `doc_id` | 稳定标识一份原始文档 |
| `title` | 文档标题 |
| `attraction` | 所属景点，用于业务过滤 |
| `category` | 知识类别，用于业务过滤 |
| `source` | 原始文档路径或可靠来源链接 |
| `updated_at` | 文档内容更新时间 |

Chunk 级 Metadata：

| 字段 | 用途 |
| --- | --- |
| `chunk_id` | 稳定标识一个 Chunk |
| `doc_id` | 关联原始文档 |
| `section` | 原文章节或标题路径，便于定位 |
| `content` | 交由 Embedding 和 LLM 使用的 Chunk 原文 |

文档级字段随 Chunk 一同写入 Qdrant payload。用户看到的参考文献由程序根据这些字段生成，不能让模型自行编造来源。

## 3. 实施与学习路线

### 阶段一：明确业务数据与测试基线

- [ ] 在 `knowledge_base/` 下建立三个景点目录，并准备 12 份 Markdown 文档。
- [ ] 为每份文档确定标题、景点、类别、来源和更新时间。
- [ ] 准备 20 条测试问题，建议四类场景各 5 条。
- [ ] 为每条问题记录答案要点、是否应回答、预期证据文档或章节。
- [ ] 对票价、开放时间等时效性信息保留资料更新时间；没有可靠资料时不补全。

**完成标准**：知识库范围和测试基线固定，后续改动可以用同一组问题比较效果。

### 阶段二：掌握并实现文档入库

- [ ] 理解 Loader 如何把 Markdown 转换为统一的文档对象。
- [ ] 理解切分长度、重叠和语义边界对检索的影响。
- [ ] 实现标题感知的 Markdown 切分：优先保留章节和段落完整，再对超长内容按长度与重叠切分。
- [ ] 确认每个 Chunk 保留所属景点、类别、标题和章节上下文。
- [ ] 实现 Metadata 模型和稳定的 ID 生成规则。
- [ ] 检查切分结果是否同时具备答案完整性和可追溯性。

**完成标准**：原始文档能够转换成一批内容自洽、Metadata 完整、能够定位到原文的 Chunk。

### 阶段三：建立 Qdrant 向量索引

- [ ] 理解 Embedding、向量相似度和常见相似度度量的基本概念。
- [ ] 调用 Embedding API 批量向量化 Chunk。
- [ ] 理解 Qdrant 的 collection、vector 和 payload。
- [ ] 将向量写入 Qdrant，并保存 Chunk 原文与全部 Metadata。
- [ ] 完成 `scripts/build_index.py`，支持全量构建并报告入库数量。
- [ ] 使用样例查询确认向量结果能够正确还原原文和来源。

**完成标准**：全量索引可以重复构建，Qdrant 中的数据能够支持检索和来源追踪。

### 阶段四：实现 Dense Retrieval 与 Metadata Filter

- [ ] 实现问题向量化和 Qdrant Top-K 检索。
- [ ] 返回 Chunk 原文、相似度分数和 Metadata，而不只返回文本。
- [ ] 支持按 `attraction` 和 `category` 过滤。
- [ ] 第一版优先使用明确筛选条件，或只处理问题中清楚出现的景点和类别，不增加复杂查询路由。
- [ ] 用测试问题检查预期证据是否进入候选结果。
- [ ] 对未召回或被低排名资料干扰的案例，判断问题来自切分、查询、过滤还是 Top-K 设置。

**完成标准**：系统能按问题返回相关证据，并能通过 Metadata 限定检索范围。

### 阶段五：实现 Prompt、生成与 Citation

- [ ] 在 `generation/` 中构造上下文，只向模型提供本次检索到的资料。
- [ ] 在 Prompt 中明确回答约束：只依据资料作答，证据不足则拒答。
- [ ] 要求事实性结论使用 `[1]`、`[2]` 等编号引用。
- [ ] 由程序根据检索结果的 Metadata 生成参考文献列表。
- [ ] 每条引用可以反查到文档标题、景点、章节、原始来源和更新时间。
- [ ] 区分知识库没有答案、资料不足和问题不明确等情况，不通过猜测完成回答。
- [ ] 对时效性内容展示资料更新时间。

**完成标准**：回答能够正确使用证据，引用真实可追溯，无依据时不编造。

### 阶段六：完成 Pipeline、入口与 MVP 验收

- [ ] 在 `pipeline.py` 中串联检索与生成，不把业务逻辑堆进入口文件。
- [ ] 在 `main.py` 中支持输入问题、可选的景点或类别筛选，以及输出答案与引用。
- [ ] 为 Loader、切分和过滤编写单元测试，为入库和问答编写集成测试。
- [ ] 运行全部 20 条问题，记录检索结果、最终回答、引用和是否正确。
- [ ] 将错误归类为未检索到证据、检索到但未使用、引用错误或无依据作答。
- [ ] 确认 12 份文档全部入库，所有记录保留来源和更新时间。
- [ ] 确认可回答问题的证据能够进入 Top-K，事实结论有资料支撑。
- [ ] 确认所有展示的引用都能指向正确来源。
- [ ] 确认无答案问题不会输出没有资料支撑的具体事实。

**完成标准**：`knowledge_base -> 构建索引 -> 提问 -> 检索 -> 回答与引用` 形成稳定、可重复运行的闭环。

## 4. 第二阶段：按评估结果演进

第二阶段技术不进入首版实现。先用 20 条问题和真实错误判断瓶颈，再决定下一项。

- [ ] **Ragas 与自动评估**：扩大测试集，衡量答案忠实度、相关性以及上下文精确度与召回率，持续比较每次改动。
- [ ] **BM25 与 Hybrid Retrieval**：当建筑名称、专有名词、数字等精确匹配明显影响召回时，加入关键词检索并融合排序。
- [ ] **Reranker**：当正确资料已经进入候选集但排名靠后时，在 `retrieval` 中加入精排，再交给生成层。
- [ ] **Incremental Indexing**：为文档增加版本或内容哈希，只重建修改过的文档，并删除失效的旧 Chunk。
- [ ] **LangGraph**：只有出现复杂分支、工具调用或循环修正流程时才引入；普通 RAG 问答不需要它。

每个阶段都应先保留可工作的基础实现，再根据测试结果增加复杂度。
