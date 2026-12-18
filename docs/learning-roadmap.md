# RAG 学习路线

学习顺序以 [架构基线](architecture.md) 为准。每个主题先回答“位于架构哪一层、输入输出是什么、Metadata 由谁拥有”，再讨论库 API 和代码。

## 第一阶段：架构与数据契约

- [x] 区分 Catalog、原始内容、Revision、Document、Chunk、Embedding 和 Index Record。
- [x] 确定业务 Metadata、系统 Metadata 和人工验证时间的归属。
- [x] 决定 Catalog Schema 只在边界校验，不让处理模块判断版本。
- [x] 建立 Catalog 单一事实来源，移除原始 Markdown 中的重复 Front Matter。

## 第二阶段：读取与切分

- [x] 格式适配器把 Markdown、纯文本转换为统一的正文输入。
- [x] Loader 附加稳定身份、来源、内容类型和内容哈希。
- [x] 理解 Document 与 Chunk 的区别。
- [x] Markdown 先按标题结构切分，再对超长章节按 Token 递归兜底。
- [ ] 使用 20 条问题检查切分后证据是否容易找回，并调整 Token 预算。

## 第三阶段：Embedding 与 Qdrant

- [ ] 理解 Embedding、相似度、维度和模型输入限制。
- [ ] 使用 Embedding API 向量化 Chunk。
- [ ] 设计 Qdrant Collection、向量配置和 payload。
- [ ] 生成真正的 Build Manifest 并执行全量索引。

## 第四阶段：Retrieval

- [ ] 实现 Query Embedding 和 Dense Retrieval。
- [ ] 实现景点、类别等 Metadata Filter。
- [ ] 返回证据、分数、文档身份和章节位置。
- [ ] 用测试问题检查证据召回与排序。

## 第五阶段：Generation

- [ ] 构造只包含检索证据的 Context。
- [ ] 用 Prompt 约束模型只根据资料回答。
- [ ] 由程序根据检索 Metadata 生成 Citation。
- [ ] 证据不足或超出范围时拒答，并处理时效性提示。

## 第六阶段：评估与演进

- [ ] 运行 20 条测试问题并记录失败原因。
- [ ] 根据真实错误调整切分、过滤、Top-K 和 Prompt。
- [ ] 后续按需要学习 Ragas、Hybrid Retrieval、Reranker 和增量索引。

## 学习约定

- 先理解架构边界和数据结构，再学习第三方库封装。
- 代码示例保留小型、可验证的实现，不提前引入分布式系统。
- 概念检查直接采用“问题＋参考答案”，不要求先作答。
- 需要手写练习时，只在对话中提供参考代码；要求直接重构时再修改仓库。
