# Parent-Child Retrieval 实验

> 实验日期：2026-12-23
>
> 对应分支：`learn/parent-child-retrieval`
>
> 索引版本：`20261223T014139Z-c63d8953`
>
> 当前决策：保留可开关能力，默认关闭

## 实现

Parent-Child Retrieval 使用两套粒度：

```text
Parent：完整 Markdown 二级标题章节，供生成模型阅读
Child：当前 Token 预算切出的片段，用于 Dense、BM25 和 RRF
```

切分结果中，每个 Child 保存：

- `parent_id`：父章节的稳定 ID；
- `parent_content`：父章节完整正文；
- `parent_token_count`：父章节 Token 数。

当前 46 个 Child 对应 44 个 Parent，其中两个章节被拆成两段：

```text
forbidden-city-history / 从皇宫到公共博物馆：2 个 Child
summer-palace-visiting / 开放时间：2 个 Child
```

检索流程为：

```text
HybridRetriever 命中 Child
→ ParentChildRetriever 按 parent_id 分组
→ 同一 Parent 只保留一次
→ 分数取最高 Child 分数
→ 正文替换为完整 parent_content
→ Context 与引用使用 Parent
```

`matched_child_ids` 保留实际命中的 Child，用于追踪，不参与最终引用编号。

## 索引

重新构建的 Qdrant Collection 仍包含 46 个 Point 和 4096 维向量，新增的
Parent 字段随 Payload 一起保存。旧 Collection 没有这些字段，因此
`ParentChildRetriever` 遇到旧索引时会明确报错，而不是静默降级。

## 受控对照

两次端到端运行均使用新索引，并关闭 Query Rewrite 和 Reranker，只切换
Parent-Child：

| 指标 | Parent-Child 关闭 | Parent-Child 开启 |
| --- | ---: | ---: |
| 执行错误 | 0/20 | 0/20 |
| 无效引用编号 | 0/20 | 0/20 |
| 回答由 Context 支撑 | 18/20 | 20/20 |
| 引用正确支持结论 | 14 条正确、2 条错误 | 16 条正确、0 条错误 |
| 拒答行为正确 | 20/20 | 20/20 |
| 可回答问题完整正确 | 15/15 | 14/15 |
| Context 平均字符数 | 1281.3 | 1289.0 |

开启 Parent-Child 后，Context 平均只增加约 8 个字符，最大约 1743 字符，
没有接近 6000 字符预算。

## 结果解释

20 题中有 13 题的 Context 完全相同，只有 7 题的 Context 发生变化。可以确认
的 Parent-Child 效果主要是：

- `q20` 从 5 个 Child 合并为 4 个 Parent，Context 从 1407 字符降到 1247；
- `q08` 同样发生 Parent 去重，Context 从 1407 字符降到 1247；
- 同一 Parent 不会重复占用 Context 位置，引用指向 Parent。

`q14` 与 `q16` 在开关两种情况下的 Context 完全一致，但回答存在差异，因此
这部分差异来自模型生成波动，不能归因于 Parent-Child。

`q14` 仍缺少“皇帝居住与处理政务”的证据。原因是 Parent 的粒度是单个 H2
章节，Parent-Child 只能恢复已经命中的章节，不能自动召回另一个没有命中的章节。

## 决策

- `PARENT_CHILD_ENABLED` 默认保持 `false`，兼容不含 Parent 字段的旧索引；
- 保留完整 Parent 聚合、去重、最高分和引用映射能力；
- 当前 20 题中没有观察到 Parent-Child 直接造成的端到端回退，但真正涉及多 Child
  Parent 的题较少，尚不足以证明整体正确率提升；
- 后续增加长章节或跨段条件题后，再决定是否默认开启。

原始逐题报告保留在本地忽略目录：

```text
.qdrant/evaluations/rag_20261223T015800Z-2408469d.json
.qdrant/evaluations/rag_20261223T020848Z-c92ba183.json
```
