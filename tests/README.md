# MVP 测试基线

`question_bank.yaml` 保存第一阶段的 20 条测试问题，在 Loader、Embedding 和检索器实现之前建立，用来固定本项目的验收标准。

## 问题分布

| `scenario` | 数量 | 考察目标 |
| --- | ---: | --- |
| `single_fact` | 5 | 能否从语义相关的单份资料中找到事实 |
| `metadata_filter` | 5 | 限定景点或知识类别后能否找到正确资料 |
| `multi_evidence` | 5 | 能否综合同一文档或不同文档中的多段证据 |
| `unanswerable` | 5 | 资料不足、超出范围或无法确认时能否拒答 |

## 字段说明

- `id`：测试问题编号，修改问题文本时保持不变；
- `scenario`：对应四种问答场景；
- `question`：输入系统的问题；
- `filters`：本轮期望使用的 Metadata 条件，没有条件时为 `null`；
- `answerable`：当前知识库是否有足够证据回答；
- `expected_answer`：仅根据本知识库可以得到的答案要点；
- `expected_doc_ids`：回答应依赖的文档；
- `expected_behavior`：可回答问题应依据资料回答，不可回答问题应说明资料不足并拒答。

现阶段先标注到文档级证据。实现 Chunking 后，再为可回答问题补充应命中的 `chunk_id`，不提前假设尚未产生的切分结果。

## 基础校验

```bash
uv run python -c "import yaml; data = yaml.safe_load(open('tests/question_bank.yaml')); assert len(data['cases']) == 20; print(len(data['cases']))"
```

命令应输出 `20`。

## 入库代码测试

```bash
uv run python -m unittest discover -s tests -p 'test_*.py' -v
```

测试覆盖 Catalog 加载与去重、内容与业务 Metadata 分离、未登记文件门禁、Markdown 结构化切分，以及无可选分类的纯文本长文档入库。

## 检索代码测试

`test_retrieval.py` 使用内存数据和假客户端，不访问 Embedding API 或真实 Qdrant。测试覆盖：

- BM25 词法命中、Metadata Filter、无词项重合和重复 ID 门禁；
- RRF 排名、融合得分、限制返回数量、去重和 Payload 一致性；
- Qdrant Payload 分页读取和缺少 Payload 的错误；
- HybridRetriever 共享客户端、候选深度、过滤条件透传和关闭行为。
