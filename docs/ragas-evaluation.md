# Ragas 离线评估

> 实验日期：2026-12-23
>
> 对应分支：`learn/rag-evaluation-ragas`
>
> 当前状态：完成基础指标、标准 Experiment 接入与双评委敏感性实验

## Ragas 在项目中的位置

Ragas 只用于离线评估，不进入在线问答链路：

```text
scripts/evaluate_rag.py
→ rag_*.json
→ rag.evaluation.cases
→ EvaluationCase
→ scripts/evaluate_ragas.py
→ Ragas Dataset + @experiment
→ ragas_*.json + 本地 CSV
```

在线入口 `src/main.py` 不依赖 Ragas。Ragas 作为可选依赖锁定：

```toml
[project.optional-dependencies]
evaluation = ["ragas==0.4.4"]
```

## 四个指标

| 指标 | 输入 | 衡量内容 | 局限 |
| --- | --- | --- | --- |
| Faithfulness | 问题、回答、Context | 回答陈述是否得到 Context 支持 | 不检查引用编号是否放对位置 |
| Answer Relevancy | 问题、回答 | 回答是否切题 | 不判断答案事实是否正确 |
| Context Precision | 问题、参考答案、Context | 相关 Context 是否靠前、无关 Context 是否过多 | 依赖评委 LLM 判断 |
| Context Recall | 问题、参考答案、Context | Context 是否覆盖参考答案所需信息 | 依赖评委 LLM 判断 |

每题数据映射为：

```text
user_input          = question
response            = answer
retrieved_contexts  = 解析后的全部 Context 正文
reference           = expected_answer
```

只评估 `answerable=true` 的问题。`q16`—`q20` 的拒答正确性继续由人工评审字段判断，
不混入这四个偏事实问答的 Ragas 指标。

## 固定配置

| 项目 | 初始固定值 |
| --- | --- |
| Ragas | `0.4.4` |
| 评委 LLM | `deepseek-ai/DeepSeek-V4-Flash` |
| 评委 Embedding | `Qwen/Qwen3-VL-Embedding-8B` |
| `strictness` | `3` |
| 评委温度 | `0.0` |
| 最大并发 | `3` |

评委 LLM 可以通过 `RAGAS_JUDGE_MODEL` 独立覆盖。初始设置与被测生成模型相同，
便于先验证接口；它存在自我偏好风险，因此另做了一次独立评委敏感性实验。

## 手工三样本验证

先使用同一道事实题验证指标含义：

| 样本 | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
| --- | ---: | ---: | ---: | ---: |
| 正确回答 + 正确 Context | 1.000 | 0.757 | 1.000 | 1.000 |
| 错误回答 + 正确 Context | 0.000 | 0.914 | 1.000 | 1.000 |
| 正确回答 + 错误 Context | 0.000 | 0.757 | 0.000 | 0.000 |

这组实验说明：

- 回答切题不代表回答正确；
- 回答包含正确事实，如果没有被 Context 支持，Faithfulness 仍会下降；
- Context Precision/Recall 主要受检索材料影响，不受回答文本影响。

## 标准 Experiment 接入

正式脚本使用 Ragas 0.4.4 推荐的现代接口：

```text
ragas.Dataset
→ @experiment()
→ experiment.arun()
→ 自动保存 Dataset 与 Experiment CSV
```

逐行评分时调用 `ragas.metrics.collections`：

```text
Faithfulness
AnswerRelevancy
ContextPrecisionWithReference
ContextRecall
```

共享 `asyncio.Semaphore` 限制实际模型并发，避免 `@experiment` 同时启动全部样本导致
接口限流。结果按原始 `case_index` 排序后写入项目统一的 JSON 报告。

每次实验保存三类产物：

```text
.qdrant/ragas/datasets/ragas_input_<时间>.csv
.qdrant/ragas/experiments/ragas_eval_<run_id>_<时间>.csv
.qdrant/evaluations/ragas_<run_id>_<时间>.json
```

## 完整 15 题结果

原始回答来自同一份 `rag_20261223T020848Z-c92ba183.json`，15 条样本全部有效。

| 评委模型 | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek-V4-Flash | 0.923 | 0.786 | 0.867 | 0.944 |
| Qwen3-30B-A3B-Instruct-2507 | 0.938 | 0.828 | 0.860 | 1.000 |

原始报告中的 `evaluation_config` 和 `ragas_experiment` 保存了评委模型、Embedding、
strictness、温度、并发以及 Dataset/Experiment 名称。

## 评委敏感性结论

均值相近不代表逐题一致：

- `q14` 人工发现引用不能支持“皇帝居住和行使权力”，DeepSeek 的 Context Recall
  为 `0.5`，Qwen 为 `1.0`；Qwen 漏掉了该缺证问题。
- `q05` 的 Answer Relevancy 在 Qwen 下为 `0.0`，但回答明显切题，属于需要复核的
  异常评分。
- `q15` 在 Qwen 下的 Faithfulness 为 `0.571`、Context Precision 为 `0.25`，
  与 DeepSeek 的 `1.0 / 0.917` 差异明显。
- `q03` 在 DeepSeek 下的 Faithfulness 为 `0.5`，Qwen 为 `1.0`，后者更符合人工结论。

LLM 评委之间的差异来自陈述拆分、支持性判断口径、结构化输出和模型波动，不是可以
用固定偏移校正的误差。不同评委模型的分数不能混在同一列直接比较。

## 使用原则

1. 比较不同 RAG 方案时，固定同一评委模型和全部评估配置。
2. Ragas 适合发现异常和批量回归，不替代人工评审。
3. 对低分、异常零分、重要高分题逐题复核。
4. `Faithfulness` 不检查引用编号，引用正确性仍需人工或确定性规则。
5. 不可回答问题继续单独评审拒答，不强行计算这四项指标。
6. 关键结论使用多评委或多次运行，并记录一致项与分歧项。

原始报告与 Ragas CSV 位于本地忽略目录，不纳入版本控制。
