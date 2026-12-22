from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from rag.generation.generator import ChatModel
from rag.retrieval.query_rewrite import QueryPlanningError

QUERY_PLANNING_PROMPT = """你是检索查询规划器，不负责回答用户问题。

根据用户问题，生成 0 至 2 条适合知识库检索的独立中文查询。

只有在以下情况下才改写：
1. 一个问题需要比较或综合多个对象，可以拆成分别针对每个对象的子查询；
2. 问题中存在只有结合原问题才有意义的省略或指代，需要补全；
3. 原始表达过于口语化，可以改写成更明确的检索表达。

必须遵守：
- 不允许改变原问题意图；
- 必须保留所有明确出现的对象、时间、数字、类别、否定和限制条件；
- 不得添加原问题没有的实体、事实或答案结论；
- 每条子查询必须能脱离其他子查询单独理解；
- 不要重复原问题；
- 如果原问题已经清晰且只有一个检索目标，返回空列表；
- 只输出 JSON，不要使用 Markdown 代码块，不要解释。

输出格式：
{"queries": ["查询1", "查询2"]}

没有改写时输出：
{"queries": []}
"""


class ChatQueryPlanner:
    def __init__(
        self,
        chat_model: ChatModel,
        *,
        max_queries: int = 2,
    ) -> None:
        if max_queries < 0:
            raise ValueError("max_queries 不能小于 0")

        self._chat_model = chat_model
        self._max_queries = max_queries

    def plan(self, question: str) -> tuple[str, ...]:
        if not question.strip():
            raise ValueError("问题不能为空")

        if self._max_queries == 0:
            return ()

        try:
            response = self._chat_model.invoke(
                [
                    SystemMessage(content=QUERY_PLANNING_PROMPT),
                    HumanMessage(content=f"用户问题：\n{question.strip()}"),
                ]
            )
        except Exception as error:
            raise QueryPlanningError("查询规划模型调用失败") from error

        text = self._message_text(response)
        payload = self._parse_json(text)

        raw_queries = payload.get("queries")

        if not isinstance(raw_queries, list):
            raise QueryPlanningError("查询计划缺少 queries 列表")

        if not all(isinstance(item, str) for item in raw_queries):
            raise QueryPlanningError("查询计划中的查询必须是字符串")

        queries: dict[str, None] = {}
        original = question.strip()

        for raw_query in raw_queries:
            query = raw_query.strip()
            if not query or query == original:
                continue
            queries[query] = None

        if len(queries) > self._max_queries:
            raise QueryPlanningError(
                f"改写查询数量过多：最多 {self._max_queries} 条，实际 {len(queries)} 条"
            )

        return tuple(queries)

    @staticmethod
    def _message_text(response: AIMessage) -> str:
        content = response.content

        if isinstance(content, str):
            text = content.strip()

        elif isinstance(content, list):
            parts: list[str] = []

            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    block_text = block.get("text")
                    if isinstance(block_text, str):
                        parts.append(block_text)

            text = "\n".join(parts).strip()

        else:
            raise QueryPlanningError("查询规划模型返回了无法识别的内容")

        if not text:
            raise QueryPlanningError("查询规划模型返回了空结果")

        return text

    @staticmethod
    def _parse_json(text: str) -> dict:
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2 and lines[-1].strip() == "```":
                text = "\n".join(lines[1:-1]).strip()

        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise QueryPlanningError("查询规划模型没有返回有效 JSON") from error

        if not isinstance(payload, dict):
            raise QueryPlanningError("查询计划根节点必须是 JSON 对象")

        return payload
