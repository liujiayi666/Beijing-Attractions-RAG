import re
from dataclasses import dataclass
from typing import Any

_CONTEXT_BLOCK_PATTERN = re.compile(
    r"(?ms)^\[(\d+)\]\n"
    r"标题：.*?\n"
    r"(?:章节：.*?\n)?"
    r"来源：.*?\n"
    r"(?:资料验证时间：.*?\n)?"
    r"内容：\n"
    r"(.*?)"
    r"(?=^\[\d+\]\n标题：|\Z)"
)


def _required_text(
    raw: dict[str, Any],
    key: str,
    *,
    case_id: str,
) -> str:
    value = raw.get(key)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{case_id} 缺少有效 {key}")

    return value.strip()


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    question: str
    response: str
    reference: str
    retrieved_contexts: tuple[str, ...]
    manual_review: dict[str, Any]


def parse_contexts(context_text: str) -> tuple[str, ...]:
    if not isinstance(context_text, str) or not context_text.strip():
        raise ValueError("Context 不能为空")

    matches = list(_CONTEXT_BLOCK_PATTERN.finditer(context_text))

    if not matches:
        raise ValueError("Context 中没有可解析的引用块")

    contexts: list[str] = []

    for expected_id, match in enumerate(matches, start=1):
        citation_id = int(match.group(1))

        if citation_id != expected_id:
            raise ValueError(
                f"Context 引用编号不连续：期望 {expected_id}，实际 {citation_id}"
            )

        content = match.group(2).strip()

        if not content:
            raise ValueError(f"Context [{citation_id}] 正文为空")

        contexts.append(content)

    return tuple(contexts)


def load_cases(
    report: dict[str, Any],
    *,
    case_ids: set[str] | None = None,
) -> list[EvaluationCase]:
    raw_cases = report.get("cases")

    if not isinstance(raw_cases, list):
        raise ValueError("评估报告缺少 cases 列表")

    cases: list[EvaluationCase] = []

    for raw in raw_cases:
        if not isinstance(raw, dict):
            raise ValueError("cases 中的元素必须是对象")

        if raw.get("error") is not None:
            continue

        if raw.get("answerable") is not True:
            continue

        case_id = str(raw.get("id", "")).strip()

        if not case_id:
            raise ValueError("评估样本缺少 id")

        if case_ids is not None and case_id not in case_ids:
            continue

        question = _required_text(raw, "question", case_id=case_id)
        answer = _required_text(raw, "answer", case_id=case_id)
        reference = _required_text(raw, "expected_answer", case_id=case_id)
        context_text = _required_text(raw, "context_text", case_id=case_id)

        manual_review = raw.get("manual_review")

        cases.append(
            EvaluationCase(
                id=case_id,
                question=question,
                response=answer,
                reference=reference,
                retrieved_contexts=parse_contexts(context_text),
                manual_review=(
                    dict(manual_review) if isinstance(manual_review, dict) else {}
                ),
            )
        )

    if case_ids is not None:
        missing = sorted(case_ids - {case.id for case in cases})

        if missing:
            raise ValueError(f"未找到指定题号：{', '.join(missing)}")

    if not cases:
        raise RuntimeError("没有符合条件的可回答评估样本")

    return cases
