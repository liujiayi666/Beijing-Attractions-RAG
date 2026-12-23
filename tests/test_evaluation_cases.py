from __future__ import annotations

import unittest

from rag.evaluation.cases import load_cases, parse_contexts


def make_context_text() -> str:
    return """[1]
标题：天坛概况
章节：建造时间
来源：https://example.test/one
资料验证时间：2026-12-18
内容：
天坛占地 273 公顷。

[2]
标题：天坛文化
章节：祭天与祈谷
来源：https://example.test/two
内容：
皇帝在这里举行祭天仪式。"""


def make_case(
    case_id: str,
    *,
    answerable: bool = True,
    error: object = None,
) -> dict:
    return {
        "id": case_id,
        "answerable": answerable,
        "error": error,
        "question": f"问题-{case_id}",
        "answer": f"回答-{case_id}",
        "expected_answer": f"参考答案-{case_id}",
        "context_text": make_context_text(),
        "manual_review": {
            "status": "reviewed",
            "answer_correct": True,
        },
    }


class ParseContextsTests(unittest.TestCase):
    def test_parses_ordered_context_blocks(self) -> None:
        contexts = parse_contexts(make_context_text())

        self.assertEqual(
            contexts,
            (
                "天坛占地 273 公顷。",
                "皇帝在这里举行祭天仪式。",
            ),
        )

    def test_rejects_discontinuous_citation_ids(self) -> None:
        text = make_context_text().replace("[2]", "[3]", 1)

        with self.assertRaisesRegex(ValueError, "不连续"):
            parse_contexts(text)

    def test_rejects_empty_context(self) -> None:
        with self.assertRaisesRegex(ValueError, "不能为空"):
            parse_contexts("")


class LoadCasesTests(unittest.TestCase):
    def test_loads_only_answerable_successful_cases(self) -> None:
        report = {
            "cases": [
                make_case("q01"),
                make_case("q02", answerable=False),
                make_case(
                    "q03",
                    error={"type": "RuntimeError", "message": "failed"},
                ),
            ]
        }

        cases = load_cases(report)

        self.assertEqual([case.id for case in cases], ["q01"])
        self.assertEqual(cases[0].response, "回答-q01")
        self.assertEqual(cases[0].reference, "参考答案-q01")
        self.assertEqual(cases[0].manual_review["status"], "reviewed")
        self.assertEqual(len(cases[0].retrieved_contexts), 2)

    def test_filters_requested_case_ids(self) -> None:
        report = {
            "cases": [
                make_case("q01"),
                make_case("q04"),
            ]
        }

        cases = load_cases(report, case_ids={"q04"})

        self.assertEqual([case.id for case in cases], ["q04"])

    def test_rejects_missing_requested_case_id(self) -> None:
        report = {"cases": [make_case("q01")]}

        with self.assertRaisesRegex(ValueError, "q99"):
            load_cases(report, case_ids={"q99"})

    def test_rejects_missing_answer(self) -> None:
        case = make_case("q01")
        case["answer"] = ""

        with self.assertRaisesRegex(ValueError, "answer"):
            load_cases({"cases": [case]})


if __name__ == "__main__":
    unittest.main()