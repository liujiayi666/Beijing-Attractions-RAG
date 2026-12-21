from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from rag.config import RagSettings
from rag.generation.context import format_references
from rag.pipeline import RagPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beijing-attractions-rag",
        description="北京景点知识库 RAG 命令行问答",
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="要询问的问题；省略时进入手动输入",
    )
    parser.add_argument(
        "--attraction",
        help="按景点过滤，例如 forbidden_city",
    )
    parser.add_argument(
        "--category",
        help="按类别过滤，例如 visiting",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help="返回的候选证据数量，默认使用配置中的值",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="同时显示交给模型的证据上下文",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.top_k is not None and args.top_k <= 0:
        parser.error("--top-k 必须大于 0")

    question = args.question

    if question is None:
        try:
            question = input("问题：")
        except EOFError:
            parser.error("没有提供问题")
    question = question.strip()
    if not question:
        parser.error("问题不能为空")

    settings = RagSettings()

    with RagPipeline(settings) as pipeline:
        response = pipeline.ask(
            question,
            top_k=args.top_k,
            attraction=args.attraction,
            category=args.category,
        )

    if args.show_context:
        print("Context：")
        print(response.context_text)
        print("=" * 60)

    print("回答：")
    print(response.answer)

    if response.references:
        print("\n参考资料：")
        print(format_references(response.references))

    if response.invalid_citation_ids:
        print(
            "\n警告：回答包含无效引用编号："
            + ", ".join(map(str, response.invalid_citation_ids)),
            file=sys.stderr,
        )

    return 0
