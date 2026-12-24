from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from typing import Literal

from langx_app.chain import create_rag_chain
from langx_app.config import LangxRagSettings
from langx_app.graph import create_rag_graph

RunMode = Literal["chain", "graph"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langx-app",
        description="使用 LangChain LCEL 或 LangGraph 回答北京景点问题。",
    )
    parser.add_argument("question", help="要查询的自然语言问题")
    parser.add_argument(
        "--mode",
        choices=("chain", "graph"),
        default="chain",
        help="执行入口：chain 使用 LCEL，graph 使用 LangGraph（默认 chain）",
    )
    return parser


def run_chain(question: str, settings: LangxRagSettings) -> str:
    vector_store, chain = create_rag_chain(settings)

    try:
        answer = chain.invoke(question)
        return str(answer)
    finally:
        vector_store.client.close()


def run_graph(question: str, settings: LangxRagSettings) -> str:
    vector_store, graph = create_rag_graph(settings)

    try:
        result = graph.invoke({"question": question})
        if not isinstance(result, Mapping) or not isinstance(
            result.get("answer"), str
        ):
            raise RuntimeError("LangGraph 没有返回有效 answer")
        return result["answer"]
    finally:
        vector_store.client.close()


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    settings = LangxRagSettings()

    if args.mode == "chain":
        answer = run_chain(args.question, settings)
    else:
        answer = run_graph(args.question, settings)

    print(answer)


if __name__ == "__main__":
    main()
