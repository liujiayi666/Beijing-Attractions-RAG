from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from langx_app.cli import build_parser, main


class CliTests(unittest.TestCase):
    def test_parser_accepts_chain_and_graph_modes(self) -> None:
        parser = build_parser()

        chain_args = parser.parse_args(["天坛开放时间？"])
        graph_args = parser.parse_args(["天坛开放时间？", "--mode", "graph"])

        self.assertEqual(chain_args.mode, "chain")
        self.assertEqual(graph_args.mode, "graph")
        self.assertEqual(graph_args.question, "天坛开放时间？")

    @patch("langx_app.cli.run_graph", return_value="图回答 [1]")
    @patch("langx_app.cli.run_chain")
    @patch("langx_app.cli.LangxRagSettings")
    def test_main_dispatches_graph_mode(
        self,
        settings_class,
        run_chain,
        run_graph,
    ) -> None:
        output = io.StringIO()

        with redirect_stdout(output):
            main(["天坛占地多少公顷？", "--mode", "graph"])

        settings = settings_class.return_value
        run_graph.assert_called_once_with("天坛占地多少公顷？", settings)
        run_chain.assert_not_called()
        self.assertEqual(output.getvalue(), "图回答 [1]\n")


if __name__ == "__main__":
    unittest.main()
