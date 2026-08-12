from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.base import build_planner
from rpent.planner.pi_agent import PiPlanner
from rpent.tools.toolkit import ToolResult


class _Toolkit:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def get_tools_spec(self) -> list[dict]:
        return [
            {
                "name": "finish",
                "description": "finish",
                "input_schema": {
                    "type": "object",
                    "properties": {"status": {"type": "string"}},
                    "required": ["status"],
                },
            }
        ]

    def execute_tool(self, name: str, arguments: dict) -> ToolResult:
        self.calls.append((name, arguments))
        return ToolResult(
            name=name,
            result={"_finish": True, "status": arguments["status"]},
        )

    def cancel_active_and_wait(self) -> None:
        return None


def _write_config(root: Path, *, faux_responses: bool = False) -> Path:
    path = root / "config.yaml"
    scripted = (
        "  faux_responses:\n"
        "    - tool_call:\n"
        "        id: call-1\n"
        "        name: finish\n"
        "        arguments:\n"
        "          status: success"
        if faux_responses
        else ""
    )
    path.write_text(
        textwrap.dedent(
            """
            planner:
              backend: pi
              provider: faux
              model: scripted
              base_url: http://unused.invalid/v1
              thinking_level: "off"
              max_tokens: 128
              max_turns: 2
              timeout_s: 5
              context_window: 4096
            """
        ).strip()
        + ("\n" + scripted if scripted else "")
        + "\n",
        encoding="utf-8",
    )
    return path


class PiPlannerTest(unittest.TestCase):
    def test_build_planner_requires_bridge_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _write_config(Path(tmp))
            with self.assertRaisesRegex(ValueError, "pi-bridge-command"):
                build_planner(
                    "pi",
                    output_dir=tmp,
                    recipe_tag="test",
                    env_name="libero",
                    pi_config=config,
                    dashboard_events=NullDashboardEventSink(),
                    max_tokens=128,
                )

    def test_rejects_model_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _write_config(Path(tmp))
            with self.assertRaisesRegex(ValueError, "frozen config"):
                PiPlanner(
                    output_dir=tmp,
                    config_path=config,
                    bridge_command=["unused"],
                    dashboard_events=NullDashboardEventSink(),
                    model="different-model",
                    max_tokens=128,
                )

    def test_solve_dispatches_tool_and_returns_finish(self) -> None:
        bridge_source = """
            import json
            import sys

            start = json.loads(sys.stdin.readline())
            assert start["context_window"] == 4096
            print(json.dumps({
                "type": "ready",
                "protocol_version": 1,
                "active_tools": ["finish"],
            }), flush=True)
            print(json.dumps({
                "type": "tool_call",
                "id": "call-1",
                "name": "finish",
                "arguments": {"status": "success"},
            }), flush=True)
            tool_result = json.loads(sys.stdin.readline())
            print(json.dumps({
                "type": "result",
                "finish_result": tool_result["finish_result"],
                "messages": [],
                "stats": {"turns_used": 1, "tool_calls": 1},
                "error": None,
            }), flush=True)
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            planner = PiPlanner(
                output_dir=root / "run",
                config_path=_write_config(root),
                bridge_command=[
                    sys.executable,
                    "-u",
                    "-c",
                    textwrap.dedent(bridge_source),
                ],
                dashboard_events=NullDashboardEventSink(),
                max_tokens=128,
            )
            toolkit = _Toolkit()
            result = planner.solve(
                system_prompt="system",
                user_message="user",
                toolkit=toolkit,  # type: ignore[arg-type]
                max_turns=2,
            )

            self.assertEqual(
                toolkit.calls,
                [("finish", {"status": "success"})],
            )
            self.assertEqual(result.finish_result["status"], "success")
            self.assertIsNone(result.error)
            self.assertEqual(result.stats["context_window"], 4096)
            self.assertEqual(len(result.stats["system_prompt_sha256"]), 64)
            self.assertEqual(len(result.stats["user_message_sha256"]), 64)
            self.assertEqual(len(result.stats["tool_schema_sha256"]), 64)
            self.assertTrue(Path(result.stats["run_manifest_path"]).is_file())
            manifest = Path(result.stats["run_manifest_path"]).read_text(
                encoding="utf-8"
            )
            self.assertIn('"system_prompt_sha256"', manifest)
            self.assertIn('"user_message_sha256"', manifest)
            self.assertIn('"tool_schema_sha256"', manifest)

    @unittest.skipUnless(
        os.environ.get("RPENT_PI_NODE_BRIDGE"),
        "set RPENT_PI_NODE_BRIDGE to run the real Node/Pi bridge test",
    )
    def test_real_node_pi_bridge_with_faux_provider(self) -> None:
        bridge = Path(os.environ["RPENT_PI_NODE_BRIDGE"]).resolve()
        self.assertTrue(bridge.is_file(), bridge)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            planner = PiPlanner(
                output_dir=root / "run",
                config_path=_write_config(root, faux_responses=True),
                bridge_command=["node", str(bridge)],
                dashboard_events=NullDashboardEventSink(),
                max_tokens=128,
            )
            toolkit = _Toolkit()
            result = planner.solve(
                system_prompt="Call finish.",
                user_message="Finish successfully.",
                toolkit=toolkit,  # type: ignore[arg-type]
                max_turns=2,
            )

            self.assertEqual(
                toolkit.calls,
                [("finish", {"status": "success"})],
            )
            self.assertEqual(result.finish_result["status"], "success")
            self.assertIsNone(result.error)
            self.assertEqual(result.stats["termination_reason"], "finish")
            self.assertTrue(Path(result.stats["bridge_stream_path"]).is_file())
            manifest = Path(result.stats["run_manifest_path"]).read_text(
                encoding="utf-8"
            )
            self.assertIn('"model": "scripted"', manifest)
            self.assertIn('"thinking_level": "off"', manifest)
            self.assertIn('"tool_schema_sha256"', manifest)


if __name__ == "__main__":
    unittest.main()
