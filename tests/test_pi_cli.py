from __future__ import annotations

import unittest
from argparse import Namespace

from rpent.cli.main import _build_argparser
from rpent.dashboard.launcher import apply_to_args, defaults_from_args


class PiCliTest(unittest.TestCase):
    def test_parser_accepts_pi_flags(self) -> None:
        args = _build_argparser().parse_args(
            [
                "--env",
                "libero",
                "--planner",
                "pi",
                "--model",
                "qwen/qwen3.5-plus",
                "--base-url",
                "https://api.ppio.com/openai/v1",
                "--max-turns",
                "50",
                "--max-tokens",
                "8192",
                "--planner-timeout-s",
                "1200",
                "--pi-config",
                "/tmp/config.yaml",
                "--pi-thinking-level",
                "off",
                "--pi-bridge-command",
                "node /tmp/dist/src/main.js",
            ]
        )

        self.assertEqual(args.planner, "pi")
        self.assertEqual(args.pi_config, "/tmp/config.yaml")
        self.assertEqual(args.pi_thinking_level, "off")
        self.assertEqual(
            args.pi_bridge_command,
            "node /tmp/dist/src/main.js",
        )

    def test_dashboard_launcher_round_trips_pi_fields(self) -> None:
        args = Namespace(
            planner="pi",
            model="qwen/qwen3.5-plus",
            cuda_device="0",
            max_turns=50,
            max_episode_steps=10000,
            planner_timeout_s=1200,
            claude_code_max_budget_usd=None,
            pi_config="/tmp/config.yaml",
            pi_thinking_level="off",
            pi_bridge_command="node /tmp/dist/src/main.js",
            no_images=False,
        )
        defaults = defaults_from_args(args)
        target = Namespace(claude_code_max_budget_usd=None)

        apply_to_args(target, defaults)

        self.assertEqual(target.planner, "pi")
        self.assertEqual(target.pi_config, "/tmp/config.yaml")
        self.assertEqual(target.pi_thinking_level, "off")
        self.assertEqual(
            target.pi_bridge_command,
            "node /tmp/dist/src/main.js",
        )


if __name__ == "__main__":
    unittest.main()
