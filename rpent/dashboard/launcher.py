"""Small adapter between the dashboard launch form and CLI args."""

from __future__ import annotations

from typing import Any


def defaults_from_args(args: Any) -> dict[str, Any]:
    """Build form defaults for the selected planner."""
    return {
        "planner": args.planner,
        "model": args.model,
        "cuda-device": args.cuda_device,
        "max-turns": args.max_turns,
        "max-episode-steps": args.max_episode_steps,
        "planner-timeout-s": args.planner_timeout_s,
        "claude-code-max-budget-usd": args.claude_code_max_budget_usd,
        "pi-config": args.pi_config,
        "pi-thinking-level": args.pi_thinking_level,
        "pi-bridge-command": args.pi_bridge_command,
        "no-images": args.no_images,
    }


def apply_to_args(args: Any, payload: dict[str, Any]) -> None:
    """Apply values submitted by the Dashboard launch form."""
    args.planner = payload["planner"]
    args.model = payload.get("model") or None
    args.cuda_device = payload.get("cuda-device") or None
    args.max_turns = int(payload["max-turns"])
    args.max_episode_steps = int(payload["max-episode-steps"])
    timeout = payload.get("planner-timeout-s")
    args.planner_timeout_s = None if timeout in ("", None) else int(timeout)
    args.no_images = bool(payload.get("no-images", False))
    args.pi_config = payload.get("pi-config") or None
    args.pi_thinking_level = payload.get("pi-thinking-level") or None
    args.pi_bridge_command = payload.get("pi-bridge-command") or None
    if args.planner == "claude_code":
        budget = payload.get("claude-code-max-budget-usd")
        args.claude_code_max_budget_usd = (
            None if budget in ("", None) else float(budget)
        )
