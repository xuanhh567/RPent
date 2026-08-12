"""Pi Coding Agent planner backed by the RPent NDJSON bridge."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import queue
import shlex
import subprocess
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import yaml

from rpent.dashboard.events import (
    DashboardEventSink,
    TranscriptEvent,
    UsageEvent,
)
from rpent.dashboard.interaction import DashboardInteractionPort
from rpent.planner.base import PlannerResult
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("pi")

_THINKING_LEVELS = {"off", "minimal", "low", "medium", "high", "xhigh", "max"}


class PiPlanner:
    """Run one isolated Pi Coding Agent subprocess per RPent episode."""

    def __init__(
        self,
        *,
        output_dir: str | Path,
        config_path: str | Path,
        bridge_command: str | list[str],
        dashboard_events: DashboardEventSink,
        model: str | None = None,
        base_url: str | None = None,
        thinking_level: str | None = None,
        max_tokens: int | None = None,
        timeout_s: int | None = None,
    ) -> None:
        self._output_dir = Path(output_dir)
        self._config_path = Path(config_path).expanduser().resolve()
        self._config = _load_planner_config(self._config_path)
        self._provider = _required_str(self._config, "provider")
        self._model = _freeze_override("model", model, self._config)
        self._base_url = _freeze_override("base_url", base_url, self._config)
        self._thinking_level = _freeze_override(
            "thinking_level", thinking_level, self._config
        )
        if self._thinking_level not in _THINKING_LEVELS:
            raise ValueError(f"unsupported Pi thinking level: {self._thinking_level!r}")
        self._max_tokens = _freeze_int("max_tokens", max_tokens, self._config)
        self._timeout_s = _freeze_int("timeout_s", timeout_s, self._config)
        self._context_window = int(self._config.get("context_window", 128_000))
        if self._context_window <= 0:
            raise ValueError("planner.context_window must be positive")
        self._faux_responses = _optional_faux_responses(self._config)
        if self._faux_responses is not None and self._provider != "faux":
            raise ValueError("planner.faux_responses is only valid for provider 'faux'")
        self._no_images = bool(self._config.get("no_images", False))
        self._bridge_command = bridge_command
        self._dashboard_events = dashboard_events

    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
    ) -> PlannerResult:
        """Run Pi until it calls RPent's finish tool or reaches a limit."""
        if input_queue is not None:
            raise ValueError("Pi planner does not support terminal steering")
        frozen_max_turns = _required_positive_int(self._config, "max_turns")
        if max_turns != frozen_max_turns:
            raise ValueError(
                "Pi max_turns differs from the frozen config: "
                f"CLI={max_turns!r}, config={frozen_max_turns!r}"
            )

        try:
            from rpent_pi_agent import PiBridgeClient, PiBridgeError
        except ImportError as exc:
            raise RuntimeError(
                "rpent-pi-agent is not installed; install the EXP-003 bridge "
                "package before using --planner pi"
            ) from exc

        if dashboard_interaction is not None:
            dashboard_interaction.set_planner_activity(
                "busy",
                accepting_input=False,
            )

        logger.info(
            "invoking Pi model %s via %s (thinking=%s, timeout=%ds)",
            self._model,
            self._provider,
            self._thinking_level,
            self._timeout_s,
        )
        started = time.time()
        tools = toolkit.get_tools_spec()
        invocation_hashes = {
            "system_prompt_sha256": _sha256_text(system_prompt),
            "user_message_sha256": _sha256_text(user_message),
            "tool_schema_sha256": _sha256_json(tools),
        }
        client = PiBridgeClient(
            command=self._bridge_command,
            output_dir=self._output_dir,
            timeout_s=self._timeout_s,
        )
        try:
            terminal = client.run(
                system_prompt=system_prompt,
                user_message=user_message,
                tools=tools,
                provider=self._provider,
                model=self._model,
                base_url=self._base_url,
                thinking_level=self._thinking_level,
                max_tokens=self._max_tokens,
                max_turns=max_turns,
                context_window=self._context_window,
                faux_responses=self._faux_responses,
                no_images=self._no_images,
                execute_tool=toolkit.execute_tool,
                cancel_active_and_wait=toolkit.cancel_active_and_wait,
            )
        except PiBridgeError as exc:
            elapsed = round(time.time() - started, 1)
            stats = {
                "backend": "pi_coding_agent",
                "provider": self._provider,
                "model": self._model,
                "thinking_level": self._thinking_level,
                "elapsed_s": elapsed,
                "config_path": str(self._config_path),
                **invocation_hashes,
            }
            stats["run_manifest_path"] = str(
                self._write_run_manifest(stats=stats, error=str(exc))
            )
            return PlannerResult(
                stats=stats,
                error=str(exc),
            )
        finally:
            if dashboard_interaction is not None:
                dashboard_interaction.seal_interaction()

        stats = dict(terminal.get("stats") or {})
        stats.update(
            {
                "backend": "pi_coding_agent",
                "provider": self._provider,
                "model": self._model,
                "base_url": self._base_url,
                "thinking_level": self._thinking_level,
                "context_window": self._context_window,
                "elapsed_s": round(time.time() - started, 1),
                "config_path": str(self._config_path),
                **invocation_hashes,
            }
        )
        stats["run_manifest_path"] = str(
            self._write_run_manifest(
                stats=stats,
                error=terminal.get("error"),
            )
        )
        messages = terminal.get("messages")
        if not isinstance(messages, list):
            messages = []
        self._emit_dashboard(messages, stats)
        return PlannerResult(
            finish_result=terminal.get("finish_result"),
            messages=messages,
            stats=stats,
            error=terminal.get("error"),
        )

    def _emit_dashboard(
        self,
        messages: list[dict[str, Any]],
        stats: dict[str, Any],
    ) -> None:
        for message in messages:
            if message.get("role") != "assistant":
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    self._dashboard_events.emit(
                        TranscriptEvent(
                            {"type": "text", "text": str(block.get("text", ""))}
                        )
                    )
        self._dashboard_events.emit(
            UsageEvent(
                inp=int(stats.get("total_input_tokens") or 0),
                out=int(stats.get("total_output_tokens") or 0),
                tool_calls=int(stats.get("tool_calls") or 0),
            )
        )

    def _write_run_manifest(
        self,
        *,
        stats: dict[str, Any],
        error: Any,
    ) -> Path:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        path = self._output_dir / "pi_run_manifest.json"
        manifest = {
            "schema_version": 1,
            "planner": {
                "backend": "pi",
                "provider": self._provider,
                "model": self._model,
                "base_url": self._base_url,
                "thinking_level": self._thinking_level,
                "max_tokens": self._max_tokens,
                "max_turns": _required_positive_int(self._config, "max_turns"),
                "timeout_s": self._timeout_s,
                "context_window": self._context_window,
            },
            "config": {
                "path": str(self._config_path),
                "sha256": _sha256_file(self._config_path),
            },
            "invocation": {
                "system_prompt_sha256": stats.get("system_prompt_sha256"),
                "user_message_sha256": stats.get("user_message_sha256"),
                "tool_schema_sha256": stats.get("tool_schema_sha256"),
            },
            "runtime": {
                "python": platform.python_version(),
                "node": stats.get("node_version"),
                "pi_coding_agent": stats.get("pi_coding_agent_version"),
                "bridge_runtime": stats.get("bridge_runtime_version"),
                "rpent_pi_agent": _package_version("rpent-pi-agent"),
                "rpent_commit": _git_commit(Path(__file__).resolve().parents[2]),
                "bridge_command": (
                    shlex.join(self._bridge_command)
                    if isinstance(self._bridge_command, list)
                    else self._bridge_command
                ),
            },
            "result": {
                "termination_reason": stats.get("termination_reason"),
                "error": str(error) if error else None,
            },
        }
        path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return path


def _load_planner_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Pi config does not exist: {path}")
    with path.open(encoding="utf-8") as config_file:
        document = yaml.safe_load(config_file)
    if not isinstance(document, dict):
        raise ValueError("Pi config root must be a mapping")
    planner = document.get("planner")
    if not isinstance(planner, dict):
        raise ValueError("Pi config must contain a planner mapping")
    if planner.get("backend") != "pi":
        raise ValueError("Pi config planner.backend must be 'pi'")
    return planner


def _required_str(config: dict[str, Any], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"planner.{key} must be a non-empty string")
    return value


def _freeze_override(
    key: str,
    override: str | None,
    config: dict[str, Any],
) -> str:
    frozen = _required_str(config, key)
    if override is not None and override != frozen:
        raise ValueError(
            f"Pi {key} differs from the frozen config: "
            f"CLI={override!r}, config={frozen!r}"
        )
    return frozen


def _required_positive_int(config: dict[str, Any], key: str) -> int:
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"planner.{key} must be a positive integer")
    return value


def _freeze_int(
    key: str,
    override: int | None,
    config: dict[str, Any],
) -> int:
    frozen = _required_positive_int(config, key)
    if override is not None and override != frozen:
        raise ValueError(
            f"Pi {key} differs from the frozen config: "
            f"CLI={override!r}, config={frozen!r}"
        )
    return frozen


def _optional_faux_responses(
    config: dict[str, Any],
) -> list[dict[str, Any]] | None:
    value = config.get("faux_responses")
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(response, dict) for response in value
    ):
        raise ValueError("planner.faux_responses must be a list of mappings")
    return value


def default_bridge_command() -> str | None:
    """Return the bridge command configured for this host, if any."""
    return os.environ.get("RPENT_PI_BRIDGE_COMMAND")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _git_commit(root: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
