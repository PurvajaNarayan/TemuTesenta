"""Provider that shells out to the local Claude Code CLI in headless mode.

Uses the user's logged-in Claude plan. It never uses ``ANTHROPIC_API_KEY``: the key
is removed from the subprocess environment so a stray key can't bill the API.

Safety: the CLI runs with no tools (``--tools ""``), a single turn, no MCP servers,
no settings files, no session persistence, and inside an empty temporary working
directory, so it can't read or edit project files.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import tempfile
from typing import Any

from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from temutesenta.llm.base import LLMProvider, json_instructions
from temutesenta.llm.errors import LLMAuthError, LLMLimitError, LLMTransientError

log = logging.getLogger(__name__)

#: Short instruction passed as the -p argument; the real content goes through stdin.
PROMPT_DIRECTIVE = (
    "Follow the system instructions exactly. The full input is provided on stdin. "
    "Answer in a single response."
)

#: Environment variables removed from the subprocess.
STRIPPED_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE")

_LIMIT_PATTERNS = re.compile(
    r"usage limit|limit reached|rate.?limit|quota|too many requests|\b429\b|"
    r"credit balance|out of (extra )?usage|limit will reset|resets at|hit your (usage )?limit|resets? \d",
    re.IGNORECASE,
)
_AUTH_PATTERNS = re.compile(
    r"not logged in|please run /login|/login|invalid api key|authentication|"
    r"unauthori[sz]ed|\b401\b|\b403\b|oauth token|expired token|credential",
    re.IGNORECASE,
)

_semaphores: dict[int, asyncio.Semaphore] = {}


def _semaphore(limit: int) -> asyncio.Semaphore:
    """One global semaphore per event loop, shared by all ClaudeCodeProvider instances."""
    loop_id = id(asyncio.get_running_loop())
    if loop_id not in _semaphores:
        _semaphores[loop_id] = asyncio.Semaphore(limit)
    return _semaphores[loop_id]


def classify_failure(text: str, api_status: int | None = None) -> Exception:
    """Map CLI error output to the right exception type."""
    if api_status in (401, 403) or _AUTH_PATTERNS.search(text):
        return LLMAuthError(f"Claude Code auth problem: {text.strip()[:300]}")
    if api_status == 429 or _LIMIT_PATTERNS.search(text):
        return LLMLimitError(f"Claude usage limit reached: {text.strip()[:300]}")
    return LLMTransientError(f"Claude Code CLI failed: {text.strip()[:300]}")


class ClaudeCodeProvider(LLMProvider):
    """Calls ``claude -p ... --output-format json`` and returns the ``result`` field."""

    name = "claude_code"

    def __init__(
        self,
        model: str,
        cli_path: str = "claude",
        timeout_s: float = 180.0,
        max_retries: int = 2,
        max_concurrency: int = 1,
        backoff_s: float = 2.0,
    ) -> None:
        super().__init__(model)
        self.cli_path = cli_path
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.max_concurrency = max(1, min(2, max_concurrency))
        self.backoff_s = backoff_s

    def build_command(self, system: str) -> list[str]:
        """Return the argv for one headless, tool-less, single-turn call."""
        return [
            self.cli_path,
            "-p",
            PROMPT_DIRECTIVE,
            "--model",
            self.model,
            "--output-format",
            "json",
            "--tools",
            "",
            "--max-turns",
            "1",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--setting-sources",
            "",
            "--system-prompt",
            system,
        ]

    @staticmethod
    def subprocess_env() -> dict[str, str]:
        """Copy of the environment without API-billing credentials."""
        env = dict(os.environ)
        for key in STRIPPED_ENV:
            env.pop(key, None)
        return env

    async def complete(
        self, task: str, system: str, user: str, json_schema: dict[str, Any] | None
    ) -> str:
        full_system = system + (json_instructions(json_schema) if json_schema else "")
        retrying = AsyncRetrying(
            retry=retry_if_exception_type(LLMTransientError),
            stop=stop_after_attempt(self.max_retries + 1),
            wait=wait_exponential(multiplier=self.backoff_s, min=self.backoff_s, max=30),
            reraise=True,
        )
        async with _semaphore(self.max_concurrency):
            async for attempt in retrying:
                with attempt:
                    return await self._run_once(full_system, user)
        raise LLMTransientError("unreachable")  # pragma: no cover

    async def _run_once(self, system: str, user: str) -> str:
        """Run the CLI once and parse its JSON envelope."""
        with tempfile.TemporaryDirectory(prefix="temutesenta-llm-") as workdir:
            try:
                proc = await asyncio.create_subprocess_exec(
                    *self.build_command(system),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=workdir,
                    env=self.subprocess_env(),
                )
            except FileNotFoundError as e:
                raise LLMAuthError(
                    f"Claude Code CLI not found at '{self.cli_path}'. Install it and run `claude`."
                ) from e
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(user.encode("utf-8")), timeout=self.timeout_s
                )
            except TimeoutError as e:
                proc.kill()
                await proc.wait()
                raise LLMTransientError(f"Claude Code timed out after {self.timeout_s}s") from e

        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        stderr = stderr_b.decode("utf-8", errors="replace").strip()
        return self.parse_output(stdout, stderr, proc.returncode or 0)

    @staticmethod
    def parse_output(stdout: str, stderr: str, returncode: int) -> str:
        """Extract ``result`` from the CLI's JSON output or raise a typed error."""
        try:
            envelope = json.loads(stdout) if stdout else None
        except json.JSONDecodeError:
            envelope = None

        if not isinstance(envelope, dict):
            raise classify_failure(f"exit={returncode} {stderr} {stdout}")

        is_error = bool(envelope.get("is_error")) or envelope.get("subtype") not in (
            None,
            "success",
        )
        result = envelope.get("result")
        if is_error or returncode != 0 or not isinstance(result, str):
            status = envelope.get("api_error_status")
            detail = f"{envelope.get('subtype')} {result or ''} {stderr}"
            raise classify_failure(detail, status if isinstance(status, int) else None)
        return result
