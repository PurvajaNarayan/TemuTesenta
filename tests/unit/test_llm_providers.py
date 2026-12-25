"""ClaudeCodeProvider and AnthropicAPIProvider tests (no real model calls)."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import anthropic
import httpx
import pytest

from temutesenta.llm.anthropic_api import AnthropicAPIProvider, BatchItem
from temutesenta.llm.claude_code import ClaudeCodeProvider
from temutesenta.llm.errors import (
    LLMAuthError,
    LLMConfigError,
    LLMLimitError,
    LLMTransientError,
)

# ---------------- ClaudeCodeProvider ----------------


def test_command_is_text_only_single_turn():
    cmd = ClaudeCodeProvider("haiku").build_command("SYS")
    assert cmd[:2] == ["claude", "-p"]
    joined = " ".join(cmd)
    assert "--model haiku" in joined
    assert "--output-format json" in joined
    assert cmd[cmd.index("--tools") + 1] == ""  # no tools
    assert cmd[cmd.index("--max-turns") + 1] == "1"
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert cmd[cmd.index("--system-prompt") + 1] == "SYS"


def test_env_strips_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    env = ClaudeCodeProvider.subprocess_env()
    assert "ANTHROPIC_API_KEY" not in env
    assert "PATH" in env


def _envelope(**kw):
    base = {"type": "result", "subtype": "success", "is_error": False, "result": "hello"}
    return json.dumps({**base, **kw})


def test_parse_success():
    assert ClaudeCodeProvider.parse_output(_envelope(), "", 0) == "hello"


@pytest.mark.parametrize(
    ("stdout", "stderr", "code", "exc"),
    [
        (
            _envelope(is_error=True, result="Claude AI usage limit reached|1766500000"),
            "",
            1,
            LLMLimitError,
        ),
        (
            _envelope(is_error=True, result="You've hit your limit · resets 5pm"),
            "",
            1,
            LLMLimitError,
        ),
        (_envelope(is_error=True, result="x", api_error_status=429), "", 1, LLMLimitError),
        (
            _envelope(is_error=True, result="Invalid API key · Please run /login"),
            "",
            1,
            LLMAuthError,
        ),
        ("", "Error: Not logged in. Please run /login", 1, LLMAuthError),
        (
            _envelope(is_error=True, subtype="error_during_execution", result="boom"),
            "",
            1,
            LLMTransientError,
        ),
        ("garbage", "segfault", 139, LLMTransientError),
    ],
)
def test_parse_errors(stdout, stderr, code, exc):
    with pytest.raises(exc):
        ClaudeCodeProvider.parse_output(stdout, stderr, code)


def test_auth_error_is_a_limit_error():
    assert issubclass(LLMAuthError, LLMLimitError)


def _fake_cli(tmp_path: Path, body: str) -> str:
    """Write an executable fake `claude` that runs the given Python body."""
    script = tmp_path / "fake_claude"
    script.write_text(f"#!{sys.executable}\nimport sys, os, json\n{body}\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


async def test_complete_runs_in_empty_tempdir_with_stdin(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-leak")
    cli = _fake_cli(
        tmp_path,
        "data = sys.stdin.read()\n"
        "info = {'cwd_files': os.listdir('.'), 'cwd': os.getcwd(), 'stdin': data,\n"
        "        'has_key': 'ANTHROPIC_API_KEY' in os.environ, 'argv': sys.argv[1:]}\n"
        "print(json.dumps({'type':'result','subtype':'success','is_error':False,\n"
        "                  'result': json.dumps(info)}))",
    )
    p = ClaudeCodeProvider("haiku", cli_path=cli)
    out = json.loads(await p.complete("t", "SYSTEM", "LONG RESUME TEXT", {"type": "object"}))
    assert out["cwd_files"] == []
    assert "temutesenta-llm-" in out["cwd"]
    assert out["stdin"] == "LONG RESUME TEXT"  # long text via stdin, not argv
    assert "LONG RESUME TEXT" not in " ".join(out["argv"])
    assert out["has_key"] is False
    sys_prompt = out["argv"][out["argv"].index("--system-prompt") + 1]
    assert sys_prompt.startswith("SYSTEM") and "JSON Schema" in sys_prompt
    assert not Path(out["cwd"]).exists()  # temp dir cleaned up


async def test_complete_retries_transient_then_succeeds(tmp_path):
    counter = tmp_path / "count"
    cli = _fake_cli(
        tmp_path,
        f"p = {str(counter)!r}\n"
        "n = int(open(p).read()) if os.path.exists(p) else 0\n"
        "open(p, 'w').write(str(n + 1))\n"
        "sys.stdin.read()\n"
        "if n == 0:\n    print('crash'); sys.exit(1)\n"
        "print(json.dumps({'type':'result','subtype':'success','is_error':False,'result':'ok'}))",
    )
    p = ClaudeCodeProvider("haiku", cli_path=cli, max_retries=2, backoff_s=0)
    assert await p.complete("t", "s", "u", None) == "ok"
    assert counter.read_text() == "2"


async def test_complete_limit_error_not_retried(tmp_path):
    counter = tmp_path / "count"
    cli = _fake_cli(
        tmp_path,
        f"p = {str(counter)!r}\n"
        "n = int(open(p).read()) if os.path.exists(p) else 0\n"
        "open(p, 'w').write(str(n + 1)); sys.stdin.read()\n"
        "print(json.dumps({'type':'result','subtype':'success','is_error':True,\n"
        "  'result':'Claude AI usage limit reached'})); sys.exit(1)",
    )
    p = ClaudeCodeProvider("haiku", cli_path=cli)
    with pytest.raises(LLMLimitError):
        await p.complete("t", "s", "u", None)
    assert counter.read_text() == "1"


async def test_complete_timeout(tmp_path):
    cli = _fake_cli(tmp_path, "import time; time.sleep(10)")
    p = ClaudeCodeProvider("haiku", cli_path=cli, timeout_s=0.5, max_retries=0)
    with pytest.raises(LLMTransientError, match="timed out"):
        await p.complete("t", "s", "u", None)


async def test_missing_cli_is_clear_error():
    p = ClaudeCodeProvider("haiku", cli_path="/nonexistent/claude")
    with pytest.raises(LLMAuthError, match="not found"):
        await p.complete("t", "s", "u", None)


# ---------------- AnthropicAPIProvider ----------------


def _message(text: str, stop_reason: str = "end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)], stop_reason=stop_reason
    )


def _client():
    client = MagicMock()
    client.messages.create = AsyncMock(return_value=_message('{"a": 1}'))
    client.messages.batches.create = AsyncMock(return_value=SimpleNamespace(id="batch_1"))
    client.messages.batches.retrieve = AsyncMock(
        return_value=SimpleNamespace(processing_status="ended")
    )
    return client


def test_api_requires_key():
    with pytest.raises(LLMConfigError):
        AnthropicAPIProvider("haiku", api_key=None)


async def test_api_complete_uses_cache_control_and_model_alias():
    client = _client()
    p = AnthropicAPIProvider("haiku", api_key=None, client=client)
    out = await p.complete("job_scoring", "MASTER RESUME", "job text", {"type": "object"})
    assert out == '{"a": 1}'
    kwargs = client.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kwargs["system"][0]["text"].startswith("MASTER RESUME")
    assert kwargs["messages"] == [{"role": "user", "content": "job text"}]


def _status_error(cls, code):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("err", response=httpx.Response(code, request=req), body=None)


@pytest.mark.parametrize(
    ("err", "expected"),
    [
        (_status_error(anthropic.RateLimitError, 429), LLMLimitError),
        (_status_error(anthropic.AuthenticationError, 401), LLMAuthError),
        (_status_error(anthropic.PermissionDeniedError, 403), LLMAuthError),
        (_status_error(anthropic.InternalServerError, 500), LLMTransientError),
    ],
)
async def test_api_error_mapping(err, expected):
    client = _client()
    client.messages.create = AsyncMock(side_effect=err)
    p = AnthropicAPIProvider("sonnet", api_key=None, client=client)
    with pytest.raises(expected):
        await p.complete("t", "s", "u", None)


async def test_api_batch_roundtrip():
    client = _client()

    class Results:
        def __init__(self, items):
            self.items = items

        def __aiter__(self):
            async def gen():
                for i in self.items:
                    yield i

            return gen()

    ok = SimpleNamespace(
        custom_id="job-2", result=SimpleNamespace(type="succeeded", message=_message("B"))
    )
    bad = SimpleNamespace(custom_id="job-1", result=SimpleNamespace(type="errored"))
    client.messages.batches.results = AsyncMock(return_value=Results([ok, bad]))

    p = AnthropicAPIProvider("haiku", api_key=None, client=client)
    batch_id = await p.submit_batch(
        [
            BatchItem("job-1", "job_scoring", "sys", "a"),
            BatchItem("job-2", "job_scoring", "sys", "b", {"type": "object"}),
        ]
    )
    assert batch_id == "batch_1"
    reqs = client.messages.batches.create.call_args.kwargs["requests"]
    assert [r["custom_id"] for r in reqs] == ["job-1", "job-2"]
    assert reqs[0]["params"]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert await p.batch_ended(batch_id)
    results = await p.fetch_batch_results(batch_id)
    assert results["job-2"] == "B"
    assert isinstance(results["job-1"], Exception)


def test_no_api_key_in_env_needed_for_default_routes(settings):
    assert all(
        settings.route_for(t).startswith("claude_code:")
        for t in (
            "job_scoring",
            "job_analysis",
            "email_sorting",
            "resume_tailoring",
            "app_answers",
            "cover_letter",
        )
    )
    assert settings.route_for("cover_letter") == "claude_code:sonnet"
