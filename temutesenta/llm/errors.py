"""LLM error hierarchy."""


class LLMError(Exception):
    """Base class for all LLM failures."""


class LLMLimitError(LLMError):
    """Usage limit / rate limit / quota reached. Work must pause, not be dropped."""


class LLMAuthError(LLMLimitError):
    """Not logged in / invalid credentials. Treated like a limit: pause and alert."""


class LLMTransientError(LLMError):
    """Timeouts, crashes, 5xx — safe to retry with backoff."""


class LLMInvalidOutputError(LLMError):
    """The model returned output that failed JSON/schema validation twice."""


class LLMConfigError(LLMError):
    """Bad routing config (unknown provider, missing API key, ...)."""
