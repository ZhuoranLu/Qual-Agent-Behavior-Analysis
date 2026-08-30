"""
endpoints.py — OpenAI-compatible endpoint registry.

Lets the pipeline talk to any provider that exposes the
`/v1/chat/completions` shape. Each entry wires up:
  · api_key_env  — env var the bearer token is loaded from
  · base_url     — e.g. https://api.deepseek.com/v1 (None = OpenAI default)
  · model_header — name of a per-request model header (e.g. "x-model-id"),
                   populated from the requested model name at client
                   construction. Needed by gateways that route by header
                   rather than by the `model` field.
  · extra_headers — any static headers to attach to every request.

Usage:
    from llm.endpoints import build_async_client, build_sync_client
    client = build_async_client("openai", model="gpt-5-mini")
    # pass client into anything that accepts a `client` kwarg

Add a provider that is not listed here with `register_endpoint(...)`.

Environment variables expected (define in .env):
  · OPENAI_API_KEY
  · DEEPSEEK_API_KEY
  · GEMINI_API_KEY
"""

from __future__ import annotations

import asyncio
import os
import random
from typing import Any

from dotenv import load_dotenv
from openai import (
    AsyncOpenAI,
    OpenAI,
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
)

load_dotenv()


def chat_streaming_to_text_sync(client: OpenAI, **kwargs) -> str:
    """Sync version of chat_streaming_to_text. Used inside asyncio.to_thread."""
    kwargs["stream"] = True
    stream = client.chat.completions.create(**kwargs)
    parts: list[str] = []
    for chunk in stream:
        if not getattr(chunk, "choices", None):
            continue
        delta = chunk.choices[0].delta
        if delta and getattr(delta, "content", None):
            parts.append(delta.content)
    return "".join(parts)


async def chat_streaming_to_text_with_retry(
    client: AsyncOpenAI,
    *,
    max_retries: int = 5,
    base_delay: float = 5.0,
    **kwargs,
) -> str:
    """Streaming chat completion with retry on rate-limit / connection blips."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return await chat_streaming_to_text(client, **kwargs)
        except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                raise
            delay = base_delay * (2 ** attempt) * (0.5 + random.random())
            await asyncio.sleep(delay)
    raise last_exc  # type: ignore[misc]


async def chat_streaming_to_text(client: AsyncOpenAI, **kwargs) -> str:
    """Make a streaming chat completion call and return aggregated content.

    Used to bypass long-tail gateway timeouts (e.g. Azure Application Gateway's
    240s default) — the streamed response keeps the connection alive while the
    model thinks. Final aggregated text is returned exactly as a non-stream
    `response.choices[0].message.content` would.

    Defensively skips chunks with empty `choices` (e.g. SSE [DONE] markers some
    providers emit).
    """
    kwargs["stream"] = True
    stream = await client.chat.completions.create(**kwargs)
    parts: list[str] = []
    async for chunk in stream:
        if not getattr(chunk, "choices", None):
            continue
        delta = chunk.choices[0].delta
        if delta and getattr(delta, "content", None):
            parts.append(delta.content)
    return "".join(parts)


async def chat_with_retry(
    client: AsyncOpenAI,
    *,
    max_retries: int = 15,
    base_delay: float = 5.0,
    **kwargs,
):
    """Call client.chat.completions.create with exponential backoff on 429s / network blips.

    Retries on RateLimitError, APIConnectionError, APITimeoutError,
    InternalServerError (5xx). Other errors propagate immediately. Backoff
    grows as base_delay * 2**attempt with full jitter.
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return await client.chat.completions.create(**kwargs)
        except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                raise
            delay = base_delay * (2 ** attempt) * (0.5 + random.random())
            await asyncio.sleep(delay)
    raise last_exc  # type: ignore[misc]


ENDPOINTS: dict[str, dict[str, Any]] = {
    "openai": {
        "api_key_env": "OPENAI_API_KEY",
        "base_url": None,            # SDK default
        "model_header": None,
        "extra_headers": {},
    },
    "deepseek": {
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com/v1",
        "model_header": None,
        "extra_headers": {},
    },
    "gemini": {
        "api_key_env": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model_header": None,
        "extra_headers": {},
    },
}


def _resolve(endpoint: str, model: str | None) -> dict[str, Any]:
    if endpoint not in ENDPOINTS:
        raise ValueError(
            f"Unknown endpoint '{endpoint}'. Known: {sorted(ENDPOINTS)}"
        )
    cfg = ENDPOINTS[endpoint]
    api_key_env = cfg["api_key_env"]
    if api_key_env not in os.environ:
        raise RuntimeError(
            f"Endpoint '{endpoint}' requires env var {api_key_env}"
        )
    kwargs: dict[str, Any] = {"api_key": os.environ[api_key_env]}
    if cfg.get("base_url"):
        kwargs["base_url"] = cfg["base_url"]

    headers: dict[str, str] = dict(cfg.get("extra_headers") or {})
    mh = cfg.get("model_header")
    if mh and model:
        headers[mh] = model
    if headers:
        kwargs["default_headers"] = headers
    return kwargs


def build_async_client(
    endpoint: str = "openai",
    model: str | None = None,
    *,
    timeout: float | None = None,
) -> AsyncOpenAI:
    kw = _resolve(endpoint, model)
    if timeout is not None:
        kw["timeout"] = timeout
    return AsyncOpenAI(**kw)


def build_sync_client(
    endpoint: str = "openai",
    model: str | None = None,
    *,
    timeout: float | None = None,
) -> OpenAI:
    kw = _resolve(endpoint, model)
    if timeout is not None:
        kw["timeout"] = timeout
    return OpenAI(**kw)


def register_endpoint(
    name: str,
    *,
    api_key_env: str,
    base_url: str | None = None,
    model_header: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> None:
    """Register a new endpoint at runtime (useful for notebooks/tests)."""
    ENDPOINTS[name] = {
        "api_key_env": api_key_env,
        "base_url": base_url,
        "model_header": model_header,
        "extra_headers": dict(extra_headers or {}),
    }
