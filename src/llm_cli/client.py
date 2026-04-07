"""
client.py — HTTP client for sending chat/completion requests to LLM servers.

Supports:
  • Ollama native API  — POST /api/chat  (NDJSON streaming)
  • OpenAI-compatible — POST /v1/chat/completions (SSE streaming)

Both streaming and non-streaming (stream=False) modes are available.
Non-streaming is the default to keep the output simple; streaming prints
chunks incrementally then returns the full concatenated response.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import httpx

# Default timeout: 120 s to handle slow cloud LLM responses
_DEFAULT_TIMEOUT = 120.0


class LLMError(Exception):
    """Raised when the LLM server returns an error or we can't reach it."""


class LLMClient:
    """
    Unified client for talking to Ollama or OpenAI-compatible endpoints.

    Usage::

        client = LLMClient(preset)
        response = client.send("How long do bees live?")
    """

    def __init__(self, preset: dict[str, Any], timeout: float = _DEFAULT_TIMEOUT):
        self.preset = preset
        self.timeout = timeout
        self._http = httpx.Client(timeout=timeout)

    # ─── Public API ──────────────────────────────────────────────────────────

    def send(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        history: Optional[list[dict[str, str]]] = None,
        stream: bool = True,
    ) -> str:
        """
        Send *prompt* to the configured LLM and return the full response text.

        When *stream* is True the response tokens are printed to stdout as they
        arrive, and the complete text is also returned so callers can store it.

        Parameters
        ----------
        prompt        The user's message.
        model         Model name override (uses preset's default_model if None).
        system_prompt System prompt override (uses preset's default if None).
        history       Previous conversation turns as list of {role, content}.
        stream        Stream tokens to stdout while receiving (default True).
        """
        resolved_model = model or self.preset.get("default_model") or ""
        if not resolved_model:
            raise LLMError(
                "No model specified.  Set one with --model or configure a "
                "default_model in the preset."
            )

        resolved_system = system_prompt or self.preset.get("default_system_prompt")
        api_type = self.preset.get("api_type", "ollama").lower()

        if api_type == "ollama":
            return self._send_ollama(
                prompt=prompt,
                model=resolved_model,
                system_prompt=resolved_system,
                history=history or [],
                stream=stream,
            )
        elif api_type == "openai":
            return self._send_openai(
                prompt=prompt,
                model=resolved_model,
                system_prompt=resolved_system,
                history=history or [],
                stream=stream,
            )
        else:
            raise LLMError(
                f"Unknown api_type '{api_type}'.  Must be 'ollama' or 'openai'."
            )

    def close(self) -> None:
        """Release the underlying HTTP connection pool."""
        self._http.close()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ─── Ollama implementation ────────────────────────────────────────────────

    def _send_ollama(
        self,
        prompt: str,
        model: str,
        system_prompt: Optional[str],
        history: list[dict[str, str]],
        stream: bool,
    ) -> str:
        """
        POST /api/chat to the Ollama server.

        Ollama streams NDJSON: each line is a JSON object with a
        ``message.content`` field (and optionally ``message.thinking``).
        We print ``content`` only and skip ``thinking``.
        """
        base_url = self.preset["api_url"].rstrip("/")
        url = f"{base_url}/api/chat"

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }

        try:
            if stream:
                return self._stream_ollama(url, payload)
            else:
                response = self._http.post(url, json=payload)
                _raise_for_status(response, "Ollama")
                data = response.json()
                # Surface Ollama-level error field (e.g. model not found in non-stream)
                if data.get("error"):
                    raise LLMError(f"Ollama error: {data['error']}")
                return data.get("message", {}).get("content", "")
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Cannot connect to Ollama at {base_url}.\n"
                f"Is Ollama running?  Start it with: ollama serve\n"
                f"Details: {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(
                f"Request to Ollama timed out after {self.timeout}s.\n"
                f"The model may be loading or the server is overloaded."
            ) from exc
        except (httpx.UnsupportedProtocol, httpx.InvalidURL) as exc:
            raise LLMError(
                f"Invalid server URL '{base_url}'.\n"
                f"Make sure the URL starts with http:// or https://\n"
                f"Details: {exc}"
            ) from exc

    def _stream_ollama(self, url: str, payload: dict[str, Any]) -> str:
        """Stream NDJSON from Ollama, printing content chunks, return full text."""
        chunks: list[str] = []
        with self._http.stream("POST", url, json=payload) as response:
            _raise_for_status(response, "Ollama")
            for raw_line in response.iter_lines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue  # skip malformed lines

                # Surface Ollama-level errors embedded in the stream
                if chunk.get("error"):
                    raise LLMError(f"Ollama error: {chunk['error']}")

                content = chunk.get("message", {}).get("content", "")
                if content:
                    print(content, end="", flush=True)
                    chunks.append(content)

                if chunk.get("done"):
                    break

        if chunks:
            print()  # newline after streaming finishes (only if we got content)
        return "".join(chunks)

    # ─── OpenAI-compatible implementation ────────────────────────────────────

    def _send_openai(
        self,
        prompt: str,
        model: str,
        system_prompt: Optional[str],
        history: list[dict[str, str]],
        stream: bool,
    ) -> str:
        """
        POST /v1/chat/completions (or {base_url}/chat/completions).

        Handles SSE streaming (data: {...}\\n\\n format) or non-streaming JSON.
        """
        base_url = self.preset["api_url"].rstrip("/")
        # Support both bare base URLs and those that already include /v1
        if base_url.endswith("/v1"):
            url = f"{base_url}/chat/completions"
        else:
            url = f"{base_url}/v1/chat/completions"

        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = self.preset.get("api_key")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }

        try:
            if stream:
                return self._stream_openai(url, headers, payload)
            else:
                response = self._http.post(url, json=payload, headers=headers)
                _raise_for_status(response, "OpenAI-compatible")
                data = response.json()
                return (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Cannot connect to server at {base_url}.\n"
                f"Check the URL in your preset.\nDetails: {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(
                f"Request timed out after {self.timeout}s."
            ) from exc
        except (httpx.UnsupportedProtocol, httpx.InvalidURL) as exc:
            raise LLMError(
                f"Invalid server URL '{base_url}'.\n"
                f"Make sure the URL starts with http:// or https://\n"
                f"Details: {exc}"
            ) from exc

    def _stream_openai(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> str:
        """Stream SSE from an OpenAI-compatible endpoint, return full text."""
        chunks: list[str] = []
        with self._http.stream("POST", url, json=payload, headers=headers) as resp:
            _raise_for_status(resp, "OpenAI-compatible")
            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line or line == "data: [DONE]":
                    continue
                if line.startswith("data: "):
                    line = line[6:]  # strip "data: " prefix
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue

                content = (
                    chunk.get("choices", [{}])[0]
                    .get("delta", {})
                    .get("content", "")
                )
                if content:
                    print(content, end="", flush=True)
                    chunks.append(content)

        if chunks:
            print()  # newline after streaming finishes (only if we got content)
        return "".join(chunks)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _raise_for_status(response: httpx.Response, provider: str) -> None:
    """Raise LLMError with a helpful message if the HTTP status is an error."""
    if response.status_code >= 400:
        try:
            body = response.text[:500]
        except Exception:
            body = "(could not read response body)"
        raise LLMError(
            f"{provider} server returned HTTP {response.status_code}.\n"
            f"Response: {body}"
        )
