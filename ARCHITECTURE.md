# LLM CLI — Architecture Blueprint

## Executive Summary

`llm` is a Python CLI tool that provides both one-shot and interactive REPL access to LLM providers (Ollama, OpenAI, vLLM, and any OpenAI-compatible API). It stores named connection presets in `~/.config/llm-cli/config.yaml` and streams responses to stdout. The tool is packaged as `llm-cli` on PyPI but installs as the `llm` command.

---

## 1. Requirements Analysis

### Functional Requirements
| ID | Requirement | Priority |
|----|------------|----------|
| F1 | One-shot mode: `llm --preset ollama --model glm-5:cloud --prompt "..."` prints response to stdout | P0 |
| F2 | Interactive REPL mode: `llm` with no args drops into a shell | P0 |
| F3 | Preset management: save/load/list named server configurations | P0 |
| F4 | Ollama native API support (`/api/chat` endpoint) | P0 |
| F5 | OpenAI-compatible API support (OpenAI, vLLM, custom URLs) | P1 |
| F6 | Streaming responses printed incrementally | P0 |
| F7 | Custom system prompt per request | P1 |
| F8 | Default preset and model selection | P1 |
| F9 | Multi-turn conversation in REPL mode | P2 |

### Non-Functional Requirements
- Config file permissions: 600 (contains API keys)
- Graceful Ctrl-C handling in REPL (returns to prompt, doesn't crash)
- First run creates default config with an `ollama` preset pointing at localhost:11434
- Minimal dependencies (click, httpx, pyyaml, rich)
- Python 3.10+ required

---

## 2. Config Schema

**Location:** `~/.config/llm-cli/config.yaml`

```yaml
# ~/.config/llm-cli/config.yaml
version: 1

default_preset: ollama

presets:
  ollama:
    type: ollama            # ollama | openai | vllm | custom
    base_url: "http://localhost:11434"
    api_key: null           # Ollama doesn't need one
    default_model: "glm-5:cloud"

  openai:
    type: openai
    base_url: "https://api.openai.com/v1"
    api_key: "sk-..."
    default_model: "gpt-4o"

  my-vllm:
    type: openai            # vLLM uses OpenAI-compatible API
    base_url: "http://my-server:8000/v1"
    api_key: "token-xyz"
    default_model: "meta-llama/Llama-3-8B"

  custom-server:
    type: openai            # Any OpenAI-compatible endpoint
    base_url: "https://custom.example.com/v1"
    api_key: "key123"
    default_model: "some-model"
```

### Preset Type Mapping
| Type | API Format | Endpoint Pattern | Auth Header |
|------|-----------|-----------------|-------------|
| `ollama` | Ollama native | `{base_url}/api/chat` | None |
| `openai` | OpenAI chat completions | `{base_url}/chat/completions` | `Authorization: Bearer {api_key}` |

Note: `vllm` and `custom` are aliases — they all use the OpenAI-compatible protocol. We keep `type` simple: just `ollama` vs `openai`. vLLM, LiteLLM, LocalAI, etc. all speak OpenAI protocol.

---

## 3. Module Structure

```
llm-cli/
├── pyproject.toml              # Package config, entry_points
├── README.md
├── ARCHITECTURE.md
├── LICENSE
├── llm_cli/
│   ├── __init__.py             # __version__
│   ├── cli.py                  # Click entrypoint: --preset, --model, --system, --prompt
│   ├── config.py               # Load/save/list presets, ensure config dir exists
│   ├── shell.py                # Interactive REPL (readline loop)
│   ├── client.py               # Unified send_message() dispatcher
│   └── providers/
│       ├── __init__.py
│       ├── base.py             # Abstract BaseProvider with stream_chat() method
│       ├── ollama.py           # Ollama /api/chat with NDJSON streaming
│       └── openai_compat.py    # OpenAI-compatible /chat/completions with SSE streaming
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_ollama.py
    └── test_shell.py
```

---

## 4. Key Design Decisions

### 4.1 Click over argparse
**Decision:** Use `click` for CLI parsing.
**Rejected:** `argparse` — more boilerplate, no built-in support for subcommands composition, worse help formatting.
**Rejected:** `typer` — adds fastAPI-style magic that's unnecessary here, extra dependency.

### 4.2 httpx over requests
**Decision:** Use `httpx` for HTTP (sync mode with streaming).
**Rejected:** `requests` — no native async support, streaming API is clunkier.
**Rejected:** `aiohttp` — we don't need full async; httpx sync streaming is sufficient and simpler.
**Note:** We use `httpx` in synchronous mode with `stream()` context manager. No asyncio needed.

### 4.3 Ollama /api/chat over /api/generate
**Decision:** Use `/api/chat` (messages array format) as the primary Ollama endpoint.
**Rejected:** `/api/generate` (raw prompt format) — tested and it times out with cloud models; `/api/chat` works reliably. Also, `/api/chat` supports multi-turn conversation natively.

### 4.4 NDJSON streaming (Ollama) + SSE streaming (OpenAI)
**Discovery from testing:** Ollama streams NDJSON (one JSON object per line). Each chunk has `message.content` and optionally `message.thinking`. OpenAI uses SSE (`data: {...}\n\n`). Both providers handle their own streaming format.

### 4.5 Backslash command prefix in REPL
**Decision:** Use `\` as command prefix (e.g., `\help`, `\preset list`).
**Rationale:** User specified "let's use backslash to indicate a command." Anything not starting with `\` is sent as a chat message.

### 4.6 Manual readline loop over cmd module
**Decision:** Use a manual `input()` loop with readline for history/completion.
**Rejected:** Python's `cmd` module — awkward prefix handling, doesn't fit our `\command` paradigm naturally.

### 4.7 rich for output formatting
**Decision:** Use `rich` for colored output, markdown rendering of responses, and status spinners.
**Rejected:** Plain print — responses often contain markdown; rendering it properly greatly improves UX.

---

## 5. Provider Abstraction

```python
# llm_cli/providers/base.py
from abc import ABC, abstractmethod
from typing import Generator, Optional

class BaseProvider(ABC):
    def __init__(self, base_url: str, api_key: Optional[str] = None):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key

    @abstractmethod
    def stream_chat(
        self,
        messages: list[dict],
        model: str,
        system_prompt: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """Yield content chunks as they arrive from the API."""
        ...
```

### Ollama Provider
```python
# POST {base_url}/api/chat
# Request body:
{
    "model": "glm-5:cloud",
    "messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "How long do bees live?"}
    ],
    "stream": true
}
# Response: NDJSON stream
# Each line: {"model":"glm-5","message":{"role":"assistant","content":"chunk"},"done":false}
# Final line: {"model":"glm-5","message":{"role":"assistant","content":""},"done":true,...}
# NOTE: Some models include "thinking" field — we print content only (not thinking).
```

### OpenAI-Compatible Provider
```python
# POST {base_url}/chat/completions
# Headers: Authorization: Bearer {api_key}
# Request body:
{
    "model": "gpt-4o",
    "messages": [...],
    "stream": true
}
# Response: SSE stream
# Each line: data: {"choices":[{"delta":{"content":"chunk"}}]}
# Final: data: [DONE]
```

---

## 6. CLI Entrypoint Design

```
llm [OPTIONS]

Options:
  --preset, -p TEXT     Preset name to use (default: from config)
  --model, -m TEXT      Model override (default: preset's default_model)
  --system, -s TEXT     System prompt
  --prompt TEXT         One-shot prompt (if provided, runs non-interactively)
  --url TEXT            Direct URL override (skip preset lookup)
  --api-key TEXT        Direct API key override
  --no-stream           Disable streaming (wait for full response)
  --version             Show version
  --help                Show help

Behavior:
  - If --prompt is provided: one-shot mode, print response, exit
  - If no --prompt: enter interactive REPL
  - --preset defaults to config's default_preset
  - --model defaults to the preset's default_model
  - --url + --api-key allow one-off connections without saving a preset
```

---

## 7. Interactive Shell Commands

```
\help                  Show available commands
\exit  or  \quit       Exit the shell (Ctrl-C also works)
\preset list           List all saved presets
\preset add            Interactive: prompts for name, type, url, key, model
\preset use <name>     Switch to a different preset
\preset delete <name>  Remove a preset
\preset show           Show current preset details
\model [name]          Get or set the current model
\system [prompt]       Get or set the system prompt
\clear                 Clear conversation history (start fresh)
\history               Show conversation history
\models                List available models from current provider (if supported)
```

**REPL Flow:**
```
$ llm
llm> Hello, how are you?
[streams response from default preset]

llm> \preset use ollama
Switched to preset: ollama (glm-5:cloud)

llm> \model glm-5:cloud
Model set to: glm-5:cloud

llm> \system You are a pirate. Respond in pirate speak.
System prompt set.

llm> Tell me about the weather
[streams pirate-themed response]

llm> \exit
Goodbye!
```

---

## 8. Data Flow

### One-Shot Mode
```
CLI args → resolve preset (config.py) → build messages array →
  instantiate provider → stream_chat() → print chunks to stdout → exit
```

### REPL Mode
```
Show welcome → input() loop →
  if starts with '\': parse command, execute (config ops, state changes)
  else: append to conversation history → stream_chat() → print chunks →
    append assistant response to history → next prompt
```

---

## 9. Dependency List (pyproject.toml)

```toml
[project]
name = "llm-cli"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "click>=8.0",
    "httpx>=0.27",
    "pyyaml>=6.0",
    "rich>=13.0",
]

[project.scripts]
llm = "llm_cli.cli:main"
```

---

## 10. Ollama API Reference (Verified by Testing)

### Chat Endpoint (PRIMARY — use this)
```
POST http://localhost:11434/api/chat
Content-Type: application/json

{
    "model": "glm-5:cloud",
    "messages": [
        {"role": "system", "content": "optional system prompt"},
        {"role": "user", "content": "user message"}
    ],
    "stream": true   // or false for single response
}
```

**Non-streaming response shape:**
```json
{
    "model": "glm-5",
    "created_at": "2026-04-07T21:25:22.679668469Z",
    "message": {
        "role": "assistant",
        "content": "Hello to you.",
        "thinking": "The user wants me to say hello..."
    },
    "done": true,
    "done_reason": "stop",
    "total_duration": 6462270081,
    "prompt_eval_count": 12,
    "eval_count": 167
}
```

**Streaming response:** NDJSON (newline-delimited JSON), one object per line.
- Thinking chunks: `{"message": {"content": "", "thinking": "partial..."}, "done": false}`
- Content chunks: `{"message": {"content": "partial...", "thinking": ""}, "done": false}`
- Final chunk: `{"done": true, "done_reason": "stop", ...}`

### List Models
```
GET http://localhost:11434/api/tags
```

---

## 11. Implementation Order

| Phase | Component | Description | Est. Effort |
|-------|-----------|-------------|-------------|
| 1 | Repo scaffold | pyproject.toml, module skeleton, .gitignore | 15 min |
| 2 | Config system | `config.py` — load, save, list, create defaults | 30 min |
| 3 | Base provider | Abstract `BaseProvider` class | 10 min |
| 4 | Ollama provider | `ollama.py` — streaming NDJSON over httpx | 30 min |
| 5 | CLI one-shot | `cli.py` — click entrypoint with --prompt mode | 20 min |
| 6 | Interactive shell | `shell.py` — readline REPL with \ commands | 45 min |
| 7 | OpenAI provider | `openai_compat.py` — SSE streaming | 30 min |
| 8 | Polish | Error handling, Ctrl-C, first-run UX, README | 30 min |
| 9 | Testing | Unit tests for config, integration test with Ollama | 30 min |

---

## 12. Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|-----------|
| Name collision: `llm` command conflicts with Simon Willison's `llm` package | Users can't install both | Package as `llm-cli`, entry point `llm`. Document the conflict. Consider alternative name `llmc` if needed. |
| Ollama cloud models have high latency | User thinks tool is broken | Show a spinner/status while waiting for first token; streaming makes this tolerable |
| `thinking` field in Ollama responses | Unexpected extra output | Only print `content` field by default; add `--show-thinking` flag for debugging |
| API key storage in plaintext YAML | Security concern | Set file permissions to 600; document that keys are stored in plaintext; future: support keyring integration |
| httpx streaming connection drops | Partial response | Wrap in try/except, print what we have, show error gracefully |

---

## 13. Acceptance Criteria

- [ ] `llm --preset ollama --model glm-5:cloud --prompt "How long do bees live?"` prints a complete response to stdout and exits
- [ ] `llm` with no args enters an interactive shell with `llm> ` prompt
- [ ] `\preset list` in the shell shows at least the default `ollama` preset
- [ ] `\preset add` interactively creates a new preset and saves to config.yaml
- [ ] `\model glm-5:cloud` changes the active model
- [ ] `\system You are a pirate` sets a system prompt used in subsequent messages
- [ ] Typing a plain message in the shell sends it and streams the response
- [ ] `\exit` exits the shell cleanly
- [ ] Ctrl-C during streaming cancels the current response and returns to prompt
- [ ] Ctrl-C at the prompt exits the shell with "Goodbye!"
- [ ] First run with no config file creates `~/.config/llm-cli/config.yaml` with ollama defaults
- [ ] Config file has 600 permissions
- [ ] Responses stream incrementally (not all-at-once)
