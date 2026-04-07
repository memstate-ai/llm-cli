"""
shell.py — Interactive REPL for llm-cli.

Prompt: '> '
Commands start with '/' (e.g. /help, /preset add).
Anything else is sent to the LLM as a chat message.

Session state:
  • current preset
  • current model
  • current system prompt
  • conversation history (multi-turn)
"""

from __future__ import annotations

import sys
from typing import Any, Optional

from llm_cli import __version__
from llm_cli.client import LLMClient, LLMError
from llm_cli.config import (
    add_preset,
    get_preset,
    list_presets,
    get_default_preset_name,
    remove_preset,
)

# Try to enable readline for history/arrow keys (Unix only, optional)
try:
    import readline  # noqa: F401 — side-effect: enables arrow key history
    _HAS_READLINE = True
except ImportError:
    _HAS_READLINE = False


# ─── Mutable session state container ─────────────────────────────────────────

class _State:
    """Holds all mutable REPL session state in one place."""
    def __init__(self, preset: dict, model: str, system: Optional[str]) -> None:
        self.preset = preset
        self.model = model
        self.system = system
        self.history: list[dict[str, str]] = []
        self.should_exit = False


# ─── REPL entry point ────────────────────────────────────────────────────────


def run_shell(
    preset_name: Optional[str] = None,
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> None:
    """
    Launch the interactive REPL.

    Parameters
    ----------
    preset_name   Preset to use on start (defaults to the configured default).
    model         Model override for this session.
    system_prompt System prompt override for this session.
    """
    # ── Resolve initial state ──────────────────────────────────────────────
    try:
        initial_preset_name = preset_name or get_default_preset_name()
        current_preset = get_preset(initial_preset_name)
    except (KeyError, RuntimeError) as exc:
        _print_error(str(exc))
        sys.exit(1)

    current_model: str = model or current_preset.get("default_model") or ""
    current_system: Optional[str] = (
        system_prompt or current_preset.get("default_system_prompt")
    )

    state = _State(current_preset, current_model, current_system)
    _print_banner(state)

    # ── Main loop ──────────────────────────────────────────────────────────
    while True:
        try:
            raw = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye! 👋")
            break

        if not raw:
            continue

        if raw.startswith("/"):
            _handle_command(raw, state)
            if state.should_exit:
                print("Bye! 👋")
                break
        else:
            # Plain text → send as a chat message
            _send_message(raw, state)


# ─── Command dispatcher ──────────────────────────────────────────────────────


def _handle_command(raw: str, state: _State) -> None:
    """
    Parse and execute a /command.  Mutates *state* in place.
    Prints an error and returns if the command is invalid.
    """
    # Strip leading slash and split into tokens.
    # maxsplit=1 so that "/system Be helpful and kind" → ["system", "Be helpful and kind"]
    parts = raw[1:].split(maxsplit=1)
    if not parts:
        _print_error("Empty command.  Type /help for available commands.")
        return

    cmd = parts[0].lower()
    rest = parts[1] if len(parts) > 1 else ""

    # ── /help ──────────────────────────────────────────────────────────────
    if cmd == "help":
        _print_help()

    # ── /exit / /quit ──────────────────────────────────────────────────────
    elif cmd in ("exit", "quit"):
        state.should_exit = True

    # ── /status ────────────────────────────────────────────────────────────
    elif cmd == "status":
        _print_status(state)

    # ── /clear ─────────────────────────────────────────────────────────────
    elif cmd == "clear":
        state.history = []
        print("  ✓ Conversation history cleared.")

    # ── /model ─────────────────────────────────────────────────────────────
    elif cmd == "model":
        if not rest:
            print(f"  Current model: {state.model or '(none)'}")
        else:
            state.model = rest.strip()
            print(f"  ✓ Model set to '{state.model}'")

    # ── /system ────────────────────────────────────────────────────────────
    elif cmd == "system":
        if not rest:
            print(f"  Current system prompt: {state.system or '(none)'}")
        else:
            state.system = rest.strip()
            print(f"  ✓ System prompt set to: {state.system[:60]}{'…' if len(state.system) > 60 else ''}")

    # ── /preset ────────────────────────────────────────────────────────────
    elif cmd == "preset":
        _handle_preset_command(rest, state)

    # ── Unknown ────────────────────────────────────────────────────────────
    else:
        _print_error(
            f"Unknown command '/{cmd}'.  Type /help for available commands."
        )


# ─── /preset subcommands ──────────────────────────────────────────────────────


def _handle_preset_command(rest: str, state: _State) -> None:
    """Handle all /preset subcommands."""
    # rest might be "list", "add", "use mypreset", "remove mypreset"
    sub_parts = rest.split(maxsplit=1)
    if not sub_parts:
        _print_error(
            "Usage: /preset list | /preset add | "
            "/preset use NAME | /preset remove NAME"
        )
        return

    sub = sub_parts[0].lower()
    sub_arg = sub_parts[1].strip() if len(sub_parts) > 1 else ""

    if sub == "list":
        _cmd_preset_list()

    elif sub == "add":
        new_preset = _cmd_preset_add()
        if new_preset:
            # Automatically switch to the newly created preset
            state.preset = new_preset
            state.model = new_preset.get("default_model") or state.model
            if new_preset.get("default_system_prompt"):
                state.system = new_preset["default_system_prompt"]
            state.history = []
            print(f"  → Now using preset '{new_preset['name']}'")

    elif sub == "use":
        if not sub_arg:
            _print_error("Usage: /preset use NAME")
            return
        try:
            new_preset = get_preset(sub_arg)
            state.preset = new_preset
            state.model = new_preset.get("default_model") or state.model
            if new_preset.get("default_system_prompt"):
                state.system = new_preset["default_system_prompt"]
            state.history = []  # reset history when switching preset
            print(f"  ✓ Switched to preset '{sub_arg}'  (model: {state.model})")
        except KeyError as exc:
            _print_error(str(exc))

    elif sub == "remove":
        if not sub_arg:
            _print_error("Usage: /preset remove NAME")
            return
        try:
            remove_preset(sub_arg)
            print(f"  ✓ Preset '{sub_arg}' removed.")
            # If we removed the active preset, fall back gracefully
            if state.preset.get("name") == sub_arg:
                try:
                    fb_name = get_default_preset_name()
                    state.preset = get_preset(fb_name)
                    state.model = state.preset.get("default_model") or state.model
                    state.history = []
                    print(f"  → Switched to fallback preset '{fb_name}'")
                except Exception:
                    _print_error(
                        "The active preset was removed and no fallback is available.  "
                        "Use /preset add to create a new one."
                    )
        except KeyError as exc:
            _print_error(str(exc))

    else:
        _print_error(
            f"Unknown preset subcommand '{sub}'.  "
            "Try: /preset list, /preset add, /preset use NAME, /preset remove NAME"
        )


# ─── LLM message sending ──────────────────────────────────────────────────────


def _send_message(text: str, state: _State) -> None:
    """Send *text* to the LLM and append both turns to history."""
    try:
        with LLMClient(state.preset) as client:
            response = client.send(
                text,
                model=state.model,
                system_prompt=state.system,
                history=state.history,
                stream=True,
            )
        # Only append to history if we got a valid response
        if response:
            state.history.append({"role": "user", "content": text})
            state.history.append({"role": "assistant", "content": response})
    except LLMError as exc:
        _print_error(str(exc))
    except KeyboardInterrupt:
        # User hit Ctrl-C during streaming — drop back to prompt
        print("\n  (interrupted)")
    except Exception as exc:
        _print_error(f"Unexpected error: {exc}")


# ─── Preset add wizard ────────────────────────────────────────────────────────


def _cmd_preset_add() -> Optional[dict[str, Any]]:
    """
    Interactive wizard to collect preset info and save it.
    Returns the new preset dict, or None if the user cancelled.
    """
    print("\n  ── Add a new preset ──")
    print("  (Press Ctrl-C to cancel)\n")

    try:
        name = _prompt_required("  Preset name (e.g. 'my-vllm'): ")

        # Warn if the preset already exists
        existing = {p["name"] for p in list_presets()}
        if name in existing:
            confirm = input(
                f"  Preset '{name}' already exists.  Overwrite? [y/N]: "
            ).strip().lower()
            if confirm not in ("y", "yes"):
                print("  Cancelled.")
                return None

        api_url = _prompt_required(
            "  Server URL (e.g. 'http://localhost:11434'): "
        )

        api_type_raw = (
            input("  API type — ollama or openai [openai]: ").strip().lower()
            or "openai"
        )
        if api_type_raw not in ("ollama", "openai"):
            _print_error("api_type must be 'ollama' or 'openai'.")
            return None

        api_key: Optional[str] = None
        if api_type_raw == "openai":
            key_in = input("  API key (leave blank if not required): ").strip()
            api_key = key_in or None

        default_model = (
            input("  Default model (e.g. 'gpt-4o', 'llama3:8b'): ").strip()
        )
        default_system = (
            input(
                "  Default system prompt (optional, press Enter to skip): "
            ).strip()
            or None
        )

    except (EOFError, KeyboardInterrupt):
        print("\n  Cancelled.")
        return None

    try:
        preset = add_preset(
            name=name,
            api_url=api_url,
            api_type=api_type_raw,
            api_key=api_key,
            default_model=default_model,
            default_system_prompt=default_system,
        )
        print(f"\n  ✓ Preset '{name}' saved successfully.")
        return preset
    except (ValueError, RuntimeError) as exc:
        _print_error(str(exc))
        return None


def _cmd_preset_list() -> None:
    """Print a formatted table of all presets."""
    presets = list_presets()
    if not presets:
        print("  No presets configured.  Use /preset add to create one.")
        return

    print()
    print(f"  {'NAME':<20} {'TYPE':<8} {'URL':<35} {'MODEL'}")
    print(f"  {'─'*20} {'─'*8} {'─'*35} {'─'*20}")
    for p in presets:
        key_indicator = "🔑 " if p.get("api_key") else "   "
        print(
            f"  {p['name']:<20} {p['api_type']:<8} "
            f"{p['api_url']:<35} {key_indicator}{p.get('default_model', '')}"
        )
    print()


# ─── Display helpers ──────────────────────────────────────────────────────────


def _print_banner(state: _State) -> None:
    print(f"\n  llm-cli v{__version__} — interactive shell")
    print(
        f"  Preset : {state.preset['name']}  |  "
        f"Model: {state.model or '(none)'}  |  "
        f"URL: {state.preset['api_url']}"
    )
    if state.system:
        truncated = state.system[:70]
        suffix = "…" if len(state.system) > 70 else ""
        print(f"  System : {truncated}{suffix}")
    print()
    print("  Type a message to chat, or /help for commands.")
    print("  Press Ctrl-C or type /exit to quit.\n")


def _print_help() -> None:
    print("""
  ── Commands ────────────────────────────────────────────────────────
  /help                    Show this help message
  /exit  /quit             Exit the shell
  /status                  Show current preset, model, system prompt
  /clear                   Clear conversation history

  /preset list             List all saved presets
  /preset add              Add a new preset (interactive wizard)
  /preset use NAME         Switch to a different preset
  /preset remove NAME      Delete a preset

  /model [NAME]            Show or set the current model
  /system [TEXT]           Show or set the system prompt
  ────────────────────────────────────────────────────────────────────
  Anything else is sent to the LLM as a chat message.
""")


def _print_status(state: _State) -> None:
    print(f"\n  Preset  : {state.preset['name']}")
    print(f"  API URL : {state.preset['api_url']}")
    print(f"  API Type: {state.preset['api_type']}")
    print(f"  Model   : {state.model or '(none)'}")
    print(f"  System  : {state.system or '(none)'}")
    print(f"  History : {len(state.history) // 2} turn(s)")
    print()


def _print_error(msg: str) -> None:
    # Use sys.stderr so error messages don't pollute piped stdout
    print(f"  ✗ {msg}", file=sys.stderr)


def _prompt_required(prompt_text: str) -> str:
    """Repeat the prompt until a non-blank answer is given."""
    while True:
        val = input(prompt_text).strip()
        if val:
            return val
        print("  (required — please enter a value)")
