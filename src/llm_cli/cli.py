"""
cli.py — Main entry point for the `llm` command.

Single-shot mode (--prompt provided):
    llm --preset ollama --model glm-5:cloud --prompt "How long do bees live?"
    → prints response to stdout and exits 0

Interactive shell mode (no --prompt):
    llm
    llm --preset ollama --model glm-5:cloud
    → drops into the interactive REPL
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from llm_cli import __version__
from llm_cli.client import LLMClient, LLMError
from llm_cli.config import (
    get_default_preset_name,
    get_preset,
    add_preset,
)


# ─── Argument parser ──────────────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm",
        description=(
            "The easiest LLM CLI tool.\n\n"
            "Single-shot:  llm --preset ollama --prompt 'How long do bees live?'\n"
            "Interactive:  llm  (no --prompt drops into a REPL)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Interactive shell commands:\n"
            "  /help            Show available commands\n"
            "  /preset list     List saved presets\n"
            "  /preset add      Add a new preset\n"
            "  /preset use NAME Switch preset\n"
            "  /model NAME      Change model\n"
            "  /system TEXT     Set system prompt\n"
            "  /clear           Clear conversation history\n"
            "  /exit            Quit\n"
        ),
    )

    parser.add_argument(
        "--version", "-V",
        action="version",
        version=f"llm-cli {__version__}",
    )

    # ── Connection ────────────────────────────────────────────────────────
    conn_group = parser.add_argument_group("connection")
    conn_group.add_argument(
        "--preset", "-p",
        metavar="NAME",
        help="Preset name to use (default: the configured default preset, usually 'ollama')",
    )
    conn_group.add_argument(
        "--url", "-u",
        metavar="URL",
        help=(
            "Override server URL directly (e.g. http://my-server:8000).  "
            "Creates an ad-hoc preset; use --api-type and --api-key as needed."
        ),
    )
    conn_group.add_argument(
        "--api-type",
        metavar="TYPE",
        choices=["ollama", "openai"],
        default="openai",
        help="API type when using --url: 'ollama' or 'openai' (default: openai)",
    )
    conn_group.add_argument(
        "--api-key", "-k",
        metavar="KEY",
        help="API key when using --url or to override the preset's key",
    )

    # ── Request ───────────────────────────────────────────────────────────
    req_group = parser.add_argument_group("request")
    req_group.add_argument(
        "--model", "-m",
        metavar="MODEL",
        help="Model name override (default: preset's default_model)",
    )
    req_group.add_argument(
        "--system", "-s",
        metavar="TEXT",
        dest="system_prompt",
        help="System prompt to send with the request",
    )
    req_group.add_argument(
        "--prompt",
        metavar="TEXT",
        help=(
            "Prompt text.  When provided, runs in single-shot mode "
            "(prints response and exits).  Omit to enter interactive shell."
        ),
    )
    req_group.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable token streaming (wait for full response before printing)",
    )

    return parser


# ─── Main ─────────────────────────────────────────────────────────────────────


def main(argv: Optional[list[str]] = None) -> None:
    """Entry point registered in pyproject.toml as 'llm'."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    # ── Resolve preset ────────────────────────────────────────────────────
    try:
        preset = _resolve_preset(args)
    except (KeyError, RuntimeError, ValueError) as exc:
        _die(str(exc))
        return  # unreachable; _die calls sys.exit

    # ── Single-shot mode ──────────────────────────────────────────────────
    if args.prompt:
        _run_single_shot(args, preset)
    else:
        # Interactive shell
        from llm_cli.shell import run_shell
        run_shell(
            preset_name=preset["name"] if not args.url else None,
            model=args.model,
            system_prompt=args.system_prompt,
        )
        # If --url was passed we already have a resolved preset; hand it over
        # by starting shell with the ad-hoc preset already set.
        # But run_shell takes preset_name — if URL given, we need a different approach.
        # (Handled below)


def main(argv: Optional[list[str]] = None) -> None:  # type: ignore[no-redef]  # noqa: F811
    """Entry point registered in pyproject.toml as 'llm'."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    # ── Resolve preset (from --preset, --url, or default) ─────────────────
    try:
        preset = _resolve_preset(args)
    except (KeyError, RuntimeError, ValueError) as exc:
        _die(str(exc))
        return

    # ── Single-shot mode ──────────────────────────────────────────────────
    if args.prompt:
        _run_single_shot(args, preset)
        return

    # ── Interactive shell mode ────────────────────────────────────────────
    from llm_cli.shell import run_shell

    # If the user passed --url we synthesised an ad-hoc preset that isn't
    # saved to disk.  We pass it directly into run_shell via a slightly
    # different path: temporarily save it with a generated name so the shell
    # can look it up, OR (simpler) start with preset_name=None and let the
    # shell default, then override in state.  The cleanest approach:
    # always pass the preset name if it exists in config, otherwise save
    # the ad-hoc preset under a temporary name.
    if args.url:
        _run_shell_with_preset(preset, args.model, args.system_prompt)
    else:
        run_shell(
            preset_name=preset["name"],
            model=args.model,
            system_prompt=args.system_prompt,
        )


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _resolve_preset(args: argparse.Namespace) -> dict:
    """
    Determine which preset to use.

    Priority (highest → lowest):
      1. --url  (ad-hoc, not saved to disk)
      2. --preset NAME
      3. configured default preset
    """
    if args.url:
        # Build a transient preset from the command-line flags
        return {
            "name": "<ad-hoc>",
            "api_url": args.url.rstrip("/"),
            "api_type": args.api_type,
            "api_key": args.api_key,
            "default_model": args.model or "",
            "default_system_prompt": args.system_prompt,
        }

    name = args.preset or get_default_preset_name()
    preset = get_preset(name)  # raises KeyError if not found

    # Allow command-line API key override
    if args.api_key:
        preset = dict(preset)  # shallow copy — don't mutate disk data
        preset["api_key"] = args.api_key

    return preset


def _run_single_shot(args: argparse.Namespace, preset: dict) -> None:
    """Execute one prompt, print the response, and exit."""
    use_stream = not args.no_stream

    try:
        with LLMClient(preset) as client:
            response = client.send(
                args.prompt,
                model=args.model,
                system_prompt=args.system_prompt,
                stream=use_stream,
            )
        # If not streaming, response wasn't printed yet
        if not use_stream:
            print(response)
    except LLMError as exc:
        _die(str(exc))
    except KeyboardInterrupt:
        print()
        sys.exit(130)


def _run_shell_with_preset(
    preset: dict,
    model_override: Optional[str],
    system_override: Optional[str],
) -> None:
    """
    Start the interactive shell using an already-resolved preset dict.

    This is used when --url was given (ad-hoc preset, not on disk).
    We temporarily save it so the shell's lookup-by-name works,
    then clean up on exit.
    """
    import tempfile

    tmp_name = f"__adhoc_{id(preset)}"
    add_preset(
        name=tmp_name,
        api_url=preset["api_url"],
        api_type=preset["api_type"],
        api_key=preset.get("api_key"),
        default_model=preset.get("default_model", ""),
        default_system_prompt=preset.get("default_system_prompt"),
    )
    try:
        from llm_cli.shell import run_shell
        run_shell(
            preset_name=tmp_name,
            model=model_override,
            system_prompt=system_override,
        )
    finally:
        try:
            from llm_cli.config import remove_preset
            remove_preset(tmp_name)
        except Exception:
            pass


def _die(message: str) -> None:
    """Print an error message to stderr and exit with code 1."""
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
