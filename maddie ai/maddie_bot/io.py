"""Input/output adapters for interacting with the Maddie AI bot."""

from __future__ import annotations

import sys
from typing import List, Protocol


class IOAdapter(Protocol):
    """Basic interface used by graph nodes to communicate with users."""

    def send(self, message: str) -> None: ...

    def ask_text(self, prompt: str) -> str: ...

    def ask_choice(self, prompt: str, options: List[str]) -> str: ...

    def ask_confirmation(self, prompt: str, default: bool = True) -> bool: ...


class ConsoleIO(IOAdapter):
    """Simple stdio adapter so we can manually test the graph locally."""

    def __init__(self, *, interactive: bool | None = None) -> None:
        if interactive is None:
            interactive = sys.stdin.isatty()
        self._interactive = interactive
        try:
            from rich import print  # type: ignore

            self._printer = print
        except Exception:  # pragma: no cover - optional dependency
            self._printer = print

    def send(self, message: str) -> None:
        self._printer(f"[bot] {message}")

    def ask_text(self, prompt: str) -> str:
        if not self._interactive:
            self._printer(f"[auto-input] {prompt.strip()} -> placeholder response")
            return "Auto-generated response"
        try:
            return input(f"[user prompt] {prompt.strip()} ")
        except EOFError:
            self._printer("[auto-input] EOF encountered, returning placeholder text.")
            return "Auto-generated response"

    def ask_choice(self, prompt: str, options: List[str]) -> str:
        self._printer(f"[bot] {prompt}")
        for idx, option in enumerate(options, start=1):
            self._printer(f"  {idx}. {option}")
        if not self._interactive:
            selection = options[0] if options else "Book service"
            self._printer(f"[auto-input] Selected default option: {selection}")
            return selection
        while True:
            try:
                raw = input("[choice #] ").strip()
            except EOFError:
                selection = options[0] if options else "Book service"
                self._printer(f"[auto-input] EOF; using {selection}")
                return selection
            if raw.isdigit():
                index = int(raw) - 1
                if 0 <= index < len(options):
                    selection = options[index]
                    self._printer(f"[user] {selection}")
                    return selection
            if raw:
                # allow freeform answer for intents outside suggestions
                self._printer(f"[user] {raw}")
                return raw
            self._printer("Please enter a valid option number or text.")

    def ask_confirmation(self, prompt: str, default: bool = True) -> bool:
        suffix = "[Y/n]" if default else "[y/N]"
        if not self._interactive:
            self._printer(f"[auto-input] Confirmation default -> {default}")
            return default
        while True:
            try:
                raw = input(f"[confirm] {prompt} {suffix} ").strip().lower()
            except EOFError:
                self._printer(f"[auto-input] EOF; returning default {default}")
                return default
            if not raw:
                return default
            if raw in {"y", "yes"}:
                return True
            if raw in {"n", "no"}:
                return False
            self._printer("Please answer with 'y' or 'n'.")

