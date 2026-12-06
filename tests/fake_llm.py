"""A deterministic stand-in LLM for tests (no network, no API key)."""

from __future__ import annotations


class StubLLM:
    """Returns a grounded, cited answer for any prompt."""

    def __init__(self, text: str | None = None) -> None:
        self.text = (
            text
            or "Employees may work remotely up to three days per week "
            "after completing 90 days, with manager approval. [S1]"
        )
        self.calls: list[str] = []

    def generate(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self.text
