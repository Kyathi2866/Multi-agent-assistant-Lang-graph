"""LLM access — one small interface, three backends.

- OpenAI (ChatOpenAI) when OPENAI_API_KEY is set.
- Azure OpenAI (AzureChatOpenAI) when AZURE_OPENAI_* is set.
- MockLLM when no key is set: deterministic, no network, used by the
  tests, the evaluation script, and the app's extractive mode.

The graph never imports an LLM client directly; it calls
``LLMClient.generate(prompt) -> str``. That is what makes the whole
pipeline testable without an API key.
"""

from __future__ import annotations

from typing import Protocol

from .config import Settings, load_settings


class LLMClient(Protocol):
    def generate(self, prompt: str) -> str: ...


class MockLLMClient:
    """Deterministic stand-in: echoes the prompt's sources, adds no facts.

    In extractive mode the graph does not rely on this text for facts —
    it builds the answer from retrieved chunks. This client exists so the
    LLM code path (prompt -> model -> text) is exercised in tests.
    """

    def generate(self, prompt: str) -> str:
        return (
            "Based on the provided sources: the answer is in the cited "
            "documents. See the source excerpts for the exact wording."
        )


class LangChainLLMClient:
    """Thin wrapper around a LangChain chat model."""

    def __init__(self, chat_model) -> None:
        self._model = chat_model

    def generate(self, prompt: str) -> str:
        message = self._model.invoke(prompt)
        return str(getattr(message, "content", message))


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """Pick a backend from the environment; fall back to the mock."""
    settings = settings or load_settings()
    try:
        if settings.llm_provider == "azure" and settings.azure_api_key:
            from langchain_openai import AzureChatOpenAI

            return LangChainLLMClient(
                AzureChatOpenAI(
                    api_key=settings.azure_api_key,
                    azure_endpoint=settings.azure_endpoint,
                    deployment_name=settings.azure_deployment,
                    api_version=settings.azure_api_version,
                    temperature=0,
                )
            )
        if settings.llm_provider == "openai" and settings.openai_api_key:
            from langchain_openai import ChatOpenAI

            return LangChainLLMClient(
                ChatOpenAI(
                    api_key=settings.openai_api_key,
                    model=settings.openai_model,
                    temperature=0,
                )
            )
    except Exception:  # pragma: no cover - missing/invalid key: fall back
        pass
    return MockLLMClient()
