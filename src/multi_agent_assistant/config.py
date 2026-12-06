"""Configuration — read from the environment, never hardcoded.

Supported LLM setups (pick one, or none for extractive / mock mode):
- OpenAI:            OPENAI_API_KEY, OPENAI_MODEL (default gpt-4o-mini)
- Azure OpenAI:      AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT,
                     AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION

With no key set, the app runs in extractive mode: answers are built from
the retrieved sample documents only, with no LLM call. That is the mode
the tests and the evaluation script use.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "none"  # "openai" | "azure" | "none"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    azure_api_key: str | None = None
    azure_endpoint: str | None = None
    azure_deployment: str | None = None
    azure_api_version: str = "2024-02-01"
    docs_dir: str = "data/sample_docs"
    default_top_k: int = 3


def load_settings() -> Settings:
    """Load settings from the environment (a .env file is loaded by run.py)."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if not provider:
        if os.getenv("AZURE_OPENAI_API_KEY"):
            provider = "azure"
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        else:
            provider = "none"
    return Settings(
        llm_provider=provider,
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        azure_api_key=os.getenv("AZURE_OPENAI_API_KEY") or None,
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT") or None,
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT") or None,
        azure_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
        docs_dir=os.getenv("DOCS_DIR", "data/sample_docs"),
        default_top_k=int(os.getenv("DEFAULT_TOP_K", "3")),
    )
