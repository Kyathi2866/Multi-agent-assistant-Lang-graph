"""FastAPI app — POST /ask, GET /health.

Run with:  uvicorn multi_agent_assistant.app:app --reload
or:         python run.py
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from .config import load_settings
from .graph import MultiAgentAssistant
from .schemas import AskRequest, AskResponse, HealthResponse

logger = logging.getLogger("multi_agent_assistant")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(
    title="Multi-Agent Assistant (LangGraph)",
    description=(
        "Researcher -> Summarizer -> Verifier over sample documents. "
        "Answers are grounded in retrieved sources and flagged for "
        "escalation when a claim is unsupported."
    ),
    version="0.1.0",
)


@lru_cache(maxsize=1)
def get_assistant() -> MultiAgentAssistant:
    settings = load_settings()
    return MultiAgentAssistant(docs_dir=settings.docs_dir)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = load_settings()
    assistant = get_assistant()
    return HealthResponse(
        status="ok",
        llm_provider=settings.llm_provider,
        documents_loaded=len({c.document for c in assistant.chunks}),
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    started = time.monotonic()
    try:
        result = get_assistant().ask(request.question, top_k=request.top_k)
    except Exception as exc:  # pragma: no cover - defensive
        logger.exception("ask failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    logger.info(
        "ask question=%.80s confidence=%.2f escalate=%s latency_ms=%d",
        request.question,
        result.confidence,
        result.escalate,
        int((time.monotonic() - started) * 1000),
    )
    return result
