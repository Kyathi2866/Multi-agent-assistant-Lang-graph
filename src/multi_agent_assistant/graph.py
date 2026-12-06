"""The LangGraph: Researcher -> Summarizer -> Verifier.

State flows through three agents. The Verifier is deterministic — it
does not trust the LLM's word for it. It re-checks every sentence of the
final answer against the retrieved source text (token overlap) and sets
``escalate`` + lowers ``confidence`` when a claim is unsupported. That
check runs even in extractive (no-LLM) mode.
"""

from __future__ import annotations

import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .llm import LLMClient, MockLLMClient, get_llm_client
from .prompts import RESEARCHER_PROMPT, SUMMARIZER_PROMPT
from .retrieval import Chunk, RetrievedChunk, load_chunks, retrieve, tokens
from .schemas import AskResponse, SourceRef

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
REFUSAL = "I could not find this in the provided documents."


class AgentState(TypedDict, total=False):
    question: str
    top_k: int
    retrieved: list[RetrievedChunk]
    draft: str
    summary: str
    answer: str
    sources: list[SourceRef]
    confidence: float
    escalate: bool
    unsupported_claims: list[str]
    trace: list[str]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(text.strip()) if s.strip()]


def _format_context(retrieved: list[RetrievedChunk]) -> str:
    lines = []
    for i, item in enumerate(retrieved, start=1):
        lines.append(
            f"[S{i}] {item.chunk.document} — {item.chunk.section}: "
            f"{item.excerpt(max_chars=500)}"
        )
    return "\n".join(lines)


def _is_real_llm(llm: LLMClient) -> bool:
    return not isinstance(llm, MockLLMClient)


def _extractive_draft(retrieved: list[RetrievedChunk]) -> str:
    # Attach the citation to every sentence, so the Summarizer can pick
    # any sentence without losing its source.
    parts = []
    for i, item in enumerate(retrieved, start=1):
        excerpt = " ".join(item.chunk.text.split())
        for sentence in _sentences(excerpt):
            parts.append(f"[S{i}] {sentence}")
    return " ".join(parts)


class MultiAgentAssistant:
    """Owns the documents, the LLM client, and the compiled graph."""

    def __init__(
        self,
        docs_dir: str = "data/sample_docs",
        llm: LLMClient | None = None,
    ) -> None:
        self.docs_dir = docs_dir
        self.chunks: list[Chunk] = load_chunks(docs_dir)
        self.llm: LLMClient = llm or get_llm_client()
        self.graph = self._build_graph()

    # -- graph construction -------------------------------------------------
    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("researcher", self._researcher)
        graph.add_node("summarizer", self._summarizer)
        graph.add_node("verifier", self._verifier)
        graph.add_edge(START, "researcher")
        graph.add_edge("researcher", "summarizer")
        graph.add_edge("summarizer", "verifier")
        graph.add_edge("verifier", END)
        return graph.compile()

    # -- agents -------------------------------------------------------------
    def _researcher(self, state: AgentState) -> AgentState:
        question = state["question"]
        top_k = state.get("top_k", 3)
        retrieved = retrieve(question, self.chunks, top_k=top_k)
        sources = [
            SourceRef(
                id=f"S{i}",
                document=item.chunk.document,
                section=item.chunk.section,
                excerpt=item.excerpt(),
                score=item.score,
            )
            for i, item in enumerate(retrieved, start=1)
        ]
        trace = list(state.get("trace", []))
        trace.append(f"researcher: retrieved {len(retrieved)} chunk(s)")
        if not retrieved:
            return {**state, "retrieved": [], "sources": [], "draft": REFUSAL, "trace": trace}
        if _is_real_llm(self.llm):
            context = _format_context(retrieved)
            prompt = RESEARCHER_PROMPT.format(question=question, context=context)
            draft = self.llm.generate(prompt)
        else:
            draft = _extractive_draft(retrieved)
        return {**state, "retrieved": retrieved, "sources": sources, "draft": draft, "trace": trace}

    def _summarizer(self, state: AgentState) -> AgentState:
        draft = state.get("draft", "")
        trace = list(state.get("trace", []))
        trace.append("summarizer: condensed the draft answer")
        if draft == REFUSAL:
            return {**state, "summary": REFUSAL, "trace": trace}
        if _is_real_llm(self.llm):
            prompt = SUMMARIZER_PROMPT.format(draft=draft)
            summary = self.llm.generate(prompt)
        else:
            # Extractive mode: keep the sentences most relevant to the
            # question (token-overlap ratio), in their original order, so an
            # off-topic retrieved chunk does not leak into the answer.
            # If too few sentences clear the bar, fill with the earliest
            # sentences from the top-ranked chunk.
            question_tokens = tokens(state.get("question", ""))
            sentences = _sentences(draft)

            def _ratio(sentence: str) -> float:
                toks = tokens(sentence)
                if not toks or not question_tokens:
                    return 0.0
                return len(toks & question_tokens) / len(toks)

            ranked = sorted(
                range(len(sentences)), key=lambda i: _ratio(sentences[i]), reverse=True
            )
            chosen = [i for i in ranked if _ratio(sentences[i]) >= 0.15][:3]
            # Fill only from the top-ranked chunk ([S1]), never from a
            # lower-ranked chunk — a short, focused answer beats a padded one.
            for i in range(len(sentences)):
                if len(chosen) >= 3:
                    break
                if i not in chosen and sentences[i].startswith("[S1]"):
                    chosen.append(i)
            chosen = sorted(chosen[:3])
            summary = " ".join(sentences[i] for i in chosen) or draft
        return {**state, "summary": summary, "trace": trace}

    def _verifier(self, state: AgentState) -> AgentState:
        summary = state.get("summary", "")
        sources = state.get("sources", [])
        retrieved = state.get("retrieved", [])
        trace = list(state.get("trace", []))
        trace.append("verifier: checked every sentence against the sources")

        source_texts = [item.chunk.text for item in retrieved]
        sentences = _sentences(summary)
        unsupported: list[str] = []
        supported_count = 0

        if not retrieved:
            return {
                **state,
                "answer": summary,
                "confidence": 0.0,
                "escalate": True,
                "unsupported_claims": [],
                "trace": trace,
            }

        for sentence in sentences:
            if REFUSAL.lower() in sentence.lower():
                supported_count += 1
                continue
            # Citations are markers, not claims — strip them before checking.
            sentence_clean = re.sub(r"\[S\d+\]", "", sentence).strip()
            sentence_tokens = tokens(sentence_clean)
            if not sentence_tokens:
                supported_count += 1
                continue
            best = max(
                (
                    len(sentence_tokens & tokens(source))
                    / max(len(sentence_tokens), 1)
                    for source in source_texts
                ),
                default=0.0,
            )
            if best >= 0.30:
                supported_count += 1
            else:
                unsupported.append(sentence)

        total = max(len(sentences), 1)
        confidence = round(supported_count / total, 2)
        escalate = bool(unsupported) or confidence < 0.6
        answer = summary
        if escalate and unsupported:
            answer = (
                summary
                + " Note: I could not verify part of this answer from the "
                "provided documents — please check the sources or ask a human."
            )
        return {
            **state,
            "answer": answer,
            "confidence": confidence,
            "escalate": escalate,
            "unsupported_claims": unsupported,
            "trace": trace,
        }

    # -- public entry point -------------------------------------------------
    def ask(self, question: str, top_k: int = 3) -> AskResponse:
        result = self.graph.invoke(
            {"question": question, "top_k": top_k, "trace": []}
        )
        return AskResponse(
            answer=result.get("answer", REFUSAL),
            summary=result.get("summary", REFUSAL),
            sources=result.get("sources", []),
            confidence=result.get("confidence", 0.0),
            escalate=result.get("escalate", True),
            unsupported_claims=result.get("unsupported_claims", []),
            trace=result.get("trace", []),
        )
