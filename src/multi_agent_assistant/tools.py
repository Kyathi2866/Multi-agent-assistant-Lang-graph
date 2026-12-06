"""Tools the Researcher agent can call.

Each tool is a LangChain ``@tool`` so the graph (and a future agent loop)
can call it by name, with a typed schema and a description the model can
read. The retrieval tool is the only tool that touches the documents.
"""

from __future__ import annotations

from langchain_core.tools import tool

from .retrieval import Chunk, RetrievedChunk, load_chunks, retrieve

_CHUNKS: list[Chunk] | None = None


def _get_chunks(docs_dir: str) -> list[Chunk]:
    global _CHUNKS
    if _CHUNKS is None:
        _CHUNKS = load_chunks(docs_dir)
    return _CHUNKS


def make_retrieve_tool(docs_dir: str):
    """Build the retrieve_documents tool bound to one docs directory."""

    @tool("retrieve_documents")
    def retrieve_documents(question: str, top_k: int = 3) -> str:
        """Search the sample policy documents for passages relevant to a question.

        Args:
            question: The user's question, in plain language.
            top_k: How many passages to return (1-5).
        """
        chunks = _get_chunks(docs_dir)
        results = retrieve(question, chunks, top_k=top_k)
        if not results:
            return "No relevant passages found in the sample documents."
        lines = []
        for i, item in enumerate(results, start=1):
            lines.append(
                f"[S{i}] {item.chunk.document} — {item.chunk.section} "
                f"(score {item.score}): {item.excerpt()}"
            )
        return "\n".join(lines)

    return retrieve_documents


# Re-exported for tests that want the raw retrieval result, not the tool text.
__all__ = ["make_retrieve_tool", "retrieve", "load_chunks", "RetrievedChunk"]
