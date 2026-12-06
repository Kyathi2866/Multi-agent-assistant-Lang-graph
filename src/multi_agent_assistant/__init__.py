"""Multi-agent assistant with LangGraph.

Three agents, one graph:
- Researcher: retrieves relevant sample documents (RAG).
- Summarizer: turns the retrieved evidence into a concise answer.
- Verifier: checks that answer against the sources and flags anything
  unsupported, instead of letting it through unchecked.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
