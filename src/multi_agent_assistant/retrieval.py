"""Retrieval over the local sample documents.

No external vector store and no API key are needed here: documents are
chunked by section, scored by token overlap with the question (with a
small bonus for exact-phrase matches), and ranked. This keeps retrieval
deterministic and testable, and it is easy to swap in Azure AI Search,
FAISS or Pinecone later — see README.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "how", "when",
    "where", "who", "why", "does", "do", "did", "can", "could", "should",
    "would", "will", "of", "to", "in", "on", "for", "and", "or", "with",
    "by", "at", "from", "it", "its", "this", "that", "i", "me", "my",
    "we", "you", "your", "please", "tell", "about", "long", "many", "much",
}


def tokens(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in STOPWORDS and len(word) > 1
    }


@dataclass
class Chunk:
    document: str
    section: str
    text: str

    @property
    def tokens(self) -> set[str]:
        return tokens(self.text)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float

    def excerpt(self, max_chars: int = 280) -> str:
        text = " ".join(self.chunk.text.split())
        return text if len(text) <= max_chars else text[:max_chars].rstrip() + "…"


def load_chunks(docs_dir: str | Path) -> list[Chunk]:
    """Load every .md file in docs_dir, one chunk per ## section."""
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        document = path.stem.replace("-", " ").title()
        section = document
        buffer: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                if buffer:
                    chunks.append(Chunk(document, section, "\n".join(buffer)))
                    buffer = []
                section = line[3:].strip()
            elif line.startswith("> ") or line.startswith("# "):
                continue  # skip the sample-data disclaimer / title line
            else:
                buffer.append(line)
        if buffer:
            chunks.append(Chunk(document, section, "\n".join(buffer)))
    return [c for c in chunks if c.text.strip()]


def retrieve(question: str, chunks: list[Chunk], top_k: int = 3) -> list[RetrievedChunk]:
    """Rank chunks by token overlap with the question."""
    query_tokens = tokens(question)
    scored: list[RetrievedChunk] = []
    for chunk in chunks:
        chunk_tokens = chunk.tokens
        if not query_tokens or not chunk_tokens:
            continue
        overlap = len(query_tokens & chunk_tokens)
        if overlap == 0:
            continue
        score = overlap / max(len(query_tokens), 1)
        # Small bonus when the question's words appear together in the chunk.
        if any(
            phrase in chunk.text.lower()
            for phrase in _phrases(question)
        ):
            score = min(1.0, score + 0.15)
        scored.append(RetrievedChunk(chunk, round(min(1.0, score), 3)))
    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:top_k]


def _phrases(question: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", question.lower()) if w not in STOPWORDS]
    return [" ".join(words[i : i + 2]) for i in range(len(words) - 1)]
