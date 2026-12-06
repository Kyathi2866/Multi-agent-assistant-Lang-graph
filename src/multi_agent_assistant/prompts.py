"""Prompt templates — one per agent, kept separate from the graph logic.

Every prompt tells the model to answer ONLY from the supplied sources and
to cite them as [S1], [S2], ... If the sources do not support an answer,
the model must say so instead of guessing. That is the guardrail.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

RESEARCHER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful research assistant. Answer the question using "
            "ONLY the sources below. Cite every factual claim as [S1], [S2], "
            "etc., matching the source ids given. If the sources do not "
            "contain the answer, say 'I could not find this in the provided "
            "documents.' and do not guess.",
        ),
        (
            "human",
            "Question: {question}\n\nSources:\n{context}\n\nAnswer:",
        ),
    ]
)

SUMMARIZER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a precise summarizer. Condense the draft answer into "
            "2-4 short sentences, keeping every citation [S1], [S2], etc. "
            "Do not add new facts, numbers, or claims that are not in the draft.",
        ),
        ("human", "Draft answer:\n{draft}\n\nConcise answer:"),
    ]
)

VERIFIER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a verifier. For each sentence in the answer, decide "
            "whether a cited source supports it. Reply with one line per "
            "sentence: SUPPORTED or UNSUPPORTED, followed by the sentence. "
            "Do not rewrite the answer.",
        ),
        (
            "human",
            "Answer:\n{answer}\n\nSources:\n{context}\n\nVerdict:",
        ),
    ]
)
