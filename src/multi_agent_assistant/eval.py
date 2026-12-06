"""Simple groundedness / relevance evaluation (no API key needed).

Runs five sample questions through the graph in extractive mode and
checks, for each one:
  1. the expected document was retrieved in the top-k,
  2. the answer cites a source (a [S..] marker is present),
  3. confidence is at least 0.5 and nothing is flagged unsupported
     when the answer should be fully grounded.

Exit code 0 = all checks passed, 1 = at least one failed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multi_agent_assistant.graph import MultiAgentAssistant  # noqa: E402
from multi_agent_assistant.llm import MockLLMClient  # noqa: E402

CASES = [
    ("How many days per week can I work remotely?", "Remote Work Policy"),
    ("How long are customer records kept?", "Data Retention Guide"),
    ("When should a case be escalated to engineering?", "Support Escalation Guide"),
    ("Can I paste customer data into a public AI tool?", "Ai Use Policy"),
    ("How long are support tickets retained?", "Data Retention Guide"),
]


def main() -> int:
    assistant = MultiAgentAssistant(llm=MockLLMClient())
    failures = 0
    for question, expected_doc in CASES:
        result = assistant.ask(question)
        retrieved_docs = [s.document for s in result.sources]
        checks = {
            "expected doc retrieved": expected_doc in retrieved_docs,
            "answer cites a source": "[S" in result.answer,
            "confidence >= 0.5": result.confidence >= 0.5,
            "no unsupported claims": not result.unsupported_claims,
        }
        passed = all(checks.values())
        failures += 0 if passed else 1
        print(f"\nQ: {question}")
        print(f"  expected: {expected_doc} | retrieved: {retrieved_docs}")
        print(f"  confidence={result.confidence} escalate={result.escalate}")
        for name, ok in checks.items():
            print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"\n{len(CASES) - failures}/{len(CASES)} cases passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
