from multi_agent_assistant.graph import MultiAgentAssistant
from multi_agent_assistant.llm import MockLLMClient
from multi_agent_assistant.retrieval import load_chunks, retrieve


def test_remote_work_question_retrieves_remote_work_policy():
    chunks = load_chunks("data/sample_docs")
    assert chunks, "sample documents should load"
    results = retrieve("How many days per week can I work remotely?", chunks, top_k=3)
    assert results
    assert results[0].chunk.document == "Remote Work Policy"


def test_data_retention_question_retrieves_retention_guide():
    chunks = load_chunks("data/sample_docs")
    results = retrieve("How long are customer records kept?", chunks, top_k=3)
    assert results
    assert results[0].chunk.document == "Data Retention Guide"


def test_unrelated_question_retrieves_nothing():
    chunks = load_chunks("data/sample_docs")
    results = retrieve("zzzzqqq blorp fnord", chunks, top_k=3)
    assert results == []


def test_extractive_answer_is_grounded_and_not_escalated():
    assistant = MultiAgentAssistant(llm=MockLLMClient())
    result = assistant.ask("How many days per week can I work remotely?")
    assert result.sources
    assert result.sources[0].document == "Remote Work Policy"
    assert "[S1]" in result.answer
    assert result.confidence >= 0.5
    assert result.escalate is False
    assert result.unsupported_claims == []
    assert result.trace == [
        "researcher: retrieved 3 chunk(s)",
        "summarizer: condensed the draft answer",
        "verifier: checked every sentence against the sources",
    ]


def test_unanswerable_question_escalates():
    assistant = MultiAgentAssistant(llm=MockLLMClient())
    result = assistant.ask("zzzzqqq blorp fnord")
    assert result.escalate is True
    assert result.confidence == 0.0
    assert "could not find" in result.answer.lower()
