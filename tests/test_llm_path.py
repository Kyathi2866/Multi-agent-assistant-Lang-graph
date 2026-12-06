from multi_agent_assistant.graph import MultiAgentAssistant
from tests.fake_llm import StubLLM


def test_stub_llm_path_uses_prompt_templates():
    assistant = MultiAgentAssistant(llm=StubLLM())
    result = assistant.ask("How many days per week can I work remotely?")
    # The stub is used by both Researcher and Summarizer.
    assert len(assistant.llm.calls) == 2
    assert "three days per week" in result.answer
    assert result.confidence >= 0.5
    assert result.escalate is False
