from fastapi.testclient import TestClient

from multi_agent_assistant.app import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents_loaded"] >= 4


def test_ask_returns_structured_answer():
    response = client.post(
        "/ask",
        json={"question": "How long are customer records kept?", "top_k": 3},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["sources"], "should cite at least one source"
    assert body["sources"][0]["document"] == "Data Retention Guide"
    assert "[S" in body["answer"]
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["escalate"], bool)
    assert "researcher" in " ".join(body["trace"])


def test_ask_rejects_too_short_question():
    response = client.post("/ask", json={"question": "hi"})
    assert response.status_code == 422


def test_ask_rejects_top_k_out_of_range():
    response = client.post(
        "/ask", json={"question": "How long are customer records kept?", "top_k": 99}
    )
    assert response.status_code == 422
