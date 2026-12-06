# Multi-Agent Assistant with LangGraph

A small, honest portfolio project: three agents — **Researcher, Summarizer,
Verifier** — answer questions from a set of sample policy documents, using
LangGraph, RAG, tool/function calling, prompt templates, and structured
responses, behind a FastAPI API.

No production claims, no real users, no real company data. The documents in
`data/sample_docs/` are fictional samples written for this project. The
evaluation numbers here are for those sample questions only.

## Architecture

```
                ┌──────────────┐
                │  POST /ask   │
                │  FastAPI     │
                └──────┬───────┘
                       │ AskRequest (validated)
                       ▼
            ┌────────────────────┐
            │  LangGraph         │
            │                    │
            │  researcher ──────►│ retrieve_documents tool
            │      │              │ (RAG over data/sample_docs)
            │      ▼              │
            │  summarizer ──────►│ prompt template, concise answer
            │      │              │
            │      ▼              │
            │  verifier ────────►│ deterministic groundedness check
            │                    │ (token overlap vs. sources)
            └──────┬─────────────┘
                   │ AskResponse
                   ▼
      answer + summary + sources [S1..] + confidence + escalate flag
```

**What each agent does**

| Agent | Job |
|---|---|
| **Researcher** | Calls the `retrieve_documents` tool (RAG over the local sample docs), then drafts an answer citing sources as `[S1]`, `[S2]` — or says it could not find the answer. With an LLM key set, it uses the researcher prompt template; without one, it builds an extractive draft from the retrieved chunks. |
| **Summarizer** | Condenses the draft to 2–3 sentences, keeping every citation. It adds no new facts. In extractive mode it keeps the sentences most relevant to the question. |
| **Verifier** | Deterministic, not LLM-based: it re-checks every sentence of the final answer against the retrieved source text (token overlap). Unsupported sentences are listed in `unsupported_claims`, `confidence` drops, and `escalate` is set to `true` with a note in the answer. |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional — only if you want a real LLM
```

## How to run

```bash
python run.py
# open http://127.0.0.1:8000/docs
```

Without any API key the app runs in **extractive mode** — answers come
from the retrieved sample documents only, with no LLM call. That is the
mode the tests and the evaluation script use, so everything below works
offline.

To use a real LLM, set one of these in `.env` (never hardcode keys):

```bash
# OpenAI
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# or Azure OpenAI
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=<deployment-name>
AZURE_OPENAI_API_VERSION=2024-02-01
```

## Example

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How long are customer records kept?"}'
```

```json
{
  "answer": "[S1] Customer records are retained for seven years after the account is closed. [S1] After seven years, records are securely deleted unless a legal hold applies.",
  "summary": "[S1] Customer records are retained for seven years after the account is closed. [S1] After seven years, records are securely deleted unless a legal hold applies.",
  "sources": [
    {
      "id": "S1",
      "document": "Data Retention Guide",
      "section": "Customer Records",
      "excerpt": "Customer records are retained for seven years after the account is closed...",
      "score": 0.817
    }
  ],
  "confidence": 1.0,
  "escalate": false,
  "unsupported_claims": [],
  "trace": [
    "researcher: retrieved 3 chunk(s)",
    "summarizer: condensed the draft answer",
    "verifier: checked every sentence against the sources"
  ]
}
```

Try an unanswerable question, e.g. `"What is the office wifi password?"` —
you will get `escalate: true`, `confidence: 0.0`, and the answer
"I could not find this in the provided documents."

## Tests and evaluation

```bash
python -m pytest -q
python scripts/evaluate.py
```

- `pytest` — 10 tests, all run without an API key (the LLM call is mocked).
  Covers retrieval ranking, the full graph in extractive mode, the
  stub-LLM prompt path, the Verifier's escalation on unanswerable
  questions, and the FastAPI contract (`/health`, `/ask`, validation).
- `scripts/evaluate.py` — 5 sample questions; for each one it checks the
  expected document was retrieved, the answer cites a source, confidence
  is ≥ 0.5, and there are no unsupported claims. Exits non-zero on failure.

## Project structure

```
├── data/sample_docs/          fictional sample policies (NOT real company data)
├── scripts/evaluate.py        groundedness / relevance evaluation
├── src/multi_agent_assistant/
│   ├── app.py                 FastAPI app: POST /ask, GET /health
│   ├── config.py              env-based settings (OpenAI / Azure / none)
│   ├── graph.py               LangGraph: Researcher -> Summarizer -> Verifier
│   ├── llm.py                 LLM interface: OpenAI, Azure, Mock
│   ├── prompts.py             prompt templates (one per agent)
│   ├── retrieval.py           chunking + deterministic retrieval
│   ├── schemas.py             Pydantic request / response models
│   └── tools.py               retrieve_documents tool (LangChain @tool)
├── tests/                     pytest, mocked LLM, no API key needed
├── requirements.txt
├── run.py                     `python run.py` starts the API
└── README.md
```

## Swapping in a real vector store

`retrieval.py` is deliberately simple (token-overlap ranking over local
chunks) so the project runs anywhere. To use Azure AI Search, FAISS, or
Pinecone, replace `load_chunks` / `retrieve` with an embedding-based
retriever returning the same `RetrievedChunk` type — the graph, the
Verifier, and the API do not need to change.

## Resume bullet

Copy-paste (adjust to your own wording):

> Built a multi-agent document assistant with LangGraph (Researcher,
> Summarizer, and Verifier agents) over RAG-retrieved sample policies,
> with tool/function calling, prompt templates, and structured FastAPI
> responses including source citations, confidence scores, and
> escalation flags for unsupported claims; added groundedness/relevance
> evaluation and PyTest coverage that runs without an API key.

## License

MIT — see [LICENSE](LICENSE).
