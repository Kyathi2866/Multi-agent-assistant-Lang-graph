"""Start the API server:  python run.py  (then open http://127.0.0.1:8000/docs)"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# Load .env if present (no keys are ever hardcoded).
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:
    pass

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "multi_agent_assistant.app:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
