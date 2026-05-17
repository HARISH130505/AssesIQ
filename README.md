# AssesIQ — SHL Assessment Recommender Agent

A stateless, retrieval-grounded FastAPI conversational recommendation agent for SHL assessments.

## Architecture

```
User Request → Intent Extraction (Gemini) → Hybrid Retrieval (Semantic + Keyword)
             → Grounded Generation (Gemini) → Hallucination Guard → JSON Response
```

**Key Design Decisions:**
- **Stateless**: Full conversation history sent each turn — no server-side state.
- **Retrieval-First**: All recommendations come from a curated 100-item SHL catalog. The LLM is only used for intent understanding and response generation — never for inventing assessments.
- **Hybrid Search**: 0.7 semantic (sentence-transformers) + 0.3 keyword (term frequency) for max Recall@10.
- **Hallucination Guard**: Post-generation cross-reference ensures every name/URL exists in catalog.

## Setup

```bash
# 1. Create virtual environment (use standard Python, NOT MSYS2)
py -3.12 -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate catalog
python create_catalog.py

# 4. Create .env with your Gemini API key
echo GEMINI_API_KEY=your_key_here > .env

# 5. Run
uvicorn main:app --host 0.0.0.0 --port 8000
```

## API Endpoints

### `GET /health`
Returns `{"status": "ok"}`.

### `POST /chat`
```json
{
  "messages": [
    {"role": "user", "content": "I need a Java developer test"}
  ]
}
```

**Response:**
```json
{
  "reply": "Here are recommended assessments...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://...", "test_type": "Skills"}
  ],
  "end_of_conversation": false
}
```

## Project Structure

| File | Purpose |
|------|---------|
| `main.py` | FastAPI app with `/health` and `/chat` endpoints |
| `agent.py` | Core agent: intent extraction → retrieval → generation |
| `retrieval.py` | Hybrid semantic + keyword search over catalog |
| `models.py` | Strict Pydantic schemas for evaluator compliance |
| `prompts.py` | System prompts with explicit JSON schema enforcement |
| `config.py` | Environment variable management |
| `catalog.json` | 100 curated SHL assessments |
| `test_evaluator.py` | Local test suite (vague, specific, refinement, injection) |

## Deployment (Render)

Configured via `render.yaml` and `Procfile`. Set `GEMINI_API_KEY` as an environment variable.
