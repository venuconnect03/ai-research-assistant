# AI Research Assistant

A LangGraph agent that plans a research task, searches the web, checks whether the findings are sufficient, asks for human approval before researching further, and writes a cited Markdown report.

## Features

- Research planning and report writing with Gemini
- Web search with Tavily
- Research and report evaluation with a local model (Qwen 2.5 7B on Ollama)
- Human-in-the-loop approval using LangGraph interrupts
- State checkpointing in SQLite
- Citation check that matches cited URLs against collected sources
- Retries with exponential backoff for model and search calls
- Command-line app and FastAPI service

## Workflow

```mermaid
flowchart TD
    A[Plan research] --> B[Search the web]
    B --> C[Evaluate research]
    C -->|sufficient or round limit reached| F[Generate report]
    C -->|gaps found| D{Human approval}
    D -->|approve| E[Additional research]
    D -->|reject| F
    E --> C
    F --> G[Evaluate report]
    G --> H[Validate citations]
    H --> I[Save report]
```

## Setup

You need Python 3.10 or later, [Ollama](https://ollama.com), a Gemini API key and a Tavily API key.

1. Clone the repository and open its folder.
2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```

3. Install the dependencies and download the evaluation model:

   ```bash
   pip install -r requirements.txt
   ollama pull qwen2.5:7b
   ```

4. Create a `.env` file in the project folder:

   ```text
   GEMINI_API_KEY=your_key_here
   TAVILY_API_KEY=your_key_here
   RESEARCH_API_KEY=choose_a_secret
   ```

   `RESEARCH_API_KEY` is needed only for the API.

## Usage

### Command line

```bash
python app.py
```

Enter a question, and answer `approve` or `reject` if asked. The report is saved to `research_report.md`.

### API

```bash
uvicorn api:app --reload
```

Interactive documentation is at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Health check |
| POST | `/research` | Start a research task |
| POST | `/research/{thread_id}/approval` | Approve or reject more research |

The POST endpoints require an `X-API-Key` header.

```bash
curl -X POST http://127.0.0.1:8000/research \
  -H "X-API-Key: your_secret" \
  -H "Content-Type: application/json" \
  -d '{"query": "What are AI agents?"}'
```

If the response status is `awaiting_approval`, use the returned `thread_id`:

```bash
curl -X POST http://127.0.0.1:8000/research/THREAD_ID/approval \
  -H "X-API-Key: your_secret" \
  -H "Content-Type: application/json" \
  -d '{"decision": "approve"}'
```

## Tests

```bash
python -m unittest test_app
```

## Limitations

- The citation check confirms that a URL was collected, not that the source supports the claim.
- Evaluation scores come from a small local model and are only a rough guide.
- Each run overwrites `research_report.md`.