# kora-grid

A FastAPI application that extracts documents, creates embeddings, and stores
them in Chroma.

## Docker setup

### 1. Prepare

Install and start Docker Desktop (or Docker Engine with the Compose plugin).
Create a local environment file if you do not already have one:

```bash
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env`. `HF_TOKEN` is optional for the
public embedding model. Do not commit `.env`.

### 2. Build and start

From the project directory:

```bash
docker compose up --build -d
docker compose ps
docker compose logs -f app
```

The first build downloads Python dependencies, including PyTorch, and can take
significant time and disk space. Open http://localhost:8000/docs for the API
documentation. The first document upload downloads the embedding model; the
model cache persists in a Docker volume. To leave the log viewer, press Ctrl+C.

### 3. Stop, restart, and reset

```bash
# Stop containers without deleting the database
docker compose down

# Start again, rebuilding if source or dependencies changed
docker compose up --build -d

# View logs for both services
docker compose logs -f
```

To **permanently delete all Chroma vectors and the downloaded model cache**:

```bash
docker compose down --volumes
docker compose up --build -d
```

The next upload downloads the model again. Resetting does not touch the old
`kora_db` directory described below.

### How it works

1. `Dockerfile` builds the API image using Python 3.12 and installs the
   dependencies from `uv.lock`. `.dockerignore` excludes local environments,
   secrets, and the old database from the build context.
2. `compose.yaml` starts two services: `app` for FastAPI and `chroma` for the
   database. Compose waits for Chroma's heartbeat before starting the API.
3. The application uses `CHROMA_HOST=chroma` and `CHROMA_PORT=8000` to
   connect over Compose's private network. On your computer, the API is at
   `localhost:8000` and Chroma is at `localhost:8001`; both published ports
   listen only on localhost. This setup is intended for local development.
4. Chroma writes to `/data` inside its container, backed by the Docker-managed
   `chroma_data` volume, not by a directory in this repository. Ordinary
   container restarts and `docker compose down` preserve this volume.
   The separate `model_cache` volume stores downloaded Hugging Face models.


### Run the API outside Docker

Start Chroma with `docker compose up -d chroma`, set `GROQ_API_KEY` in your
environment or `.env`, and run:

```bash
uv run fastapi dev
```

The API defaults to `localhost:8001` for Chroma outside Docker; override
`CHROMA_HOST` and `CHROMA_PORT` if needed.

### Stream a Groq response

Set `GROQ_API_KEY` in your environment before starting the server. Then send a
prompt to the `/chat` endpoint:

```bash
curl -N http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "tell me a little history about charlie chaplin"}'
```

The response is streamed as plain text using Groq's `openai/gpt-oss-120b` model.
An empty prompt returns HTTP 422, a missing API key returns HTTP 503, and a
failure to start the Groq request returns HTTP 502. If the upstream stream fails
after the response has started, the connection terminates and the response may
be incomplete.

### Answer questions about uploaded documents

After uploading documents, send a question and optional conversation history to
`/answer`:

```bash
curl http://localhost:8000/answer \
  -H "Content-Type: application/json" \
  -d '{"question":"What does it say?", "history":[{"role":"user","content":"Summarize the document."},{"role":"assistant","content":"It discusses the project."}]}'
```

The API embeds the question with the same model used for ingestion, retrieves
up to 10 closest chunks, and sends them with the history and question to Groq.
The response is JSON: `{"answer": "..."}`. History is supplied by the caller
and is not stored. Invalid input returns HTTP 422, a missing collection returns
HTTP 404, a missing Groq API key returns HTTP 503, and a failed or empty Groq
response returns HTTP 502.

### Upload and extract a document

Send a Markdown (`.md` or `.markdown`), PDF, or Word (`.docx`) file:

```bash
curl -X POST http://localhost:8000/ingest -F "file=@document.pdf"
```

Extracted text is split into chunks and embedded locally using the
`sentence-transformers/all-MiniLM-L6-v2` model. Chunks are stored in the
Chroma collection. **Each upload replaces the entire collection**, including
chunks from previous uploads.
To upload multiple files, repeat the `file` field:

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@document.pdf" -F "file=@notes.md"
```

The response is an object containing `results` and `errors`
arrays. Successful results retain their input order; each error includes the
filename, a zero-based input `index`, a `status_code`, and `detail`. A batch
reports individual extraction errors in the response.

Original files are not stored. Markdown must be UTF-8; PDF extraction requires selectable
text (no OCR), and encrypted PDFs are not supported. DOCX extraction includes
body paragraphs and tables. Unsupported extensions return HTTP 415; unreadable
documents and documents without extractable text return HTTP 422.

### Deploy to FastAPI Cloud

Sign up and log in at https://fastapicloud.com, then deploy with:

```bash
uv run fastapi deploy
```

## RAG evaluations

The runner uses `evaluation/evaluation_dataset.json` and the existing Chroma
collection. It does **not** ingest the evaluation answers into the knowledge base
or replace your documents.

### Setup and run

```bash
uv sync --group eval
docker compose up -d chroma
# Start Ollama and download the local judge (once).
ollama pull llama3.2

# Fast retrieval-only baseline: no answer generation or judge calls.
uv run --group eval python -m evaluation.run --retrieval-only --open

# Full evaluation: Groq answers + local Ragas judge.
uv run --group eval python -m evaluation.run --open
```

Ingest the knowledge-base documents first using `/ingest`. Filenames must contain
their source IDs, for example `KG-002_Products_and_Services.md`. Source IDs come
from filenames, **not** mentions of other documents inside a chunk.
Chroma defaults to `localhost:8001`; non-empty `CHROMA_HOST`, `CHROMA_PORT`, and
`GROQ_API_KEY` values are read from your environment or `.env`.
The runner executes the same retrieval and answer-generation code as `/answer`,
without needing the FastAPI server. The exact retrieved excerpts used to
generate an answer are also used to judge its faithfulness.

### Scores and dashboard

Each run writes `evaluation/results/dashboard.html` and `results.json`, updated
after every question. Open the HTML directly in a browser (no server needed),
or use `--open`. The dark dashboard shows five percentage cards, the number of
scored questions, and expandable per-question answers, sources, and errors.
JSON includes aggregate means/counts plus the individual scores, answers, and
retrieved contexts. Generated results are gitignored; they may contain private
knowledge-base text.

Default **k=10** for both retrieval metrics:

| Metric | Definition |
| --- | --- |
| Recall@10 | Distinct expected source documents found in the top 10 chunks / total distinct expected source documents |
| Precision@10 | Number of the top 10 chunks whose source is expected / 10 |
| Faithfulness | Ragas `Faithfulness`: support for the answer's claims in the retrieved excerpts |
| Correctness | Ragas `AnswerCorrectness`: factual agreement with `ground_truth` (75%) and embedding similarity (25%) |
| Relevance | Ragas `AnswerRelevancy`: question/answer relevance, using generated questions and embeddings |

Retrieval uses the dataset's `expected_sources` labels. These are **source-level
proxies**, not chunk-level relevance judgments: a chunk from an expected document
counts as relevant even if it is not the answering passage. Recall deduplicates
source IDs; precision counts chunk slots, including different chunks from the
same document. If fewer than 10 chunks are retrieved, precision still divides
by 10. The dashboard also shows the best attainable precision given how many
chunks exist for the expected documents.

`None documented` cases have undefined retrieval metrics and are excluded from
retrieval averages. All cases, **including abstentions**, are sent to the three
Ragas metrics. Standard Ragas relevancy can penalize a correctly non-committal
answer, so inspect abstention cases separately in the details/JSON. Review the
dataset labels when documents change; the judge does not repair ground truth.
Means are macro averages over scored questions. Undefined/failed scores are
shown as missing, not zero; errors are displayed and cause a nonzero exit code.
Display colours (green ≥92%, orange <85%) are not acceptance thresholds.

### Smaller runs, resume, and judge configuration

```bash
# Smoke-test a single case before a full run.
uv run --group eval python -m evaluation.run --ids CAL-01 --open

# First three cases; change k if desired (1–10).
uv run --group eval python -m evaluation.run --limit 3 -k 10 --open

# Resume the same command/selection, reusing answers and successful scores.
uv run --group eval python -m evaluation.run --limit 3 -k 10 --resume --open
```

Each new run replaces the previous output. Copy the results elsewhere if you
want to retain a comparison. Resume requires the same dataset selection, corpus,
k, and model configuration; it retries missing scores and rejects incompatible
results. It also checks that retrieved contexts still match before reusing an
answer. An interrupted question may need to be rerun.

The default judge is the local Ollama `llama3.2` model, using schema-enforced
structured outputs. The judge and embedding model run locally; answer generation
still sends retrieved excerpts to Groq as `/answer` normally does. Local judges
are slower and less reliable than strong hosted judges; scores are estimates,
not objective guarantees. Both embeddings for Ragas metrics and pipeline
retrieval use `sentence-transformers/all-MiniLM-L6-v2`.

To select another OpenAI-compatible judge, set these in `.env` (or export them):

```dotenv
EVAL_JUDGE_MODEL=llama3.2
EVAL_JUDGE_BASE_URL=http://localhost:11434/v1
EVAL_JUDGE_API_KEY=ollama
```

The judge endpoint must support JSON-schema structured outputs. For a hosted
judge, use its actual model, URL, and key; never commit keys. A full 40-case run
makes 40 Groq answer calls plus hundreds of judge calls, so allow for rate limits,
local runtime, and any hosted costs. `--retrieval-only` needs neither a judge nor
a Groq key.

Run the focused offline tests without calling Groq or Ollama:

```bash
uv run --group eval python -m unittest discover -s tests -p test_evaluation.py
```

## Project Structure

- `main.py` - FastAPI application and router registration
- `controllers/` - HTTP endpoints, request validation, and response handling
- `services/` - Application logic and Groq integration
- `compose.yaml` - API, Chroma, networking, and persistent volumes
- `Dockerfile` - API image build
- `pyproject.toml` - Project dependencies

## Learn More

- [FastAPI Documentation](https://fastapi.tiangolo.com)
- [FastAPI Cloud](https://fastapicloud.com)
