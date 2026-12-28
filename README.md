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
