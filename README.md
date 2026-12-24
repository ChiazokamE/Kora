# kora-grid

A project created with FastAPI CLI.

## Quick Start

### Start the development server

```bash
uv run fastapi dev
```

Visit http://localhost:8000

### Stream a Groq response

Set `GROQ_API_KEY` in your environment before starting the server. Then send a
prompt to the `/chat` endpoint:

```bash
curl -N http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "tell me a little history about charlie chaplin"}'
```

The response is streamed as plain text using Groq's `openai/gpt-oss-20b` model.
An empty prompt returns HTTP 422, a missing API key returns HTTP 503, and a
failure to start the Groq request returns HTTP 502. If the upstream stream fails
after the response has started, the connection terminates and the response may
be incomplete.

### Upload and extract a document

Send a Markdown (`.md` or `.markdown`), PDF, or Word (`.docx`) file:

```bash
curl -X POST http://localhost:8000/ingest -F "file=@document.pdf"
```

Set `GROQ_API_KEY` in the server's environment before uploading. Extracted
document text is sent to Groq's `openai/gpt-oss-20b` model for chunking.
If Groq reports a JSON generation failure, the service retries and may split
the document into overlapping sections; persistent failures are reported.
The response contains the filename, extracted text, and a `chunks` array.
Chunks target about 1,000 characters, with up to 100 characters of overlap.
To upload multiple files, repeat the `file` field:

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@document.pdf" -F "file=@notes.md"
```

For multiple files, the response is an object containing `results` and `errors`
arrays. Successful results retain their input order; each error includes the
filename, a zero-based input `index`, a `status_code`, and `detail`. A batch
returns HTTP 200 even if some or all files fail. A single-file request retains
the original response and error status codes.

Files are not stored or indexed. Markdown must be UTF-8; PDF extraction requires selectable
text (no OCR), and encrypted PDFs are not supported. DOCX extraction includes
body paragraphs and tables. Unsupported extensions return HTTP 415; unreadable
documents and documents without extractable text return HTTP 422.
Missing Groq configuration returns HTTP 503; a failed Groq request or invalid
model response returns HTTP 502. Batch responses report these errors per file.

### Deploy to FastAPI Cloud

Sign up and log in at https://fastapicloud.com, then deploy with:

```bash
uv run fastapi deploy
```

## Project Structure

- `main.py` - FastAPI application and router registration
- `controllers/` - HTTP endpoints, request validation, and response handling
- `services/` - Application logic and Groq integration
- `database/` - Place for future database connections and persistence; no database is configured yet
- `pyproject.toml` - Project dependencies

## Learn More

- [FastAPI Documentation](https://fastapi.tiangolo.com)
- [FastAPI Cloud](https://fastapicloud.com)
