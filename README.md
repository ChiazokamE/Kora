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
