# Code Engine for Bug Fixing

A Python-based agent that helps non-technical users fix bugs and make changes to codebases through natural language requests.

This POC was created as part of the [Dust](https://dust.tt/) AI Agents Hackathon in Paris.

## Features

- Uses LLM to analyze and fix code issues
- Git integration: every request is committed and pushed to its own branch, ready for review
- Reads, edits and creates files, only inside the codebase
- REST API for integration with other applications

## Setup

You need Python 3.11 or later, and git.

1. Clone the repository
2. Install dependencies:
   ```
   pip install -r requirements.txt -c constraints.txt
   ```
   `constraints.txt` pins every indirect dependency to a tested version.
3. Copy `.env.example` to `.env` and fill it in:
   ```
   MODEL_ID=anthropic/claude-sonnet-5-6
   API_KEY=your_api_key
   CODEBASE_PATH=/path/to/codebase
   API_TOKEN=a_long_random_secret
   ```
   `MODEL_ID` is a [LiteLLM model name](https://docs.litellm.ai/docs/providers), for a model that supports tool calling.
   `CODEBASE_PATH` must be a git checkout with a remote to pull from and push to.
   `API_TOKEN` is only needed for the API server. You can generate one with
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

## Usage

### As a command-line tool:
```
python agent.py "fix the button click handler in main.js"
```

It prints the agent's steps, then a summary and the branch that was pushed.

### As an API server:
```
python api.py
```

Then send POST requests to `/api/run` with the headers `Authorization: Bearer <API_TOKEN>` and
`Content-Type: application/json`, and a JSON body (`context` is optional):
```json
{
  "query": "fix the button click handler in main.js",
  "context": "additional context about the application"
}
```

The response contains a summary and the branch that was pushed (`null` if nothing was pushed):
```json
{
  "result": "Fixed the click handler in main.js",
  "branch": "bugfix-agent/20250418-110925-a1b2c3"
}
```

Errors are returned as `{"error": "..."}`:

| Status | Meaning |
|---|---|
| 400 | The body isn't a valid JSON object, `query` is missing, or a value isn't text |
| 401 | The token is missing or wrong |
| 409 | The checkout has uncommitted changes, or an interrupted run left it on its branch |
| 413 | The body is larger than 1 MB |
| 500 | The agent failed: the server log has the details |
| 503 | `API_TOKEN` is not set on the server |

`GET /health` returns `{"status": "ok"}` and needs no token.

The server listens on `127.0.0.1:5000`. Set `API_HOST` to listen on another address.
Requests are processed one at a time, because they all edit the same checkout.

## Branches

Each run pulls the branch checked out in `CODEBASE_PATH`, creates a `bugfix-agent/...` branch from it,
then goes back to the original branch. Merging is up to you.

- Use a dedicated clone: a run refuses to start if there are uncommitted changes.
- If a run stops before committing, its changes are committed to its branch in the local checkout only.

## Security

- The agent never pushes to your base branch, but it uses your git credentials.
  Protect important branches on the remote as well.
- File tools only reach files inside `CODEBASE_PATH`, and never `.git`.
- Git hooks are disabled for the agent's git commands, so pre-commit checks do not run.
- The model can only call the tools in `agent.py`: it cannot run its own code or shell commands.
- Files in the codebase, including any secrets in them, can be sent to the model provider.
- Pushing a branch can start your CI, which then runs code the agent changed. Limit what CI can access on `bugfix-agent/` branches.

## Technical Details

- Built with smolagents' `ToolCallingAgent` from HuggingFace
- Uses LiteLLM for model access
- Git operations handled through subprocess, relying on a user being authenticated on the system

## Testing

The project has a two-tier test suite that never calls paid LLM APIs.

### Install test dependencies

```
pip install -r requirements-dev.txt -c constraints.txt
```

### Unit tests (default)

```bash
pytest
```

Runs the real agent on temporary git repositories, with only the LLM scripted — no network, no GPU, no API key needed.

### E2E / integration tests

These exercise the real `smolagents → LiteLLM → HTTP` pipeline against a local server.

```bash
# Mock OpenAI-compatible server (spun up in-process, no GPU needed)
pytest -m e2e

# Real Ollama (requires: ollama serve + ollama pull smollm2:135m)
pytest -m ollama

# Real LM Studio (requires: LM Studio running on port 1234)
pytest -m lmstudio

# All integration tests at once
pytest -m "e2e or ollama or lmstudio"
```

The Ollama and LM Studio tests auto-skip when the server is not reachable.

GitHub Actions runs the unit and mock-server tests on every pull request.

### Updating dependencies

Change the versions in `requirements.txt`, then refresh the pinned ones with [uv](https://docs.astral.sh/uv/):

```bash
uv pip compile requirements-dev.txt --universal --python-version 3.11 --upgrade -o constraints.txt
```

## Next steps

In order to improve the agent's capabilities for medium and large code base, we would need to have some kind of codebase embedding and RAG.
