# Code Engine for Bug Fixing

A Python-based agent that helps non-technical users fix bugs and make changes to codebases through natural language requests.

This POC was created as part of the [Dust](https://dust.tt/) AI Agents Hackathon in Paris.

## Features

- Uses LLM to analyze and fix code issues
- Git integration: every request is committed and pushed to its own branch, ready for review
- File management capabilities (read/write)
- REST API for integration with other applications

## Setup

1. Clone the repository
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Create a `.env` file with the following variables:
   ```
   MODEL_ID=your_model_name
   API_KEY=your_api_key
   CODEBASE_PATH=/path/to/codebase
   API_TOKEN=a_long_random_secret
   ```
   `CODEBASE_PATH` must be a git checkout with a remote to pull from and push to.
   `API_TOKEN` is only needed for the API server. You can generate one with
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

## Usage

### As a command-line tool:
```
python agent.py "fix the button click handler in main.js"
```

### As an API server:
```
python api.py
```

Then send POST requests to `/api/run` with the headers `Authorization: Bearer <API_TOKEN>` and
`Content-Type: application/json`, and a JSON body:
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
- The model's Python code runs in smolagents' local executor, which is not a security sandbox.
  Run the agent in a container before exposing it to people you don't trust.

## Technical Details

- Built with smolagents from HuggingFace
- Uses LiteLLM for model access
- Git operations handled through subprocess, relying on a user being authenticated on the system

## Next steps

In order to improve the agent's capabilities for medium and large code base, we would need to have some kind of codebase embedding and RAG.
