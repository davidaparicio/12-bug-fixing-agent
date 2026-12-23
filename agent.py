from dotenv import load_dotenv
from typing import List
from smolagents import CodeAgent, LiteLLMModel, tool
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import secrets
import subprocess
import threading
import os

load_dotenv()

GIT_TIMEOUT_SECONDS = 120
BRANCH_PREFIX = "bugfix-agent/"

# All runs edit, commit and push the same checkout, so only one may be active.
_run_lock = threading.Lock()

# Branch pushed by the active run, if any. Protected by _run_lock.
_pushed_branch = None

def _codebase_root() -> Path:
    codebase_path = os.getenv("CODEBASE_PATH")
    if not codebase_path:
        raise RuntimeError("CODEBASE_PATH is not set")
    return Path(codebase_path).resolve(strict=True)

def _resolve_in_codebase(file_path: str) -> Path:
    """
    Resolves a path (relative paths start at the codebase root) and rejects
    anything outside the codebase or inside a .git directory: git config and
    hooks can run arbitrary commands.
    """
    root = _codebase_root()
    resolved = (root / file_path).resolve()
    if not resolved.is_relative_to(root):
        raise PermissionError(f"Path is outside the codebase: {file_path}")
    # Case-insensitive because .GIT is .git on macOS and Windows.
    if any(part.lower() == ".git" for part in resolved.relative_to(root).parts):
        raise PermissionError(f"Access to git internals is not allowed: {file_path}")
    return resolved

def _git(*args: str) -> str:
    # Hooks are disabled because they can live in (or call) files the agent edits.
    result = subprocess.run(
        ["git", "-c", f"core.hooksPath={os.devnull}", *args],
        cwd=_codebase_root(),
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr or result.stdout}")
    return result.stdout

def _current_branch() -> str:
    return _git("symbolic-ref", "--short", "HEAD").strip()

@contextmanager
def _run_branch():
    """
    Checks out a new branch, based on the latest version of the current branch,
    and always goes back to the original branch afterwards.
    """
    base = _current_branch()
    if base.startswith(BRANCH_PREFIX):
        raise RuntimeError(f"The codebase is still on {base}, from an interrupted run. Check out the base branch first.")
    # Otherwise they would end up in the agent's commit.
    if _git("status", "--porcelain"):
        raise RuntimeError("The codebase has uncommitted changes. Commit or stash them first.")
    _git("pull", "--ff-only")

    branch = f"{BRANCH_PREFIX}{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
    _git("switch", "-c", branch)
    try:
        yield
    finally:
        # Keep unfinished work on the run's branch, out of the next run.
        if _git("status", "--porcelain"):
            _git("add", ".")
            _git("commit", "-m", "Unfinished changes from the bug fixing agent")
        _git("switch", base)
        if not _git("rev-list", f"{base}..{branch}"):
            _git("branch", "-d", branch)

@tool
def get_codebase() -> str:
    """
    Gets the whole codebase in order to analyze the request.
    """

    import os

    codebase_content = ""
    for root, dirs, files in os.walk(os.getenv("CODEBASE_PATH", "")):
        files = [f for f in files if not f[0] == '.']
        dirs[:] = [d for d in dirs if not d[0] == '.']

        for file in files:
            with open(os.path.join(root, file), 'r') as f:
                codebase_content += f"Filename: {os.path.join(root, file)}\n"
                codebase_content += f.read()
                codebase_content += "\n\n"

    return codebase_content

@tool
def commit_code(commit_message: str) -> str:
    """
    Commits all current changes locally. Use push_code to send them to the remote repository.

    Args:
        commit_message (str): The commit message.
    """

    _git("add", ".")
    return _git("commit", "-m", commit_message)

@tool
def push_code() -> str:
    """
    Pushes the committed code to the remote repository, on the branch created for this run.
    """

    global _pushed_branch
    branch = _current_branch()
    _git("-c", "push.default=current", "push")
    _pushed_branch = branch
    return f"Pushed to branch {branch}"

@tool
def get_file_contents(file_path: str) -> str:
    """
    Retrieves the contents of a file.

    Args:
        file_path (str): The path to the file.

    Returns:
        str: The contents of the file.
    """

    with open(_resolve_in_codebase(file_path), 'r') as file:
        return file.read()

@tool
def write_file(file_path: str, content: str) -> str:
    """
    Writes content to a file.

    Args:
        file_path (str): The path to the file.
        content (str): The content to write.

    Returns:
        str: The path to the file.
    """

    with open(_resolve_in_codebase(file_path), 'w') as file:
        file.write(content)
    return file_path

@tool
def list_all_files() -> List[str]:
    """
    Lists all files.

    Returns:
        List[str]: A list of file paths.
    """
    import os

    file_list = []
    for path, subdirs, files in os.walk(os.getenv('CODEBASE_PATH', '')):
        files = [f for f in files if not f[0] == '.']
        subdirs[:] = [d for d in subdirs if not d[0] == '.']

        for name in files:
            file_list.append(os.path.join(path, name))

    return file_list

INSTRUCTIONS = """
You are a bug fixing agent.
Your role is to help non-technical users fix functional bugs and typos.
You start from the latest code, on a new branch created for this request.
Always commit and push the code at the end as a last action. A person will review it before it is merged.

Your main task is to make changes to the codebase.
`replace` python method must always have the third parameter set to 1.
You can change multiple parts of the codebase.

After you've made the changes, check the files to make sure they are correct.

Final answer: a short summary of what you changed, in plain language."""

def build_model():
    return LiteLLMModel(
        model_id=os.getenv("MODEL_ID"),
        api_key=os.getenv("API_KEY"),
    )

def build_agent():
    agent = CodeAgent(
        tools=[
            list_all_files,
            write_file,
            get_file_contents,
            commit_code,
            push_code,
        ],
        model=build_model(),
    )
    agent.prompt_templates["system_prompt"] += INSTRUCTIONS
    return agent

def _run(task):
    # A new agent per run: agents keep their conversation in memory, so sharing
    # one would leak a request's messages into another.
    global _pushed_branch
    with _run_lock:
        _pushed_branch = None
        with _run_branch():
            result = build_agent().run(task)
        return {"result": result, "branch": _pushed_branch}

def run_agent(query, context):
    return _run(f"""
Web application context:
---
{context}
---

User query that is describing the required changes:
{query}
""")

if __name__ == "__main__":
    import sys
    print(_run(" ".join(sys.argv[1:])))
