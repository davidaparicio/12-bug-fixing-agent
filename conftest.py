"""
Shared fixtures.

Unit tests run the real smolagents agent and real git. Only the LLM is
replaced, by a ScriptedModel, so no test makes a paid API call. The e2e tests
also use the real LiteLLMModel, against a local server.
"""

import subprocess
from types import SimpleNamespace

import pytest
from smolagents import ChatMessage, CodeAgent, LiteLLMModel, MessageRole, Model
from smolagents.models import ChatMessageToolCall, ChatMessageToolCallFunction

import agent


class ScriptedModel(Model):
    """Plays back tool calls, as (name, arguments) pairs, as the model's successive steps."""

    def __init__(self, *steps):
        super().__init__(model_id="scripted")
        self.steps = list(steps)
        self.prompts: list[str] = []

    def generate(self, messages, **kwargs):
        self.prompts.append(str([m.content for m in messages]))
        name, arguments = self.steps.pop(0)
        call = ChatMessageToolCall(
            id=f"call_{len(self.prompts)}",
            type="function",
            function=ChatMessageToolCallFunction(name=name, arguments=arguments),
        )
        return ChatMessage(role=MessageRole.ASSISTANT, content="", tool_calls=[call])


def final(answer):
    return ("final_answer", {"answer": answer})


def git(cwd, *args):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture(autouse=True)
def _set_env(monkeypatch, tmp_path):
    """Isolate every test from the developer's .env, git config and API keys."""
    monkeypatch.setenv("MODEL_ID", "fake-provider/fake-model")
    monkeypatch.setenv("API_KEY", "sk-fake-test-key")
    monkeypatch.setenv("API_TOKEN", "test-token")
    monkeypatch.setenv("CODEBASE_PATH", str(tmp_path))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.com")


@pytest.fixture()
def script_model(monkeypatch):
    """Make the agent use a ScriptedModel that plays the given steps."""

    def _script(*steps):
        model = ScriptedModel(*steps)
        monkeypatch.setattr(agent, "build_model", lambda: model)
        return model

    return _script


@pytest.fixture()
def repo(monkeypatch, tmp_path):
    """A codebase on main, tracking a local bare remote, in a path with a space."""
    remote = tmp_path / "remote.git"
    work = tmp_path / "my codebase"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    git(tmp_path, "init", "-q", "-b", "main", str(work))
    git(work, "remote", "add", "origin", str(remote))
    (work / "app.py").write_text("print('helo')\n")
    git(work, "add", ".")
    git(work, "commit", "-q", "-m", "initial")
    git(work, "push", "-q", "-u", "origin", "main")
    monkeypatch.setenv("CODEBASE_PATH", str(work))
    return SimpleNamespace(work=work, remote=remote)


@pytest.fixture()
def real_litellm_model_class():
    """The LiteLLMModel class used by the e2e tests."""
    return LiteLLMModel


@pytest.fixture()
def real_code_agent_class():
    """The CodeAgent class used by the e2e tests."""
    return CodeAgent
