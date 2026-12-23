"""Tests for building and running the agent, with only the LLM scripted."""

import json
import runpy
import threading
from unittest.mock import patch

import pytest
from litellm import ModelResponse

import agent
from conftest import ScriptedModel, final, git


class TestModel:
    def test_uses_env_vars(self):
        model = agent.build_model()

        assert model.model_id == "fake-provider/fake-model"
        assert model.api_key == "sk-fake-test-key"

    @pytest.fixture()
    def completion(self):
        """Stands in for LiteLLM's request to the provider: two calls in one reply."""
        calls = [
            {"id": f"call_{i}", "type": "function",
             "function": {"name": "commit_code", "arguments": json.dumps({"commit_message": m})}}
            for i, m in enumerate(["first", "second"])
        ]
        message = {"role": "assistant", "content": None, "tool_calls": calls}
        with patch("litellm.completion") as mock:
            mock.return_value = ModelResponse(
                choices=[{"message": message}], usage={"prompt_tokens": 1, "completion_tokens": 1}
            )
            yield mock

    def test_request_is_accepted_by_current_claude_models(self, completion):
        """They reject sampling parameters and forced tool use."""
        agent.build_model().generate([], tools_to_call_from=[agent.push_code])

        sent = completion.call_args.kwargs
        assert not {"temperature", "top_p", "top_k"} & sent.keys()
        assert sent["tool_choice"] == "auto"
        assert sent["parallel_tool_calls"] is False

    def test_request_without_tools_has_no_tool_settings(self, completion):
        """smolagents asks for a last answer without tools when it runs out of steps."""
        agent.build_model().generate([])

        assert not {"tools", "tool_choice", "parallel_tool_calls"} & completion.call_args.kwargs.keys()

    def test_keeps_only_the_first_of_simultaneous_tool_calls(self, completion):
        message = agent.build_model().generate([], tools_to_call_from=[agent.commit_code])

        assert [json.loads(c.function.arguments) for c in message.tool_calls] == [
            {"commit_message": "first"}
        ]


def branches(cwd):
    return git(cwd, "branch", "--format=%(refname:short)").split()


FIX = ("replace_in_file", {"file_path": "app.py", "old_text": "helo", "new_text": "hello"})
COMMIT = ("commit_code", {"commit_message": "Fix the greeting's typo"})
PUSH = ("push_code", {})


class TestRunAgent:
    def test_passes_instructions_query_and_context(self, repo, script_model):
        model = script_model(final("done"))

        assert agent.run_agent("change color to blue", "CSS file")["result"] == "done"
        assert "bug fixing agent" in model.prompts[0]
        assert "change color to blue" in model.prompts[0]
        assert "CSS file" in model.prompts[0]

    def test_leaves_out_missing_context(self, repo, script_model):
        model = script_model(final("done"))

        agent.run_agent("fix it")

        assert "Web application context" not in model.prompts[0]
        assert "None" not in model.prompts[0].split("New task:")[-1]

    def test_command_line_requires_a_query(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["agent.py"])

        with pytest.raises(SystemExit, match="Usage"):
            runpy.run_path(agent.__file__, run_name="__main__")

    def test_pushes_fix_to_its_own_branch(self, repo, script_model):
        script_model(FIX, COMMIT, PUSH, final("fixed"))

        response = agent.run_agent("fix the typo", None)

        branch = response["branch"]
        assert response == {"result": "fixed", "branch": branch}
        assert branch.startswith("bugfix-agent/")
        assert git(repo.remote, "show", f"{branch}:app.py") == "print('hello')\n"
        assert git(repo.remote, "log", "-1", "--format=%s", branch) == "Fix the greeting's typo\n"
        assert git(repo.remote, "log", "--format=%s", "main") == "initial\n"
        # The checkout is back on an unchanged base branch, ready for the next run.
        assert git(repo.work, "branch", "--show-current") == "main\n"
        assert (repo.work / "app.py").read_text() == "print('helo')\n"

    def test_runs_do_not_build_on_each_other(self, repo, script_model):
        pushed = []
        for name in ("one.txt", "two.txt"):
            script_model(
                ("write_file", {"file_path": name, "content": "x"}), COMMIT, PUSH, final("ok")
            )
            pushed.append(agent.run_agent("add a file", None)["branch"])

        assert pushed[0] != pushed[1]
        files = git(repo.remote, "ls-tree", "--name-only", pushed[1]).split()
        assert files == ["app.py", "two.txt"]

    def test_starts_from_latest_remote_code(self, repo, script_model, tmp_path):
        other = tmp_path / "other"
        git(tmp_path, "clone", "-q", str(repo.remote), str(other))
        (other / "app.py").write_text("from a colleague")
        git(other, "commit", "-q", "-am", "colleague's change")
        git(other, "push", "-q")
        model = script_model(("get_file_contents", {"file_path": "app.py"}), final("read"))

        agent.run_agent("read", None)

        assert "from a colleague" in model.prompts[1]

    def test_model_cannot_run_code(self, repo, script_model):
        """Code is only an unknown tool or plain text; the agent carries on."""
        script_model(
            ("python_interpreter", {"code": "open('INJECTED', 'w')"}), final("gave up")
        )

        assert agent.run_agent("fix", None)["result"] == "gave up"
        assert git(repo.work, "status", "--porcelain") == ""

    def test_tool_errors_are_reported_to_the_model(self, repo, script_model):
        model = script_model(("get_file_contents", {"file_path": "../secret"}), final("ok"))

        agent.run_agent("read", None)

        assert "outside the codebase" in model.prompts[1]

    def test_run_without_changes_leaves_no_branch(self, repo, script_model):
        script_model(final("nothing to fix"))

        assert agent.run_agent("look", None) == {"result": "nothing to fix", "branch": None}
        assert branches(repo.work) == ["main"]

    def test_pushed_branch_is_not_reported_by_the_next_run(self, repo, script_model):
        script_model(FIX, COMMIT, PUSH, final("ok"))
        assert agent.run_agent("fix", None)["branch"]
        script_model(final("ok"))

        assert agent.run_agent("look", None)["branch"] is None

    def test_failed_run_keeps_its_work_off_the_base_branch(self, repo, script_model):
        script_model(FIX)  # then the model fails: there is no next step

        with pytest.raises(Exception, match="pop from empty list"):
            agent.run_agent("fix", None)

        assert git(repo.work, "branch", "--show-current") == "main\n"
        assert git(repo.work, "status", "--porcelain") == ""
        assert (repo.work / "app.py").read_text() == "print('helo')\n"
        (saved,) = [b for b in branches(repo.work) if b != "main"]
        assert git(repo.work, "show", f"{saved}:app.py") == "print('hello')\n"
        assert branches(repo.remote) == ["main"]

    @pytest.mark.parametrize("name", ["app.py", "untracked.txt"])
    def test_refuses_to_start_with_uncommitted_changes(self, repo, script_model, name):
        model = script_model(final("ok"))
        (repo.work / name).write_text("my own work")

        with pytest.raises(agent.CodebaseNotReadyError, match="uncommitted changes"):
            agent.run_agent("fix", None)

        assert (repo.work / name).read_text() == "my own work"
        assert branches(repo.work) == ["main"]
        assert not model.prompts

    def test_refuses_to_start_from_an_interrupted_run(self, repo, script_model):
        script_model(final("ok"))
        git(repo.work, "switch", "-q", "-c", "bugfix-agent/interrupted")

        with pytest.raises(agent.CodebaseNotReadyError, match="interrupted run"):
            agent.run_agent("fix", None)

    def test_concurrent_runs_are_isolated_and_serialized(self, repo, monkeypatch):
        barrier = threading.Barrier(2, timeout=0.5)
        overlapped = []
        models = []

        class OverlapDetectingModel(ScriptedModel):
            def generate(self, messages, **kwargs):
                try:
                    barrier.wait()  # only passes if both runs are active at once
                    overlapped.append(True)
                except threading.BrokenBarrierError:
                    pass
                return super().generate(messages, **kwargs)

        def build_model():
            models.append(OverlapDetectingModel(("list_all_files", {}), final("ok")))
            return models[-1]

        monkeypatch.setattr(agent, "build_model", build_model)
        threads = [
            threading.Thread(target=agent.run_agent, args=(query, None))
            for query in ("QUERY_A", "QUERY_B")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert not overlapped
        assert len(models) == 2
        for model in models:
            assert len(model.prompts) == 2
            seen = [{q for q in ("QUERY_A", "QUERY_B") if q in p} for p in model.prompts]
            assert seen[0] == seen[1] and len(seen[0]) == 1
