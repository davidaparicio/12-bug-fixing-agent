"""Tests for building and running the agent, with only the LLM scripted."""

import threading
from pathlib import Path

import pytest
from dotenv import dotenv_values
from litellm import get_optional_params

import agent
from conftest import ScriptedModel, git


class TestModel:
    def test_uses_env_vars(self):
        model = agent.build_model()

        assert model.model_id == "fake-provider/fake-model"
        assert model.api_key == "sk-fake-test-key"

    def test_example_model_accepts_our_parameters(self):
        """LiteLLM raises if the documented model rejects a parameter we send."""
        env_file = Path(agent.__file__).with_name(".env.example")
        provider, model_name = dotenv_values(env_file)["MODEL_ID"].split("/")

        get_optional_params(
            model=model_name, custom_llm_provider=provider, **agent.build_model().kwargs
        )


def branches(cwd):
    return git(cwd, "branch", "--format=%(refname:short)").split()


FIX = (
    "code = get_file_contents('app.py')\n"
    "write_file('app.py', code.replace('helo', 'hello', 1))"
)
COMMIT = "commit_code(\"Fix the greeting's typo\")"


class TestRunAgent:
    def test_passes_instructions_query_and_context(self, repo, script_model):
        model = script_model("final_answer('done')")

        assert agent.run_agent("change color to blue", "CSS file")["result"] == "done"
        assert "bug fixing agent" in model.prompts[0]
        assert "change color to blue" in model.prompts[0]
        assert "CSS file" in model.prompts[0]

    def test_pushes_fix_to_its_own_branch(self, repo, script_model):
        script_model(FIX, COMMIT + "\npush_code()", "final_answer('fixed')")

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
                f"write_file('{name}', 'x')", COMMIT, "push_code()", "final_answer('ok')"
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
        script_model("final_answer(get_file_contents('app.py'))")

        assert agent.run_agent("read", None)["result"] == "from a colleague"

    def test_run_without_changes_leaves_no_branch(self, repo, script_model):
        script_model("final_answer('nothing to fix')")

        assert agent.run_agent("look", None) == {"result": "nothing to fix", "branch": None}
        assert branches(repo.work) == ["main"]

    def test_pushed_branch_is_not_reported_by_the_next_run(self, repo, script_model):
        script_model(FIX, COMMIT, "push_code()", "final_answer('ok')")
        assert agent.run_agent("fix", None)["branch"]
        script_model("final_answer('ok')")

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
        model = script_model("final_answer('ok')")
        (repo.work / name).write_text("my own work")

        with pytest.raises(RuntimeError, match="uncommitted changes"):
            agent.run_agent("fix", None)

        assert (repo.work / name).read_text() == "my own work"
        assert branches(repo.work) == ["main"]
        assert not model.prompts

    def test_refuses_to_start_from_an_interrupted_run(self, repo, script_model):
        script_model("final_answer('ok')")
        git(repo.work, "switch", "-q", "-c", "bugfix-agent/interrupted")

        with pytest.raises(RuntimeError, match="interrupted run"):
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
            models.append(OverlapDetectingModel("print(1)", "final_answer('ok')"))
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
