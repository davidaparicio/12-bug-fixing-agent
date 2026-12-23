"""Tests for building and running the agent, with only the LLM scripted."""

import threading
from pathlib import Path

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


class TestRunAgent:
    def test_passes_instructions_query_and_context(self, script_model):
        model = script_model("final_answer('done')")

        assert agent.run_agent("change color to blue", "CSS file") == "done"
        assert "bug fixing agent" in model.prompts[0]
        assert "change color to blue" in model.prompts[0]
        assert "CSS file" in model.prompts[0]

    def test_fixes_commits_and_pushes(self, repo, script_model):
        script_model(
            "pull_code()",
            "code = get_file_contents('app.py')\n"
            "write_file('app.py', code.replace('helo', 'hello', 1))",
            "commit_code(\"Fix the greeting's typo\")\npush_code()",
            "final_answer({'result': 'fixed'})",
        )

        assert agent.run_agent("fix the typo", None) == {"result": "fixed"}
        assert git(repo.remote, "show", "main:app.py") == "print('hello')\n"
        assert git(repo.remote, "log", "-1", "--format=%s", "main") == "Fix the greeting's typo\n"

    def test_concurrent_runs_are_isolated_and_serialized(self, monkeypatch):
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
