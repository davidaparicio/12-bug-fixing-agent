"""Tests for the HTTP layer in api.py, with run_agent mocked."""

import runpy
from unittest.mock import patch

import pytest

import api
from agent import CodebaseNotReadyError

AUTH = {"Authorization": "Bearer test-token"}


@pytest.fixture()
def run_agent():
    with patch("api.run_agent", return_value={"result": "ok", "branch": "bugfix-agent/x"}) as mock:
        yield mock


@pytest.fixture()
def client(run_agent):
    return api.app.test_client()


class TestRunEndpoint:
    def test_success(self, client, run_agent):
        resp = client.post(
            "/api/run", json={"query": "fix bug", "context": "details"}, headers=AUTH
        )

        assert resp.status_code == 200
        assert resp.get_json() == {"result": "ok", "branch": "bugfix-agent/x"}
        run_agent.assert_called_once_with("fix bug", "details")

    @pytest.mark.parametrize("body", [{"query": "x"}, {"query": "x", "context": None}])
    def test_context_is_optional(self, client, run_agent, body):
        resp = client.post("/api/run", json=body, headers=AUTH)

        assert resp.status_code == 200
        run_agent.assert_called_once_with("x", "")

    @pytest.mark.parametrize(
        "body",
        [{}, {"context": "no query here"}, {"query": 5}, {"query": "x", "context": 5}, ["x"], "x", None],
    )
    def test_invalid_body_returns_400(self, client, run_agent, body):
        resp = client.post("/api/run", json=body, headers=AUTH)

        assert resp.status_code == 400
        assert "error" in resp.get_json()
        run_agent.assert_not_called()

    @pytest.mark.parametrize(
        "content_type, data",
        [("application/json", "not json"), ("application/x-www-form-urlencoded", '{"query": "x"}')],
    )
    def test_unreadable_body_returns_400(self, client, run_agent, content_type, data):
        resp = client.post("/api/run", data=data, content_type=content_type, headers=AUTH)

        assert resp.status_code == 400
        assert "Content-Type: application/json" in resp.get_json()["error"]
        run_agent.assert_not_called()

    def test_too_large_body_returns_413(self, client, run_agent):
        resp = client.post("/api/run", json={"query": "x" * 1024 * 1024}, headers=AUTH)

        assert resp.status_code == 413
        assert "error" in resp.get_json()
        run_agent.assert_not_called()

    def test_agent_failure_is_hidden_from_the_caller_and_logged(self, client, run_agent, caplog):
        run_agent.side_effect = RuntimeError("private detail")

        resp = client.post("/api/run", json={"query": "x"}, headers=AUTH)

        assert resp.status_code == 500
        assert "private detail" not in resp.get_json()["error"]
        assert "private detail" in caplog.text

    def test_checkout_problem_is_explained_to_the_caller(self, client, run_agent):
        run_agent.side_effect = CodebaseNotReadyError("uncommitted changes")

        resp = client.post("/api/run", json={"query": "x"}, headers=AUTH)

        assert resp.status_code == 409
        assert resp.get_json() == {"error": "uncommitted changes"}


class TestServer:
    def start(self):
        with patch("flask.Flask.run") as run:
            runpy.run_path(api.__file__, run_name="__main__")
        return run.call_args.kwargs

    def test_is_local_and_not_in_debug_mode_by_default(self, monkeypatch):
        monkeypatch.delenv("API_HOST", raising=False)

        options = self.start()

        assert options["host"] == "127.0.0.1"
        assert not options.get("debug")

    def test_host_can_be_changed(self, monkeypatch):
        monkeypatch.setenv("API_HOST", "0.0.0.0")

        assert self.start()["host"] == "0.0.0.0"


class TestHealth:
    def test_needs_no_token(self, client):
        resp = client.get("/health")

        assert resp.status_code == 200
        assert resp.get_json() == {"status": "ok"}


class TestAuthentication:
    @pytest.mark.parametrize(
        "headers",
        [
            {},
            {"Authorization": "Bearer wrong"},
            {"Authorization": "Bearer "},
            {"Authorization": "test-token"},
            {"Authorization": "Bearer t\u00e9st"},
        ],
    )
    def test_rejects_bad_token(self, client, run_agent, headers):
        resp = client.post("/api/run", json={"query": "x"}, headers=headers)

        assert resp.status_code == 401
        run_agent.assert_not_called()

    @pytest.mark.parametrize("token", [None, ""])
    def test_refuses_to_serve_without_configured_token(
        self, client, run_agent, monkeypatch, token
    ):
        if token is None:
            monkeypatch.delenv("API_TOKEN")
        else:
            monkeypatch.setenv("API_TOKEN", token)

        resp = client.post(
            "/api/run", json={"query": "x"}, headers={"Authorization": "Bearer "}
        )

        assert resp.status_code == 503
        run_agent.assert_not_called()
