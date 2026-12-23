"""Tests for the HTTP layer in api.py, with run_agent mocked."""

from unittest.mock import patch

import pytest

import api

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

    def test_context_is_optional(self, client):
        resp = client.post("/api/run", json={"query": "do something"}, headers=AUTH)

        assert resp.status_code == 200

    @pytest.mark.parametrize("body", [{}, {"context": "no query here"}])
    def test_missing_query_returns_400(self, client, run_agent, body):
        resp = client.post("/api/run", json=body, headers=AUTH)

        assert resp.status_code == 400
        assert "error" in resp.get_json()
        run_agent.assert_not_called()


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
