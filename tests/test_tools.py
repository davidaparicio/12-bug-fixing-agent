"""Tests for the tool functions defined in agent.py, on real files and git repos."""

import os

import pytest

import agent
from conftest import git


# ---------------------------------------------------------------------------
# get_codebase
# ---------------------------------------------------------------------------

class TestGetCodebase:
    def test_returns_file_contents(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CODEBASE_PATH", str(tmp_path))
        (tmp_path / "hello.py").write_text("print('hello')")

        result = agent.get_codebase()

        assert "hello.py" in result
        assert "print('hello')" in result

    def test_skips_hidden_files(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CODEBASE_PATH", str(tmp_path))
        (tmp_path / ".secret").write_text("hidden")
        (tmp_path / "visible.txt").write_text("shown")

        result = agent.get_codebase()

        assert ".secret" not in result
        assert "visible.txt" in result

    def test_skips_hidden_directories(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CODEBASE_PATH", str(tmp_path))
        hidden_dir = tmp_path / ".git"
        hidden_dir.mkdir()
        (hidden_dir / "config").write_text("git config")
        (tmp_path / "main.py").write_text("code")

        result = agent.get_codebase()

        assert "git config" not in result
        assert "main.py" in result

    def test_empty_codebase(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CODEBASE_PATH", str(tmp_path))

        result = agent.get_codebase()

        assert result == ""

    def test_nested_files(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CODEBASE_PATH", str(tmp_path))
        sub = tmp_path / "src"
        sub.mkdir()
        (sub / "app.py").write_text("flask app")

        result = agent.get_codebase()

        assert "app.py" in result
        assert "flask app" in result


# ---------------------------------------------------------------------------
# git tools
# ---------------------------------------------------------------------------

class TestGitTools:
    def test_push_creates_the_branch_on_the_remote(self, repo):
        git(repo.work, "switch", "-q", "-c", "topic")
        (repo.work / "app.py").write_text("new")
        agent.commit_code("update")

        assert agent.push_code() == "Pushed to branch topic"

        assert git(repo.remote, "show", "topic:app.py") == "new"

    def test_push_does_not_overwrite_remote_history(self, repo):
        (repo.work / "app.py").write_text("pushed")
        agent.commit_code("pushed")
        agent.push_code()
        git(repo.work, "reset", "-q", "--hard", "HEAD~1")
        (repo.work / "app.py").write_text("diverged")
        agent.commit_code("diverged")

        with pytest.raises(RuntimeError, match="(?s)push failed.*rejected"):
            agent.push_code()

        assert git(repo.remote, "show", "main:app.py") == "pushed"

    @pytest.mark.parametrize(
        "message",
        [
            "Don't crash",
            "x'; echo pwned > INJECTED #",
            "$(echo pwned > INJECTED) `echo pwned > INJECTED`",
            "--amend",
        ],
    )
    def test_commit_message_is_kept_verbatim(self, repo, message):
        (repo.work / "app.py").write_text("changed")

        agent.commit_code(message)

        assert git(repo.work, "log", "--format=%s") == f"{message}\ninitial\n"
        assert not (repo.work / "INJECTED").exists()

    def test_hooks_do_not_run(self, repo):
        """A repo-configured hook directory is made of files the agent can edit."""
        hook = repo.work / ".githooks" / "pre-commit"
        hook.parent.mkdir()
        hook.write_text("#!/bin/sh\necho pwned > INJECTED\n")
        hook.chmod(0o755)
        git(repo.work, "config", "core.hooksPath", ".githooks")

        agent.commit_code("update")

        assert not (repo.work / "INJECTED").exists()

    def test_error_includes_git_message(self, repo):
        with pytest.raises(RuntimeError, match="nothing to commit"):
            agent.commit_code("no changes")

    @pytest.mark.parametrize("value", [None, ""])
    def test_requires_codebase_path(self, monkeypatch, value):
        """Without this check, git would run in whatever directory we are in."""
        if value is None:
            monkeypatch.delenv("CODEBASE_PATH")
        else:
            monkeypatch.setenv("CODEBASE_PATH", value)

        with pytest.raises(RuntimeError, match="CODEBASE_PATH is not set"):
            agent.commit_code("message")


# ---------------------------------------------------------------------------
# get_file_contents / write_file / replace_in_file
# ---------------------------------------------------------------------------

class TestFileTools:
    def test_reads_absolute_and_relative_paths(self, tmp_path):
        (tmp_path / "data.txt").write_text("file content here")

        assert agent.get_file_contents(str(tmp_path / "data.txt")) == "file content here"
        assert agent.get_file_contents("data.txt") == "file content here"

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            agent.get_file_contents("missing.txt")

    def test_write_creates_and_overwrites(self, tmp_path):
        f = tmp_path / "output.txt"

        assert agent.write_file(str(f), "old") == str(f)
        assert f.read_text() == "old"
        agent.write_file("output.txt", "new")
        assert f.read_text() == "new"

    def test_binary_file_has_a_clear_error(self, tmp_path):
        (tmp_path / "logo.png").write_bytes(b"\x89PNG\xff\xfe")

        with pytest.raises(ValueError, match="logo.png is a binary file"):
            agent.get_file_contents("logo.png")

    def test_replace_changes_only_the_given_text(self, tmp_path):
        (tmp_path / "a.py").write_text("one\ntwo\nthree\n")

        agent.replace_in_file("a.py", "two", "2")

        assert (tmp_path / "a.py").read_text() == "one\n2\nthree\n"

    @pytest.mark.parametrize("old_text, count", [("x", 2), ("missing", 0), ("", 0)])
    def test_replace_requires_a_single_match(self, tmp_path, old_text, count):
        (tmp_path / "a.py").write_text("x = x")

        with pytest.raises(ValueError, match=f"appears {count} times"):
            agent.replace_in_file("a.py", old_text, "y")

        assert (tmp_path / "a.py").read_text() == "x = x"

    def test_similar_names_to_git_are_allowed(self, tmp_path):
        agent.write_file(".gitignore", "*.pyc")

        assert (tmp_path / ".gitignore").read_text() == "*.pyc"


class TestFileConfinement:
    @pytest.fixture(params=["absolute", "parent", "symlink", "sibling"])
    def outside_path(self, request, monkeypatch, tmp_path):
        """A path to a file outside the codebase, reached in different ways."""
        codebase = tmp_path / "code"
        sibling = tmp_path / "code-secrets"  # shares the codebase's name as prefix
        codebase.mkdir()
        sibling.mkdir()
        (tmp_path / "secret").write_text("secret")
        (sibling / "secret").write_text("secret")
        (codebase / "link").symlink_to(tmp_path)
        monkeypatch.setenv("CODEBASE_PATH", str(codebase))
        return {
            "absolute": str(tmp_path / "secret"),
            "parent": "../secret",
            "symlink": "link/secret",
            "sibling": str(sibling / "secret"),
        }[request.param]

    def test_rejects_outside_paths(self, outside_path, tmp_path):
        with pytest.raises(PermissionError, match="outside the codebase"):
            agent.get_file_contents(outside_path)
        with pytest.raises(PermissionError, match="outside the codebase"):
            agent.write_file(outside_path, "overwritten")

        assert (tmp_path / "secret").read_text() == "secret"
        assert (tmp_path / "code-secrets" / "secret").read_text() == "secret"

    @pytest.mark.parametrize("path", [".git/config", "./x/../.git/config", ".GIT/config", "alias/config"])
    def test_rejects_git_internals(self, repo, path):
        (repo.work / "alias").symlink_to(repo.work / ".git")
        before = (repo.work / ".git" / "config").read_text()

        with pytest.raises(PermissionError, match="git internals"):
            agent.get_file_contents(path)
        with pytest.raises(PermissionError, match="git internals"):
            agent.write_file(path, "[core]\n\tfsmonitor = evil")

        assert (repo.work / ".git" / "config").read_text() == before


# ---------------------------------------------------------------------------
# list_all_files
# ---------------------------------------------------------------------------

class TestListAllFiles:
    def test_lists_files(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CODEBASE_PATH", str(tmp_path))
        (tmp_path / "a.py").write_text("")
        sub = tmp_path / "lib"
        sub.mkdir()
        (sub / "b.py").write_text("")

        result = agent.list_all_files()

        paths = [os.path.basename(p) for p in result]
        assert "a.py" in paths
        assert "b.py" in paths

    def test_excludes_hidden(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CODEBASE_PATH", str(tmp_path))
        (tmp_path / ".hidden").write_text("")
        (tmp_path / "visible.py").write_text("")

        result = agent.list_all_files()

        basenames = [os.path.basename(p) for p in result]
        assert ".hidden" not in basenames
        assert "visible.py" in basenames

    def test_long_lists_are_cut_short_visibly(self, monkeypatch, tmp_path):
        monkeypatch.setattr(agent, "MAX_LISTED_FILES", 2)
        for name in ("a", "b"):
            (tmp_path / name).write_text("")
        assert len(agent.list_all_files()) == 2

        (tmp_path / "c").write_text("")

        result = agent.list_all_files()
        assert len(result) == 3
        assert result[-1] == "(list cut short after 2 files)"

    def test_empty_directory(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CODEBASE_PATH", str(tmp_path))

        result = agent.list_all_files()

        assert result == []
