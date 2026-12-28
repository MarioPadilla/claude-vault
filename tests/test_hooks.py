import json
import os
import time
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from claude_vault.cli import app
from claude_vault.hooks import (
    cleanup_period_days,
    install_hook,
    uninstall_hook,
    unsynced_old_sessions,
)

runner = CliRunner()


def _session(path: Path, days_old: float = 0, text: str = "hello") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "type": "user",
        "timestamp": "2026-05-08T12:00:00.000Z",
        "cwd": "/tmp/proj",
        "message": {"role": "user", "content": text},
    }
    path.write_text(json.dumps(entry) + "\n" if text else "")
    mtime = time.time() - days_old * 86400
    os.utime(path, (mtime, mtime))
    return path


def test_install_keeps_other_settings_and_is_idempotent(tmp_path):
    settings = tmp_path / "settings.json"
    other = {"type": "command", "command": "echo adiós"}
    settings.write_text(
        json.dumps({"model": "opus", "hooks": {"SessionEnd": [{"hooks": [other]}]}})
    )

    assert install_hook(settings, "claude-vault", Path("/v")) == "added"
    assert install_hook(settings, "claude-vault", Path("/v")) == "unchanged"

    data = json.loads(settings.read_text(encoding="utf-8"))
    assert data["model"] == "opus"
    handlers = [h for g in data["hooks"]["SessionEnd"] for h in g["hooks"]]
    assert handlers[0] == other
    assert handlers[1]["command"] == "claude-vault"
    assert handlers[1]["args"] == ["hook-sync", "--vault-path", str(Path("/v"))]
    assert len(handlers) == 2
    assert "adiós" in settings.read_text(encoding="utf-8")


def test_install_from_another_vault_moves_the_hook(tmp_path):
    settings = tmp_path / "settings.json"
    install_hook(settings, "claude-vault", Path("/old"))

    assert install_hook(settings, "claude-vault", Path("/new")) == "updated"

    groups = json.loads(settings.read_text())["hooks"]["SessionEnd"]
    handlers = [h for g in groups for h in g["hooks"]]
    assert [h["args"][-1] for h in handlers] == [str(Path("/new"))]


def test_uninstall_removes_only_ours(tmp_path):
    settings = tmp_path / "settings.json"
    install_hook(settings, "claude-vault", Path("/v"))
    assert uninstall_hook(settings) == 1
    assert json.loads(settings.read_text()) == {}

    other = {"type": "command", "command": "echo bye"}
    settings.write_text(json.dumps({"hooks": {"SessionEnd": [{"hooks": [other]}]}}))
    install_hook(settings, "claude-vault", Path("/v"))
    assert uninstall_hook(settings) == 1
    assert json.loads(settings.read_text()) == {
        "hooks": {"SessionEnd": [{"hooks": [other]}]}
    }
    assert uninstall_hook(settings) == 0


def test_hook_install_cli_rejects_broken_settings(tmp_path, fake_claude_home):
    settings = fake_claude_home / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text("{not json")
    with runner.isolated_filesystem(temp_dir=tmp_path):
        runner.invoke(app, ["init"])
        result = runner.invoke(app, ["hook-install"])

    assert result.exit_code == 1
    assert "not valid JSON" in result.stdout
    assert settings.read_text() == "{not json"


def test_hook_install_cli_writes_vault_path(tmp_path, fake_claude_home):
    with runner.isolated_filesystem(temp_dir=tmp_path):
        runner.invoke(app, ["init"])
        result = runner.invoke(app, ["hook-install"])
        vault = str(Path.cwd().resolve())

    assert result.exit_code == 0
    data = json.loads((fake_claude_home / "settings.json").read_text())
    handler = data["hooks"]["SessionEnd"][0]["hooks"][0]
    assert handler["args"] == ["hook-sync", "--vault-path", vault]


def test_cleanup_period_days(tmp_path):
    settings = tmp_path / "settings.json"
    assert cleanup_period_days(settings) == 30
    settings.write_text(json.dumps({"cleanupPeriodDays": 90}))
    assert cleanup_period_days(settings) == 90
    settings.write_text("{broken")
    assert cleanup_period_days(settings) == 30


def test_unsynced_old_sessions(tmp_path):
    projects = tmp_path / "projects"
    _session(projects / "p" / "old.jsonl", days_old=27)
    _session(projects / "p" / "synced.jsonl", days_old=27)
    _session(projects / "p" / "recent.jsonl", days_old=1)
    _session(projects / "p" / "empty.jsonl", days_old=27, text="")
    _session(projects / "p" / "old" / "subagents" / "agent-1.jsonl", days_old=27)

    assert unsynced_old_sessions(projects, {"synced"}, 25) == 1
    assert unsynced_old_sessions(tmp_path / "missing", set(), 25) == 0


def test_status_warns_about_old_unsynced_sessions(tmp_path, fake_claude_home):
    _session(fake_claude_home / "projects" / "p" / "old.jsonl", days_old=27)
    with runner.isolated_filesystem(temp_dir=tmp_path):
        runner.invoke(app, ["init"])
        result = runner.invoke(app, ["status"])

    assert result.exit_code == 0
    assert "1 Claude Code session(s) older than 25 days" in result.stdout


def test_hook_sync_starts_detached_sync(tmp_path):
    transcript = _session(tmp_path / "s.jsonl")
    with runner.isolated_filesystem(temp_dir=tmp_path):
        runner.invoke(app, ["init"])
        with patch("claude_vault.cli.subprocess.Popen") as popen:
            result = runner.invoke(
                app,
                ["hook-sync", "--vault-path", "."],
                input=json.dumps({"transcript_path": str(transcript)}),
            )

    assert result.exit_code == 0
    args = popen.call_args.args[0]
    assert args[1:5] == ["-m", "claude_vault.cli", "sync", str(transcript)]
    assert popen.call_args.kwargs["start_new_session"] is True


def test_hook_sync_ignores_unusable_input(tmp_path):
    with runner.isolated_filesystem(temp_dir=tmp_path):
        runner.invoke(app, ["init"])
        with patch("claude_vault.cli.subprocess.Popen") as popen:
            for stdin in ["not json", "{}", json.dumps({"transcript_path": "x.txt"})]:
                result = runner.invoke(
                    app, ["hook-sync", "--vault-path", "."], input=stdin
                )
                assert result.exit_code == 0

    popen.assert_not_called()


def test_hook_sync_without_vault_fails(tmp_path):
    result = runner.invoke(app, ["hook-sync", "--vault-path", str(tmp_path)])
    assert result.exit_code == 1
