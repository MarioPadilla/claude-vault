import json
import os
import time
from pathlib import Path
from typing import Set

from .code_parser import ClaudeCodeHistoryParser

DEFAULT_CLEANUP_DAYS = 30


def claude_home() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")


def _read_settings(path: Path) -> dict:
    if not path.exists():
        return {}
    settings: dict = json.loads(path.read_text(encoding="utf-8"))
    return settings


def _write_settings(path: Path, settings: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(settings, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def _is_ours(handler: dict) -> bool:
    parts = [handler.get("command", ""), *handler.get("args", [])]
    text = " ".join(str(p) for p in parts)
    return "claude-vault" in text and "hook-sync" in text


def install_hook(settings_path: Path, exe: str, vault_path: Path) -> str:
    """Point the SessionEnd hook at vault_path: "added", "updated" or "unchanged" """
    # Exec form (args) needs no shell quoting, so it works in PowerShell too.
    # hook-sync returns at once; the timeout only lifts the 1.5s SessionEnd
    # budget so a cold Python start isn't cut off
    handler = {
        "type": "command",
        "command": exe,
        "args": ["hook-sync", "--vault-path", str(vault_path)],
        "timeout": 10,
    }
    settings = _read_settings(settings_path)
    groups = settings.get("hooks", {}).get("SessionEnd", [])
    ours = [h for g in groups for h in g.get("hooks", []) if _is_ours(h)]
    if ours == [handler]:
        return "unchanged"
    if ours:
        uninstall_hook(settings_path)
        settings = _read_settings(settings_path)
    groups = settings.setdefault("hooks", {}).setdefault("SessionEnd", [])
    groups.append({"hooks": [handler]})
    _write_settings(settings_path, settings)
    return "updated" if ours else "added"


def uninstall_hook(settings_path: Path) -> int:
    """Remove our SessionEnd hooks, return how many were removed"""
    settings = _read_settings(settings_path)
    hooks = settings.get("hooks", {})
    removed = 0
    kept = []
    for group in hooks.get("SessionEnd", []):
        handlers = [h for h in group.get("hooks", []) if not _is_ours(h)]
        removed += len(group.get("hooks", [])) - len(handlers)
        if handlers:
            kept.append({**group, "hooks": handlers})
    if not removed:
        return 0
    if kept:
        hooks["SessionEnd"] = kept
    else:
        del hooks["SessionEnd"]
    if not hooks:
        del settings["hooks"]
    _write_settings(settings_path, settings)
    return removed


def cleanup_period_days(settings_path: Path) -> int:
    try:
        days = _read_settings(settings_path).get("cleanupPeriodDays")
    except (OSError, ValueError):
        return DEFAULT_CLEANUP_DAYS
    return days if isinstance(days, int) and days > 0 else DEFAULT_CLEANUP_DAYS


def unsynced_old_sessions(projects_dir: Path, synced_ids: Set[str], days: int) -> int:
    """Count sessions last touched more than `days` ago that aren't in the vault"""
    if not projects_dir.is_dir():
        return 0
    cutoff = time.time() - days * 86400
    parser = ClaudeCodeHistoryParser()
    count = 0
    for f in projects_dir.rglob("*.jsonl"):
        if parser._is_internal_jsonl(f) or f.stem in synced_ids:
            continue
        # A session with no messages never syncs, so it would warn forever
        if f.stat().st_mtime < cutoff and parser.parse(f):
            count += 1
    return count
