from pathlib import Path

import frontmatter
from typer.testing import CliRunner

from claude_vault.cli import app
from claude_vault.mcp_server import MAX_CHARS, Scope, VaultReader
from claude_vault.pii import PIIDetector

DETECTOR = PIIDetector().version


def _write(vault: Path, name: str, body: str, **meta) -> None:
    folder = vault / "conversations"
    folder.mkdir(parents=True, exist_ok=True)
    meta.setdefault("uuid", name)
    meta.setdefault("title", name)
    meta.setdefault("date", "2026-12-01")
    post = frontmatter.Post(body, **meta)
    (folder / f"{name}.md").write_text(frontmatter.dumps(post), encoding="utf-8")


def _scanned(**meta):
    return {"pii_scanned": True, "pii_detector": DETECTOR, **meta}


def test_search_only_shows_allowed_and_counts_withheld(tmp_path):
    _write(tmp_path, "clean", "we fixed the docker build", **_scanned())
    _write(tmp_path, "never", "docker notes")
    _write(
        tmp_path,
        "risky",
        "docker password hunter2",
        **_scanned(pii_detected=True, risk_level="high"),
    )
    _write(tmp_path, "other", "nothing relevant", **_scanned())

    result = VaultReader(tmp_path).search("docker")

    assert [r["uuid"] for r in result["results"]] == ["clean"]
    assert "docker build" in result["results"][0]["snippet"]
    assert result["withheld_conversations"] == 2


def test_search_cannot_probe_withheld_text(tmp_path):
    _write(
        tmp_path,
        "risky",
        "key sk-ant-q7x9k2",
        **_scanned(pii_detected=True, risk_level="high"),
    )
    reader = VaultReader(tmp_path)

    assert reader.search("sk-ant-q") == reader.search("sk-ant-z")


def test_tags_as_string_or_number(tmp_path):
    _write(tmp_path, "str", "docker", tags="work", **_scanned())
    _write(tmp_path, "num", "docker", tags=5, **_scanned())

    result = VaultReader(tmp_path, Scope(tags=("work",))).search("docker")

    assert [(r["uuid"], r["tags"]) for r in result["results"]] == [("str", ["work"])]
    assert len(VaultReader(tmp_path).search("docker")["results"]) == 2


def test_search_ranks_more_terms_first(tmp_path):
    _write(tmp_path, "one", "docker only", **_scanned())
    _write(tmp_path, "both", "docker and kubernetes", **_scanned())
    _write(tmp_path, "headings", "## 🤖 Claude\n\nhello", **_scanned())

    result = VaultReader(tmp_path).search("docker kubernetes")

    assert [r["uuid"] for r in result["results"]] == ["both", "one"]
    assert VaultReader(tmp_path).search("   ")["results"] == []
    assert VaultReader(tmp_path).search("claude")["results"] == []


def test_get_conversation_withholds_and_pages(tmp_path):
    _write(tmp_path, "never", "secret stuff")
    _write(tmp_path, "long", "x" * (MAX_CHARS + 10), **_scanned())
    reader = VaultReader(tmp_path)

    assert reader.get_conversation("never") == {
        "uuid": "never",
        "withheld": "never scanned for PII",
    }
    assert "text" not in reader.get_conversation("never")
    assert reader.get_conversation("missing")["error"] == "not found"

    first = reader.get_conversation("long")
    assert len(first["text"]) == MAX_CHARS
    assert first["next_offset"] == MAX_CHARS
    rest = reader.get_conversation("long", first["next_offset"])
    assert len(rest["text"]) == 10
    assert rest["next_offset"] is None


def test_scope_hides_conversations_entirely(tmp_path):
    _write(tmp_path, "a", "docker", tags=["work"], title="[api] docker", **_scanned())
    _write(tmp_path, "b", "docker", tags=["home"], title="[web] docker", **_scanned())
    _write(tmp_path, "c", "docker", tags=["work"], **_scanned())

    by_tag = VaultReader(tmp_path, Scope(tags=("work",)))
    assert {r["uuid"] for r in by_tag.search("docker")["results"]} == {"a", "c"}
    assert by_tag.get_conversation("b")["error"] == "not found"

    by_project = VaultReader(tmp_path, Scope(projects=("api",)))
    assert [r["uuid"] for r in by_project.search("docker")["results"]] == ["a"]
    assert by_project.status()["shown"] == 1


def test_status_explains_withheld(tmp_path):
    _write(tmp_path, "clean", "hi", **_scanned())
    _write(tmp_path, "never", "hi")
    _write(tmp_path, "stale", "hi", pii_scanned=True, pii_detector="old")

    status = VaultReader(tmp_path).status()

    assert status["shown"] == 1
    assert status["withheld"] == 2
    assert status["withheld_reasons"] == {
        "never scanned for PII": 1,
        "scanned by an older detector": 1,
    }
    assert "--detect-pii" in status["how_to_show_more"]


def test_mcp_command_needs_a_vault(tmp_path):
    result = CliRunner().invoke(app, ["mcp", "--vault-path", str(tmp_path)])
    assert result.exit_code == 1
