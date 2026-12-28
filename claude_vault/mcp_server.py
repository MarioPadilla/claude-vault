"""Read-only MCP server over a vault.

Only conversations the privacy policy allows are shown; everything else is
withheld and counted, so an empty result doesn't look like a broken vault.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import frontmatter

from .markdown import _MESSAGE_HEADING
from .pii import PIIDetector
from .privacy import Policy, Verdict, evaluate

MAX_CHARS = 40_000
_PROJECT = re.compile(r"^\[([^\]]+)\] ")


def _tags(meta: Dict[str, Any]) -> List[str]:
    # Hand-edited frontmatter can hold a single tag as a string
    tags = meta.get("tags")
    if isinstance(tags, str):
        return [tags]
    return [str(t) for t in tags] if isinstance(tags, list) else []


@dataclass(frozen=True)
class Scope:
    """Which conversations the server can see at all. Empty means all."""

    tags: Tuple[str, ...] = ()
    projects: Tuple[str, ...] = ()

    def matches(self, meta: Dict[str, Any]) -> bool:
        if self.tags and not set(self.tags) & set(_tags(meta)):
            return False
        if self.projects:
            # Code sessions are titled "[project] first message"
            found = _PROJECT.match(str(meta.get("title", "")))
            if not found or found.group(1) not in self.projects:
                return False
        return True


class VaultReader:
    def __init__(self, vault_path: Path, scope: Scope = Scope()):
        self.vault_path = vault_path
        self.scope = scope
        self.policy = Policy()
        self.detector_version = PIIDetector().version

    def _entries(self) -> Iterator[Tuple[frontmatter.Post, Verdict]]:
        conversations = self.vault_path / "conversations"
        for path in sorted(conversations.rglob("*.md")):
            try:
                post = frontmatter.load(path)
            except Exception:
                continue
            if post.get("uuid") and self.scope.matches(post.metadata):
                yield post, evaluate(post.metadata, self.detector_version, self.policy)

    @staticmethod
    def _summary(post: frontmatter.Post) -> Dict[str, Any]:
        return {
            "uuid": str(post["uuid"]),
            "title": str(post.get("title", "")),
            "date": str(post.get("date", "")),
            "tags": _tags(post.metadata),
        }

    def search(self, query: str, limit: int = 10) -> Dict[str, Any]:
        terms = query.lower().split()
        scored = []
        withheld = 0
        for post, verdict in self._entries():
            # Never look inside withheld text: a per-query count would let a
            # model probe it for secrets one character at a time
            if not verdict.allowed:
                withheld += 1
                continue
            # Without this every conversation matches "claude" or "you"
            body = _MESSAGE_HEADING.sub("", post.content)
            text = f"{post.get('title', '')}\n{body}".lower()
            hits = [t for t in terms if t in text]
            if not hits:
                continue
            score = (len(hits), sum(text.count(t) for t in hits))
            start = max(body.lower().find(hits[0]) - 100, 0)
            snippet = " ".join(body[start : start + 300].split())
            scored.append((score, str(post.get("date", "")), post, snippet))

        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
        results = [
            {**self._summary(post), "snippet": snippet}
            for _, _, post, snippet in scored[: max(limit, 1)]
        ]
        return {"results": results, "withheld_conversations": withheld}

    def get_conversation(self, uuid: str, offset: int = 0) -> Dict[str, Any]:
        for post, verdict in self._entries():
            if str(post["uuid"]) != uuid:
                continue
            if not verdict.allowed:
                return {"uuid": uuid, "withheld": verdict.reason}
            offset = max(offset, 0)
            end = offset + MAX_CHARS
            return {
                **self._summary(post),
                "text": post.content[offset:end],
                "total_chars": len(post.content),
                "next_offset": end if end < len(post.content) else None,
            }
        return {"uuid": uuid, "error": "not found"}

    def status(self) -> Dict[str, Any]:
        shown = 0
        reasons: Dict[str, int] = {}
        for _, verdict in self._entries():
            if verdict.allowed:
                shown += 1
            else:
                key = verdict.reason or "withheld"
                reasons[key] = reasons.get(key, 0) + 1
        result: Dict[str, Any] = {
            "scope": {
                "tags": list(self.scope.tags),
                "projects": list(self.scope.projects),
            },
            "shown": shown,
            "withheld": sum(reasons.values()),
            "withheld_reasons": reasons,
        }
        if reasons:
            result["how_to_show_more"] = (
                "Conversations never scanned, or scanned by an older detector, "
                "show up after the user runs a sync with --detect-pii. Ones "
                "flagged with medium or high risk stay withheld."
            )
        return result


def serve(reader: VaultReader) -> None:
    try:
        from mcp.server import MCPServer
    except ImportError:
        # mcp 1.x, the last line that runs on Python 3.10
        from mcp.server.fastmcp import FastMCP as MCPServer
    from mcp.types import ToolAnnotations

    server = MCPServer(
        "claude-vault",
        instructions=(
            "Read-only access to the user's past Claude conversations. "
            "Conversations that may hold secrets or personal data are withheld."
        ),
    )
    read_only = ToolAnnotations(readOnlyHint=True)

    @server.tool(annotations=read_only)
    def search(query: str, limit: int = 10) -> Dict[str, Any]:
        """Find past conversations containing any of the words in query, best matches first."""
        return reader.search(query, limit)

    @server.tool(annotations=read_only)
    def get_conversation(uuid: str, offset: int = 0) -> Dict[str, Any]:
        """Full text of one conversation by uuid. Long ones come in parts: call again with next_offset."""
        return reader.get_conversation(uuid, offset)

    @server.tool(annotations=read_only)
    def vault_status() -> Dict[str, Any]:
        """How many conversations are shown and how many are withheld, and why."""
        return reader.status()

    server.run()
