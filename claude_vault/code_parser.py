import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from .models import Conversation, Message


class ClaudeCodeHistoryParser:
    """Parser for Claude Code History format (JSONL from .claude folder)"""

    def parse(self, claude_path: Path) -> List[Conversation]:
        """
        Parse Claude Code History from .claude folder or specific .jsonl file

        Args:
            claude_path: Path to .claude folder or a specific .jsonl file

        Returns:
            List of Conversation objects
        """
        conversations = []

        if claude_path.is_file() and claude_path.suffix == ".jsonl":
            # Parse single JSONL file (skip internal files even when passed directly)
            if not self._is_internal_jsonl(claude_path):
                conv = self._parse_session_file(claude_path)
                if conv:
                    conversations.append(conv)
        elif claude_path.is_dir():
            # Parse entire .claude directory
            if claude_path.name == ".claude":
                # Look in projects subdirectory
                projects_dir = claude_path / "projects"
                if projects_dir.exists():
                    for jsonl_file in projects_dir.rglob("*.jsonl"):
                        if self._is_internal_jsonl(jsonl_file):
                            continue
                        try:
                            conv = self._parse_session_file(jsonl_file)
                            if conv:
                                conversations.append(conv)
                        except Exception as e:
                            print(f"Warning: Failed to parse {jsonl_file.name}: {e}")
            else:
                # Regular directory, look for .jsonl files
                for jsonl_file in claude_path.rglob("*.jsonl"):
                    if self._is_internal_jsonl(jsonl_file):
                        continue
                    try:
                        conv = self._parse_session_file(jsonl_file)
                        if conv:
                            conversations.append(conv)
                    except Exception as e:
                        print(f"Warning: Failed to parse {jsonl_file.name}: {e}")

        return conversations

    @staticmethod
    def _is_internal_jsonl(jsonl_path: Path) -> bool:
        """Skip JSONL files that are not standalone conversations.

        Claude Code writes one JSONL per Task-tool subagent invocation
        (filename pattern ``agent-<hash>.jsonl``) and stamps each one with
        the *parent* session's ``sessionId``. Treating them as separate
        conversations causes UUID collisions: many parsed Conversations
        share one DB row, the markdown gets clobbered nondeterministically,
        and every re-sync re-tags the same logical conversation N times
        because each subagent file produces a different content hash.

        The dispatch prompt and final result of every subagent are already
        captured in the parent session's transcript (as the Task tool call
        and its tool_result), so skipping these files preserves the data
        users actually search for and removes the duplication.

        Also skips ``history.jsonl``, which is a top-level Claude prompt
        history index, not a session.
        """
        name = jsonl_path.name
        return name == "history.jsonl" or name.startswith("agent-")

    def _parse_session_file(self, jsonl_path: Path) -> Optional[Conversation]:
        """Parse a single session JSONL file"""

        entries = []

        # Read all entries from JSONL file
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)

                    # Skip file-history-snapshot entries
                    if entry.get("type") == "file-history-snapshot":
                        continue

                    # Skip meta messages
                    if entry.get("isMeta"):
                        continue

                    # Skip command execution messages
                    content = entry.get("message", {}).get("content", "")
                    if isinstance(content, str) and (
                        "<command-name>" in content
                        or "<local-command-stdout>" in content
                    ):
                        continue

                    entries.append(entry)

                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse line: {e}")
                    continue

        if not entries:
            return None

        # Parse messages
        messages = []
        created_at = None
        updated_at = None
        project_path = None

        for entry in entries:
            # A message typed while Claude is working is stored as a
            # queued_command attachment, not as a "user" entry
            queued = self._queued_user_message(entry)
            if queued:
                entry = {**entry, "type": "user", "message": queued}

            entry_type = entry.get("type")

            if entry_type in ["user", "assistant"]:
                message = self._parse_message(entry)
                if message:
                    messages.append(message)

                # Track timestamps (convert milliseconds to seconds)
                timestamp = self._parse_timestamp(entry.get("timestamp"))
                if not created_at or timestamp < created_at:
                    created_at = timestamp
                if not updated_at or timestamp > updated_at:
                    updated_at = timestamp

                # Track project path
                if not project_path:
                    project_path = entry.get("cwd", "")

        if not messages:
            return None

        # Generate title from first user message
        title = self._generate_title(messages, project_path)

        # Default timestamps
        if not created_at:
            created_at = datetime.now(timezone.utc)
        if not updated_at:
            updated_at = created_at

        return Conversation(
            # The filename is the session's own ID. A fork's first sessionId can
            # be the original's, which made the two overwrite each other.
            id=jsonl_path.stem,
            title=title,
            messages=messages,
            created_at=created_at,
            updated_at=updated_at,
            tags=self._extract_tags(title, messages, project_path),
        )

    @staticmethod
    def _queued_user_message(entry: dict) -> Optional[dict]:
        """Return a queued message the user typed, or None for anything else"""
        att = entry.get("attachment")
        if not isinstance(att, dict) or att.get("type") != "queued_command":
            return None
        origin = att.get("origin")
        kind = origin.get("kind") if isinstance(origin, dict) else origin
        if (
            att.get("commandMode") != "prompt"
            or att.get("isMeta")
            or kind not in (None, "human")
        ):
            return None
        prompt = att.get("prompt")
        # Same noise filter as regular entries, and only plain text
        if not isinstance(prompt, str) or not prompt.strip():
            return None
        if "<command-name>" in prompt or "<local-command-stdout>" in prompt:
            return None
        return {"role": "user", "content": prompt}

    def _parse_message(self, entry: dict) -> Optional[Message]:
        """Parse a message from JSONL entry"""

        msg_data = entry.get("message", {})
        role = msg_data.get("role")

        if not role:
            return None

        # Extract content
        content = self._extract_content(msg_data)

        if not content:
            return None

        # Handle errors as special messages
        if entry.get("error"):
            error_type = entry["error"]
            content = f"⚠️ **Error: {error_type}**\n\n{content}"

        return Message(
            role=role,
            content=content.strip(),
            timestamp=self._parse_timestamp(entry.get("timestamp")),
            uuid=entry.get("uuid"),
        )

    def _extract_content(self, msg_data: dict) -> str:
        """Extract text content from message"""

        content_parts = []

        # Handle string content directly
        if isinstance(msg_data.get("content"), str):
            return str(msg_data["content"])

        # Handle array content
        if isinstance(msg_data.get("content"), list):
            for item in msg_data["content"]:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        text = item.get("text", "")
                        if text:
                            content_parts.append(text)
                    elif item.get("type") == "tool_use":
                        # Format tool use
                        tool_name = item.get("name", "Tool")
                        tool_input = item.get("input", {})
                        content_parts.append(
                            f"**[Tool: {tool_name}]**\n```json\n{json.dumps(tool_input, indent=2)}\n```"
                        )
                elif isinstance(item, str):
                    content_parts.append(item)

        return "\n\n".join(content_parts)

    def _parse_timestamp(self, timestamp) -> datetime:
        """Parse timestamp - handles both ISO string and milliseconds.

        Always returns timezone-aware (UTC) to avoid naive/aware comparison
        errors when JSONL files mix timestamp formats.
        """
        if not timestamp:
            return datetime.now(timezone.utc)

        try:
            # Handle milliseconds timestamp (like 1767000268465)
            if isinstance(timestamp, (int, float)):
                return datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc)

            # Handle ISO string
            if isinstance(timestamp, str):
                dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt

        except Exception as e:
            print(f"Warning: Could not parse timestamp {timestamp}: {e}")

        return datetime.now(timezone.utc)

    def _generate_title(
        self, messages: List[Message], project_path: Optional[str] = None
    ) -> str:
        """Generate title from first user message, avoiding user-specific paths"""

        # Get first user message
        for msg in messages:
            if msg.role == "user":
                # Take first 60 chars
                title = msg.content[:60].strip().replace("\n", " ")
                if len(msg.content) > 60:
                    title += "..."

                # Add project context only if it's an actual project (not home/user dir)
                if project_path:
                    path_parts = Path(project_path).parts

                    # Skip if it's just a user directory (e.g., /Users/username or /home/user)
                    if len(path_parts) > 2:  # More than just /Users/username
                        # Use the last meaningful part (the actual project name)
                        project_name = path_parts[-1]

                        # Skip generic names
                        if project_name not in [
                            "~",
                            "home",
                            "tmp",
                            "Documents",
                            "Desktop",
                        ]:
                            title = f"[{project_name}] {title}"

                return title

        return "Code Session"

    def _extract_tags(
        self, title: str, messages: List[Message], project_path: Optional[str] = None
    ) -> List[str]:
        """Extract tags from conversation"""

        tags = ["code-session"]  # Always add this tag

        # Extract from title and content
        combined = f"{title.lower()} {' '.join([m.content[:200].lower() for m in messages[:3]])}"

        keywords = {
            "python": ["python", "py", "pip", "django", "flask"],
            "javascript": ["javascript", "js", "node", "npm", "react"],
            "debugging": ["debug", "error", "bug", "fix"],
            "api": ["api", "rest", "graphql", "endpoint"],
            "database": ["database", "sql", "postgres", "mysql"],
            "testing": ["test", "testing", "pytest", "jest"],
        }

        for tag, patterns in keywords.items():
            if any(
                re.search(r"\b" + re.escape(pattern) + r"\b", combined)
                for pattern in patterns
            ):
                tags.append(tag)

        return tags[:6]
