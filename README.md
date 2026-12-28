# Claude Vault

Transform your Claude conversations into a searchable, organized knowledge base in Obsidian.

## Quick Start

```bash
pip install -e .
claude-vault init          # run inside your Obsidian vault folder
claude-vault sync ~/Downloads/conversations.json
```

That's it. Your conversations are now in `conversations/` as Markdown files.

## Installation

**Requirements:** Python 3.9+, optional: [Ollama](https://ollama.ai) for AI tagging and semantic search.

```bash
git clone https://github.com/MarioPadilla/claude-vault.git
cd claude-vault
python3 -m venv venv && source venv/bin/activate
pip install -e .
```

**Optional — Ollama setup for AI features:**

```bash
ollama serve
ollama pull llama3.2:3b        # for tagging & summarization
ollama pull nomic-embed-text   # for semantic search
```

## Features

- **Local-first** — everything stays on your machine, no external APIs required
- **Three import formats** — Claude Web exports (`.json`), Claude Code history (`.jsonl`), and OpenCode sessions (`.db`) auto-detected
- **AI tagging & summarization** — local LLM (Ollama) generates tags and summaries; falls back to keyword extraction
- **Semantic search** — find conversations by concept, not just exact words
- **Smart relationship detection** — automatically links related conversations via shared tags
- **Bi-directional sync** — rename or move files freely; UUID tracking keeps everything in sync
- **Watch mode** — auto-syncs when your export files change
- **PII protection** — detect, redact, or skip conversations containing personal or sensitive data
- **Dry-run mode** — preview all changes before writing anything

## Usage

### Export your conversations

1. Go to [claude.ai](https://claude.ai) → Settings → Export data
2. This downloads `conversations.json`
3. For Claude Code history, point directly at `~/.claude`

### Sync

```bash
# Web export (auto-detected)
claude-vault sync ~/Downloads/conversations.json

# Claude Code history
claude-vault sync ~/.claude

# OpenCode (auto-detected from .db extension)
claude-vault sync ~/.local/share/opencode/opencode.db

# OpenCode (uses default path)
claude-vault sync --source opencode

# Preview changes without writing
claude-vault sync conversations.json --dry-run
```

### Search

```bash
# Semantic search (requires Ollama + nomic-embed-text)
claude-vault search "async error handling"

# Keyword search
claude-vault search "python" --mode keyword

# Filter by tag
claude-vault search "API" --tag debugging
```

### Watch mode

```bash
claude-vault watch-add ~/Downloads --source web   # register a path
claude-vault watch                                # start (foreground)
claude-vault watch-status
claude-vault watch-stop
```

### Keep Claude Code sessions before they're deleted

Claude Code deletes sessions after 30 days (`cleanupPeriodDays`). To sync each session into your vault as soon as it ends, add a `SessionEnd` hook:

```bash
claude-vault hook-install      # run inside your vault, adds the hook to ~/.claude/settings.json
claude-vault hook-uninstall    # remove it
```

The hook starts the sync in the background, so quitting Claude Code doesn't wait for it. The output of the last run is in `.claude-vault/hook.log`. `claude-vault status` also warns when sessions close to the cleanup aren't in the vault yet.

### Let an assistant search your history (MCP)

A small read-only MCP server, so Claude Code (or any MCP client) can search past conversations. Needs Python 3.10+:

```bash
pip install 'claude-vault[mcp]'
claude mcp add vault -- claude-vault mcp --vault-path ~/my-vault
```

It has three tools: `search`, `get_conversation` and `vault_status`. It only reads, and runs only while the client is using it.

**Only scanned conversations are shown.** Anything never scanned for PII, scanned by an older detector, or flagged medium or high risk is withheld. `vault_status` says how many and why. To show more, sync with `--detect-pii`.

To limit what it can see, add `--tag work` or `--project my-repo` (both repeatable). `--project` matches Claude Code sessions by the `[project]` prefix in their title, which sessions started in your home folder don't have.

### PII & sensitive content protection

Scan conversations for personal or confidential data before they are written to disk.

> **Off by default.** Without `--detect-pii` (or `pii.enabled` in the config) nothing is scanned, and a sync writes your conversations exactly as they are, including any password or API key you pasted into a chat. `sync` tells you when it wrote files without a scan. This matters most if your vault lives in a synced folder (Drive, iCloud, Dropbox).

**What it looks for:**

- Provider tokens: Anthropic, OpenAI, GitHub, GitLab, Google, AWS, Slack, Stripe, Hugging Face, npm, SendGrid
- JWTs, `Authorization: Bearer/Basic` headers, private key blocks, and connection strings with a password
- `name = value` credentials (`password:`, `api_key=`, `AWS_SECRET_ACCESS_KEY=`...), and long random-looking tokens
- Emails, phone numbers, SSNs (US format), credit card numbers (checksum-validated), IP addresses
- If Ollama is running, an LLM pass also classifies broader sensitive content

It is built for coding sessions: git SHAs, hashes, UUIDs, identifiers and token counts are not flagged.

**Risk levels:** `high` (SSN, card, provider token, JWT, private key, connection string), `medium` (email, phone, random token), `low` (IP, credential context).

```bash
# Tag conversations that contain PII (adds pii-* tags + frontmatter fields)
claude-vault sync conversations.json --detect-pii

# Redact PII before writing — stored files contain [REDACTED-EMAIL] etc.
claude-vault sync conversations.json --detect-pii --redact-pii

# Skip conversations at medium risk or above entirely
claude-vault sync conversations.json --detect-pii --skip-sensitive
```

To make these behaviours permanent, set them in `~/.claude-vault/config.json`:

```json
{
  "pii": {
    "enabled": false,
    "redact": false,
    "skip_sensitive": false,
    "use_llm": true,
    "risk_threshold": "medium"
  }
}
```

If the config file cannot be read (invalid JSON, wrong value), Claude Vault warns and falls back to the defaults, which means PII handling is **off**.

**What scanned files look like.** Every conversation that went through the scan carries `pii_scanned: true`, `pii_detector` (the detector version) and `pii_llm` (`false` when only the regex pass ran, for example because Ollama was down). A conversation with none of these was never scanned: treat it as unknown, not as clean. Findings add `pii_detected`, `risk_level` and `pii_types`. When the detector improves, the next PII-enabled sync scans each conversation once more.

**Limits to know about**

- **Redacting the vault does not undo a leak.** A key that appeared in a chat was already sent to the model provider. If a real credential shows up, rotate it.
- **Your source data is untouched.** Claude Code keeps plaintext transcripts in `~/.claude/projects/`. Claude Vault only controls what it writes into your vault; it does not clean those files.
- **`--skip-sensitive` does not remove files that already exist.** It keeps new sensitive conversations out. If a file was written before, sync lists it ("already in your vault, not removed") and leaves it for you to delete or move.
- **Detection is pattern matching plus an optional LLM, not a guarantee.** It misses secrets that have no recognisable format (for example a bare hex key), and it can flag harmless text. Review a vault before sharing it.
- Redaction covers message text, titles and summaries. A file that already exists keeps its old filename on re-sync.

### Other commands

```bash
claude-vault status              # vault statistics
claude-vault retag               # regenerate AI tags (requires Ollama)
claude-vault retag --force       # regenerate even existing tags
claude-vault verify              # check file/database consistency
claude-vault verify --cleanup    # remove orphaned database entries
claude-vault config              # view current configuration
```

Use `claude-vault [command] --help` for full options on any command.

## Configuration

Global config lives at `~/.claude-vault/config.json`. Run `claude-vault config` to view and edit it.

Key settings:

| Section | Key | Default | Purpose |
| ------- | --- | ------- | ------- |
| `ollama` | `model` | `llama3.2:3b` | Model used for tagging |
| `ollama` | `url` | `http://localhost:11434/api/generate` | Ollama endpoint |
| `embeddings` | `model` | `nomic-embed-text` | Model used for semantic search |
| `pii` | `risk_threshold` | `medium` | Minimum level to tag as `sensitive` |
| `pii` | `use_llm` | `true` | Enable LLM-based classification |
| root | `custom_keywords` | `null` | Extra tag → keyword mappings for fallback tagging |

## Troubleshooting

| Error | Fix |
| ----- | --- |
| "Ollama not running" | Run `ollama serve` |
| Semantic search returns nothing | Run `ollama pull nomic-embed-text` |
| "Module not found" | Run `pip install -e .` |
| "Not initialized" | Run `claude-vault init` first |

## Contributing

Contributions are welcome. Please see [CONTRIBUTING.md](CONTRIBUTING.md) for setup and pull request guidelines.

## License

Claude Vault is dual-licensed:

**AGPL-3.0 (free)** — for personal use, open-source projects, education, and non-commercial work. Modifications must be shared under the same license.

**Commercial license** — required for proprietary applications, SaaS products, or any deployment where you cannot comply with AGPL-3.0 copyleft terms. Contact via GitHub for pricing.

| Use case | License |
| -------- | ------- |
| Personal / open-source / education | AGPL-3.0 ✅ |
| Internal tool (source shared with employees) | AGPL-3.0 ✅ |
| Commercial SaaS or closed-source product | Commercial 💼 |
| Enterprise deployment (no source disclosure) | Commercial 💼 |
