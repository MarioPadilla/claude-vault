# Changelog

## [0.12.0](https://github.com/MarioPadilla/claude-vault/compare/v0.11.0...v0.12.0) (2026-12-28)


### Features

* **mcp:** read-only MCP server over the vault ([#77](https://github.com/MarioPadilla/claude-vault/issues/77)) ([935a5be](https://github.com/MarioPadilla/claude-vault/commit/935a5be02602a510cbaf2dd7ece19b9ce94bdca6))

## [0.11.0](https://github.com/MarioPadilla/claude-vault/compare/v0.10.0...v0.11.0) (2026-12-28)


### Features

* **code:** sync sessions when they end and warn before Claude Code deletes them ([#74](https://github.com/MarioPadilla/claude-vault/issues/74)) ([a493f4f](https://github.com/MarioPadilla/claude-vault/commit/a493f4f44ddd792403b7b7ed7d29ed1d1e5e5e46))

## [0.10.0](https://github.com/MarioPadilla/claude-vault/compare/v0.9.2...v0.10.0) (2026-12-14)


### Features

* **privacy:** add a policy for what is safe to show a model, and show scan counts in status ([#69](https://github.com/MarioPadilla/claude-vault/issues/69)) ([9a49b78](https://github.com/MarioPadilla/claude-vault/commit/9a49b789b1250fabe4756c326ef0049dbd386f4b))


### Bug Fixes

* **sync:** never overwrite a file that isn't this conversation's ([#70](https://github.com/MarioPadilla/claude-vault/issues/70)) ([f1f074c](https://github.com/MarioPadilla/claude-vault/commit/f1f074c364f86bae7cabeca7afd40f7a207e71da))

## [0.9.2](https://github.com/MarioPadilla/claude-vault/compare/v0.9.1...v0.9.2) (2026-12-11)


### Bug Fixes

* **code:** give each Claude Code session its own ID from the filename ([#63](https://github.com/MarioPadilla/claude-vault/issues/63)) ([1f0e961](https://github.com/MarioPadilla/claude-vault/commit/1f0e961877d340da7d58e84733fec26ff82afb09))
* **code:** keep messages typed while Claude was working ([#65](https://github.com/MarioPadilla/claude-vault/issues/65)) ([bc40a1e](https://github.com/MarioPadilla/claude-vault/commit/bc40a1eff2e685c97d13ba617336783cd45df92c))
* **sync:** always generate a summary, even when tags already exist ([#66](https://github.com/MarioPadilla/claude-vault/issues/66)) ([37c29d6](https://github.com/MarioPadilla/claude-vault/commit/37c29d66699965c647073532994b2d8ff9bb5b77))
* **sync:** stop conversations with the same date and title overwriting each other ([#64](https://github.com/MarioPadilla/claude-vault/issues/64)) ([72bfcf9](https://github.com/MarioPadilla/claude-vault/commit/72bfcf9eac7229feee42cc80ebf977b96f14137f))

## [0.9.1](https://github.com/MarioPadilla/claude-vault/compare/v0.9.0...v0.9.1) (2026-10-10)


### Bug Fixes

* **sync:** drop stale search index entries when a conversation is rewritten ([#57](https://github.com/MarioPadilla/claude-vault/issues/57)) ([925d964](https://github.com/MarioPadilla/claude-vault/commit/925d9646cd44c43fd57bd8ea8fd844996898c04b))
* **verify:** detect conversation files that were cut short or emptied ([#54](https://github.com/MarioPadilla/claude-vault/issues/54)) ([8b86e67](https://github.com/MarioPadilla/claude-vault/commit/8b86e675fd3aa0823eccabf36b7223bbe439efa8))

## [0.9.0](https://github.com/MarioPadilla/claude-vault/compare/v0.8.11...v0.9.0) (2026-10-10)


### Features

* **pii:** mark scanned conversations in the frontmatter ([#51](https://github.com/MarioPadilla/claude-vault/issues/51)) ([12dee31](https://github.com/MarioPadilla/claude-vault/commit/12dee31474be2a533629dccf4b64fa09436eee9c))
* **pii:** warn when files are written without a PII scan, document defaults and limits ([#53](https://github.com/MarioPadilla/claude-vault/issues/53)) ([29ecb4e](https://github.com/MarioPadilla/claude-vault/commit/29ecb4e2d7225656ff46b0ac9851ec986c682ba9))

## [0.8.11](https://github.com/MarioPadilla/claude-vault/compare/v0.8.10...v0.8.11) (2026-10-10)


### Bug Fixes

* **config:** read config as UTF-8 with BOM support and warn when it cannot be read ([#45](https://github.com/MarioPadilla/claude-vault/issues/45)) ([8c98272](https://github.com/MarioPadilla/claude-vault/commit/8c98272fd8e3c63a9acaf971fa11f639a7c28660))
* **sync:** redact and scan the title and summary, not only message bodies ([#47](https://github.com/MarioPadilla/claude-vault/issues/47)) ([38a68c4](https://github.com/MarioPadilla/claude-vault/commit/38a68c4b5c8c43edb32e0451b916ffc2ba27e3b9))
* **sync:** report sensitive files that skip_sensitive leaves in the vault ([#48](https://github.com/MarioPadilla/claude-vault/issues/48)) ([9e1291a](https://github.com/MarioPadilla/claude-vault/commit/9e1291a84114bbfd5291f8c9f32704371dc8f322))
* **sync:** rescan stored conversations when the PII detector changes ([#49](https://github.com/MarioPadilla/claude-vault/issues/49)) ([6537a5d](https://github.com/MarioPadilla/claude-vault/commit/6537a5da6467496ec941e8b45952d3eb38378665))
* **watcher:** reject invalid PIDs before probing or signalling them ([#50](https://github.com/MarioPadilla/claude-vault/issues/50)) ([b4c58cb](https://github.com/MarioPadilla/claude-vault/commit/b4c58cb87ff53c9c591cf0403f4b0a63bd514029))

## [0.8.10](https://github.com/MarioPadilla/claude-vault/compare/v0.8.9...v0.8.10) (2026-10-10)


### Bug Fixes

* **pii:** cut false positives on code and catch common secret formats ([#43](https://github.com/MarioPadilla/claude-vault/issues/43)) ([0d742ab](https://github.com/MarioPadilla/claude-vault/commit/0d742ab7eae6063e2dd15488aeaf1c9ee4974e72))

## [0.8.9](https://github.com/MarioPadilla/claude-vault/compare/v0.8.8...v0.8.9) (2026-10-10)


### Bug Fixes

* **sync:** skip unchanged conversations already processed under the same PII settings ([#40](https://github.com/MarioPadilla/claude-vault/issues/40)) ([99e3194](https://github.com/MarioPadilla/claude-vault/commit/99e319457dcc825fd9a5f1e5af7fe32b84e40d6c)), closes [#34](https://github.com/MarioPadilla/claude-vault/issues/34)

## [0.8.8](https://github.com/MarioPadilla/claude-vault/compare/v0.8.7...v0.8.8) (2026-10-10)


### Bug Fixes

* **retag:** write UTF-8 explicitly to prevent file truncation on Windows ([#36](https://github.com/MarioPadilla/claude-vault/issues/36)) ([c9cfeeb](https://github.com/MarioPadilla/claude-vault/commit/c9cfeeb9dd6f5b20ccc761591601fcd1a328b196)), closes [#35](https://github.com/MarioPadilla/claude-vault/issues/35)
* **sync:** honor config.pii settings in sync and watch ([#39](https://github.com/MarioPadilla/claude-vault/issues/39)) ([ab43d0c](https://github.com/MarioPadilla/claude-vault/commit/ab43d0cd1b5425900e5a053956e3bdf6c82df688)), closes [#35](https://github.com/MarioPadilla/claude-vault/issues/35)
* **watcher:** use platform-aware PID liveness check to avoid killing processes on Windows ([#37](https://github.com/MarioPadilla/claude-vault/issues/37)) ([308aa34](https://github.com/MarioPadilla/claude-vault/commit/308aa3416fff462985ab64256ad1bcef201fd5c0)), closes [#35](https://github.com/MarioPadilla/claude-vault/issues/35)

## [0.8.7](https://github.com/MarioPadilla/claude-vault/compare/v0.8.6...v0.8.7) (2026-06-29)


### Bug Fixes

* **tagging:** use word-boundary matching to prevent substring false positives ([#32](https://github.com/MarioPadilla/claude-vault/issues/32)) ([ab972ad](https://github.com/MarioPadilla/claude-vault/commit/ab972adf6b7f38653e7e4ee0461ca7a67a02927b)), closes [#30](https://github.com/MarioPadilla/claude-vault/issues/30)

## [0.8.6](https://github.com/MarioPadilla/claude-vault/compare/v0.8.5...v0.8.6) (2026-06-29)


### Bug Fixes

* **sync:** skip LLM tagging for conversations whose content hash is unchanged ([#29](https://github.com/MarioPadilla/claude-vault/issues/29)) ([8315743](https://github.com/MarioPadilla/claude-vault/commit/8315743695522a69836a979a297527b017612e38))

## [0.8.5](https://github.com/MarioPadilla/claude-vault/compare/v0.8.4...v0.8.5) (2026-05-28)


### Bug Fixes

* **watcher:** route syncs to the correct parser based on source type ([#27](https://github.com/MarioPadilla/claude-vault/issues/27)) ([712177e](https://github.com/MarioPadilla/claude-vault/commit/712177efb8b6c8c249f8718792d6b5294c45fc7e))

## [0.8.4](https://github.com/MarioPadilla/claude-vault/compare/v0.8.3...v0.8.4) (2026-05-27)


### Bug Fixes

* **deps:** pin typer below 0.26.0 to preserve isolated_filesystem ([#26](https://github.com/MarioPadilla/claude-vault/issues/26)) ([dbc41d4](https://github.com/MarioPadilla/claude-vault/commit/dbc41d4b31cdb87b27d0d1a946fe2eeca87a08a0))
* **parser:** normalize all timestamps to UTC-aware datetimes ([#24](https://github.com/MarioPadilla/claude-vault/issues/24)) ([e7fa6a8](https://github.com/MarioPadilla/claude-vault/commit/e7fa6a8538f6bda3e8b56436cc0005d213767a08)), closes [#21](https://github.com/MarioPadilla/claude-vault/issues/21)

## [0.8.3](https://github.com/MarioPadilla/claude-vault/compare/v0.8.2...v0.8.3) (2026-05-25)


### Bug Fixes

* **parser:** skip subagent and history JSONL files ([#20](https://github.com/MarioPadilla/claude-vault/issues/20)) ([a787fa1](https://github.com/MarioPadilla/claude-vault/commit/a787fa192a4920292a18995e78b368b0fecd897a))

## [0.8.2](https://github.com/MarioPadilla/claude-vault/compare/v0.8.1...v0.8.2) (2026-05-19)


### Bug Fixes

* auto-detect code source from directories with non-standard names ([#16](https://github.com/MarioPadilla/claude-vault/issues/16)) ([c1b49ac](https://github.com/MarioPadilla/claude-vault/commit/c1b49ac5c32ada202a6f6142bb23354c9cc98569))

## [0.8.1](https://github.com/MarioPadilla/claude-vault/compare/v0.8.0...v0.8.1) (2026-05-19)


### Bug Fixes

* cast frontmatter .get() return values to satisfy newer mypy ([#17](https://github.com/MarioPadilla/claude-vault/issues/17)) ([5ecc2b9](https://github.com/MarioPadilla/claude-vault/commit/5ecc2b9efaaeb5285778c092cbcb0ece5e836e2b))

## [0.8.0](https://github.com/MarioPadilla/claude-vault/compare/v0.7.0...v0.8.0) (2026-03-27)


### Features

* add OpenCode SQLite database support ([#12](https://github.com/MarioPadilla/claude-vault/issues/12)) ([dd8ae73](https://github.com/MarioPadilla/claude-vault/commit/dd8ae73ef8f9776aa4517b1011a132ee84c78d71))

## [0.7.0](https://github.com/MarioPadilla/claude-vault/compare/v0.6.0...v0.7.0) (2026-03-26)


### Features

* add PII and sensitive content detection ([555c856](https://github.com/MarioPadilla/claude-vault/commit/555c8564ca7d54b60780b82dd4f6307f5c75f676))

## [0.6.0](https://github.com/MarioPadilla/claude-vault/compare/v0.5.0...v0.6.0) (2026-02-24)


### Features

* add dry-run mode and progress indicators ([c29f01a](https://github.com/MarioPadilla/claude-vault/commit/c29f01af423c52f263b1ada1ab2994e75b8fae28))

## [0.5.0](https://github.com/MarioPadilla/claude-vault/compare/v0.4.2...v0.5.0) (2026-02-23)


### Features

* add watch mode and semantic search capabilities ([dff05f5](https://github.com/MarioPadilla/claude-vault/commit/dff05f59dc4fe308a840359ff5c818c5a5d0a290))

## [0.4.2](https://github.com/MarioPadilla/claude-vault/compare/v0.4.1...v0.4.2) (2026-01-29)


### Documentation

* fix markdown formatting in README ([e73bbc9](https://github.com/MarioPadilla/claude-vault/commit/e73bbc9995a030c465f468f27b19ac284642416f))

## [0.4.1](https://github.com/MarioPadilla/claude-vault/compare/v0.4.0...v0.4.1) (2026-01-19)


### Bug Fixes

* Resolve mypy CI error by ignoring pytest internals ([6da6430](https://github.com/MarioPadilla/claude-vault/commit/6da6430cec1d008dcb53de0e8b9c6fea76d129f8))
* Skip following imports for pytest in mypy config ([a5008cc](https://github.com/MarioPadilla/claude-vault/commit/a5008cc767044126fe0f071a4e79b6b46f2e0dc6))

## [0.4.0](https://github.com/MarioPadilla/claude-vault/compare/v0.3.1...v0.4.0) (2026-01-19)


### Features

* add AI summarization to conversations ([d195e40](https://github.com/MarioPadilla/claude-vault/commit/d195e40e6d2aecafe36cb6871cf73436315178cf))


### Documentation

* update README with AI summarization feature ([b8b5f53](https://github.com/MarioPadilla/claude-vault/commit/b8b5f53209d32ae1ba94b77b9dfb2eb0809e9774))

## [0.3.1](https://github.com/MarioPadilla/claude-vault/compare/v0.3.0...v0.3.1) (2026-01-13)


### Bug Fixes

* Downgrade pre-commit to support Python 3.8 ([e538611](https://github.com/MarioPadilla/claude-vault/commit/e5386116553b41cf607b5bea65b506f110910353))
* Resolve mypy type errors and update configuration ([796e4e5](https://github.com/MarioPadilla/claude-vault/commit/796e4e5ab922e59af83c6d33108971db50c00fdd))

## [0.3.0](https://github.com/MarioPadilla/claude-vault/compare/v0.2.0...v0.3.0) (2026-01-13)


### Features

* Implement global config system and add CONTRIBUTING.md ([fd51864](https://github.com/MarioPadilla/claude-vault/commit/fd5186452ac0945b6fa476065679c23565834aac))

## [0.2.0](https://github.com/MarioPadilla/claude-vault/compare/v0.1.0...v0.2.0) (2025-12-29)


### Features

* add support for Claude Code History JSONL format ([ca445e2](https://github.com/MarioPadilla/claude-vault/commit/ca445e232dcd8e57e2d0cfd466b58ed1616867e6))

## 0.1.0 (2025-12-23)


### Features

* initial release of Claude Vault ([2befb56](https://github.com/MarioPadilla/claude-vault/commit/2befb56484a10dd72aca49b7c0f9d0eb761a1b27))


### Documentation

* update README ([fc78802](https://github.com/MarioPadilla/claude-vault/commit/fc7880261eed5a5d64f009f22fe85b2a3ec1ae7b))
