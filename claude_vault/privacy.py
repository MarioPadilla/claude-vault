"""Decide which conversations are safe to show to a model.

Pure rules over the frontmatter that sync writes, shared by the CLI and anything
that serves the vault to an agent later, so they can't drift apart.

Unknown is not safe: a conversation that was never scanned, or was scanned by an
older detector, is withheld by default.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import frontmatter

from .pii import _RISK_ORDER

SCANNED = "scanned"
UNSCANNED = "unscanned"
STALE = "stale"


@dataclass(frozen=True)
class Policy:
    """What may be shown. Every default is the restrictive one."""

    # Highest risk level that may still be shown; anything above is withheld
    max_risk: str = "low"
    allow_unscanned: bool = False
    allow_stale: bool = False

    def __post_init__(self) -> None:
        # A typo must not quietly become a different ceiling
        if self.max_risk not in _RISK_ORDER:
            raise ValueError(
                f"max_risk must be one of {sorted(_RISK_ORDER)}, got {self.max_risk!r}"
            )


@dataclass(frozen=True)
class Verdict:
    scan: str  # SCANNED | UNSCANNED | STALE
    allowed: bool
    reason: Optional[str] = None  # why it is withheld
    flagged: bool = False  # PII was found, whether or not it is withheld


def scan_state(meta: Dict[str, Any], detector_version: str) -> str:
    """Was this conversation checked, and by the current detector?"""
    if not meta.get("pii_scanned"):
        return UNSCANNED
    if meta.get("pii_detector") != detector_version:
        return STALE
    return SCANNED


def evaluate(
    meta: Dict[str, Any], detector_version: str, policy: Optional[Policy] = None
) -> Verdict:
    """Apply the policy to one conversation's frontmatter."""
    policy = policy or Policy()
    scan = scan_state(meta, detector_version)
    risk = meta.get("risk_level")
    flagged = bool(meta.get("pii_detected"))

    if scan == UNSCANNED and not policy.allow_unscanned:
        return Verdict(scan, False, "never scanned for PII", flagged)
    if scan == STALE and not policy.allow_stale:
        return Verdict(scan, False, "scanned by an older detector", flagged)

    # A risk level counts even without the flag (a half-written or edited file),
    # and a detection with no usable risk level is treated as the worst case
    if flagged or risk is not None:
        if risk not in _RISK_ORDER:
            risk = "high"
        if _RISK_ORDER[risk] > _RISK_ORDER[policy.max_risk]:
            return Verdict(scan, False, f"{risk} risk", flagged)

    return Verdict(scan, True, None, flagged)


def read_meta(path: Path) -> Dict[str, Any]:
    """Frontmatter of a vault file; empty if it can't be read."""
    try:
        return dict(frontmatter.load(path).metadata)
    except Exception:
        return {}


def summarize(verdicts: Iterable[Verdict]) -> Dict[str, int]:
    """Counts for a status display: how many, and why some are withheld."""
    counts = {
        "total": 0,
        SCANNED: 0,
        UNSCANNED: 0,
        STALE: 0,
        "flagged": 0,
        "withheld": 0,
    }
    for v in verdicts:
        counts["total"] += 1
        counts[v.scan] += 1
        counts["flagged"] += v.flagged
        counts["withheld"] += not v.allowed
    return counts


def vault_summary(
    conversations_dir: Path, detector_version: str, policy: Optional[Policy] = None
) -> Dict[str, int]:
    """Summarize every conversation file in a vault.

    Only files with a uuid count: a README or a loose note in the folder is not
    a conversation and would otherwise show up as "never scanned".
    """
    files = (
        sorted(conversations_dir.rglob("*.md")) if conversations_dir.exists() else []
    )
    metas = (read_meta(f) for f in files)
    return summarize(
        evaluate(meta, detector_version, policy) for meta in metas if meta.get("uuid")
    )
