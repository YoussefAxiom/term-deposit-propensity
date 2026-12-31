"""A tripwire against committing credentials.

The repository ships a public dataset and plain Python, so any match here is a
mistake that has to be fixed before the commit goes anywhere.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = {
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "github_token": re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}"),
    "github_pat": re.compile(r"github_pat_[A-Za-z0-9_]{22,}"),
    "private_key": re.compile(r"-----BEGIN (RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
    "slack_token": re.compile(r"xox[abprs]-[A-Za-z0-9-]{10,}"),
    "generic_bearer": re.compile(r"(?i)authorization:\s*bearer\s+[A-Za-z0-9._-]{20,}"),
    "hardcoded_password": re.compile(r"(?i)\b(password|passwd|secret|api_key|apikey|token)\s*=\s*['\"][^'\"]{8,}['\"]"),
}

TEXT_SUFFIXES = {".py", ".md", ".yml", ".yaml", ".txt", ".html", ".cfg", ".toml", ""}


def tracked_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [ROOT / f for f in out if (ROOT / f).is_file()]


def test_no_credentials_in_tracked_files():
    hits = []
    for path in tracked_files():
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for name, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                hits.append(f"{path.relative_to(ROOT)}: {name} -> {match.group(0)[:12]}...")
    assert not hits, "possible secrets in tracked files:\n" + "\n".join(hits)


def test_no_credentials_in_git_history():
    log = subprocess.run(
        ["git", "log", "-p", "--all"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    hits = [name for name, pattern in PATTERNS.items() if pattern.search(log)]
    assert not hits, f"possible secrets in git history: {hits}"


def test_the_dataset_is_not_a_credential_dump():
    """The raw CSV must stay the untouched UCI file: no extra columns."""
    header = (ROOT / "data" / "bank-additional-full.csv").read_text(encoding="utf-8").split("\n", 1)[0]
    assert header.count(";") == 20
