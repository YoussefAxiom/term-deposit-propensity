# Security and quality gate

Every item below was run against commit `d05cdb3` and later; the CI workflow repeats the
automatic ones on every push.

| Gate | Command | Result |
| --- | --- | --- |
| Test suite | `pytest -q` | 57 passed |
| Dependency audit | `pip-audit -r requirements.txt` | 0 known vulnerabilities across 18 dependencies |
| Static analysis | `bandit -r src` | 0 issues (all severities, all confidence levels) |
| Code scanning | CodeQL `security-and-quality` (GitHub Actions) | see the CodeQL workflow run on the commit |
| Secret scan | `tests/test_no_secrets.py` | no credentials in tracked files or in git history |
| Input validation | review | no server, no API, no forms: the artefact is a static page plus an offline training script |
| Authentication | review | none exists by design; nothing is deployed that accepts requests |

## Surface

The published artefact is a static HTML page. It has no JavaScript, no forms, no network calls
and no server-side component, so there is no request surface to validate and no authentication
to get wrong. The Python code runs offline on a public dataset and writes two files.

The one credential this project ever needed was a temporary deploy key used to push commits,
because the available GitHub tooling is read-only. Two keys were created and both were deleted
from the repository settings immediately after the last push; the private keys were deleted from
the machine as well. Neither key exists on any other repository or on the account.

## Known limitations

- `pip-audit` reflects the advisory database on the day it runs; CI re-runs it on every push.
- CodeQL covers Python only, which is the whole codebase.
- The dataset is public and unmodified; it contains no personal data beyond the anonymised
  UCI sample (no names, no account numbers).
