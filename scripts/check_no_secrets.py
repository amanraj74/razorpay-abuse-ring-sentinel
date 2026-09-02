"""Guard against accidentally committing secrets."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PATTERNS = [
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"sk_live_[0-9a-zA-Z]{24,}"),
    re.compile(r"-----BEGIN [A-Z ]+PRIVATE KEY-----"),
    re.compile(r"rzp_live_[0-9a-zA-Z]{14,}"),
    re.compile(r"password\s*=\s*[\"'][^\"']{8,}[\"']", re.IGNORECASE),
]


def main() -> int:
    targets = [Path(p) for p in sys.argv[1:]] or list(Path(".").rglob("*.py"))
    violations: list[str] = []

    for path in targets:
        if not path.is_file():
            continue
        if path.name == "check_no_secrets.py":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pattern in PATTERNS:
            if pattern.search(text):
                violations.append(f"{path}: {pattern.pattern}")

    if violations:
        print("Possible secret detected. Move to environment variables.")
        for violation in violations:
            print(f"  - {violation}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())