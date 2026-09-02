"""Guard against accidentally committing raw PII fields outside the security module."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PII_FIELDS = (
    "raw_email",
    "raw_phone",
    "raw_card_number",
    "raw_account_number",
)

SECURITY_PATH = Path("src/security")

PATTERNS = [
    re.compile(rf"\b{field}\s*[:=]\s*[\"']", re.IGNORECASE) for field in PII_FIELDS
]


def main() -> int:
    targets = [Path(p) for p in sys.argv[1:]] or list(Path(".").rglob("*.py"))
    violations: list[str] = []

    for path in targets:
        if not path.is_file():
            continue
        if SECURITY_PATH in path.parents:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pattern in PATTERNS:
            if pattern.search(text):
                violations.append(f"{path}: {pattern.pattern}")

    if violations:
        print("Raw PII detected in committed files. Use src/security/hashing.py instead.")
        for violation in violations:
            print(f"  - {violation}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())