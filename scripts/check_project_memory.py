#!/usr/bin/env python3
"""Check RTN's project memory and report only line numbers and finding types."""

import argparse
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit


URL = re.compile(r"https?://[^\s)>`]+", re.IGNORECASE)
PRIVATE_ZONE = re.compile(r"\.(?:internal|lan|local|localhost|test|ts\.net)$", re.IGNORECASE)
HOST = re.compile(
    r"(?<![\w/.-])[a-z0-9][a-z0-9-]*\.(?:(?:[a-z0-9][a-z0-9-]*\.)+[a-z][a-z0-9-]+"
    r"|internal|lan|local|localhost|test)\b",
    re.IGNORECASE,
)
ACCOUNT = re.compile(
    r"\b[\w.%+-]+@[\w.-]+"
    r"|\b(?:username|user|account)\s*[:=]\s*['\"`]?[\w.-]+"
    r"|\bas\s+`[\w.-]+`\s+to\s+`[\w-]+(?:\.[\w-]+)+`",
    re.IGNORECASE,
)
SSH_TARGET = re.compile(r"(?:^|[\s`])ssh\s+(?:-[a-zA-Z]+\s+)*[\w.-]+\b")
PERSONAL_PATH = re.compile(
    r"(?<![\w/])(?:~/(?!<)|/(?:Users|home)/[\w.-]+|/storage/[\w.-]+/home/[\w.-]+)"
)
HOST_PATH = re.compile(r"(?<![\w/])/(?:mnt|media|Volumes|scratch|data)/[^\s`|<>)]+/[^\s`|<>)]*")
CREDENTIAL = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
    r"|\b(?:api[_ -]?key|access[_ -]?token|password|client[_ -]?secret)\s*[:=]\s*['\"`]?[\w.-]+"
    r"|\b(?:ghp_|github_pat_|sk-proj-|xox[baprs]-)[\w-]{12,}",
    re.IGNORECASE,
)
FILE_OR_PUBLIC_HOST = re.compile(
    r"\.(?:csv|h5|json|md|npy|npz|pdf|png|py|sha256|sh|tar|gz|tgz|txt|zip)$"
    r"|\.metacentrum\.cz$",
    re.IGNORECASE,
)


def finding_types(line: str) -> list[str]:
    def private_url(match: re.Match[str]) -> bool:
        try:
            parsed = urlsplit(match[0])
            host = parsed.hostname or ""
        except ValueError:
            return True
        return bool(parsed.username or "." not in host or PRIVATE_ZONE.search(host))

    # Public reference URLs and repo filenames are routine in the memory.
    prose = URL.sub("", line)
    return [
        label
        for label, found in (
            ("credential", CREDENTIAL.search(line)),
            ("account identifier", ACCOUNT.search(line)),
            ("SSH target", SSH_TARGET.search(prose)),
            (
                "host identifier",
                any(private_url(url) for url in URL.finditer(line))
                or any(not FILE_OR_PUBLIC_HOST.search(host[0]) for host in HOST.finditer(prose)),
            ),
            ("machine-specific path", PERSONAL_PATH.search(prose) or HOST_PATH.search(prose)),
        )
        if found
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true", help="Check the copy of MEMORY.md in the Git index.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        if args.staged:
            result = subprocess.run(
                ["git", "show", ":MEMORY.md"], cwd=root, capture_output=True, check=True
            )
            memory = result.stdout.decode("utf-8")
        else:
            memory = (root / "MEMORY.md").read_text(encoding="utf-8")
    except (OSError, UnicodeError, subprocess.CalledProcessError):
        print("Could not read the selected copy of MEMORY.md.")
        return 2

    flagged = False
    for number, line in enumerate(memory.splitlines(), 1):
        if types := finding_types(line):
            print(f"MEMORY.md:{number}: {', '.join(types)}")
            flagged = True

    if not flagged:
        print("No configured privacy patterns matched in MEMORY.md.")
    return int(flagged)


if __name__ == "__main__":
    raise SystemExit(main())
