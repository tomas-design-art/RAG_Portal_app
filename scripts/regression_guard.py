#!/usr/bin/env python3
"""
Regression guard for known recurring bugs.

Usage:
    python scripts/regression_guard.py

Exit code:
    0: pass
    1: violations found
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent

TARGET_STREAMLIT_FILES = [
    ROOT / "app.py",
    ROOT / "analysis.py",
    ROOT / "document.py",
]
RAG_DIRECT = ROOT / "rag_direct.py"
COPILOT_INSTRUCTIONS = ROOT / ".github" / "copilot-instructions.md"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _check_streamlit_patterns(path: Path, content: str) -> List[str]:
    errs: List[str] = []

    # ISSUE-001: text_area with value= and key= in same call
    text_area_calls = re.findall(r"st\.text_area\((.*?)\)\s*", content, flags=re.S)
    for call in text_area_calls:
        if "value=" in call and "key=" in call:
            errs.append(f"{path.name}: st.text_area() で value= と key= の同時指定を検出")
            break

    # ISSUE-002: chat_input should not be used in target pillars
    if re.search(r"st\.chat_input\(", content):
        errs.append(f"{path.name}: st.chat_input() の使用を検出")

    # ISSUE-003: popover '?' should not be used for tooltips
    if re.search(r"st\.popover\(\s*[\"']\?[\"']\s*\)", content):
        errs.append(f"{path.name}: st.popover('?') の使用を検出")

    return errs


def _check_rag_direct(path: Path, content: str) -> List[str]:
    errs: List[str] = []

    # direct_ingest/direct_reset should return structured error, not None
    ingest_block = re.search(
        r"def\s+direct_ingest\(.*?\):(?P<body>.*?)(?:\n\ndef\s+direct_reset\(|\Z)",
        content,
        flags=re.S,
    )
    if ingest_block and re.search(r"except\s+Exception\s+as\s+e:\s*\n\s*logger\.error\([^\n]*\)\s*\n\s*return\s+None", ingest_block.group("body"), flags=re.S):
        errs.append("rag_direct.py: direct_ingest の例外時 return None を検出")

    reset_block = re.search(
        r"def\s+direct_reset\(.*?\):(?P<body>.*)",
        content,
        flags=re.S,
    )
    if reset_block and re.search(r"except\s+Exception\s+as\s+e:\s*\n\s*logger\.error\([^\n]*\)\s*\n\s*return\s+None", reset_block.group("body"), flags=re.S):
        errs.append("rag_direct.py: direct_reset の例外時 return None を検出")

    return errs


def _check_instruction_file(path: Path, content: str) -> List[str]:
    errs: List[str] = []
    required = ["KNOWN_ISSUES.md", "CODING_RULES.md", "INCIDENT_LOG.md"]
    for token in required:
        if token not in content:
            errs.append(f".github/copilot-instructions.md: {token} への参照が不足")
    return errs


def main() -> int:
    errors: List[str] = []

    for p in TARGET_STREAMLIT_FILES:
        if not p.exists():
            errors.append(f"{p.name}: ファイルが存在しません")
            continue
        errors.extend(_check_streamlit_patterns(p, _read(p)))

    if RAG_DIRECT.exists():
        errors.extend(_check_rag_direct(RAG_DIRECT, _read(RAG_DIRECT)))
    else:
        errors.append("rag_direct.py: ファイルが存在しません")

    if COPILOT_INSTRUCTIONS.exists():
        errors.extend(_check_instruction_file(COPILOT_INSTRUCTIONS, _read(COPILOT_INSTRUCTIONS)))
    else:
        errors.append(".github/copilot-instructions.md: ファイルが存在しません")

    if errors:
        print("[FAIL] regression_guard detected violations:")
        for err in errors:
            print(f" - {err}")
        return 1

    print("[PASS] regression_guard: no known-issue regressions detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
