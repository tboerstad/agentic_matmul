"""Lint the Mojo sources for the habits that make generated code hard to own.

The rules follow the "AI slop" linters (aislop, slop-scan, Factory's agent
lint guidance), cut down to what applies to this repo and to Mojo:

    size       a file over 400 lines, a function over 80, nesting over 5 deep,
               a function with more than 6 arguments
    comments   decorative separators, TODO stubs, history narration, em-dashes,
               contrastive negation ("not X, but Y"), malformed docstring
               summaries
    code       bare `except:`, unused or repeated imports, placeholder names

Usage: python tools/lint.py [paths...]   (defaults to matmul bench tests examples)
Exits 1 when anything is flagged.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

MAX_FILE_LINES = 400
MAX_FUNCTION_LINES = 80
MAX_NESTING = 5
MAX_ARGUMENTS = 6

SEPARATOR = re.compile(r"#\s*([-=*#~_])\1{3,}")
STUB = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")
NARRATION = re.compile(r"\b(previously|no longer|we now|refactored|old version|new version)\b", re.I)
CONTRAST = re.compile(r"\bnot\b[^.;:()]{1,60},\s+but\b|,\s+not\s+(a|an|the|just|only|merely)\b", re.I)
PLACEHOLDER = re.compile(r"\bvar\s+(tmp|temp|foo|bar|baz|stuff|thing|res|data2|val2)\b")
DEF = re.compile(r"^(\s*)def\s+(\w+)")
IMPORT = re.compile(r"^from\s+[\w.]+\s+import\s+(.+)$")


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.detail}"


def indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def signature_arguments(lines: list[str], start: int) -> int:
    """Count the value arguments of the def that starts on `lines[start]`."""
    text = ""
    for line in lines[start : start + 40]:
        text += line.split("#")[0]
        if text.rstrip().endswith(":") and text.count("(") == text.count(")"):
            break
    depth = 0
    open_at = -1
    for i, ch in enumerate(text):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        elif ch == "(" and depth == 0:
            open_at = i
            break
    if open_at < 0:
        return 0
    depth = 0
    args: list[str] = [""]
    for ch in text[open_at + 1 :]:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                break
            depth -= 1
        if ch == "," and depth == 0:
            args.append("")
        else:
            args[-1] += ch
    names = [a.strip().split(":")[0].split()[-1] for a in args if a.strip() and a.strip() != "*"]
    return len([n for n in names if n != "self"])


def docstring_findings(path: Path, lines: list[str]) -> list[Finding]:
    """A docstring's first paragraph must read as a sentence."""
    found: list[Finding] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith('"""'):
            body = stripped[3:]
            start = i
            while '"""' not in body and i + 1 < len(lines):
                i += 1
                body += "\n" + lines[i].strip()
            summary = body.split('"""')[0].split("\n\n")[0].strip()
            if summary and summary[0].isalpha() and not summary[0].isupper():
                found.append(Finding(path, start + 1, "docstring", "summary starts in lower case"))
            if summary and summary[-1] not in ".!?`:":
                found.append(Finding(path, start + 1, "docstring", "summary does not end a sentence"))
        i += 1
    return found


def import_findings(path: Path, lines: list[str]) -> list[Finding]:
    found: list[Finding] = []
    text = "\n".join(lines)
    joined = re.sub(r"\(\s*([^)]*?)\s*\)", lambda m: m.group(1).replace("\n", " "), text)
    seen: set[str] = set()
    for number, line in enumerate(joined.split("\n"), 1):
        match = IMPORT.match(line)
        if not match:
            continue
        for item in match.group(1).split(","):
            name = item.strip().split(" as ")[-1].strip()
            if not name:
                continue
            if name in seen:
                found.append(Finding(path, number, "import", f"`{name}` imported twice"))
            seen.add(name)
            uses = len(re.findall(rf"\b{re.escape(name)}\b", text))
            if uses < 2 and path.name != "__init__.mojo":
                found.append(Finding(path, number, "import", f"`{name}` is never used"))
    return found


def size_findings(path: Path, lines: list[str]) -> list[Finding]:
    """File length, and per function: length, nesting and argument count.

    A function runs from its `def` to the last line indented deeper than it,
    nested closures included."""
    found: list[Finding] = []
    if len(lines) > MAX_FILE_LINES:
        found.append(Finding(path, 1, "size", f"{len(lines)} lines, limit {MAX_FILE_LINES}"))
    for start, line in enumerate(lines):
        match = DEF.match(line)
        if not match:
            continue
        name, base = match.group(2), len(match.group(1))
        end = start
        deepest = 0
        for number in range(start + 1, len(lines)):
            body = lines[number]
            if not body.strip():
                continue
            closes_signature = indent_of(body) == base and body.strip()[0] in "])"
            if indent_of(body) <= base and not closes_signature:
                break
            end = number
            if body.rstrip().endswith(":") and not body.lstrip().startswith(("def ", "#")):
                deepest = max(deepest, (indent_of(body) - base) // 4)
        if end - start + 1 > MAX_FUNCTION_LINES:
            found.append(Finding(path, start + 1, "size", f"`{name}` is {end - start + 1} lines, limit {MAX_FUNCTION_LINES}"))
        if deepest > MAX_NESTING:
            found.append(Finding(path, start + 1, "size", f"`{name}` nests {deepest} deep, limit {MAX_NESTING}"))
        count = signature_arguments(lines, start)
        if count > MAX_ARGUMENTS:
            found.append(Finding(path, start + 1, "size", f"`{name}` takes {count} arguments, limit {MAX_ARGUMENTS}"))
    return found


def line_findings(path: Path, lines: list[str]) -> list[Finding]:
    found: list[Finding] = []
    in_docstring = False
    for number, line in enumerate(lines, 1):
        prose = in_docstring or line.lstrip().startswith("#") or '"""' in line
        if line.count('"""') % 2 == 1:
            in_docstring = not in_docstring
        if prose and SEPARATOR.search(line):
            found.append(Finding(path, number, "comment", "decorative separator"))
        if prose and NARRATION.search(line):
            found.append(Finding(path, number, "comment", "narrates history instead of the code"))
        if prose and CONTRAST.search(line):
            found.append(Finding(path, number, "comment", "contrastive negation, say it directly"))
        if STUB.search(line):
            found.append(Finding(path, number, "comment", "stub marker"))
        if "\u2014" in line or "\u2013" in line:
            found.append(Finding(path, number, "comment", "em-dash or en-dash"))
        if re.match(r"\s*except\s*:", line):
            found.append(Finding(path, number, "code", "bare except hides the failure"))
        if PLACEHOLDER.search(line):
            found.append(Finding(path, number, "code", "placeholder name"))
    return found


def lint(path: Path) -> list[Finding]:
    lines = path.read_text().split("\n")
    return (
        size_findings(path, lines)
        + line_findings(path, lines)
        + docstring_findings(path, lines)
        + import_findings(path, lines)
    )


def main(arguments: list[str]) -> int:
    roots = [Path(a) for a in arguments] or [Path(d) for d in ("matmul", "bench", "tests", "examples")]
    files = sorted(f for root in roots for f in ([root] if root.is_file() else root.rglob("*.mojo")))
    findings = [finding for f in files for finding in lint(f)]
    for finding in findings:
        print(finding)
    print(f"{len(files)} files, {len(findings)} findings")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
