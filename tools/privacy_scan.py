#!/usr/bin/env python3
"""Scan tracked files and origin refs for data that must not go public.

Adapted from caminus's tools/privacy_scan.py (relicensed to MIT by the author).
The category layout, the salted-digest mechanism for private terms and the
fragment-built patterns are derived from it.

The scan reads every file tracked by `git ls-files`, skipping only the `.git`
and `target` directories and binary blobs.  With `--refs` it also walks every
ref under `refs/remotes/origin/` and scans the files `git grep` finds there.
Each hit prints `path:line category`; the matched text is never printed and a
private term is never named.  The exit status is 1 when anything is found and
2 for a tool error.

Usage:

    python -I tools/privacy_scan.py .
    python -I tools/privacy_scan.py --refs
    python -I tools/privacy_scan.py --digest "Some Term"
    python -I tools/privacy_scan.py --self-test

Only the Python standard library and `git` are used.  The tool never writes to
the workspace, never touches the network and never modifies a ref.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import os
import re
import subprocess
import sys
import unicodedata
from typing import Callable, NamedTuple, Sequence

EXIT_CLEAN = 0
EXIT_HITS = 1
EXIT_ERROR = 2

SKIP_PARTS = {".git", "target"}

# Patterns are assembled from these fragments so that this file does not
# match its own scan.  A literal Windows directory or session prefix here
# would make tools/privacy_scan.py the first file it reports.
_SLASH = "/"
_BACKSLASH = chr(92)
_DRIVE = r"[A-Za-z]:"
# A Windows path pasted from Git Bash or a JSON string may use a forward
# slash; both count.  A separator written inside a JSON, Rust or Python string
# is escaped, so one or two backslashes are accepted.
_WIN_SEP = "(" + re.escape(_BACKSLASH) + "{1,2}|" + _SLASH + ")"

# --- secret ---------------------------------------------------------------

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # GitHub personal access, OAuth, app, server and refresh tokens, plus the
    # fine-grained form.
    re.compile(r"\bgh" + r"[posur]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bgithub" + r"_pat_[A-Za-z0-9_]{60,}\b"),
    # OpenAI and Anthropic API keys.
    re.compile(r"\bsk-" + r"[A-Za-z0-9_-]{20,}\b"),
    # Hugging Face and PyPI upload tokens.
    re.compile(r"\bhf" + r"_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bpypi-" + r"[A-Za-z0-9_-]{40,}\b"),
    # AWS access key ids, Slack tokens and Google credentials.
    re.compile(r"\b(?:AKIA|ASIA)" + r"[0-9A-Z]{16}\b"),
    re.compile(r"\bxox" + r"[abprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAIza" + r"[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bya29\." + r"[0-9A-Za-z_-]{20,}\b"),
    # PEM private-key blocks.
    re.compile(
        r"-----BEGIN "
        r"(?:[A-Z0-9]+ )*"
        r"PRIVATE KEY"
        r"(?: BLOCK)?-----",
        re.IGNORECASE,
    ),
    # Quoted credential assignments such as `token = "..."`, including the
    # JSON form `"password": "..."`.  Values that are template references
    # rather than literals are ignored.
    re.compile(
        r"\b(?:token|secret|api[_-]?key|access[_-]?key|password|passwd)"
        r"\b[\"']?\s*[:=]\s*[\"'](?![$<%])[^\"'\s]{12,}[\"']",
        re.IGNORECASE,
    ),
)

# --- machine path ---------------------------------------------------------

_MACHINE_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        _DRIVE + _WIN_SEP + r"(?:Users|Games)\b", re.IGNORECASE
    ),
    re.compile(
        r"(?<![\w.-])" + _SLASH + r"home" + _SLASH + r"[A-Za-z0-9._-]+"
    ),
    re.compile(r"(?<![\w.-])" + _SLASH + r"Users" + _SLASH),
)

# --- agent session --------------------------------------------------------

_AGENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bses" + r"_[A-Za-z0-9]{8,}\b"),
    # A product URL such as the bare code entry point is not a session; the
    # path has to name one.
    re.compile(
        r"\bclaude" + r"\.ai/(?:chat|code|share)/[^\s)>\]]+"
    ),
    re.compile(
        r"\b(?:chat"
        + r"gpt\.com|chat\.openai\.com)/"
        r"(?:[A-Za-z0-9._-]+/)*(?:c|share|chat)/[A-Za-z0-9-]{8,}"
    ),
)

_TEXT_PATTERNS: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = (
    ("secret", _SECRET_PATTERNS),
    ("machine path", _MACHINE_PATH_PATTERNS),
    ("agent session", _AGENT_PATTERNS),
)

# --- private term ---------------------------------------------------------

# Salted digests of terms that must not appear in the public tree, such as
# the removed project names and the title's name.  The salt is public; it
# only stops a digest from being reversed with a generic table.  Add a term
# with `--digest`, which prints the value for this set.  Matching is over one
# to three consecutive words of a line after NFKC, case and punctuation
# folding, so neither this file nor its output ever names a term.
_PRIVATE_SALT = b"gantry privacy scan v1"
PRIVATE: frozenset[str] = frozenset()
_MAX_TERM_WORDS = 3

# ---------------------------------------------------------------------------
# Text scanning


class Hit(NamedTuple):
    path: str
    line: int
    category: str


_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def fold(text: str) -> str:
    """Fold a string to space-separated lowercase words."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(_WORD.findall(normalized))


def _digest_folded(folded: str) -> str:
    return hashlib.sha256(_PRIVATE_SALT + b"\0" + folded.encode("utf-8")).hexdigest()


def digest(term: str) -> str:
    """Return the salted digest for TERM using the scanner's folding rules."""
    folded = fold(term)
    if not folded:
        raise ValueError("the term has no letters or digits")
    return _digest_folded(folded)


def private_hits(line: str, terms: frozenset[str]) -> bool:
    """True when LINE contains a held term as one to three whole words."""
    if not terms:
        return False
    words = fold(line).split()
    for start in range(len(words)):
        words_here: list[str] = []
        for size in range(1, _MAX_TERM_WORDS + 1):
            if start + size > len(words):
                break
            words_here.append(words[start + size - 1])
            if _digest_folded(" ".join(words_here)) in terms:
                return True
    return False


def scan_text(
    path: str,
    text: str,
    terms: frozenset[str] | None = None,
) -> list[Hit]:
    """Return one hit per category per line of TEXT."""
    held = PRIVATE if terms is None else terms
    hits: list[Hit] = []
    for number, line in enumerate(text.splitlines(), 1):
        for category, patterns in _TEXT_PATTERNS:
            if any(pattern.search(line) for pattern in patterns):
                hits.append(Hit(path, number, category))
        if private_hits(line, held):
            hits.append(Hit(path, number, "private term"))
    return hits


# ---------------------------------------------------------------------------
# Git access


class ScanError(RuntimeError):
    """A git invocation or repository lookup failed."""


def _run_git(root: str, *args: str) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            ["git", "-C", root, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise ScanError("git executable not found on PATH") from exc


def _git(root: str, *args: str) -> bytes:
    proc = _run_git(root, *args)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()
        if len(detail) > 800:
            detail = detail[:800] + "..."
        raise ScanError(f"git {' '.join(args[:2])} failed: {detail}")
    return proc.stdout


def _split_nul(data: bytes) -> list[str]:
    return [
        item
        for item in data.decode("utf-8", "surrogateescape").split("\0")
        if item
    ]


def repository_root(path: str) -> str:
    proc = _run_git(path, "rev-parse", "--show-toplevel")
    if proc.returncode != 0:
        raise ScanError(f"{path} is not inside a git repository")
    root = proc.stdout.decode("utf-8", "surrogateescape").strip()
    if not root:
        raise ScanError(f"{path} is not inside a git repository")
    return root


def _skipped(path: str) -> bool:
    parts = path.replace(_BACKSLASH, _SLASH).split(_SLASH)
    return any(part in SKIP_PARTS for part in parts)


def _decode(data: bytes) -> str | None:
    """Decode a blob, or return None when it is binary."""
    if b"\0" in data[:8192]:
        return None
    return data.decode("utf-8", "replace")


def read_tracked(root: str, path: str) -> str | None:
    full = os.path.join(root, *path.split(_SLASH))
    try:
        with open(full, "rb") as handle:
            data = handle.read()
    except OSError:
        data = _git(root, "show", ":" + path)
    return _decode(data)


def report(hits: Sequence[Hit]) -> None:
    for hit in hits:
        print(f"{hit.path}:{hit.line} {hit.category}")


def scan_tree(root: str) -> tuple[list[Hit], int]:
    hits: list[Hit] = []
    scanned = 0
    for path in _split_nul(_git(root, "ls-files", "-z")):
        if _skipped(path):
            continue
        text = read_tracked(root, path)
        if text is None:
            continue
        scanned += 1
        hits.extend(scan_text(path, text))
    return hits, scanned


# ---------------------------------------------------------------------------
# Ref audit


# A coarse over-approximation for `git grep`: it must match every possible
# hit, and the exact patterns above decide what is reported.  Keeping it broad
# means a ref audit lists a few extra candidate files, never fewer.
_COARSE = (
    "gh[pousr]_|github_pat_|sk-|hf_|pypi-|AKIA|ASIA|xox|AIza|ya29\\.|"
    "PRIVATE KEY|token|secret|api[_-]?key|access[_-]?key|password|passwd|"
    "[A-Za-z]:|"
    + _SLASH
    + "home/|"
    + _SLASH
    + "Users/|ses_|claude|chatgpt|chat\\.openai"
)


def origin_refs(root: str) -> list[str]:
    data = _git(
        root, "for-each-ref", "--format=%(refname)", "refs/remotes/origin/"
    )
    refs = [
        line
        for line in data.decode("utf-8", "replace").splitlines()
        if line
    ]
    # origin/HEAD is a symbolic duplicate of another ref.
    return [ref for ref in refs if not ref.endswith("/HEAD")]


def ref_candidates(
    root: str, ref: str, terms: frozenset[str]
) -> list[str]:
    if terms:
        data = _git(root, "ls-tree", "-r", "-z", "--name-only", ref)
        return _split_nul(data)
    proc = _run_git(
        root,
        "grep",
        "-l",
        "-z",
        "-I",
        "-i",
        "-E",
        "-e",
        _COARSE,
        ref,
    )
    if proc.returncode == 1:
        return []
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()
        raise ScanError(f"git grep on {ref} failed: {detail}")
    prefix = ref + ":"
    return [
        entry[len(prefix) :]
        for entry in _split_nul(proc.stdout)
        if entry.startswith(prefix)
    ]


def scan_ref(
    root: str, ref: str, terms: frozenset[str] | None = None
) -> tuple[list[Hit], int]:
    held = PRIVATE if terms is None else terms
    hits: list[Hit] = []
    scanned = 0
    for path in ref_candidates(root, ref, held):
        if _skipped(path):
            continue
        text = _decode(_git(root, "show", ref + ":" + path))
        if text is None:
            continue
        scanned += 1
        hits.extend(scan_text(ref + ":" + path, text, held))
    return hits, scanned


# ---------------------------------------------------------------------------
# Self-test


def self_test() -> int:
    cases: list[tuple[str, Callable[[], None]]] = []

    def case(name: str) -> Callable[[Callable[[], None]], Callable[[], None]]:
        def register(func: Callable[[], None]) -> Callable[[], None]:
            cases.append((name, func))
            return func

        return register

    windows_user = (
        "C:" + _BACKSLASH + "Users" + _BACKSLASH + "alice" + _BACKSLASH + "repo"
    )
    windows_games = (
        "C:" + _BACKSLASH + "Games" + _BACKSLASH + "repo"
    )
    unix_home = _SLASH + "home" + _SLASH + "alice" + _SLASH + "gantry"
    mac_home = _SLASH + "Users" + _SLASH + "alice" + _SLASH + "gantry"
    session = "ses" + "_" + "abc12345"
    claude_link = "https://claude" + ".ai/chat/12345678-abcd"
    chatgpt_link = "https://chat" + "gpt.com/c/12345678-abcd"

    @case("clean text has no hits")
    def _() -> None:
        hits = scan_text("x", "cargo test --workspace\nsee README.md")
        assert not hits, hits

    @case("Windows user directory is a machine path")
    def _() -> None:
        hits = scan_text("x", "built in " + windows_user)
        assert [hit.category for hit in hits] == ["machine path"], hits

    @case("Windows games directory is a machine path")
    def _() -> None:
        hits = scan_text("x", "built in " + windows_games)
        assert [hit.category for hit in hits] == ["machine path"], hits

    @case("Windows path with a forward slash is a machine path")
    def _() -> None:
        text = "C:" + _SLASH + "Users" + _SLASH + "alice"
        hits = scan_text("x", "built in " + text)
        assert [hit.category for hit in hits] == ["machine path"], hits

    @case("JSON-escaped Windows path is a machine path")
    def _() -> None:
        text = (
            '{"path": "'
            + "C:"
            + _BACKSLASH * 2
            + "Users"
            + _BACKSLASH * 2
            + 'alice"}'
        )
        hits = scan_text("config.json", text)
        assert [hit.category for hit in hits] == ["machine path"], hits

    @case("Windows paths are case-insensitive")
    def _() -> None:
        assert scan_text(
            "x", "c:" + _BACKSLASH + "users" + _BACKSLASH + "alice"
        )
        assert scan_text(
            "x", "C:" + _SLASH + "USERS" + _SLASH + "alice"
        )

    @case("Unix home directory is a machine path")
    def _() -> None:
        hits = scan_text("x", "built in " + unix_home)
        assert [hit.category for hit in hits] == ["machine path"], hits

    @case("macOS home directory is a machine path")
    def _() -> None:
        hits = scan_text("x", "built in " + mac_home)
        assert [hit.category for hit in hits] == ["machine path"], hits

    @case("a bare macOS home prefix is a machine path")
    def _() -> None:
        text = "the " + _SLASH + "Users" + _SLASH + " directory"
        hits = scan_text("x", text)
        assert [hit.category for hit in hits] == ["machine path"], hits

    @case("session id is an agent session")
    def _() -> None:
        hits = scan_text("x", "session " + session + " leaked")
        assert [hit.category for hit in hits] == ["agent session"], hits

    @case("Claude link is an agent session")
    def _() -> None:
        hits = scan_text("x", "see " + claude_link)
        assert [hit.category for hit in hits] == ["agent session"], hits

    @case("ChatGPT link is an agent session")
    def _() -> None:
        hits = scan_text("x", "see " + chatgpt_link)
        assert [hit.category for hit in hits] == ["agent session"], hits

    @case("GitHub token is a secret")
    def _() -> None:
        hits = scan_text("x", "value " + "gh" + "p_" + "a" * 36)
        assert [hit.category for hit in hits] == ["secret"], hits

    @case("private-key block is a secret")
    def _() -> None:
        text = "-----BEGIN " + "RSA " + "PRIVATE KEY" + "-----"
        hits = scan_text("x", text)
        assert [hit.category for hit in hits] == ["secret"], hits

    @case("quoted token assignment is a secret")
    def _() -> None:
        text = "token" + " = " + '"' + "a" * 16 + '"'
        hits = scan_text("x", text)
        assert [hit.category for hit in hits] == ["secret"], hits

    @case("quoted JSON credential key is a secret")
    def _() -> None:
        text = (
            '{"'
            + "password"
            + '": "'
            + "correct-horse-battery-staple"
            + '"}'
        )
        hits = scan_text("config.json", text)
        assert [hit.category for hit in hits] == ["secret"], hits

    @case("a template value is not a secret")
    def _() -> None:
        text = "token" + " = " + '"${{ ' + "secrets.GITHUB_TOKEN" + ' }}"'
        hits = scan_text("x", text)
        assert not hits, hits

    @case("the ref prefilter matches every category")
    def _() -> None:
        samples = [
            "gh" + "p_" + "a" * 36,
            "-----BEGIN " + "RSA " + "PRIVATE KEY" + "-----",
            "token" + " = " + '"' + "a" * 16 + '"',
            "C:" + _BACKSLASH + "Users" + _BACKSLASH + "alice",
            "D:" + _BACKSLASH + "Games" + _BACKSLASH + "alice",
            _SLASH + "home" + _SLASH + "alice",
            _SLASH + "Users" + _SLASH + "alice",
            "ses" + "_" + "abc12345",
            claude_link,
            chatgpt_link,
        ]
        for sample in samples:
            assert re.search(_COARSE, sample, re.IGNORECASE), sample

    @case("digest folds case and punctuation")
    def _() -> None:
        assert digest("Half-Life") == digest("half life")
        assert digest("Example: Term") == digest("example term")

    @case("digest does not contain the term")
    def _() -> None:
        value = digest("example-term")
        assert "example" not in value and "term" not in value

    @case("private term matches a folded line")
    def _() -> None:
        terms = frozenset({digest("Example Term")})
        assert private_hits("an EXAMPLE term appears", terms)

    @case("private term needs whole words")
    def _() -> None:
        terms = frozenset({digest("example term")})
        assert not private_hits("an example terminal", terms)
        assert not private_hits("an example term", frozenset())

    @case("report prints only the location and category")
    def _() -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            report(scan_text("x", "built in " + windows_user))
        output = buffer.getvalue()
        assert output.strip() == "x:1 machine path", output
        assert "alice" not in output and windows_user not in output, output

    failures = 0
    for name, func in cases:
        try:
            func()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL self-test: {name}: {exc}")
        except Exception as exc:  # keep the harness readable
            failures += 1
            print(f"FAIL self-test: {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS self-test: {name}")
    print(f"self-test: {len(cases) - failures}/{len(cases)} passed")
    print("RESULT " + ("PASS" if failures == 0 else "FAIL"))
    return EXIT_CLEAN if failures == 0 else EXIT_HITS


# ---------------------------------------------------------------------------
# CLI


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="privacy_scan.py",
        description=(
            "Report secrets, machine paths, agent session ids and private "
            "terms in a repository's tracked files and pulled refs."
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="repository or directory inside one (default: .)",
    )
    parser.add_argument(
        "--refs",
        action="store_true",
        help="also audit every ref under refs/remotes/origin/",
    )
    parser.add_argument(
        "--digest",
        metavar="TERM",
        help="print the digest to add to PRIVATE and exit",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run offline fixtures and exit",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    if args.digest is not None:
        try:
            value = digest(args.digest)
        except ValueError as exc:
            print(f"privacy_scan: error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        print(value, flush=True)
        print(
            "Add it to PRIVATE in tools/privacy_scan.py.",
            file=sys.stderr,
        )
        return EXIT_CLEAN

    try:
        root = repository_root(args.path)
        status = EXIT_CLEAN

        hits, scanned = scan_tree(root)
        report(hits)
        print(
            f"privacy_scan: {scanned} tracked file(s), {len(hits)} hit(s)",
            file=sys.stderr,
        )
        if hits:
            status = EXIT_HITS

        if args.refs:
            for ref in origin_refs(root):
                ref_hits, ref_scanned = scan_ref(root, ref)
                report(ref_hits)
                print(
                    f"privacy_scan: {ref}: {ref_scanned} file(s), "
                    f"{len(ref_hits)} hit(s)",
                    file=sys.stderr,
                )
                if ref_hits:
                    status = EXIT_HITS

        return status
    except ScanError as exc:
        print(f"privacy_scan: error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
