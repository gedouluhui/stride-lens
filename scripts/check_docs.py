#!/usr/bin/env python3
"""Validate required public docs, local Markdown links, and obvious placeholders."""
from __future__ import annotations

import re
import shlex
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    "README.md",
    "README.zh-CN.md",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "CHANGELOG.md",
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/feature_request.md",
]
REQUIRED_HEADINGS = {
    "README.md": [
        "## Quickstart and support", "### Problem", "### Install", "### Success",
        "### Deliberate failure", "### Evidence and coverage boundaries",
        "### Support status", "### Limitations",
    ],
    "README.zh-CN.md": [
        "## 快速开始与支持状态", "### 问题", "### 安装", "### 成功命令",
        "### 故意失败命令", "### 证据与覆盖边界", "### 支持状态", "### 限制",
    ],
    "SECURITY.md": ["# Security", "## Supported versions", "## Reporting a vulnerability", "## Security boundaries"],
    "CONTRIBUTING.md": ["# Contributing", "## Before you start", "## Development setup", "## Pull requests", "## Reporting issues"],
    "CODE_OF_CONDUCT.md": ["# Code of Conduct", "## Our pledge", "## Our standards", "## Enforcement responsibilities", "## Scope", "## Enforcement", "## Attribution"],
    "CHANGELOG.md": ["# Changelog", "## Unreleased"],
    ".github/ISSUE_TEMPLATE/bug_report.md": ["# Bug report", "## Environment", "## Exact command", "## Minimal sanitized input", "## Expected result", "## Actual result", "## Installed package reproduction"],
    ".github/ISSUE_TEMPLATE/feature_request.md": ["# Feature request", "## Problem", "## Proposed behavior", "## Alternatives", "## Additional context"],
}
PLACEHOLDER = re.compile(
    r"\b(?:TODO|TBD|FIXME|XXX)\b|your[-_ ]?(?:username|repo|repository)|<your\b|\{\{[^}]+\}\}|\[insert[^\]]*\]",
    re.IGNORECASE,
)
INLINE_LINK = re.compile(r"!?\[[^\]]*\]\(\s*(<[^>]+>|[^)\s]+)(?:\s+[\"'][^)]*[\"'])?\s*\)")
REFERENCE_DEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(<[^>]+>|\S+)", re.MULTILINE)
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)


def without_fences(text: str) -> str:
    text = re.sub(r"(?ms)^```.*?^```[ \t]*$", "", text)
    return re.sub(r"(?ms)^~~~.*?^~~~[ \t]*$", "", text)


def headings(text: str) -> set[str]:
    return {f"{len(m.group(1)) * '#'} {m.group(2).strip()}" for m in HEADING.finditer(text)}


def local_target(raw: str) -> str | None:
    target = raw.strip()
    if target.startswith("<") and ">" in target:
        target = target[1:target.index(">")]
    else:
        target = target.split()[0] if target else ""
    target = urllib.parse.unquote(target)
    if not target or target.startswith("#") or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target):
        return None
    target = target.split("#", 1)[0].split("?", 1)[0]
    return target or None


def dependency_names(requirements: str) -> set[str]:
    names = set()
    for requirement in re.findall(r"[\"']([^\"']+)[\"']", requirements):
        match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
        if match:
            names.add(re.sub(r"[-_.]+", "-", match.group(1)).lower())
    return names


def table_body(document: str, table: str) -> str:
    match = re.search(rf"(?ms)^\[{re.escape(table)}\][ \t]*\n(.*?)(?=^\[|\Z)", document)
    return match.group(1) if match else ""


def dependency_array(document: str, table: str, key: str) -> set[str]:
    body = table_body(document, table)
    match = re.search(rf"(?ms)^[ \t]*{re.escape(key)}[ \t]*=[ \t]*\[(.*?)\]", body)
    return dependency_names(match.group(1)) if match else set()


def install_target(arguments):
    if arguments[:4] != ["python", "-m", "pip", "install"]:
        raise ValueError("unsupported install command")
    value_options = {
        "-i", "--index-url", "--extra-index-url", "--trusted-host", "-f", "--find-links",
        "--proxy", "--timeout", "--retries", "--cert", "--client-cert", "--cache-dir",
        "--log", "--python", "--platform", "--python-version", "--implementation", "--abi",
        "--root", "--target", "--prefix", "--report", "--config-settings", "-c",
    }
    flag_options = {"-U", "--upgrade", "--pre", "--no-cache-dir", "--user", "--compile", "--no-compile"}
    targets = []
    index = 4
    while index < len(arguments):
        value = arguments[index]
        if value == "--":
            targets.extend(arguments[index + 1:])
            break
        if value in ("-e", "--editable"):
            index += 1
            if index >= len(arguments):
                raise ValueError("editable install requires a target")
            targets.append(arguments[index])
        elif value.startswith("--editable="):
            targets.append(value.split("=", 1)[1])
        elif value == "--no-deps" or value.startswith("--no-deps="):
            raise ValueError("--no-deps would bypass the capture dependency")
        elif value in value_options:
            index += 1
            if index >= len(arguments):
                raise ValueError(f"{value} requires a value")
        elif any(value.startswith(option + "=") for option in value_options if option.startswith("--")):
            pass
        elif value in flag_options:
            pass
        elif value.startswith("-"):
            raise ValueError(f"unsupported pip option: {value}")
        else:
            targets.append(value)
        index += 1
    if len(targets) != 1:
        raise ValueError("demo install must name exactly one local package target")
    return targets[0]


def check_install_contract(readme: str, pyproject: str) -> list[str]:
    """Ensure documented demo installs select the extra that supplies torch."""
    errors: list[str] = []
    core = dependency_array(pyproject, "project", "dependencies")
    optional = table_body(pyproject, "project.optional-dependencies")
    extras = {
        match.group(1): dependency_names(match.group(2))
        for match in re.finditer(r"(?ms)^[ \t]*([A-Za-z0-9._-]+)[ \t]*=[ \t]*\[(.*?)\]", optional)
    }
    if "torch" in core:
        errors.append("torch must remain optional rather than a core dependency")
    if "torch" not in extras.get("capture", set()):
        errors.append("the capture extra must declare torch")

    demo_sections = 0
    for section in re.split(r"(?m)(?=^## )", readme):
        if "python -m stridelens demo" not in section:
            continue
        demo_sections += 1
        installs = []
        for block in re.findall(r"(?ms)^```sh[ \t]*\n(.*?)^```[ \t]*$", section):
            installs.extend(
                line.strip()
                for line in block.splitlines()
                if line.strip().startswith("python -m pip install ")
            )
        if not installs:
            errors.append("demo instructions must include a local package install")
        for command in installs:
            try:
                arguments = shlex.split(command)
            except ValueError:
                errors.append(f"invalid demo install command: {command}")
                continue
            try:
                target = install_target(arguments)
            except ValueError as exc:
                errors.append(f"invalid demo install command: {exc}: {command}")
                continue
            if target == ".":
                errors.append(f"demo install does not select '.[capture]': {command}")
            elif target.startswith(".[") and target.endswith("]"):
                selected = {name.strip() for name in target[2:-1].split(",")}
                missing = selected - extras.keys()
                if missing:
                    errors.append(f"demo install selects undeclared extras: {', '.join(sorted(missing))}")
                resolved = set().union(*(extras[name] for name in selected if name in extras))
                if "capture" not in selected or "torch" not in resolved:
                    errors.append(f"demo install does not select '.[capture]': {command}")
            else:
                errors.append(f"demo install does not select '.[capture]': {command}")
    if not demo_sections:
        errors.append("missing demo quickstart install contract")
    return errors


def main() -> int:
    errors: list[str] = []
    checked_links = 0
    documents = {}
    for relative in REQUIRED_FILES:
        path = ROOT / relative
        if not path.is_file():
            errors.append(f"{relative}: missing required file")
            continue
        text = path.read_text(encoding="utf-8")
        documents[relative] = text
        present = headings(text)
        for required in REQUIRED_HEADINGS.get(relative, []):
            if required not in present:
                errors.append(f"{relative}: missing heading {required!r}")
        prose = without_fences(text)
        match = PLACEHOLDER.search(prose)
        if match:
            errors.append(f"{relative}: obvious placeholder {match.group(0)!r}")
        targets = [m.group(1) for m in INLINE_LINK.finditer(prose)]
        targets.extend(m.group(1) for m in REFERENCE_DEF.finditer(prose))
        for raw in targets:
            target = local_target(raw)
            if target is None:
                continue
            checked_links += 1
            candidate = (path.parent / target).resolve()
            if not candidate.exists():
                errors.append(f"{relative}: broken local link {target!r}")
    metadata = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for relative in ("README.md", "README.zh-CN.md"):
        if relative in documents:
            errors.extend(
                f"{relative}: {error}"
                for error in check_install_contract(documents[relative], metadata)
            )
    if errors:
        for error in errors:
            print(f"docs: {error}", file=sys.stderr)
        print(f"docs: FAILED ({len(errors)} errors)", file=sys.stderr)
        return 1
    print(f"docs: OK ({len(REQUIRED_FILES)} files, {checked_links} local links, demo install contract)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
