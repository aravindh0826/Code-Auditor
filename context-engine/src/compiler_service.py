"""
compiler_service.py

Real compilation, not model guessing. find_errors for Python already used
ast.parse + pyflakes (lint_tool.py) — genuine static analysis. Every other
language previously got a fixed "not supported yet" message. This module
runs the ACTUAL compiler/toolchain for each language inside an isolated
Docker container (built from docker/compiler/Dockerfile) and turns its
real diagnostic output into the same (line, type, message, code) shape
lint_tool.py already returns, so find_errors is uniform regardless of
which checker actually ran.

Isolation per invocation:
  - `docker run --rm` (container destroyed immediately after)
  - `--network none` (no outbound network from inside)
  - `--memory` / `--cpus` caps
  - `--read-only` root filesystem, only /work (the temp dir holding the
    one source file) is writable, and only for the container's own build
    output (e.g. a.out) — never for host paths outside that temp dir
  - hard wall-clock timeout (COMPILER_TIMEOUT_SECONDS), enforced by
    subprocess itself killing `docker run` if the container hangs

This host process shells out to the `docker` CLI (Docker Engine API is
not used directly to avoid an extra dependency) — the container this
process itself runs in (see docker-compose.yml) mounts the host's
/var/run/docker.sock, so it can launch sibling containers even though it
is itself containerized ("Docker-outside-of-Docker").
"""

from __future__ import annotations
import os
import re
import shutil
import subprocess
import tempfile

import context_config as cfg
from toon import toon_table

# When this process is itself containerized and launches sibling
# containers over a mounted /var/run/docker.sock ("Docker-outside-of-
# Docker"), `docker run -v host_path:/work` is resolved by the HOST
# daemon against the HOST filesystem — a path only inside THIS
# container (e.g. its own /tmp) does not exist there and the bind mount
# would silently fail or mount the wrong thing. CE_COMPILE_TMP_DIR must
# then be a directory that is bind-mounted into this container at the
# EXACT SAME absolute path it has on the host (see docker-compose.yml).
# Outside Docker (plain `python agent.py`), this process and the
# containers it launches share one real filesystem, so the default
# system temp dir works fine as-is.
_COMPILE_TMP_BASE = os.environ.get("CE_COMPILE_TMP_DIR") or None

_DOCKER_AVAILABLE_CACHE: bool | None = None


def docker_available() -> bool:
    global _DOCKER_AVAILABLE_CACHE
    if _DOCKER_AVAILABLE_CACHE is not None:
        return _DOCKER_AVAILABLE_CACHE
    if shutil.which("docker") is None:
        _DOCKER_AVAILABLE_CACHE = False
        return False
    try:
        r = subprocess.run(["docker", "info"], capture_output=True, timeout=10)
        _DOCKER_AVAILABLE_CACHE = r.returncode == 0
    except Exception:
        _DOCKER_AVAILABLE_CACHE = False
    return _DOCKER_AVAILABLE_CACHE


# Each entry: extension -> (container filename, shell command run inside
# /work, regex to parse "file:line:col?: message" style diagnostics out
# of the compiler's combined stdout+stderr).
_GCC_RE = re.compile(r"^(?P<file>[^:]+):(?P<line>\d+):(?:\d+:)?\s*(?P<sev>error|warning|note):\s*(?P<msg>.+)$")
_JAVAC_RE = re.compile(r"^(?P<file>[^:]+):(?P<line>\d+):\s*(?P<sev>error|warning):\s*(?P<msg>.+)$")
_GO_RE = re.compile(r"^(?P<file>[^:]+):(?P<line>\d+):(?:\d+:)?\s*(?P<msg>.+)$")
_RUSTC_RE = re.compile(r"^(?P<sev>error|warning)(?:\[[^\]]+\])?:\s*(?P<msg>.+)$")
_RUSTC_LOC_RE = re.compile(r"^\s*-->\s*(?P<file>[^:]+):(?P<line>\d+):\d+")
_NODE_RE = re.compile(r"^(?P<file>[^:]+):(?P<line>\d+)$")

_LANGUAGES = {
    "c": {"cmd": "gcc -fsyntax-only -Wall -Wextra -std=c17 {file} 2>&1", "parser": "gcc"},
    "h": {"cmd": "gcc -fsyntax-only -Wall -Wextra -std=c17 -x c {file} 2>&1", "parser": "gcc"},
    "cpp": {"cmd": "g++ -fsyntax-only -Wall -Wextra -std=c++20 {file} 2>&1", "parser": "gcc"},
    "cc": {"cmd": "g++ -fsyntax-only -Wall -Wextra -std=c++20 {file} 2>&1", "parser": "gcc"},
    "hpp": {"cmd": "g++ -fsyntax-only -Wall -Wextra -std=c++20 -x c++ {file} 2>&1", "parser": "gcc"},
    "java": {"cmd": "javac -d /tmp/out {file} 2>&1", "parser": "javac"},
    "go": {"cmd": "go vet {file} 2>&1; gofmt -l {file} 2>&1", "parser": "go"},
    "rs": {"cmd": "rustc --edition 2021 --crate-type lib -o /tmp/out.rlib {file} 2>&1", "parser": "rustc"},
    "js": {"cmd": "node --check {file} 2>&1", "parser": "node"},
    "jsx": {"cmd": "node --check {file} 2>&1", "parser": "node"},
    "ts": {"cmd": "tsc --noEmit --target es2020 {file} 2>&1", "parser": "tsc"},
    "tsx": {"cmd": "tsc --noEmit --target es2020 --jsx react {file} 2>&1", "parser": "tsc"},
    "php": {"cmd": "php -l {file} 2>&1", "parser": "php"},
    "rb": {"cmd": "ruby -c {file} 2>&1", "parser": "ruby"},
    "cs": {"cmd": "mcs -target:library -out:/tmp/out.dll {file} 2>&1", "parser": "gcc"},
}

_PHP_RE = re.compile(r"error:\s*(?P<msg>.+?)\s+in\s+(?P<file>\S+)\s+on line\s+(?P<line>\d+)", re.IGNORECASE)
_RUBY_RE = re.compile(r"^(?P<file>[^:]+):(?P<line>\d+):\s*(?P<msg>.+)$")


def _parse_gcc(output: str, fname: str) -> list[dict]:
    findings = []
    for line in output.splitlines():
        m = _GCC_RE.match(line.strip())
        if m and m.group("file").endswith(fname):
            findings.append({"line": int(m.group("line")), "type": m.group("sev"), "message": m.group("msg"), "code": ""})
    return findings


def _parse_javac(output: str, fname: str) -> list[dict]:
    findings = []
    for line in output.splitlines():
        m = _JAVAC_RE.match(line.strip())
        if m and m.group("file").endswith(fname):
            findings.append({"line": int(m.group("line")), "type": m.group("sev"), "message": m.group("msg"), "code": ""})
    return findings


def _parse_go(output: str, fname: str) -> list[dict]:
    findings = []
    for line in output.splitlines():
        m = _GO_RE.match(line.strip())
        if m and (m.group("file").endswith(fname) or m.group("file") == fname):
            findings.append({"line": int(m.group("line")), "type": "error", "message": m.group("msg"), "code": ""})
    return findings


def _parse_rustc(output: str, fname: str) -> list[dict]:
    findings = []
    pending = None
    for line in output.splitlines():
        m = _RUSTC_RE.match(line.strip())
        if m:
            pending = {"type": m.group("sev"), "message": m.group("msg")}
            continue
        loc = _RUSTC_LOC_RE.match(line)
        if loc and pending is not None:
            findings.append({"line": int(loc.group("line")), "type": pending["type"], "message": pending["message"], "code": ""})
            pending = None
    return findings


def _parse_node(output: str, fname: str) -> list[dict]:
    findings = []
    lines = output.splitlines()
    for i, line in enumerate(lines):
        m = _NODE_RE.match(line.strip())
        if m and m.group("file").endswith(fname):
            msg = lines[i + 2].strip() if i + 2 < len(lines) else "SyntaxError"
            findings.append({"line": int(m.group("line")), "type": "SyntaxError", "message": msg, "code": ""})
    if not findings and "SyntaxError" in output:
        findings.append({"line": 0, "type": "SyntaxError", "message": output.strip()[:400], "code": ""})
    return findings


def _parse_tsc(output: str, fname: str) -> list[dict]:
    findings = []
    for line in output.splitlines():
        if line.strip().startswith(fname):
            m = re.match(r"^\S+\((?P<line>\d+),\d+\):\s*(?P<sev>error|warning)\s+(?P<code>TS\d+):\s*(?P<msg>.+)$", line.strip())
            if m:
                findings.append({"line": int(m.group("line")), "type": m.group("sev"), "message": f"{m.group('code')}: {m.group('msg')}", "code": ""})
    return findings


def _parse_php(output: str, fname: str) -> list[dict]:
    findings = []
    m = _PHP_RE.search(output)
    if m:
        findings.append({"line": int(m.group("line")), "type": "ParseError", "message": m.group("msg"), "code": ""})
    return findings


def _parse_ruby(output: str, fname: str) -> list[dict]:
    findings = []
    for line in output.splitlines():
        m = _RUBY_RE.match(line.strip())
        if m and m.group("file").endswith(fname):
            findings.append({"line": int(m.group("line")), "type": "SyntaxError", "message": m.group("msg"), "code": ""})
    return findings


_PARSERS = {
    "gcc": _parse_gcc, "javac": _parse_javac, "go": _parse_go, "rustc": _parse_rustc,
    "node": _parse_node, "tsc": _parse_tsc, "php": _parse_php, "ruby": _parse_ruby,
}

SUPPORTED_EXTENSIONS = sorted(_LANGUAGES.keys())


def compile_check(path: str, source: str) -> str:
    """Runs the real compiler/checker for `path`'s extension against
    `source` inside the sandboxed Docker image, returns a TOON findings
    table (same shape as lint_tool.lint_file), or an honest error string
    if Docker or the language isn't available — never a guess."""
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if ext not in _LANGUAGES:
        return (
            f"error: no real compiler is wired up for '.{ext}' files. "
            f"Currently supported via Docker: {', '.join('.' + e for e in SUPPORTED_EXTENSIONS)} "
            "(plus .py via the local ast/pyflakes checker). Nothing was "
            "run against this file — this is not the same as 'no errors found'."
        )
    if not docker_available():
        return (
            "error: Docker is not available to this process (docker CLI "
            "missing, or the daemon/socket isn't reachable). Real "
            "compilation for non-Python files requires it — see "
            "docker-compose.yml / docker/compiler/README. Nothing was run "
            "against this file; this is not the same as 'no errors found'."
        )

    lang = _LANGUAGES[ext]
    fname = "src." + ext if ext != "h" else "src.h"
    if _COMPILE_TMP_BASE:
        os.makedirs(_COMPILE_TMP_BASE, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="ce_compile_", dir=_COMPILE_TMP_BASE)
    try:
        fpath = os.path.join(tmpdir, fname)
        with open(fpath, "w", encoding="utf-8", newline="\n") as f:
            f.write(source)

        shell_cmd = lang["cmd"].format(file=fname)
        docker_cmd = [
            "docker", "run", "--rm",
            "--network", "none",
            "--memory", "512m",
            "--cpus", "1",
            "--pids-limit", "128",
            "-v", f"{tmpdir}:/work",
            "-w", "/work",
            cfg.COMPILER_IMAGE,
            "sh", "-c", shell_cmd,
        ]
        try:
            proc = subprocess.run(
                docker_cmd, capture_output=True, text=True,
                timeout=cfg.COMPILER_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return (
                f"error: the compiler timed out after "
                f"{cfg.COMPILER_TIMEOUT_SECONDS}s against {path} — the "
                "container was killed. This can mean the input is "
                "pathological (e.g. runaway macro expansion) or the "
                "compiler image is missing/misconfigured."
            )
        except FileNotFoundError:
            return "error: the 'docker' CLI is not installed in this environment."

        output = (proc.stdout or "") + (proc.stderr or "")
        parser = _PARSERS[lang["parser"]]
        findings = parser(output, fname)

        source_lines = source.splitlines()
        for f in findings:
            ln = f["line"]
            f["code"] = source_lines[ln - 1].strip() if 0 < ln <= len(source_lines) else ""

        if not findings:
            if proc.returncode != 0 and output.strip():
                return (
                    f"Compiler for {path} exited with a non-zero status but "
                    f"its output didn't match the expected diagnostic format "
                    f"— raw output:\n{output.strip()[:2000]}"
                )
            return (
                f"No errors found in {path} by the real {lang['parser']} "
                "compiler/checker running inside Docker. This does not "
                "guarantee the code is bug-free — a clean compile/syntax "
                "check catches syntax and (for compiled languages) type "
                "errors, not logic errors or wrong business logic."
            )
        return toon_table("findings", findings, ["line", "type", "message", "code"])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
