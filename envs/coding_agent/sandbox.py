"""Sandbox runners for coding-agent episodes.

LocalSandbox is the default (CI-friendly: tempfile + subprocess).
DockerSandbox is used when Docker is available and explicitly selected.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

from coding_agent.rewards import SuiteResult


class Sandbox(ABC):
    """Isolated workspace where the agent edits files and runs tests."""

    @abstractmethod
    def setup(self, task_dir: Path) -> Path:
        """Materialize a writable workspace from *task_dir*. Return workspace root."""

    @abstractmethod
    def write_file(self, relative_path: str, content: str) -> None:
        """Write *content* to *relative_path* under the workspace."""

    @abstractmethod
    def apply_patch(self, patch: str) -> None:
        """Apply a unified diff *patch* to the workspace."""

    @abstractmethod
    def run_tests(self, timeout_s: float = 30.0) -> SuiteResult:
        """Execute pytest in the workspace and return pass counts."""

    @abstractmethod
    def close(self) -> None:
        """Release sandbox resources (temp dirs, containers)."""


def _safe_join(root: Path, relative: str) -> Path:
    """Resolve *relative* under *root*; reject path escape."""
    candidate = (root / relative).resolve()
    root_resolved = root.resolve()
    if not str(candidate).startswith(str(root_resolved)):
        raise ValueError(f"path escapes workspace: {relative!r}")
    return candidate


def _parse_pytest_counts(output: str) -> tuple[int, int]:
    """Best-effort parse of pytest summary lines into (passed, total)."""
    import re

    # "3 passed", "2 failed, 1 passed", "1 passed, 1 skipped", etc.
    passed = 0
    failed = 0
    errored = 0
    for match in re.finditer(r"(\d+)\s+passed", output):
        passed = int(match.group(1))
    for match in re.finditer(r"(\d+)\s+failed", output):
        failed = int(match.group(1))
    for match in re.finditer(r"(\d+)\s+error", output):
        errored = int(match.group(1))

    total = passed + failed + errored
    if total == 0 and ("=== " in output or "test session" in output.lower()):
        # No tests collected or crash before summary.
        return 0, 0
    return passed, total


def _run_pytest_local(cwd: Path, timeout_s: float) -> SuiteResult:
    cmd = [os.environ.get("PYTHON", sys.executable), "-m", "pytest", "-q", "--tb=no"]
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        output = (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") + (exc.stderr or "")
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        return SuiteResult(passed=0, total=0, output=f"timeout after {timeout_s}s\n{output}")

    passed, total = _parse_pytest_counts(output)
    if total == 0 and proc.returncode != 0:
        # Treat collection/import failure as zero credit with unknown total.
        return SuiteResult(passed=0, total=0, output=output)
    return SuiteResult(passed=passed, total=total, output=output)


class LocalSandbox(Sandbox):
    """Subprocess + tempfile sandbox (no Docker). Suitable for CI on Windows/Linux."""

    def __init__(self) -> None:
        self._workspace: Path | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @property
    def workspace(self) -> Path:
        if self._workspace is None:
            raise RuntimeError("sandbox not set up; call setup() first")
        return self._workspace

    def setup(self, task_dir: Path) -> Path:
        self.close()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="coding_agent_")
        dest = Path(self._tmpdir.name) / "workspace"
        shutil.copytree(task_dir, dest)
        self._workspace = dest
        return dest

    def write_file(self, relative_path: str, content: str) -> None:
        path = _safe_join(self.workspace, relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def apply_patch(self, patch: str) -> None:
        apply_patch_to_workspace(self.workspace, patch)

    def run_tests(self, timeout_s: float = 30.0) -> SuiteResult:
        return _run_pytest_local(self.workspace, timeout_s)

    def close(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
        self._workspace = None


class DockerSandbox(Sandbox):
    """Docker-backed sandbox: non-root user, memory/CPU limits, bind-mounted workspace."""

    def __init__(
        self,
        *,
        image: str = "coding-agent-sandbox:latest",
        memory: str = "512m",
        cpus: str = "1.0",
        copy_workspace: bool = False,
    ) -> None:
        self.image = image
        self.memory = memory
        self.cpus = cpus
        self.copy_workspace = copy_workspace
        self._host_workspace: Path | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @property
    def workspace(self) -> Path:
        if self._host_workspace is None:
            raise RuntimeError("sandbox not set up; call setup() first")
        return self._host_workspace

    def setup(self, task_dir: Path) -> Path:
        self.close()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="coding_agent_docker_")
        dest = Path(self._tmpdir.name) / "workspace"
        shutil.copytree(task_dir, dest)
        self._host_workspace = dest
        return dest

    def write_file(self, relative_path: str, content: str) -> None:
        path = _safe_join(self.workspace, relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def apply_patch(self, patch: str) -> None:
        apply_patch_to_workspace(self.workspace, patch)

    def _docker_run(self, command: Sequence[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        workspace = self.workspace.resolve()
        # Mount host workspace at /workspace; run as non-root uid matching image user `agent`.
        docker_cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--memory",
            self.memory,
            "--cpus",
            self.cpus,
            "--user",
            "agent",
            "-v",
            f"{workspace}:/workspace",
            "-w",
            "/workspace",
            self.image,
            *command,
        ]
        return subprocess.run(
            docker_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )

    def run_tests(self, timeout_s: float = 30.0) -> SuiteResult:
        try:
            proc = self._docker_run(
                ["python", "-m", "pytest", "-q", "--tb=no"],
                timeout_s=timeout_s,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("docker binary not found") from exc
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or "") + (exc.stderr or "")
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            return SuiteResult(passed=0, total=0, output=f"timeout after {timeout_s}s\n{output}")

        output = (proc.stdout or "") + (proc.stderr or "")
        passed, total = _parse_pytest_counts(output)
        return SuiteResult(passed=passed, total=total, output=output)

    def close(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
        self._host_workspace = None


def docker_available() -> bool:
    """Return True if the docker CLI can talk to a daemon."""
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def create_sandbox(*, prefer_docker: bool | None = None) -> Sandbox:
    """Factory: LocalSandbox by default; DockerSandbox when Docker is available and requested.

    Preference order:
    - prefer_docker=True  -> Docker if available else Local
    - prefer_docker=False -> Local
    - prefer_docker=None  -> env CODING_AGENT_SANDBOX=docker|local, else Local
      (Docker only auto-selected when CODING_AGENT_SANDBOX=docker and docker_available())
    """
    if prefer_docker is None:
        mode = os.environ.get("CODING_AGENT_SANDBOX", "local").strip().lower()
        prefer_docker = mode == "docker"

    if prefer_docker and docker_available():
        return DockerSandbox()
    return LocalSandbox()


def apply_patch_to_workspace(workspace: Path, patch: str) -> None:
    """Apply a unified diff using GNU/BSD patch when present, else a pure-Python fallback."""
    patch_bin = shutil.which("patch")
    if patch_bin:
        proc = subprocess.run(
            [patch_bin, "-p1", "--batch", "--forward"],
            cwd=workspace,
            input=patch,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"patch failed (exit {proc.returncode}): {proc.stderr or proc.stdout}"
            )
        return
    _apply_unified_diff(workspace, patch)


def _apply_unified_diff(workspace: Path, patch: str) -> None:
    """Minimal unified-diff applier for environments without GNU patch."""
    lines = patch.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- "):
            # Expect --- a/path or --- path
            old = line[4:].strip().split("\t")[0]
            if old.startswith("a/"):
                old = old[2:]
            i += 1
            if i >= len(lines) or not lines[i].startswith("+++ "):
                raise RuntimeError("malformed unified diff: missing +++")
            new = lines[i][4:].strip().split("\t")[0]
            if new.startswith("b/"):
                new = new[2:]
            i += 1
            target = new if new != "/dev/null" else old
            file_path = _safe_join(workspace, target)
            original = (
                file_path.read_text(encoding="utf-8").splitlines(keepends=True)
                if file_path.exists()
                else []
            )
            hunks_out: list[str] = []
            src_idx = 0
            while i < len(lines) and lines[i].startswith("@@"):
                header = lines[i]
                i += 1
                # @@ -l,s +l,s @@
                import re

                m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", header)
                if not m:
                    raise RuntimeError(f"malformed hunk header: {header!r}")
                old_start = int(m.group(1)) - 1  # 0-based
                # Copy untouched prefix
                while src_idx < old_start and src_idx < len(original):
                    hunks_out.append(original[src_idx])
                    src_idx += 1
                while i < len(lines) and not lines[i].startswith("@@") and not lines[i].startswith("--- "):
                    hl = lines[i]
                    if hl.startswith("\\"):  # "\ No newline at end of file"
                        i += 1
                        continue
                    if hl.startswith(" "):
                        hunks_out.append(original[src_idx] if src_idx < len(original) else hl[1:])
                        src_idx += 1
                    elif hl.startswith("-"):
                        src_idx += 1
                    elif hl.startswith("+"):
                        hunks_out.append(hl[1:])
                    else:
                        # Context without prefix — treat as end of hunks for this file
                        break
                    i += 1
            while src_idx < len(original):
                hunks_out.append(original[src_idx])
                src_idx += 1
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text("".join(hunks_out), encoding="utf-8")
            continue
        i += 1
