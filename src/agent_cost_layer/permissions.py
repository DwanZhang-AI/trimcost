"""Role-scoped filesystem isolation and clean isolated-review sandbox transfer.

- Every role owns `/agents/<role>/{work,records,tmp}`.
- Peer `work/`, `input/`, `INSTRUCTION.md`, and transferred `work/independent/` are strictly read-only.
- Path traversal (`..`), NUL bytes, and symlink escapes outside workspace are rejected.
- Tier-2 isolated reviewers operate in a clean disposable directory seeded strictly from whitelisted
  paths, and transfer back only newly generated reports & evidence with SHA-256 verification.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from .state import ALL_ROLES, ISOLATED_CAPABLE_REVIEWERS, OWNERS
from .util import atomic_json, atomic_write_bytes, file_sha256

INTERNAL_WORK_DIRS: tuple[str, ...] = ("records", "tmp")


def normalize_virtual_path(path: str, prefix: str = "/") -> str:
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError(f"Invalid path: {path!r}")
    p = PurePosixPath(path)
    if not p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Path must be absolute without parent traversal: {path!r}")
    norm = str(p)
    if not norm.startswith(prefix):
        raise ValueError(f"Path {norm!r} must be inside {prefix!r}")
    return norm


def is_agent_record(path: str) -> bool:
    """Identify an agent's internal bookkeeping directory (never a formal deliverable)."""
    parts = PurePosixPath(path).parts
    if len(parts) < 4 or parts[:2] != ("/", "agents"):
        return False
    return parts[3] == "records" or parts[3:5] == ("work", "records")


@dataclass(frozen=True)
class RoleFilesystemPolicy:
    role: str
    isolated: bool
    read_roots: tuple[str, ...]
    write_roots: tuple[str, ...]
    deny_write_roots: tuple[str, ...]
    deny_read_roots: tuple[str, ...] = ()

    def can_write(self, virtual_path: str) -> bool:
        norm = normalize_virtual_path(virtual_path)
        p = PurePosixPath(norm)
        for denied in self.deny_write_roots:
            if p == PurePosixPath(denied) or p.is_relative_to(denied):
                return False
        return any(p == PurePosixPath(w) or p.is_relative_to(w) for w in self.write_roots)

    def can_read(self, virtual_path: str) -> bool:
        norm = normalize_virtual_path(virtual_path)
        p = PurePosixPath(norm)
        for denied in self.deny_read_roots:
            if p == PurePosixPath(denied) or p.is_relative_to(denied):
                return False
        return any(p == PurePosixPath(r) or p.is_relative_to(r) for r in self.read_roots)


def role_filesystem(
    role: str,
    *,
    isolated: bool = False,
    review_root: str | None = None,
    blind_deny_roots: tuple[str, ...] = (),
) -> RoleFilesystemPolicy:
    base_role = role.removesuffix("_isolated")
    if role not in ALL_ROLES and base_role not in ALL_ROLES:
        raise ValueError(f"Unknown workflow role: {role!r}")
    if isolated and base_role not in ISOLATED_CAPABLE_REVIEWERS:
        raise ValueError(f"Role {role!r} is not eligible for isolated review sandbox")

    if isolated:
        expected_parent = PurePosixPath(f"/agents/{base_role}/work/independent")
        if not review_root or PurePosixPath(review_root).parent != expected_parent:
            raise ValueError(
                f"Isolated reviewer {role!r} requires review_root directly under {expected_parent}"
            )
        return RoleFilesystemPolicy(
            role=role,
            isolated=True,
            read_roots=("/",),
            write_roots=(review_root,),
            deny_write_roots=(f"{review_root}/review_inputs.json",),
            deny_read_roots=blind_deny_roots,
        )

    own_root = f"/agents/{base_role}"
    deny_writes: list[str] = [f"{own_root}/INSTRUCTION.md"]
    if base_role in ISOLATED_CAPABLE_REVIEWERS:
        # Once transferred back, independent review artifacts are strictly read-only!
        deny_writes.append(f"{own_root}/work/independent")
    return RoleFilesystemPolicy(
        role=base_role,
        isolated=False,
        read_roots=("/",),
        write_roots=(f"{own_root}/work", f"{own_root}/records", f"{own_root}/tmp"),
        deny_write_roots=tuple(deny_writes),
        deny_read_roots=blind_deny_roots,
    )


class Workspace:
    """Host-backed virtual filesystem enforcing strict role read/write boundaries."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in ("input", "experiments", "releases", "runtime", "online_backflow"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        for role in ALL_ROLES:
            if role.endswith("_isolated"):
                continue
            for part in ("work", "records", "tmp"):
                (self.root / "agents" / role / part).mkdir(parents=True, exist_ok=True)
            if role in ISOLATED_CAPABLE_REVIEWERS:
                (self.root / "agents" / role / "work" / "independent").mkdir(
                    parents=True, exist_ok=True
                )

    def resolve(self, virtual_path: str) -> Path:
        norm = normalize_virtual_path(virtual_path)
        rel = norm.lstrip("/")
        target = (self.root / rel).resolve()
        if target != self.root and not target.is_relative_to(self.root):
            raise PermissionError(f"Symlink or path escape blocked: {virtual_path!r}")
        return target

    def exists(self, virtual_path: str) -> bool:
        return self.resolve(virtual_path).exists()

    def is_file(self, virtual_path: str) -> bool:
        return self.resolve(virtual_path).is_file()

    def read_bytes(self, virtual_path: str) -> bytes:
        return self.resolve(virtual_path).read_bytes()

    def read_json(self, virtual_path: str) -> Any:
        return json.loads(self.read_bytes(virtual_path).decode("utf-8"))

    def write_bytes_system(self, virtual_path: str, data: bytes) -> None:
        """System-level write (used only by orchestrator/controller, never untrusted agents)."""
        atomic_write_bytes(self.resolve(virtual_path), data)

    def write_json_system(self, virtual_path: str, value: Any) -> None:
        atomic_json(self.resolve(virtual_path), value)

    def inventory(
        self, virtual_dir: str, exclude_top: Iterable[str] = ()
    ) -> list[dict[str, Any]]:
        base = self.resolve(virtual_dir)
        excluded = set(exclude_top)
        rows: list[dict[str, Any]] = []
        if not base.exists():
            return rows
        for dirpath, dirnames, filenames in os.walk(base):
            rel_dir = Path(dirpath).relative_to(base)
            if rel_dir == Path("."):
                dirnames[:] = sorted(d for d in dirnames if d not in excluded)
            else:
                dirnames.sort()
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                rel = (rel_dir / fname).as_posix() if rel_dir != Path(".") else fname
                if rel.split("/", 1)[0] in excluded:
                    continue
                if full.is_symlink():
                    raise PermissionError(f"Symlinks are forbidden in formal workspace: {rel}")
                rows.append(
                    {
                        "path": rel,
                        "type": "file",
                        "size": full.stat().st_size,
                        "sha256": file_sha256(full),
                    }
                )
        rows.sort(key=lambda r: r["path"])
        return rows

    def path_fingerprint(self, virtual_path: str) -> str:
        target = self.resolve(virtual_path)
        if not target.exists():
            raise FileNotFoundError(f"Referenced path does not exist: {virtual_path}")
        if target.is_file():
            return file_sha256(target)
        rows = self.inventory(virtual_path)
        return "dir:" + json.dumps(rows, sort_keys=True, separators=(",", ":"))

    def scoped(self, policy: RoleFilesystemPolicy) -> "ScopedWorkspace":
        return ScopedWorkspace(self, policy)


class ScopedWorkspace:
    """Role-scoped view enforcing read/write policies on every filesystem access."""

    def __init__(self, workspace: Workspace, policy: RoleFilesystemPolicy):
        self._ws = workspace
        self.policy = policy

    def is_file(self, virtual_path: str) -> bool:
        norm = normalize_virtual_path(virtual_path)
        if not self.policy.can_read(norm):
            raise PermissionError(f"Role {self.policy.role!r} is forbidden from reading {norm!r}")
        return self._ws.is_file(norm)

    def read_bytes(self, virtual_path: str) -> bytes:
        norm = normalize_virtual_path(virtual_path)
        if not self.policy.can_read(norm):
            raise PermissionError(
                f"Role {self.policy.role!r} is forbidden from reading {norm!r}"
            )
        return self._ws.read_bytes(norm)

    def read_json(self, virtual_path: str) -> Any:
        return json.loads(self.read_bytes(virtual_path).decode("utf-8"))

    def write_bytes(self, virtual_path: str, data: bytes) -> None:
        norm = normalize_virtual_path(virtual_path)
        if not self.policy.can_write(norm):
            raise PermissionError(
                f"Role {self.policy.role!r} is forbidden from writing {norm!r}"
            )
        self._ws.write_bytes_system(norm, data)

    def write_json(self, virtual_path: str, value: Any) -> None:
        norm = normalize_virtual_path(virtual_path)
        if not self.policy.can_write(norm):
            raise PermissionError(
                f"Role {self.policy.role!r} is forbidden from writing {norm!r}"
            )
        self._ws.write_json_system(norm, value)

    def exists(self, virtual_path: str) -> bool:
        norm = normalize_virtual_path(virtual_path)
        if not self.policy.can_read(norm):
            return False
        return self._ws.exists(norm)

    def list_files(self, virtual_dir: str) -> list[str]:
        norm = normalize_virtual_path(virtual_dir)
        if not self.policy.can_read(norm):
            raise PermissionError(
                f"Role {self.policy.role!r} is forbidden from listing {norm!r}"
            )
        return [r["path"] for r in self._ws.inventory(norm)]


class IsolatedSandbox:
    """Disposable clean sandbox for Tier-2 independent reviews (builder/quality/optimizer)."""

    def __init__(
        self,
        primary: Workspace,
        reviewer_role: str,
        request_id: str,
        whitelisted_paths: list[str],
        *,
        blind_deny_roots: tuple[str, ...] = (),
    ):
        if reviewer_role not in ISOLATED_CAPABLE_REVIEWERS:
            raise ValueError(f"{reviewer_role!r} does not support isolated review")
        self.primary = primary
        self.reviewer_role = reviewer_role
        self.request_id = request_id
        self.review_root = f"/agents/{reviewer_role}/work/independent/{request_id}"
        self._tmpdir = Path(tempfile.mkdtemp(prefix=f"iso-{reviewer_role}-{request_id}-"))
        self.workspace = Workspace(self._tmpdir)
        self.copied_paths: list[str] = []

        for vpath in whitelisted_paths:
            norm = normalize_virtual_path(vpath)
            src = primary.resolve(norm)
            if not src.exists():
                raise ValueError(f"Independent review input is not available: {norm}")
            dst = self.workspace.resolve(norm)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            self.copied_paths.append(norm)

        for sub in ("evidence", "records", "tmp"):
            self.workspace.resolve(f"{self.review_root}/{sub}").mkdir(parents=True, exist_ok=True)
        self.workspace.write_json_system(
            f"{self.review_root}/review_inputs.json",
            {"request_id": request_id, "reviewer_role": reviewer_role, "paths": self.copied_paths},
        )
        self.policy = role_filesystem(
            f"{reviewer_role}_isolated",
            isolated=True,
            review_root=self.review_root,
            blind_deny_roots=blind_deny_roots,
        )
        self.scoped = self.workspace.scoped(self.policy)

    def transfer_back(self, cited_files: set[str]) -> list[str]:
        """Verify untouched inputs and copy newly produced independent artifacts back to primary."""
        created = sorted(
            p
            for p in cited_files
            if PurePosixPath(p).is_relative_to(self.review_root)
        )
        existing = sorted(cited_files - set(created))
        for p in existing:
            if not self.primary.exists(p):
                raise ValueError(
                    f"Cited existing input {p} missing in primary workspace; copy observed evidence into {self.review_root}/evidence/"
                )
            if self.primary.path_fingerprint(p) != self.workspace.path_fingerprint(p):
                raise ValueError(
                    f"An input cited as evidence changed inside isolated sandbox: {p}. "
                    f"Save observed copy under {self.review_root}/evidence/"
                )

        transferred: list[str] = []
        for p in created:
            src = self.workspace.resolve(p)
            dst = self.primary.resolve(p)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                # Verify byte-exact SHA-256 after transfer
                if file_sha256(src) != file_sha256(dst):
                    raise RuntimeError(f"SHA-256 verification failed after transferring {p}")
            transferred.append(p)
        return transferred

    def close(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)
