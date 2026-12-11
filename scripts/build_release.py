#!/usr/bin/env python3
"""Build a deterministic source archive and SHA256SUMS for a release.

The archive contains the tracked files of one Git tree, sorted by path, with
fixed ZIP metadata and ``ZIP_STORED`` compression.  A generated
``RELEASE-METADATA.json`` binds the archive to the commit, project version and
``SOURCE_DATE_EPOCH`` used for the build.  Building the same commit twice, on
any platform with Python 3.11+, must produce byte-identical archives;
``--check-reproducible`` verifies that before the artifact is written.

Release mode (the default) reads blobs from ``HEAD`` with ``git archive``, so
the result does not depend on checkout line-ending conversion.  ``--worktree``
is a development mode for an uncommitted tree; its artifacts record
``"dirty": true`` when that tree differs from HEAD and are not release
artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
METADATA_NAME = "RELEASE-METADATA.json"
SHA256SUMS_NAME = "SHA256SUMS"
ARTIFACT_SUFFIXES = (".zip", ".tar.gz", ".whl")
# 1980-01-01T00:00:00Z, the earliest timestamp the ZIP format can represent.
_ZIP_EPOCH_MIN = 315532800
_SHA256_LINE = re.compile(r"([0-9a-f]{64})  (.+)")


class ReleaseError(Exception):
    """A release artifact could not be built or verified."""


def _git(*args: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError as exc:
        raise ReleaseError(f"git is required for release builds: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise ReleaseError(
            f"git {' '.join(args)} failed: {detail or 'unknown git error'}")
    return result.stdout


def _safe_relative(name: str) -> str:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ReleaseError(f"unsafe archive path: {name!r}")
    return name


def read_project() -> dict[str, str]:
    try:
        with (ROOT / "pyproject.toml").open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ReleaseError(f"cannot read pyproject.toml: {exc}") from exc
    project = data.get("project")
    if not isinstance(project, dict):
        raise ReleaseError("pyproject.toml has no [project] table")
    name = project.get("name")
    version = project.get("version")
    if not isinstance(name, str) or not name:
        raise ReleaseError("pyproject.toml project.name must be a non-empty string")
    if not isinstance(version, str) or not version:
        raise ReleaseError("pyproject.toml project.version must be a non-empty string")
    return {"name": name, "version": version}


def head_commit() -> str:
    commit = _git("rev-parse", "HEAD").decode("ascii", "replace").strip()
    if not re.fullmatch(r"[0-9a-f]{40,64}", commit):
        raise ReleaseError(f"unexpected git rev-parse output: {commit!r}")
    return commit


def commit_epoch() -> int:
    text = _git("log", "-1", "--format=%ct").decode("ascii", "replace").strip()
    try:
        return int(text, 10)
    except ValueError as exc:
        raise ReleaseError(
            "cannot read the HEAD commit time; pass --epoch or set SOURCE_DATE_EPOCH"
        ) from exc


def source_date_epoch(explicit: int | None) -> int:
    if explicit is not None:
        value, origin = explicit, "--epoch"
    else:
        raw = os.environ.get("SOURCE_DATE_EPOCH")
        if not raw:
            return commit_epoch()
        try:
            value = int(raw, 10)
        except ValueError as exc:
            raise ReleaseError(
                f"SOURCE_DATE_EPOCH must be an integer, got {raw!r}") from exc
        origin = "SOURCE_DATE_EPOCH"
    if value < 0:
        raise ReleaseError(f"{origin} must not be negative")
    return value


def tree_status() -> str:
    """Return ``git status --porcelain`` output for tracked and untracked files."""
    return _git(
        "status", "--porcelain=v1", "--untracked-files=normal"
    ).decode("utf-8", "replace")


def committed_tree_files() -> dict[str, bytes]:
    """Read every file of HEAD from the Git object store via a tar archive."""
    payload = _git("archive", "--format=tar", "HEAD")
    files: dict[str, bytes] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
            for member in archive.getmembers():
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ReleaseError(
                        f"unsupported tracked entry (only regular files are "
                        f"packaged): {member.name}")
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ReleaseError(f"cannot read archive member: {member.name}")
                files[_safe_relative(member.name)] = extracted.read()
    except tarfile.TarError as exc:
        raise ReleaseError(f"git archive output is not a readable tar: {exc}") from exc
    if not files:
        raise ReleaseError("git archive produced no files")
    return files


def working_tree_files(include_untracked: bool) -> dict[str, bytes]:
    """Read tracked files (and optionally untracked ones) from the working tree."""
    names = _git("ls-files", "-z").split(b"\0")
    if include_untracked:
        names += _git(
            "ls-files", "-z", "--others", "--exclude-standard").split(b"\0")
    files: dict[str, bytes] = {}
    for raw in sorted({name for name in names if name}):
        relative = _safe_relative(raw.decode("utf-8", "strict"))
        path = ROOT / relative
        if path.is_symlink():
            raise ReleaseError(f"tracked symlink is not supported: {relative}")
        try:
            files[relative] = path.read_bytes()
        except OSError as exc:
            raise ReleaseError(f"cannot read {relative}: {exc}") from exc
    if not files:
        raise ReleaseError("no files to package")
    return files


def build_metadata(
    project: dict[str, str],
    *,
    artifact: str,
    commit: str,
    dirty: bool,
    build_mode: str,
    epoch: int,
    file_count: int,
) -> bytes:
    metadata = {
        "artifact": artifact,
        "build_mode": build_mode,
        "commit": commit,
        "dirty": dirty,
        "file_count": file_count,
        "name": project["name"],
        "source_date_epoch": epoch,
        "version": project["version"],
    }
    return (
        json.dumps(metadata, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False).encode("utf-8")
        + b"\n"
    )


def build_archive(
    files: dict[str, bytes], metadata: bytes, epoch: int
) -> bytes:
    """Return the deterministic ZIP bytes for one release archive."""
    stamp = time.gmtime(max(epoch, _ZIP_EPOCH_MIN))
    date_time = (
        stamp.tm_year, stamp.tm_mon, stamp.tm_mday,
        stamp.tm_hour, stamp.tm_min, stamp.tm_sec,
    )
    entries = dict(files)
    entries[METADATA_NAME] = metadata
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=date_time)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3  # fixed Unix marker: identical on every OS
            info.external_attr = 0o100644 << 16  # fixed regular-file mode
            info.flag_bits = 0
            archive.writestr(info, entries[name])
    return buffer.getvalue()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_paths(outdir: Path) -> list[Path]:
    if not outdir.is_dir():
        raise ReleaseError(f"output directory does not exist: {outdir}")
    paths = [
        path for path in outdir.iterdir()
        if path.is_file()
        and any(path.name.endswith(suffix) for suffix in ARTIFACT_SUFFIXES)
    ]
    if not paths:
        raise ReleaseError(f"no release artifacts found in {outdir}")
    return sorted(paths, key=lambda path: path.name)


def write_sha256sums(outdir: Path) -> Path:
    lines = [
        f"{sha256_file(path)}  {path.name}" for path in artifact_paths(outdir)
    ]
    target = outdir / SHA256SUMS_NAME
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return target


def verify_sha256sums(outdir: Path) -> int:
    target = outdir / SHA256SUMS_NAME
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ReleaseError(f"cannot read {target}: {exc}") from exc
    problems: list[str] = []
    verified = 0
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        match = _SHA256_LINE.fullmatch(line)
        if match is None:
            problems.append(f"line {number}: malformed checksum line")
            continue
        expected, name = match.group(1), match.group(2)
        if Path(name).name != name or name in {".", ".."}:
            problems.append(f"line {number}: unsafe artifact name {name!r}")
            continue
        artifact = outdir / name
        if not artifact.is_file():
            problems.append(f"line {number}: missing artifact {name!r}")
            continue
        actual = sha256_file(artifact)
        if actual != expected:
            problems.append(
                f"line {number}: {name} is {actual}, expected {expected}")
            continue
        verified += 1
    if problems:
        raise ReleaseError(
            "SHA256SUMS verification failed: " + "; ".join(problems))
    if verified == 0:
        raise ReleaseError(f"{target} lists no artifacts")
    return verified


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a deterministic source archive and SHA256SUMS for a release."
        ),
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=ROOT / "dist",
        help="directory for the source archive and SHA256SUMS (default: dist/)",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="SOURCE_DATE_EPOCH override in seconds (default: HEAD commit time)",
    )
    parser.add_argument(
        "--worktree",
        action="store_true",
        help=(
            "development build from the working tree instead of HEAD; "
            "the archive is marked dirty when the tree is not clean"
        ),
    )
    parser.add_argument(
        "--include-untracked",
        action="store_true",
        help="with --worktree, also package non-ignored untracked files",
    )
    parser.add_argument(
        "--sha256sums",
        action="store_true",
        help="write SHA256SUMS for every artifact already in --outdir",
    )
    parser.add_argument(
        "--check-reproducible",
        action="store_true",
        help="build the archive twice and fail unless the bytes are identical",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="verify --outdir/SHA256SUMS instead of building an archive",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.verify:
            verified = verify_sha256sums(args.outdir)
            print(f"verified {verified} artifact(s) in {args.outdir}")
            return 0
        if args.include_untracked and not args.worktree:
            raise ReleaseError("--include-untracked requires --worktree")
        project = read_project()
        commit = head_commit()
        epoch = source_date_epoch(args.epoch)
        if args.worktree:
            status = tree_status().strip()
            files = working_tree_files(args.include_untracked)
            dirty = bool(status)
            build_mode = "worktree"
        else:
            if tree_status().strip():
                raise ReleaseError(
                    "the working tree is not clean; commit the release or use "
                    "--worktree for a development build")
            files = committed_tree_files()
            dirty = False
            build_mode = "commit"
        artifact = f"{project['name']}-{project['version']}-src.zip"
        metadata = build_metadata(
            project,
            artifact=artifact,
            commit=commit,
            dirty=dirty,
            build_mode=build_mode,
            epoch=epoch,
            file_count=len(files),
        )
        payload = build_archive(files, metadata, epoch)
        if args.check_reproducible:
            if build_archive(files, metadata, epoch) != payload:
                raise ReleaseError("archive bytes are not deterministic")
        outdir = args.outdir
        outdir.mkdir(parents=True, exist_ok=True)
        path = outdir / artifact
        path.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        print(f"artifact:   {path}")
        print(f"sha256:     {digest}")
        print(f"commit:     {commit}")
        print(f"epoch:      {epoch}")
        print(f"build_mode: {build_mode}")
        print(f"dirty:      {str(dirty).lower()}")
        print(f"files:      {len(files)}")
        if args.sha256sums:
            sums = write_sha256sums(outdir)
            print(f"checksums:  {sums}")
        return 0
    except ReleaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
