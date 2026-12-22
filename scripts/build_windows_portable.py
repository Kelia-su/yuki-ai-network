"""Build a local Windows x64 miner from a CPython installation and a matching venv."""
from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path
import shutil
import sys
import sysconfig
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(sys.base_prefix)


def dependencies(site: Path, project: dict) -> dict[str, metadata.Distribution]:
    sys.path.insert(0, str(site))
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    installed = {canonicalize_name(dist.name): dist for dist in metadata.distributions(path=[str(site)])}
    pending = [*project["dependencies"], *project["optional-dependencies"]["train"]]
    selected = {}
    while pending:
        req = Requirement(pending.pop())
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        name = canonicalize_name(req.name)
        dist = installed.get(name)
        if not dist or not req.specifier.contains(dist.version, prereleases=True):
            raise SystemExit(f"Missing or incompatible in {site}: {req}")
        if req.extras or req.url:
            raise SystemExit(f"Unsupported dependency: {req}")
        if name not in selected:
            selected[name] = dist
            pending.extend(dist.requires or [])
    return dict(sorted(selected.items()))


def runtime_files(site: Path, selected: dict, crt: Path) -> dict[str, Path]:
    tag = f"python{sys.version_info.major}{sys.version_info.minor}"
    files = {name: BASE / name for name in ("python.exe", "python3.dll", f"{tag}.dll", "LICENSE.txt")}
    for name in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
        if not (crt / name).is_file():
            raise SystemExit(f"Missing x64 MSVC runtime: {crt / name}")
    for path in crt.glob("*.dll"):
        files[path.name] = path
    for path in (BASE / "DLLs").iterdir():
        if path.suffix in {".dll", ".pyd"} and not path.name.startswith(("_test", "_ctypes_test", "_tkinter", "tcl", "tk")):
            files[f"DLLs/{path.name}"] = path
    for directory, folders, names in (BASE / "Lib").walk():
        folders[:] = [name for name in folders if name not in {
            "site-packages", "__pycache__", "test", "tests", "ensurepip", "idlelib", "tkinter", "turtledemo",
        }]
        for name in names:
            if name.endswith(".py"):
                path = directory / name
                files[path.relative_to(BASE).as_posix()] = path
    for dist in selected.values():
        records = dist.files
        if not records:
            raise SystemExit(f"Missing wheel RECORD: {dist.name}")
        for record in records:
            if record.is_absolute() or ".." in record.parts or record.suffix in {".pyc", ".pth"}:
                continue
            if record.name in {"direct_url.json", "RECORD", "INSTALLER", "REQUESTED"}:
                continue
            path = site / record
            if not path.resolve().is_relative_to(site) or not path.is_file():
                raise SystemExit(f"Invalid installed file: {record}")
            files[f"Lib/site-packages/{record.as_posix()}"] = path
    source = ROOT / "src/yuki"
    for path in (*source.rglob("*.py"), *source.glob("cuda_ext/*.cu")):
        if not path.resolve().is_relative_to(source):
            raise SystemExit(f"Source outside package: {path}")
        files[path.relative_to(ROOT / "src").as_posix()] = path
    return files


def build(output: Path, files: dict[str, Path], project: dict, versions: str) -> None:
    tag = f"python{sys.version_info.major}{sys.version_info.minor}"
    contents: dict[str, Path | bytes] = {f"runtime/{key}": value for key, value in files.items()}
    contents["LICENSE"] = ROOT / "LICENSE"
    contents["WINDOWS-PORTABLE.md"] = Path(__file__).with_name("WINDOWS-PORTABLE.md")
    contents["versions.txt"] = versions.encode("utf-8")
    contents[f"runtime/{tag}._pth"] = b".\r\nLib\r\nDLLs\r\nLib/site-packages\r\n"
    contents["runtime/portable_start.py"] = Path(__file__).with_name("portable_start.py")
    contents["Start.cmd"] = (
        '@echo off\r\nsetlocal DisableDelayedExpansion\r\n'
        '"%~dp0runtime\\python.exe" -I -B -X utf8 -u -m portable_start\r\n'
        'set "result=%errorlevel%"\r\npause\r\nexit /b %result%\r\n'
    ).encode("ascii")
    for command in ("yuki-miner", "yuki-wallet"):
        module, function = project["scripts"][command].split(":")
        contents[f"{command}.cmd"] = (
            '@echo off\r\nsetlocal DisableDelayedExpansion\r\n'
            '"%~dp0runtime\\python.exe" -I -B -X utf8 -u -c '
            f'"import sys; from {module} import {function}; sys.argv[0]=\'{command}\'; '
            f'raise SystemExit({function}())" %*\r\nexit /b %errorlevel%\r\n'
        ).encode("ascii")
    with zipfile.ZipFile(output, "x") as archive:
        for name, source in sorted(contents.items()):
            entry = zipfile.ZipInfo(f"yuki-miner/{name}")
            entry.compress_type = zipfile.ZIP_DEFLATED
            if isinstance(source, bytes):
                archive.writestr(entry, source)
            else:
                entry.file_size = source.stat().st_size
                with source.open("rb") as reader, archive.open(entry, "w") as writer:
                    shutil.copyfileobj(reader, writer, 1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv")
    parser.add_argument("--crt", type=Path, required=True, help="VS Redist x64 Microsoft.VC143.CRT directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="check the build inputs only")
    mode.add_argument("--output", type=Path, help="new local ZIP path (never overwritten)")
    args = parser.parse_args()
    if args.output and (args.output.suffix.lower() != ".zip" or args.output.exists()):
        parser.error("choose a new .zip path; existing files are never replaced")
    if sysconfig.get_platform() != "win-amd64" or sys.implementation.name != "cpython" or sys.version_info < (3, 12):
        parser.error("requires Windows x64 CPython 3.12+")
    config = (args.venv / "pyvenv.cfg").read_text(encoding="utf-8")
    if f"version = {sys.version.split()[0]}" not in config.splitlines():
        parser.error("use the CPython version that created the venv")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    site = args.venv.resolve() / "Lib/site-packages"
    selected = dependencies(site, project)
    versions = f"CPython {sys.version.split()[0]} win-amd64\n{project['name']}=={project['version']} (worktree)\n"
    versions += "".join(f"{name}=={dist.version}\n" for name, dist in selected.items())
    print(versions, flush=True)
    files = runtime_files(site, selected, args.crt)
    print(f"{len(files)} runtime files, {sum(path.stat().st_size for path in files.values())} bytes", flush=True)
    if args.output:
        output = args.output.absolute()
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as staging:
            archive = Path(staging) / "portable.zip"
            build(archive, files, project, versions)
            archive.rename(output)
        print(f"{output}: {output.stat().st_size} bytes")


if __name__ == "__main__":
    main()