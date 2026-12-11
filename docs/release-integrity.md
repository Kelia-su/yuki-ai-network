# Release integrity: reproducible source packages and SHA256 verification

Status: **integrity tooling for research/testnet source releases, not a
production supply-chain claim.** The package built here is the same research
prototype described in [release-candidate](release-candidate.md): no mainnet, no
real asset, test YUKI has no value. This document is about verifying that an
archive contains the source it claims to contain; it is not a security audit and
it does not make the code production-ready.

## What a release consists of

The `package` job in [`.github/workflows/tests.yml`](../.github/workflows/tests.yml)
runs only after the test job passes and publishes four files as one workflow
artifact:

| File | Producer | Role |
| --- | --- | --- |
| `yuki-prototype-<version>-src.zip` | `scripts/build_release.py` | **Canonical integrity artifact.** Deterministic archive of the pushed commit plus `RELEASE-METADATA.json`. |
| `yuki_prototype-<version>.tar.gz` | `python -m build` | Convenience sdist for pip. Same source tree, but its bytes are not guaranteed reproducible; verify it against the published `SHA256SUMS`. |
| `yuki_prototype-<version>-py3-none-any.whl` | `python -m build` | Convenience wheel. Same caveat as the sdist. |
| `SHA256SUMS` | `scripts/build_release.py --sha256sums` | `<sha256><two spaces><filename>` lines for every artifact above; GNU `sha256sum -c` compatible. |

The checksum list is also written to the workflow run summary, so the hashes can
be recorded without downloading the artifact. No repository secrets are used by
the packaging job, and the only network access it needs beyond `actions/*` is
`pip` installing the build backend.

`yuki-prototype` is the distribution name in `pyproject.toml`; the source
archive uses the project name verbatim, while the sdist and wheel filenames use
the normalized `yuki_prototype` spelling.

## Why the source archive is reproducible

`scripts/build_release.py` (Python 3.11+, standard library only, no network)
builds the archive with these rules:

1. **File list.** Release mode reads the tracked files of `HEAD` through
   `git archive --format=tar HEAD`. This means the archive contains exactly the
   committed tree and not build output, caches, untracked files or local
   configuration. It also means checkout line-ending conversion (`core.autocrlf`
   and friends) cannot change the packaged bytes.
2. **Order.** Members are sorted by path (`RELEASE-METADATA.json` included in
   the same sort).
3. **Timestamps.** Every member uses `SOURCE_DATE_EPOCH` when that environment
   variable is set, otherwise the `HEAD` commit time
   (`git log -1 --format=%ct`). The CI job therefore uses the commit time; it is
   recorded in the archive metadata. Epochs before 1980-01-01 are clamped to the
   ZIP minimum.
4. **No compression.** Members use `ZIP_STORED`, so the bytes do not depend on
   the zlib version of the machine that builds the archive.
5. **Fixed metadata.** `create_system` is pinned to the Unix marker, every
   member gets mode `100644`, and no extra fields or comments are written.
6. **Bound metadata.** `RELEASE-METADATA.json` is a canonical (sorted-key,
   compact) JSON object that records the artifact name, build mode, full commit
   id, version, `source_date_epoch`, file count and a `dirty` flag. The archive
   hash therefore commits to the source tree it was built from.

Consequently, two builds of the same commit with the same epoch and the same
script produce byte-identical archives and the same SHA256 on any platform
running Python 3.11+. The script can prove this before writing anything:

```bash
python scripts/build_release.py --outdir dist --check-reproducible --sha256sums
```

The CI job runs the same command (with `python -B`). If the up-front
determinism check ever fails, the step fails and no artifact is published.

Development caveat: `--worktree` builds from the working tree instead of `HEAD`
and is for testing uncommitted changes only. When the tree is not clean the
metadata records `"build_mode": "worktree"` and `"dirty": true`; such an archive
is not a release artifact and is not expected to reproduce from the commit id.

## Build a release locally

Prerequisites: a Git checkout at the release commit, Python 3.11 or newer. No
extra packages are required for the source archive (the optional pip artifacts
below need the `build` package).

```bash
# Linux / macOS
python scripts/build_release.py --outdir dist --check-reproducible --sha256sums
cat dist/SHA256SUMS
# optional pip-installable artifacts; then refresh the checksum list
python -m pip install build
export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)"
python -m build --sdist --wheel --outdir dist
python scripts/build_release.py --outdir dist --sha256sums
```

```powershell
# Windows PowerShell (same artifact bytes as a Linux build of the same commit)
python scripts\build_release.py --outdir dist --check-reproducible --sha256sums
Get-Content dist\SHA256SUMS
```

The script refuses a dirty tree so a release cannot silently include local
edits. To package an uncommitted tree while developing, use
`--worktree` (and `--include-untracked` to include new files), but do not
publish those artifacts.

## Verify a downloaded artifact

All three forms below check the downloaded files against the published
`SHA256SUMS`; use whichever is available on the verification machine.

```bash
# Linux
cd dist && sha256sum -c SHA256SUMS
```

```bash
# macOS (sha256sum is not part of the base system)
cd dist && shasum -a 256 -c SHA256SUMS
```

```powershell
# Windows PowerShell
Get-Content dist\SHA256SUMS | ForEach-Object {
    $hash, $name = $_ -split '  ', 2
    $actual = (Get-FileHash (Join-Path dist $name) -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $hash) { throw "checksum mismatch: $name" }
    "ok $name"
}
```

```bash
# Any platform with Python 3.11+ and the repo's scripts; no Git needed
python scripts/build_release.py --outdir dist --verify
```

`--verify` recomputes every listed hash, rejects entries whose file is missing
or whose name is not a plain basename, and exits non-zero on the first summary
of any mismatch.

## What the checksums prove, and what they do not

**Proves (assuming `SHA256SUMS` came from a trusted channel):**

- the downloaded bytes are exactly the bytes that were published;
- the canonical source archive contains the tracked files of the commit recorded
  in its `RELEASE-METADATA.json`, because that metadata is inside the hashed
  archive;
- a locally rebuilt source archive from the same commit and epoch has the same
  SHA256.

**Does not prove:**

- **authenticity.** `SHA256SUMS` is not signed. There is no GPG signature,
  Sigstore/Rekor entry, transparency log or SLSA provenance. If an attacker can
  replace both the artifact and the checksum file on the same distribution
  channel, verification passes. Obtain the hash list from the GitHub Actions run
  summary or release notes and compare it with the downloaded `SHA256SUMS`
  before relying on either.
- **reproducibility of the pip artifacts.** sdist and wheel bytes change with
  build backend, `pip` and compression versions. Their published hashes are for
  corruption detection and to tie a download to one workflow run; they are not
  asserted to be rebuildable across environments.
- **that the source is safe, audited or production-ready.** No external security
  audit has been performed. Scope and limits remain those in
  [release-candidate](release-candidate.md) and [STATUS](STATUS.md).

If a checked artifact mismatches, do not use it: delete it and download again,
and report the mismatch with the workflow run URL and the expected hash.

## Related artifacts

- The repository license is MIT (root [`LICENSE`](../LICENSE)); the package
  metadata declares `license = "MIT"` and ships the license file in both wheel
  and sdist.
- The earlier research-model release
  [`release/yuki-genesis-0.1-research`](../release/yuki-genesis-0.1-research)
  predates this workflow and carries its own `checksums.txt` and
  `release.sha256`; that artifact is verified separately and is not covered by
  the source-package checksums described here.
- Rebuild and checksum commands are the same ones the CI `package` job runs; see
  [`.github/workflows/tests.yml`](../.github/workflows/tests.yml).
