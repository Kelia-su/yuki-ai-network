# Git history rewrite — 2026-12-09

## What happened

The repository history was rewritten with `git filter-repo` to remove generated
model weights that had been committed before they were ignored.

Removed from all history:

- `large_local.pt`
- `large_remote.pt`
- `runs/` (183 generated LoRA/experiment paths)

Kept intentionally:

- `release/yuki-genesis-0.1-research/model.pt` — the published research model
- all source, tests, documentation and release metadata

## Size

| Metric | Before | After |
|---|---:|---:|
| `.git` pack size | 174.61 MiB | 11.84 MiB |

The working tree content was not changed by the rewrite.

## Backup

A full pre-rewrite bundle is stored outside the repository:

```text
D:\YukiRuntime\backups\yuki-before-filter-20261209-230212.bundle
```

Size: 188,836,021 bytes.

Restore into a separate directory:

```bash
git clone D:/YukiRuntime/backups/yuki-before-filter-20261209-230212.bundle yuki-before-filter
```

The bundle contains the old history and should not be force-pushed back.

## Commit mapping

The rewrite changed every commit hash. Key old → new mappings from
`.git/filter-repo/commit-map`:

| Old | New |
|---|---|
| `9c98174` (model release code pointer) | `b235060` |
| `0bee11f` | `c94eeed` |
| `e6eee99` | `2ff724e` |
| `4bc8662` | `192136b` |
| `19991bc` | `5739b19` |
| `43d7638` (founder split) | `b893376` |
| `b548845` (founder baseline) | `b3f3ced` |

The current remote `main` is `b3f3ced`. Full binary-safe mapping remains in the
local, untracked `.git/filter-repo/commit-map`.

## Impact

- Old commit hashes, links and cached clones are no longer valid.
- A collaborator with an old clone must fetch the rewritten history into a fresh
  clone; do not merge the old and new histories.
- The release model manifest still records the historical code commit
  `9c98174`. Its rewritten equivalent is `b235060`; the model bytes and release
  checksums are unchanged.
- The OpenTimestamps proof still attests the unchanged release bytes. The history
  rewrite does not invalidate that proof.

## Reproduction

```bash
git filter-repo --invert-paths \
  --path large_local.pt \
  --path large_remote.pt \
  --path runs \
  --force
```

The command rewrites history and removes the `origin` remote; re-add and
force-push only after verifying the bundle backup.
