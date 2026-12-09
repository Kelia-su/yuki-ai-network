# Yuki Genesis 0.1 Research — release package

Open research checkpoint, no quality or production claim.

- [MODEL_CARD.md](MODEL_CARD.md) — scope, limits, sample, usage
- [manifest.json](manifest.json) — hashes, config, training metadata
- [model.pt](model.pt) — checkpoint, 5.5 MB
- [LICENSE](LICENSE) — MIT
- [NOTICE.md](NOTICE.md) — FineWeb ODC-BY attribution
- [checksums.txt](checksums.txt) — file hashes

This release deliberately contains **no** Bitcoin anchor, chain transaction,
wallet, token or payment logic.

Verify with:

```bash
python scripts/verify_model_release.py release/yuki-genesis-0.1-research
```
