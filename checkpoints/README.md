# Reference weights

This release contains the classical and lightweight SR checkpoints.

```bash
gh release download reference-checkpoints --repo skethz/SR-JEPA \
  --pattern '*.pth' --dir checkpoints
python -m tools.check_checkpoints
```

The [manifest](manifest.json) records exact byte sizes, SHA-256 hashes, scales, and matching configurations. Model files are stored as GitHub release assets and ignored by Git.

See [training histories and scores](../docs/checkpoints.md).
