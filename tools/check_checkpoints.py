"""Verify the byte sizes and SHA-256 hashes of the reference checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("checkpoints"))
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1] / "checkpoints/manifest.json")
    args = parser.parse_args()
    failures = []
    for item in json.loads(args.manifest.read_text())["checkpoints"]:
        path = args.directory / item["file"]
        if not path.is_file():
            failures.append(f"Missing: {path}")
            continue
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != item["bytes"] or actual != item["sha256"]:
            failures.append(f"Mismatch: {path}")
        else:
            print(f"OK {item['file']} ({item['bytes']:,} bytes)")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
