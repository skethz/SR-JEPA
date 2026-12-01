"""Pack existing aligned HR/LR PNGs into the trainer's encoded-image LMDBs."""

import argparse
from pathlib import Path

import cv2
import lmdb
import numpy as np


def keyed_files(root, scale=None):
    result = {}
    for path in sorted(root.rglob("*.png")):
        relative = path.relative_to(root)
        stem = relative.stem
        # DIV2K uses 0001.png for HR and 0001x2.png for x2 LR.
        if scale and stem.endswith(f"x{scale}"):
            stem = stem[:-len(f"x{scale}")]
        key = (relative.parent / stem).as_posix()
        if key in result:
            raise ValueError(f"Duplicate image key: {key}")
        key.encode("ascii")  # Existing trainer uses ASCII LMDB keys.
        result[key] = path
    if not result:
        raise ValueError(f"No PNGs found in {root}")
    return result


def pack(files, output):
    size = sum(path.stat().st_size for path in files.values())
    output.mkdir(parents=True)
    env = lmdb.open(str(output), map_size=max(64 * 2**20, size * 3), subdir=True)
    metadata = []
    try:
        with env.begin(write=True) as transaction:
            for key, path in sorted(files.items()):
                raw = path.read_bytes()
                image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Invalid image: {path}")
                transaction.put(key.encode("ascii"), raw)
                metadata.append(f"{key}.png ({image.shape[0]}, {image.shape[1]}, 3) 1")
        env.sync()
    finally:
        env.close()
    (output / "meta_info.txt").write_text("\n".join(metadata) + "\n")
    print(f"Packed {len(files)} images into {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hr", type=Path, required=True)
    for scale in (2, 3, 4):
        parser.add_argument(f"--lr-x{scale}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sets = {"HR": keyed_files(args.hr)}
    for scale in (2, 3, 4):
        files = keyed_files(getattr(args, f"lr_x{scale}"), scale)
        if set(files) != set(sets["HR"]):
            raise ValueError(f"HR/x{scale} filename keys differ; use matching relative paths.")
        sets[f"LR_X{scale}"] = files
    for name in sets:
        if (args.output / f"{name}.lmdb").exists():
            raise FileExistsError(args.output / f"{name}.lmdb")
    for name, files in sets.items():
        pack(files, args.output / f"{name}.lmdb")


if __name__ == "__main__":
    main()
