"""Build a local split manifest without decoding, copying or training on footage.

Pass the video folder and a previous game-split.json (or prior intake manifest).
Only the games list is active. The other lists explain excluded files. Byte
hashes identify exact copies only, not re-encodes, trims or overlapping games.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "out" / "intake"
SPLITS = ("test", "validation", "train")  # Protected copies always win.


def build_manifest(folder: Path, previous: Path) -> dict:
    source = json.loads(previous.read_text(encoding="utf-8-sig"))
    if isinstance(source, dict) and "games" in source:
        source = source["games"] + source["missing"]
    if not isinstance(source, list) or not source:
        raise ValueError("Expected a nonempty game split list or intake manifest")
    known = {}
    for row in source:
        name = row.get("file") if isinstance(row, dict) else None
        if not isinstance(name, str) or not name.lower().endswith(".mp4") or row.get("split") not in SPLITS:
            raise ValueError(f"Invalid game split entry {row!r}")
        key = name.casefold()
        if key in known:
            raise ValueError(f"Repeated prior assignment for {name}")
        known[key] = row

    files = {}
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() == ".mp4":
            key = path.name.casefold()
            if key in files:
                raise ValueError(f"Ambiguous filenames differing only by case for {path.name}")
            files[key] = path

    missing = [row for key, row in known.items() if key not in files]
    # A legacy list has no hashes. If a protected file disappeared, a newly
    # named file could be that very game, so defer new assignments until review.
    unresolved = any(row["split"] != "train" and not row.get("sha256") for row in missing)
    owners = {row["sha256"]: row["file"] for row in missing if row.get("sha256") and row["split"] != "train"}
    games, added, duplicates, pending = [], [], [], []

    def priority(key: str):
        return SPLITS.index(known[key]["split"]) if key in known else len(SPLITS), key

    for key in sorted(files, key=priority):
        path = files[key]
        size = path.stat().st_size
        if not size:
            raise ValueError(f"Empty video {path.name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        prior = known.get(key)
        if prior and prior.get("sha256", digest) != digest:
            raise ValueError(f"File contents changed for {path.name}. Review its assignment first.")
        if digest in owners:
            duplicates.append({"file": path.name, "same_as": owners[digest], "sha256": digest})
            continue
        owners[digest] = path.name
        if prior is None:
            if unresolved:
                pending.append(path.name)
                continue
            added.append(path.name)
        games.append({"file": path.name, "split": prior["split"] if prior else "train", "bytes": size, "sha256": digest})

    return {
        "folder": str(folder.resolve()), "previous": str(previous.resolve()),
        "counts": {s: sum(g["split"] == s for g in games) for s in SPLITS},
        "games": games, "added": added, "missing": missing, "duplicates": duplicates, "pending": pending,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args(argv)
    try:
        data = build_manifest(args.folder, args.previous)
        OUT.mkdir(parents=True, exist_ok=True)
        output = OUT / datetime.now().strftime("games-%Y%m%d-%H%M%S-%f.json")
        with output.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(output)
    print(data["counts"])
    for field in ("added", "missing", "duplicates", "pending"):
        if data[field]:
            print(field, data[field])
    if data["pending"]:
        print("Review new files because a missing protected game has no previous hash.")
    return int(bool(data["missing"] or data["duplicates"] or data["pending"]))


if __name__ == "__main__":
    raise SystemExit(main())
