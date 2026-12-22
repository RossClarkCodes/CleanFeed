"""The intake reader only hashes bytes. These fixtures contain no broadcast video."""

import json

import pytest

from scripts import intake


def _previous(tmp_path, **splits):
    previous = tmp_path / "game-split.json"
    previous.write_text(json.dumps([{"file": name + ".mp4", "split": split} for name, split in splits.items()]))
    return previous


def test_new_games_are_training_only_and_input_never_changes(tmp_path, monkeypatch):
    old = _previous(tmp_path, a="test", b="validation", c="train")
    before = old.read_bytes()
    for filename in ["A.MP4", "b.mp4", "c.mp4", "new.mp4", "readme.md"]:
        (tmp_path / filename).write_bytes(filename.encode())
    monkeypatch.setattr(intake, "OUT", tmp_path / "out")
    assert intake.main([str(tmp_path), str(old)]) == 0
    manifest, = intake.OUT.glob("*.json")
    data = json.loads(manifest.read_text())
    assert data["counts"] == {"test": 1, "validation": 1, "train": 2}
    assert data["added"] == ["new.mp4"]
    assert [(g["file"], g["split"]) for g in data["games"]] == [
        ("A.MP4", "test"), ("b.mp4", "validation"), ("c.mp4", "train"), ("new.mp4", "train"),
    ]
    assert old.read_bytes() == before
    assert not intake.build_manifest(tmp_path, manifest)["added"]
    (tmp_path / "new.mp4").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="contents changed"):
        intake.build_manifest(tmp_path, manifest)


def test_exact_copies_never_enter_different_splits(tmp_path):
    old = _previous(tmp_path, a="train", z="validation", x="test")
    for filename in ["a", "z", "x", "alias", "new", "second"]:
        (tmp_path / f"{filename}.mp4").write_bytes(b"fresh" if filename in {"new", "second"} else b"covered")
    data = intake.build_manifest(tmp_path, old)
    assert [(g["file"], g["split"]) for g in data["games"]] == [("x.mp4", "test"), ("new.mp4", "train")]
    assert {r["file"]: r["same_as"] for r in data["duplicates"]} == {
        "a.mp4": "x.mp4", "z.mp4": "x.mp4", "alias.mp4": "x.mp4", "second.mp4": "new.mp4",
    }


def test_missing_protected_file_holds_unknown_aliases(tmp_path, monkeypatch):
    old = _previous(tmp_path, a="test", b="train")
    (tmp_path / "b.mp4").write_bytes(b"b")
    (tmp_path / "renamed.mp4").write_bytes(b"a")
    monkeypatch.setattr(intake, "OUT", tmp_path / "out")
    assert intake.main([str(tmp_path), str(old)]) == 1
    manifest, = intake.OUT.glob("*.json")
    data = json.loads(manifest.read_text())
    assert data["missing"] == [{"file": "a.mp4", "split": "test"}]
    assert data["pending"] == ["renamed.mp4"]
    assert [r["file"] for r in data["games"]] == ["b.mp4"]


def test_known_digest_still_protects_renamed_validation_clip(tmp_path):
    old = _previous(tmp_path, a="validation")
    f = tmp_path / "a.mp4"
    f.write_bytes(b"reserved")
    manifest = tmp_path / "intake.json"
    manifest.write_text(json.dumps(intake.build_manifest(tmp_path, old)))
    f.rename(tmp_path / "renamed.mp4")
    (tmp_path / "new.mp4").write_bytes(b"fresh")
    data = intake.build_manifest(tmp_path, manifest)
    assert [r["file"] for r in data["games"]] == ["new.mp4"]
    assert data["duplicates"][0]["same_as"] == "a.mp4"
    assert data["duplicates"][0]["file"] == "renamed.mp4"


@pytest.mark.parametrize("splits", [{"a": "other"}, {"a": "train", "A": "test"}])
def test_ambiguous_assignments_are_rejected(tmp_path, splits):
    old = _previous(tmp_path, **splits)
    with pytest.raises(ValueError):
        intake.build_manifest(tmp_path, old)
