from __future__ import annotations

from pathlib import Path

import yaml

from virtual_staining.data.layout import DatasetLayout
from virtual_staining.data.manifest import MANIFEST_SCHEMA_VERSION
from virtual_staining.data.provenance import (
    _canonical_set_payload,
    build_dataset_fingerprint_metadata,
)
from virtual_staining.data.slide_sets import SlideAsset, SlideSet
from virtual_staining.utils.hashing import sha256_file, sha256_json


def test_prepare_snapshot_paths_and_config_hash(tmp_path: Path) -> None:
    layout = DatasetLayout(tmp_path)
    layout.resolved_config_path.parent.mkdir(parents=True, exist_ok=True)
    layout.resolved_config_path.write_text(
        yaml.safe_dump({"b": 2, "a": 1}, sort_keys=False), encoding="utf-8"
    )
    assert layout.resolved_config_path.exists()
    assert sha256_file(layout.resolved_config_path).startswith("sha256:")


def _sets(root: Path) -> tuple[SlideSet, ...]:
    for name in ("lf", "af", "third", "he", "pas", "lf-mask", "pas-mask"):
        (root / name).write_bytes(name.encode())
    return (
        SlideSet(
            "S1",
            (
                SlideAsset("LF", Path("lf"), already_aligned=True, mask_path=Path("lf-mask")),
                SlideAsset("AF", Path("af"), already_aligned=False),
                SlideAsset("TH", Path("third"), already_aligned=True),
            ),
            (
                SlideAsset("HE", Path("he"), already_aligned=True),
                SlideAsset("PAS", Path("pas"), mask_path=Path("pas-mask")),
            ),
            "LF",
            patient_id="P1",
            specimen_id="SP1",
        ),
    )


def _fingerprint(root: Path, sets: tuple[SlideSet, ...]) -> str:
    return build_dataset_fingerprint_metadata(
        dataset_root=root,
        preprocessing_config={"inputs": {"modalities": ["LF", "AF", "TH"]}},
        slide_sets=sets,
    )["fingerprint"]


def test_fingerprint_is_row_order_independent_and_schema_v4(tmp_path: Path) -> None:
    sets = _sets(tmp_path)
    first = build_dataset_fingerprint_metadata(
        dataset_root=tmp_path,
        preprocessing_config={"inputs": {"modalities": ["LF", "AF", "TH"]}},
        slide_sets=sets,
    )
    reordered = _fingerprint(tmp_path, tuple(reversed(sets)))
    assert first["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert first["fingerprint"] == reordered
    assert first["fingerprint"] == sha256_json(
        {
            "dataset_root": str(tmp_path.resolve()),
            "preprocessing": first["preprocessing"],
            "canonical_inventory": _canonical_set_payload(sets),
            "files": first["files"],
            "schema_version": MANIFEST_SCHEMA_VERSION,
        }
    )


def test_each_asset_and_mask_changes_fingerprint(tmp_path: Path) -> None:
    sets = _sets(tmp_path)
    baseline = _fingerprint(tmp_path, sets)
    changed = list(sets[0].inputs)
    (tmp_path / "af").write_bytes(b"changed")
    assert _fingerprint(tmp_path, sets) != baseline
    (tmp_path / "af").write_bytes(b"af")
    changed[2] = SlideAsset("TH", Path("third"), already_aligned=False)
    assert (
        _fingerprint(tmp_path, (SlideSet("S1", tuple(changed), sets[0].targets, "LF"),)) != baseline
    )
    # Every named target and its own mask is part of the preparation identity.
    for name in ("pas", "pas-mask"):
        (tmp_path / name).write_bytes(b"changed")
        assert _fingerprint(tmp_path, sets) != baseline
        (tmp_path / name).write_bytes(name.encode())
    reordered_targets = (SlideSet("S1", sets[0].inputs, sets[0].targets[::-1], "LF"),)
    assert _fingerprint(tmp_path, reordered_targets) != baseline
    assert _canonical_set_payload(sets)[0]["targets"][1]["mask_path"] == "pas-mask"


def test_split_assignment_changes_fingerprint(tmp_path: Path) -> None:
    sets = _sets(tmp_path)
    assignment = tmp_path / "splits.csv"

    assignment.write_text(
        "group_id,unit,split\nP1,patient,train\n",
        encoding="utf-8",
    )

    config = {
        "split": {
            "unit": "patient",
            "assignment_file": "splits.csv",
        }
    }

    first = build_dataset_fingerprint_metadata(
        dataset_root=tmp_path,
        preprocessing_config=config,
        slide_sets=sets,
    )

    assignment.write_text(
        "group_id,unit,split\nP1,patient,test\n",
        encoding="utf-8",
    )

    second = build_dataset_fingerprint_metadata(
        dataset_root=tmp_path,
        preprocessing_config=config,
        slide_sets=sets,
    )

    assert first["fingerprint"] != second["fingerprint"]
    assert first["assignment_sha256"] != second["assignment_sha256"]
    assert second["assignment_sha256"] == sha256_file(assignment)
