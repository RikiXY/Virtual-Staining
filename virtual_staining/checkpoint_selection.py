from __future__ import annotations

import json
import logging
import math
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

logger = logging.getLogger(__name__)

CheckpointMode = Literal["min", "max"]
# Version 2 replaced the built-in ``loss_config`` record field with method-owned
# ``objective_metadata``; version 1 files are rejected, never converted.
CHECKPOINT_SELECTION_SCHEMA_VERSION = 2
CHECKPOINT_CATALOG_SCHEMA_VERSION = 1
RANKED_CHECKPOINT_POLICIES = frozenset({"best", "top_k"})
SUPPORTED_CHECKPOINT_POLICIES = frozenset({"latest"}) | RANKED_CHECKPOINT_POLICIES
_CHECKPOINT_NAME_PATTERN = re.compile(r"^ep(?P<epoch>\d+)\.pth$")


@dataclass(frozen=True)
class BestCheckpointRecord:
    policy: str
    metric: str
    epoch: int
    checkpoint_path: Path
    metric_value: float
    mode: str | None = None


def _save_catalog(
    checkpoints_dir: Path,
    catalog: dict[str, Any],
) -> None:
    catalog_path = checkpoints_dir / "catalog.json"
    best_path = checkpoints_dir / "best.json"

    best_payload = _build_best_payload(catalog, catalog_path)

    best_path.unlink(missing_ok=True)
    _write_payload(catalog_path, catalog)
    _write_payload(best_path, best_payload)


def update_checkpoint_selection(
    checkpoints_dir: Path,
    *,
    metrics: dict[str, float],
    modes: dict[str, str],
    top_k: int,
    epoch: int,
    checkpoint_path: Path,
    config_hash: str | None = None,
    objective_metadata: dict[str, Any] | None = None,
) -> Path:
    """Rank ``checkpoint_path`` per metric in ``best.json``.

    ``objective_metadata`` is optional JSON-compatible, method-owned provenance about the
    configured objective; it is recorded verbatim and never interpreted.
    """
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    if epoch < 0:
        raise ValueError("epoch must be greater than or equal to 0")
    if not metrics:
        raise ValueError("metrics must contain at least one finite metric value")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Cannot rank missing checkpoint file: {checkpoint_path}")

    for metric, metric_value in metrics.items():
        if isinstance(metric_value, bool) or not isinstance(metric_value, int | float):
            raise ValueError(f"Checkpoint metric {metric!r} must be numeric")
        if not math.isfinite(float(metric_value)):
            raise ValueError(f"Checkpoint metric {metric!r} must be finite")
        if metric not in modes:
            raise ValueError(f"Missing checkpoint mode for metric {metric!r}")
        if modes[metric] not in set(get_args(CheckpointMode)):
            raise ValueError("mode must be one of ['max', 'min']")

    best_path = checkpoints_dir / "best.json"
    catalog_path = checkpoints_dir / "catalog.json"

    if best_path.exists() and not catalog_path.exists():
        _load_selection_payload(best_path)
        raise ValueError("Checkpoint catalog is missing. Start a new run.")

    catalog = _load_selection_payload(
        catalog_path,
        expected_schema_version=CHECKPOINT_CATALOG_SCHEMA_VERSION,
    )

    for metric, metric_value in sorted(metrics.items()):
        mode = modes[metric]
        metric_payload = catalog["metrics"].get(metric)

        if not isinstance(metric_payload, dict) or metric_payload.get("mode") != mode:
            metric_payload = {
                "mode": mode,
                "top_k": top_k,
                "records": [],
            }

        records = [
            record
            for record in _selection_records(metric_payload, catalog_path)
            if record["epoch"] != epoch
            and _checkpoint_record_path(checkpoints_dir, str(record["checkpoint_path"])).is_file()
        ]

        record: dict[str, Any] = {
            "epoch": epoch,
            "checkpoint_path": checkpoint_path.name,
            "metric_value": float(metric_value),
        }

        if config_hash is not None:
            record["config_hash"] = config_hash

        if objective_metadata is not None:
            record["objective_metadata"] = objective_metadata

        records.append(record)

        metric_payload["top_k"] = top_k
        metric_payload["records"] = sorted(records, key=lambda record: record["epoch"])

        catalog["metrics"][metric] = metric_payload

    _save_catalog(checkpoints_dir, catalog)

    logger.info("Checkpoint selection record saved: %s", best_path)
    return best_path


def truncate_checkpoint_selection(
    checkpoints_dir: Path,
    *,
    resume_at: int,
) -> None:
    """Discard checkpoint selection records from resume_at onwards."""
    if resume_at < 0:
        raise ValueError("resume_at must be non-negative")

    catalog_path = checkpoints_dir / "catalog.json"

    if not catalog_path.exists():
        if (checkpoints_dir / "best.json").exists():
            raise ValueError("Checkpoint catalog is missing. Start a new run.")
        return

    catalog = _load_selection_payload(
        catalog_path,
        expected_schema_version=CHECKPOINT_CATALOG_SCHEMA_VERSION,
    )

    for metric_payload in _selection_metrics(catalog, catalog_path).values():
        records = _selection_records(metric_payload, catalog_path)

        metric_payload["records"] = [
            record
            for record in records
            if record["epoch"] < resume_at
            and _checkpoint_record_path(checkpoints_dir, str(record["checkpoint_path"])).is_file()
        ]

    _save_catalog(checkpoints_dir, catalog)


def load_best_checkpoint_record(
    checkpoints_dir: Path,
    *,
    policy: str,
    metric: str | None = None,
    rank: int = 1,
) -> BestCheckpointRecord:
    best_path = checkpoints_dir / "best.json"
    if not best_path.exists():
        raise FileNotFoundError(
            f"checkpoint_policy={policy!r} requires {best_path}, but that file does not exist."
        )
    if rank <= 0:
        raise ValueError("checkpoint_rank must be greater than 0")

    payload = _load_selection_payload(best_path)
    metrics = _selection_metrics(payload, best_path)
    selected_metric = _select_metric_from_policy(policy=policy, metric=metric)
    metric_payload = metrics.get(selected_metric)
    if not isinstance(metric_payload, dict):
        raise ValueError(
            f"Best checkpoint metadata at {best_path} has no records for metric "
            f"{selected_metric!r}."
        )
    mode = _selection_mode(metric_payload, best_path)
    records = _selection_records(metric_payload, best_path)
    if not records:
        raise FileNotFoundError(f"No ranked checkpoints available for metric {selected_metric!r}.")
    matching = [record for record in records if record.get("rank") == rank]
    if not matching:
        raise ValueError(
            f"Best checkpoint metadata at {best_path} has no rank {rank} for metric "
            f"{selected_metric!r}."
        )
    record = matching[0]
    checkpoint_path = _checkpoint_record_path(checkpoints_dir, str(record["checkpoint_path"]))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Best checkpoint metadata at {best_path} points to missing file {checkpoint_path}."
        )
    return BestCheckpointRecord(
        policy=policy,
        metric=selected_metric,
        epoch=int(record["epoch"]),
        checkpoint_path=checkpoint_path,
        metric_value=float(record["metric_value"]),
        mode=mode,
    )


def _resolve_best_checkpoint_path(
    checkpoints_dir: Path,
    *,
    policy: str,
    metric: str | None = None,
    rank: int = 1,
) -> Path:
    return load_best_checkpoint_record(
        checkpoints_dir,
        policy=policy,
        metric=metric,
        rank=rank,
    ).checkpoint_path


def checkpoint_entries(checkpoints_dir: Path) -> list[tuple[int, Path]]:
    candidates: list[tuple[int, Path]] = []

    for path in checkpoints_dir.glob("ep*.pth"):
        match = _CHECKPOINT_NAME_PATTERN.fullmatch(path.name)
        if match is not None and path.is_file():
            candidates.append((int(match.group("epoch")), path))

    return candidates


def latest_checkpoint_path(checkpoints_dir: Path) -> Path | None:
    candidates = checkpoint_entries(checkpoints_dir)

    if not candidates:
        return None

    return max(candidates, key=lambda candidate: (candidate[0], candidate[1].name))[1]


def resolve_checkpoint_path(
    checkpoints_dir: Path,
    *,
    policy: str,
    metric: str | None = None,
    rank: int = 1,
) -> Path:
    if policy == "latest":
        path = latest_checkpoint_path(checkpoints_dir)
        if path is None:
            raise FileNotFoundError(
                f"checkpoint_policy='latest' but no checkpoints found in {checkpoints_dir}"
            )
        return path
    if policy in RANKED_CHECKPOINT_POLICIES:
        return _resolve_best_checkpoint_path(
            checkpoints_dir, policy=policy, metric=metric, rank=rank
        )
    raise ValueError(f"Unsupported checkpoint policy: {policy!r}")


def _load_selection_payload(
    path: Path,
    *,
    expected_schema_version: int = CHECKPOINT_SELECTION_SCHEMA_VERSION,
) -> dict[str, Any]:
    if not path.exists():
        return _empty_selection_payload(expected_schema_version)

    payload = _read_payload(path)
    schema_version = payload.get("schema_version")

    if schema_version is None:
        raise ValueError(
            f"Checkpoint selection metadata at {path} is missing schema_version. "
            f"Legacy/unversioned {path.name} records are not supported; "
            f"expected schema version {expected_schema_version}."
        )
    if type(schema_version) is not int:
        raise ValueError(f"Checkpoint selection metadata at {path} has invalid schema_version.")
    if schema_version != expected_schema_version:
        raise ValueError(
            f"Unsupported checkpoint selection schema_version {schema_version} at {path}. "
            f"Supported version: {expected_schema_version}."
        )

    _selection_metrics(payload, path)
    return payload


def _empty_selection_payload(
    schema_version: int = CHECKPOINT_SELECTION_SCHEMA_VERSION,
) -> dict[str, Any]:
    return {"schema_version": schema_version, "metrics": {}}


def _read_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Best checkpoint metadata at {path} is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Best checkpoint metadata at {path} must be a JSON object.")
    return payload


def _checkpoint_record_path(checkpoints_dir: Path, checkpoint_value: str) -> Path:
    checkpoint_path = Path(checkpoint_value)
    return checkpoint_path if checkpoint_path.is_absolute() else checkpoints_dir / checkpoint_path


def _select_metric_from_policy(*, policy: str, metric: str | None) -> str:
    if metric is not None:
        return metric
    raise ValueError(f"checkpoint_policy={policy!r} requires checkpoint_metric.")


def _selection_metrics(payload: dict[str, Any], path: Path) -> dict[str, Any]:
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"Best checkpoint metadata at {path} has invalid metrics.")
    return metrics


def _selection_mode(metric_payload: dict[str, Any], path: Path) -> str:
    mode = metric_payload.get("mode")
    if not isinstance(mode, str) or mode not in set(get_args(CheckpointMode)):
        raise ValueError(f"Best checkpoint metadata at {path} has invalid metric mode.")
    return mode


def _selection_records(metric_payload: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    _selection_mode(metric_payload, path)
    records = metric_payload.get("records", [])
    if not isinstance(records, list):
        raise ValueError(f"Best checkpoint metadata at {path} has invalid records.")
    return [_normalize_top_k_record(record, path) for record in records]


def _normalize_top_k_record(record: Any, top_k_path: Path) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError(f"Top-k checkpoint metadata at {top_k_path} contains a non-object record.")
    epoch = record.get("epoch")
    if type(epoch) is not int or epoch < 0:
        raise ValueError(f"Top-k checkpoint metadata at {top_k_path} has invalid record epoch.")
    checkpoint_value = record.get("checkpoint_path")
    if not isinstance(checkpoint_value, str) or not checkpoint_value.strip():
        raise ValueError(
            f"Top-k checkpoint metadata at {top_k_path} has invalid record checkpoint_path."
        )
    metric_value = record.get("metric_value")
    if (
        isinstance(metric_value, bool)
        or not isinstance(metric_value, int | float)
        or not math.isfinite(float(metric_value))
    ):
        raise ValueError(
            f"Top-k checkpoint metadata at {top_k_path} has invalid record metric_value."
        )

    normalized = {
        "epoch": epoch,
        "checkpoint_path": checkpoint_value,
        "metric_value": float(metric_value),
    }
    if "rank" in record:
        rank = record["rank"]
        if type(rank) is not int or rank <= 0:
            raise ValueError(f"Top-k checkpoint metadata at {top_k_path} has invalid record rank.")
        normalized["rank"] = rank
    if "config_hash" in record:
        config_hash = record["config_hash"]
        if not isinstance(config_hash, str):
            raise ValueError(
                f"Top-k checkpoint metadata at {top_k_path} has invalid record config_hash."
            )
        normalized["config_hash"] = config_hash
    if "objective_metadata" in record:
        objective_metadata = record["objective_metadata"]
        if not isinstance(objective_metadata, dict):
            raise ValueError(
                f"Top-k checkpoint metadata at {top_k_path} has invalid record objective_metadata."
            )
        normalized["objective_metadata"] = objective_metadata
    return normalized


def _rank_top_k_records(
    records: list[dict[str, Any]],
    *,
    mode: str,
    top_k: int,
) -> list[dict[str, Any]]:
    metric_direction = -1.0 if mode == "max" else 1.0
    sorted_records = sorted(
        records,
        key=lambda record: (
            metric_direction * float(record["metric_value"]),
            int(record["epoch"]),
            str(record["checkpoint_path"]),
        ),
    )
    ranked_records: list[dict[str, Any]] = []
    for rank, record in enumerate(sorted_records[:top_k], start=1):
        ranked_record = dict(record)
        ranked_record["rank"] = rank
        ranked_records.append(ranked_record)
    return ranked_records


def _build_best_payload(
    catalog: dict[str, Any],
    catalog_path: Path,
) -> dict[str, Any]:
    payload = _empty_selection_payload()

    for metric, metric_payload in _selection_metrics(catalog, catalog_path).items():
        mode = _selection_mode(metric_payload, catalog_path)
        records = _selection_records(metric_payload, catalog_path)
        top_k = metric_payload["top_k"]

        if type(top_k) is not int or top_k <= 0:
            raise ValueError(f"Invalid top_k for metric {metric!r}")

        ranked_records = _rank_top_k_records(
            records,
            mode=mode,
            top_k=top_k,
        )

        payload["metrics"][metric] = {
            "mode": mode,
            "top_k": top_k,
            "records": ranked_records,
            "best": ranked_records[0] if ranked_records else None,
        }

    return payload


def _write_payload(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")

    try:
        temporary.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
