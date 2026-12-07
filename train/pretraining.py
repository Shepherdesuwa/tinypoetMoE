"""Run the two historical Luna V1 pretraining windows in one workflow."""

import fcntl
import json
from pathlib import Path
from uuid import uuid4

from configs.loader import load, project_path
from core.files import write_json


def load_pretraining_config(path=None):
    return load("pretraining", path if path is not None else project_path("configs/pretraining/luna_v1.yaml"))


def run_pretraining(plan, target, run_name):
    if not isinstance(run_name, str) or not run_name or run_name in {".", ".."} or Path(run_name).name != run_name:
        raise ValueError("Pretraining run name must be a single directory name")

    from train.mixed_pretrain import schedule

    directory = project_path(plan["output_root"]) / run_name
    first = {key: value for key, value in plan.items() if key != "continuation"}
    first["output_root"] = str(directory)
    previous = first["pretrain"]
    continuation = plan["continuation"]
    if not isinstance(continuation, dict) or set(continuation) != {"lr", "token_budget", "phases", "milestones"}:
        raise ValueError("Pretraining continuation requires lr, token_budget, phases and milestones")
    second = {**first, "pretrain": {
        **previous, **continuation,
        "phases": previous["phases"] + continuation["phases"],
        "milestones": previous["milestones"] + continuation["milestones"],
    }}
    schedule(first)
    schedule(second)
    if not continuation["phases"] or continuation["lr"] < previous["min_lr"]:
        raise ValueError("Pretraining continuation must extend the schedule from the previous minimum learning rate")

    if directory.is_symlink():
        raise ValueError(f"Pretraining workflow directory is a symbolic link: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / ".workflow.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = directory / "plan.json"
        if frozen.is_file():
            if _read_json(frozen) != plan:
                raise ValueError(f"Pretraining configuration differs from the recorded plan: {frozen}")
        else:
            if any(path != lock_path and not path.name.startswith(".plan.json.") for path in directory.iterdir()):
                raise ValueError(f"Pretraining workflow directory has no recorded plan: {directory}")
            write_json(frozen, plan, replace=False)

        first_result, source = _run_window(directory / "300m", first, target, checkpoint_name="last.pt")
        second_result, selected = _run_window(
            directory / "500m", second, target, checkpoint_name="best_val.pt", source=source,
        )
    return {
        "run_directory": str(directory), "best_checkpoint": selected["path"],
        "stages": {"300m": first_result, "500m": second_result},
    }


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _run_window(directory, config, target, *, checkpoint_name, source=None):
    from core.checkpoints import file_provenance, read_checkpoint, run_metadata
    from train.mixed_pretrain import SCHEMA, train_mixed

    selected = directory / checkpoint_name
    last = directory / "last.pt"
    result_path = directory / "result.json"
    metadata = None
    result = None

    if directory.is_symlink():
        raise ValueError(f"Pretraining stage directory is a symbolic link: {directory}")
    if directory.exists():
        with (directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            metadata = run_metadata(directory)
            if (
                metadata.get("pipeline") != SCHEMA or metadata.get("stage") != "pretrain"
                or metadata.get("run_kind") != "corpus" or not metadata.get("run_id")
                or metadata.get("config") != config or metadata.get("initial_checkpoint") != source
            ):
                raise ValueError(f"Pretraining stage configuration or checkpoint provenance differs: {directory}")
            if result_path.is_file():
                result = _read_json(result_path)
            if not last.is_file() and not (result and result.get("complete")):
                if any(directory.glob("*.pt")) or result is not None:
                    raise ValueError(f"Cannot resume pretraining without {last}")
                # A crash before the first checkpoint leaves metadata but no state to restore.
                directory.rename(directory.with_name(f".{directory.name}.interrupted-{uuid4().hex}"))
                metadata = None

    if not (result and result.get("complete")):
        if metadata is None:
            parent = Path(source["path"]) if source else None
            result = train_mixed(config, target, run_name=directory.name, extend_from=parent)
        else:
            result = train_mixed(config, target, resume=last)
        metadata = run_metadata(directory)
    budget = config["pretrain"]["token_budget"]
    if not result.get("complete") or result.get("input_tokens") not in {budget, budget + 1}:
        raise ValueError(f"Pretraining did not complete the configured token budget: {directory}")
    payload, _, _, _ = read_checkpoint(selected)
    state = payload["state"]
    expected_step = result["step"] if selected == last else result["best_step"]
    if (
        (payload["stage"], payload["run_kind"], payload["pipeline"], payload["run_id"])
        != ("pretrain", "corpus", SCHEMA, metadata["run_id"])
        or payload["initial_checkpoint"] != source or payload["data_signature"] != metadata["data_signature"]
        or payload["tokenizer_signature"] != metadata["tokenizer_signature"] or state["step"] != expected_step
        or (selected == last and (not state["complete"] or state["input_tokens"] != result["input_tokens"]))
        or (selected != last and state["best_step"] != expected_step)
    ):
        raise ValueError(f"Pretraining output does not match the recorded stage: {selected}")
    return result, file_provenance(selected, payload)
