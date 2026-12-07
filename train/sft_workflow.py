"""Run and evaluate the Luna V1 creative fine-tuning workflow."""

import fcntl
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import yaml

from configs.loader import ROOT, load, project_path
from core.files import atomic_file, sha256, write_json
from train.progress import read_json


DEFAULT_INITIAL_CHECKPOINT = Path("outputs/pretrain-mixed-500m-round2-20261122/best_val.pt")


def load_sft_config(path=None):
    return load("sft", path if path is not None else ROOT / "configs/sft/luna_v1.yaml")


def freeze_config(path, settings):
    if path.is_file():
        if load("sft", path) != settings:
            raise ValueError(f"Configuration differs from the recorded run: {path}")
        return
    with atomic_file(path, replace=False) as temporary:
        temporary.write_text(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True), encoding="utf-8")


@contextmanager
def monitor_progress(directory):
    command = [sys.executable, "-B", str(ROOT / "scripts/run.py"), "watch-sft", "--run", str(directory)]
    status = directory / "workflow-exit"
    status.unlink(missing_ok=True)
    with (directory / "workflow.log").open("a", encoding="utf-8") as log:
        monitor = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        exit_status = 1
        try:
            yield
            exit_status = 0
        finally:
            with atomic_file(status) as temporary:
                temporary.write_text(f"{exit_status}\n", encoding="utf-8")
            try:
                progress_status = monitor.wait(timeout=30)
            except subprocess.TimeoutExpired:
                monitor.kill()
                progress_status = monitor.wait()
            if progress_status and exit_status == 0:
                subprocess.run([*command, "--once"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def run_sft_workflow(settings, target, *, run_name, init=None):
    """Train, resume, or reuse the result of one named Luna V1 fine-tuning run."""
    if not run_name or run_name in {".", ".."} or Path(run_name).name != run_name:
        raise ValueError("Run name must be a single directory name")
    directory = (project_path(settings["output_root"]) / run_name).resolve()
    if directory == ROOT / "outputs/sft-psi-18k":
        raise ValueError(f"Choose a new output directory for SFT: {directory}")
    checkpoint = project_path(init if init is not None else DEFAULT_INITIAL_CHECKPOINT).resolve(strict=True)
    training = {**settings, "output_root": str(directory)}
    evaluation = {**load("eval"), **{key: training[key] for key in ("device", "precision", "seed", "data", "batch_size")}}
    manifest = project_path(training["data"]) / "manifest.json"
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / ".workflow.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"SFT workflow is already running: {directory}") from error

        freeze_config(directory / "psi-config.yaml", training)
        freeze_config(directory / "test-config.yaml", evaluation)
        run = directory / "psi"
        if run.is_symlink():
            raise ValueError(f"SFT run directory cannot be a symbolic link: {run}")
        result_path, test_path = run / "result.json", run / "test.json"
        summary_path = directory / "summary.json"
        last, best = run / "last.pt", run / "best_val.pt"
        result = read_json(result_path) if result_path.is_file() else {}
        source_digest, data_digest = sha256(checkpoint), sha256(manifest)
        if run.exists():
            metadata = read_json(run / "run.json")
            source = metadata.get("initial_checkpoint") or {}
            if (metadata["config"] != training or metadata["data_signature"] != data_digest
                    or source.get("path") != str(checkpoint) or source.get("sha256") != source_digest):
                raise ValueError(f"Checkpoint provenance or configuration differs from the recorded run: {run}")

        if test_path.is_file():
            tested = read_json(test_path)
            if (not result.get("complete") or tested["split"] != "test"
                    or tested["data_signature"] != data_digest or tested["checkpoint"]["sha256"] != sha256(best)):
                raise ValueError(f"Test report does not match the completed training run: {test_path}")
            summary = {"training": result, "test": tested}
            if not summary_path.is_file():
                write_json(summary_path, summary, replace=False)
            return summary

        if run.exists() and not result.get("complete") and not last.is_file():
            if result or best.exists():
                raise FileNotFoundError(f"Expected a resume checkpoint at {last}")
            with (run / ".lock").open("a", encoding="utf-8") as stage_lock:
                try:
                    fcntl.flock(stage_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise RuntimeError(f"SFT training is already running: {run}") from error
                interrupted = directory / f"psi.interrupted-{metadata['run_id']}"
                if interrupted.exists():
                    raise FileExistsError(f"Interrupted run already exists: {interrupted}")
                run.rename(interrupted)

        # The launcher configures CUDA visibility before importing the training or evaluation modules.
        from eval.eval import evaluate
        from train.train import train

        with monitor_progress(directory):
            if not result.get("complete"):
                options = {"resume": last} if last.is_file() else {"run_name": "psi", "init": checkpoint}
                train(training, target, "sft", **options)
                result = read_json(result_path)
            if not result.get("complete"):
                raise RuntimeError(f"SFT training did not complete: {run}")
            tested = evaluate(evaluation, target, best, output_path=test_path)
            summary = {"training": result, "test": tested}
            write_json(summary_path, summary)
        return summary
