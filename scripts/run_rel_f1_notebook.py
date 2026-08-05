#!/usr/bin/env python3
"""Execute the RelBench F1 notebook with timeout, retries, and safe fallbacks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any


POLL_SECONDS = 30
TERMINATION_GRACE_SECONDS = 60
REQUIRED_MODELS = {
    "RelGT baseline",
    "RelGT larger + weighted",
    "XGBoost baseline",
    "XGBoost balanced",
}
REQUIRED_SPLITS = {"train", "val", "test"}
REQUIRED_METRICS = {"average_precision", "accuracy", "f1", "roc_auc"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout-seconds", type=int, default=12 * 60 * 60)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=POLL_SECONDS)
    return parser.parse_args()


def sha256_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path).encode())
        if path.suffix == ".ipynb":
            notebook = json.loads(path.read_text())
            code_cells = [
                {
                    "source": cell.get("source", ""),
                    "tags": cell.get("metadata", {}).get("tags", []),
                }
                for cell in notebook.get("cells", [])
                if cell.get("cell_type") == "code"
            ]
            digest.update(
                json.dumps(code_cells, sort_keys=True, separators=(",", ":")).encode()
            )
        else:
            digest.update(path.read_bytes())
    return digest.hexdigest()


def git_revision(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(temporary, path)


def notebook_has_completion_marker(path: Path) -> bool:
    try:
        notebook = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            text = output.get("text", "")
            if isinstance(text, list):
                text = "".join(text)
            if "NOTEBOOK_RUN_COMPLETE" in text:
                return True
    return False


def validate_result(
    result_path: Path,
    executed_notebook: Path,
    source_signature: str,
) -> tuple[bool, str]:
    if not result_path.exists():
        return False, "comparison_results.json is missing"
    try:
        payload = json.loads(result_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        return False, f"invalid comparison JSON: {error}"
    if payload.get("status") != "complete":
        return False, "result status is not complete"
    if payload.get("source_signature") != source_signature:
        return False, "result was produced by different source files"
    records = payload.get("comparison", [])
    observed = {(row.get("model"), row.get("split")) for row in records}
    expected = {(model, split) for model in REQUIRED_MODELS for split in REQUIRED_SPLITS}
    if observed != expected:
        return False, f"comparison rows differ: expected {expected}, got {observed}"
    for row in records:
        for metric in REQUIRED_METRICS:
            value = row.get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                return False, f"non-finite {metric} for {row.get('model')}/{row.get('split')}"
    if not executed_notebook.exists():
        return False, "executed notebook is missing"
    if not notebook_has_completion_marker(executed_notebook):
        return False, "executed notebook lacks NOTEBOOK_RUN_COMPLETE"
    return True, "complete comparison found"


def find_existing_success(
    results_root: Path,
    source_signature: str,
) -> tuple[Path, Path] | None:
    for result_path in sorted(
        results_root.glob("*/attempt-*/comparison_results.json"), reverse=True
    ):
        executed = result_path.parent / "executed.ipynb"
        valid, _ = validate_result(result_path, executed, source_signature)
        if valid:
            return result_path, executed
    return None


def terminate_process_group(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=TERMINATION_GRACE_SECONDS)
        return
    except subprocess.TimeoutExpired:
        pass
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def classify_failure(log_text: str, timed_out: bool) -> str:
    if timed_out:
        return "resource"
    lowered = log_text.lower()
    deterministic = (
        "syntaxerror",
        "assertionerror",
        "modulenotfounderror",
        "importerror",
        "temporal leakage",
    )
    if any(pattern in lowered for pattern in deterministic):
        return "deterministic"
    resource = ("out of memory", "memoryerror", "killed: 9", "mps backend")
    if any(pattern in lowered for pattern in resource):
        return "resource"
    transient = (
        "connectionerror",
        "readtimeout",
        "httperror",
        "temporary failure",
        "resource temporarily unavailable",
        "blockingioerror",
        "cache lock",
        "connection reset",
    )
    if any(pattern in lowered for pattern in transient):
        return "transient"
    return "recoverable"


def attempt_parameters(mode: str) -> dict[str, Any]:
    if mode == "full":
        return {
            "RUN_MODE": "full",
            "TRAIN_CAP": None,
            "RELGT_K": 64,
            "RELGT_CHANNELS": 192,
            "RELGT_LOCAL_LAYERS": 2,
            "RELGT_HEADS": 6,
            "RELGT_BATCH_SIZE": 8,
            "RELGT_EPOCHS": 25,
            "RELGT_PATIENCE": 5,
            "RELGT_DROPOUT": 0.15,
            "RELGT_LR": 1e-4,
            "XGB_ESTIMATORS": 1000,
        }
    if mode == "medium":
        return {
            "RUN_MODE": "medium",
            "TRAIN_CAP": 1000,
            "RELGT_K": 32,
            "RELGT_CHANNELS": 128,
            "RELGT_LOCAL_LAYERS": 1,
            "RELGT_HEADS": 4,
            "RELGT_BATCH_SIZE": 16,
            "RELGT_EPOCHS": 8,
            "RELGT_PATIENCE": 3,
            "RELGT_DROPOUT": 0.15,
            "RELGT_LR": 1e-4,
            "XGB_ESTIMATORS": 500,
        }
    return {
        "RUN_MODE": "quick",
        "TRAIN_CAP": 500,
        "RELGT_K": 16,
        "RELGT_CHANNELS": 64,
        "RELGT_LOCAL_LAYERS": 1,
        "RELGT_HEADS": 4,
        "RELGT_BATCH_SIZE": 16,
        "RELGT_EPOCHS": 3,
        "RELGT_PATIENCE": 2,
        "RELGT_DROPOUT": 0.15,
        "RELGT_LR": 1e-4,
        "XGB_ESTIMATORS": 200,
    }


def run_attempt(
    notebook: Path,
    attempt_dir: Path,
    parameters: dict[str, Any],
    timeout_seconds: int,
    poll_seconds: int,
    source_signature: str,
    fallback_reason: str | None,
) -> tuple[bool, str, str]:
    attempt_dir.mkdir(parents=True, exist_ok=False)
    executed_notebook = attempt_dir / "executed.ipynb"
    result_path = attempt_dir / "comparison_results.json"
    heartbeat_path = attempt_dir / "heartbeat.json"
    log_path = attempt_dir / "execution.log"

    command = [sys.executable, "-m", "papermill", str(notebook), str(executed_notebook)]
    papermill_parameters = {
        **parameters,
        "RESULT_DIR": str(attempt_dir),
        "SOURCE_SIGNATURE": source_signature,
        "FALLBACK_REASON": fallback_reason,
    }
    for name, value in papermill_parameters.items():
        if value is None:
            command.extend(["-p", name, "None"])
        elif isinstance(value, bool):
            command.extend(["-p", name, str(value).lower()])
        else:
            command.extend(["-p", name, str(value)])

    start = time.monotonic()
    last_heartbeat = None
    timed_out = False
    with log_path.open("w") as log_file:
        process = subprocess.Popen(
            command,
            cwd=notebook.parents[1],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed >= timeout_seconds:
                    timed_out = True
                    terminate_process_group(process)
                    break
                if heartbeat_path.exists():
                    try:
                        heartbeat = json.loads(heartbeat_path.read_text())
                    except (OSError, json.JSONDecodeError):
                        heartbeat = None
                    if heartbeat and heartbeat != last_heartbeat:
                        print(
                            f"[{parameters['RUN_MODE']}] {elapsed / 60:.1f}m "
                            f"stage={heartbeat.get('stage')} epoch={heartbeat.get('epoch')} "
                            f"batch={heartbeat.get('batch')} "
                            f"val={heartbeat.get('validation_score')}",
                            flush=True,
                        )
                        last_heartbeat = heartbeat
                time.sleep(max(1, poll_seconds))
        except KeyboardInterrupt:
            terminate_process_group(process)
            raise

    log_text = log_path.read_text(errors="replace")
    valid, detail = validate_result(result_path, executed_notebook, source_signature)
    if process.returncode == 0 and valid:
        return True, "success", detail
    failure_class = classify_failure(log_text, timed_out)
    reason = "12-hour timeout" if timed_out else f"exit {process.returncode}: {detail}"
    atomic_json(
        attempt_dir / "failure.json",
        {
            "classification": failure_class,
            "reason": reason,
            "returncode": process.returncode,
            "timed_out": timed_out,
        },
    )
    return False, failure_class, reason


def main() -> int:
    args = parse_args()
    relgt_root = Path(__file__).resolve().parents[1]
    relbench_root = relgt_root.parent / "relbench"
    notebook = relgt_root / "notebooks" / "rel_f1_relgt_vs_xgboost.ipynb"
    results_root = relgt_root / "results" / "notebooks"
    source_paths = [
        notebook,
        Path(__file__).resolve(),
        relgt_root / "utils.py",
        relgt_root / "model.py",
        relgt_root / "encoders.py",
        relgt_root / "local_module.py",
        relgt_root / "codebook.py",
        relbench_root / "relbench" / "modeling" / "graph.py",
        relbench_root / "relbench" / "tasks" / "f1.py",
    ]
    missing = [path for path in source_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required source files are missing: {missing}")
    source_signature = sha256_files(source_paths)

    if not args.force:
        existing = find_existing_success(results_root, source_signature)
        if existing:
            print(f"Existing complete result: {existing[0]}")
            print(f"Executed notebook: {existing[1]}")
            return 0

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_root = results_root / timestamp
    run_root.mkdir(parents=True, exist_ok=False)
    atomic_json(
        run_root / "run.json",
        {
            "source_signature": source_signature,
            "relgt_revision": git_revision(relgt_root),
            "relbench_revision": git_revision(relbench_root),
            "timeout_seconds": args.timeout_seconds,
            "started_at": timestamp,
        },
    )

    modes = ["full"]
    fallback_reason = None
    for attempt_number in range(1, 4):
        mode = modes[-1]
        print(f"Starting attempt {attempt_number}/3: {mode}", flush=True)
        succeeded, failure_class, reason = run_attempt(
            notebook=notebook,
            attempt_dir=run_root / f"attempt-{attempt_number}-{mode}",
            parameters=attempt_parameters(mode),
            timeout_seconds=args.timeout_seconds,
            poll_seconds=args.poll_seconds,
            source_signature=source_signature,
            fallback_reason=fallback_reason,
        )
        if succeeded:
            attempt_dir = run_root / f"attempt-{attempt_number}-{mode}"
            atomic_json(
                results_root / "latest.json",
                {
                    "result": str(attempt_dir / "comparison_results.json"),
                    "notebook": str(attempt_dir / "executed.ipynb"),
                    "mode": mode,
                },
            )
            print(f"Notebook completed: {attempt_dir / 'executed.ipynb'}")
            print(f"Comparison results: {attempt_dir / 'comparison_results.json'}")
            return 0
        print(f"Attempt failed ({failure_class}): {reason}", flush=True)
        if failure_class == "deterministic":
            break
        fallback_reason = reason
        if attempt_number == 1 and failure_class in {"transient", "recoverable"}:
            modes.append("full")
        elif attempt_number < 3:
            modes.append(
                "medium"
                if attempt_number == 1 and mode == "full" and "medium" not in modes
                else "quick"
            )

    print(f"All permitted attempts failed. Diagnostics: {run_root}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
