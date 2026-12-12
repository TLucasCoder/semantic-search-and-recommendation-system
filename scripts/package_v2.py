"""Freeze existing MF and ID-only NN runs without retraining."""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "a2e8c70"
MODEL_RUNS = {
    "matrix_factorization": "matrix_factorization_model",
    "two_tower_nn": "two_tower_nn_model",
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot_source(output):
    commit = subprocess.check_output(
        ["git", "rev-parse", SOURCE_COMMIT], cwd=ROOT, text=True).strip()
    archive = subprocess.check_output(
        ["git", "archive", commit, "src", "scripts", "api", "docs", "README.md", "requirement.txt"],
        cwd=ROOT)
    output.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        source.extractall(output, filter="data")
    shutil.copy2(Path(__file__), output / "scripts/package_v2.py")
    return commit


def copy_run(name, checkpoint_name, release):
    import torch

    source = ROOT / "artifacts/workspace" / name
    target = release / name
    target.mkdir()
    for filename in (f"{checkpoint_name}.pth", f"{checkpoint_name}.json",
                     "split.pt", "split.users.jsonl", "test_results.json"):
        shutil.copy2(source / filename, target / filename)
    saved = torch.load(target / f"{checkpoint_name}.pth", map_location="cpu", weights_only=True)
    metadata = json.loads((target / f"{checkpoint_name}.json").read_text(encoding="utf-8"))
    if saved["training"] != {key: value for key, value in metadata.items() if key != "data"}:
        raise ValueError(f"Checkpoint settings differ from its JSON: {name}")
    if saved["data"] != metadata["data"]:
        raise ValueError(f"Checkpoint data identity differs from its JSON: {name}")
    data = saved["data"]
    for filename, fingerprint in (("split.pt", "split_sha256"),
                                  ("split.users.jsonl", "users_sha256")):
        if sha256(target / filename) != data[fingerprint]:
            raise ValueError(f"Fingerprint mismatch: {name}/{filename}")
    items = Path(data["input_items"])
    if sha256(items) != data["items_sha256"]:
        raise ValueError(f"Item mapping fingerprint mismatch: {name}")
    bundled_items = release / "data/cf/items.jsonl"
    if bundled_items.exists() and sha256(bundled_items) != data["items_sha256"]:
        raise ValueError("The models use different item mappings.")
    bundled_items.parent.mkdir(parents=True, exist_ok=True)
    if not bundled_items.exists():
        shutil.copy2(items, bundled_items)
    config = {}
    for field in ("epochs", "k_factor", "lr", "weight_decay", "seed", "ranking_k",
                  "negative_ratio", "popularity_ratio", "batch_size", "loss"):
        config[field] = metadata[field]
    write_json(target / "training_config.json", config)
    selected = next(row for row in metadata["history"] if row["epoch"] == metadata["best_epoch"])
    validation = {
        "epoch": metadata["best_epoch"], "selection_metric": metadata["selection_metric"],
        "bce": selected["validation_bce"],
        "metrics": selected["validation_recommendations"]["metrics"],
        "users": selected["validation_recommendations"]["users"],
        "ranking_history": "train",
    }
    write_json(target / "validation_results.json", validation)
    test = json.loads((target / "test_results.json").read_text(encoding="utf-8"))
    if test["ranking_history"] != "train" or test["recommendations"]["k"] != config["ranking_k"]:
        raise ValueError(f"Unexpected saved evaluation policy: {name}")
    return {
        "workspace_source": source.relative_to(ROOT).as_posix(),
        "checkpoint": f"{name}/{checkpoint_name}.pth", "training_config": config,
        "best_epoch": metadata["best_epoch"], "validation": validation["metrics"],
        "test": test["recommendations"]["metrics"],
    }


def verify_run(model_dir):
    """Reproduce validation and test rankings using only the bundled source/data."""
    import torch
    from src.data.loader import load_cf_split
    from src.model.cf_inference import CFRecommender
    try:
        from src.training.metrics.conventional import evaluate_metrics
    except ModuleNotFoundError as error:
        if error.name != "src.training.metrics.conventional":
            raise
        # Frozen v2 source predates the metric partition.
        from src.training.metrics import evaluate_metrics

    torch.set_num_threads(1)
    name = model_dir.name
    release = model_dir.parent
    checkpoint = model_dir / f"{MODEL_RUNS[name]}.pth"
    recommender = CFRecommender(checkpoint, users_path=model_dir / "split.users.jsonl",
                                items_path=release / "data/cf/items.jsonl")
    train, validation, test, _, _ = load_cf_split(
        model_dir / "split.pt", batch_size=256,
        expected_sha256=recommender.data_metadata["split_sha256"])
    saved = json.loads((model_dir / f"{MODEL_RUNS[name]}.json").read_text(encoding="utf-8"))
    report = {"status": "passed", "source_root": str(ROOT), "partitions": {}}
    for partition, loader in (("validation", validation), ("test", test)):
        print(f"Verifying {name}: {partition}", flush=True)
        result = evaluate_metrics(recommender.model, loader, train_loader=train,
                                  ranking_k=saved["ranking_k"])
        recorded = json.loads((model_dir / f"{partition}_results.json").read_text(encoding="utf-8"))
        expected = recorded["metrics"] if partition == "validation" else recorded["recommendations"]["metrics"]
        metrics = result["recommendations"]["metrics"]
        for metric, value in expected.items():
            if not math.isclose(metrics[metric], value, rel_tol=0, abs_tol=2e-6):
                raise ValueError(f"{name}/{partition}/{metric}: {metrics[metric]} != {value}")
        if not math.isclose(result["bce"], recorded["bce"], rel_tol=0, abs_tol=2e-6):
            raise ValueError(f"BCE mismatch: {name}/{partition}")
        report["partitions"][partition] = {
            "count": result["count"], "bce": result["bce"], "metrics": metrics,
        }
    write_json(release / "evaluation/results" / f"{name}_verification.json", report)
    print(f"Verified {name}", flush=True)


def package_release():
    release = ROOT / "artifacts/release/v2"
    release.mkdir(parents=True, exist_ok=False)
    for directory in ("logs", "evaluation/results", "data/cf"):
        (release / directory).mkdir(parents=True)
    manifest = {
        "version": "v2", "status": "packaging",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "packaging_git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "policy": "Copy existing canonical workspace MF/NN runs byte-for-byte; no retraining.",
        "input_policy": "Bundle saved observed splits, compact users, items, and catalogue; raw extraction inputs are not duplicated.",
        "source_policy": "Compatible v2 source snapshot before v3; actual training commit was not recorded in the checkpoints.",
        "evaluation_policy": "Recall@200; exclude training history; recommend trained items only.",
        "models": {},
    }
    write_json(release / "manifest.json", manifest)
    manifest["source_git_commit"] = snapshot_source(release / "source")
    for name, checkpoint_name in MODEL_RUNS.items():
        print(f"Copying {name}", flush=True)
        manifest["models"][name] = copy_run(name, checkpoint_name, release)
    from src.data.loader import Default_metadata
    shutil.copy2(Default_metadata, release / "data/catalogue.jsonl")
    (release / "environment.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    for name in MODEL_RUNS:
        print(f"Checking frozen {name} validation/test results", flush=True)
        with (release / "logs" / f"verify_{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-B", "-m", "scripts.package_v2", "--verify-run",
                            str(release / name)], cwd=release / "source", stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    readme = """# V2 retrieval baseline

Frozen copies of the canonical workspace MF and ID-only two-tower NN runs.
No retraining was performed. V3 feature assets and models are separate.

- Each model directory contains its checkpoint, original settings/history,
  saved split, compact users, original test report, selected validation report,
  and the actual training configuration.
- `data/` contains the item mapping and catalogue.
- `source/` contains compatible v2 source from the manifest's source commit,
  plus the packaging script. The original training commit was not recorded.
- `evaluation/results/` and `logs/` record fresh validation/test verification
  using the frozen source and explicitly supplied bundled mappings/splits.
- `environment.txt` records the packaging environment; checkpoint metadata
  records the training PyTorch version. `manifest.json` inventories SHA-256 hashes.

Both runs used eight negatives, batch size 256, eight training epochs, seed 42,
32 factors, learning rate 0.001, and validation Recall@200 selection. The selected
epoch is recorded per model. The source defaults now specify four negatives;
use each model's `training_config.json` for its actual settings.

Ranking excludes training history and recommends trained items only. Original
reports and checkpoints preserve their recorded absolute paths as provenance.
Use the bundled mapping/split overrides when loading elsewhere. For verification,
run from `source/` with the recorded environment, replacing `<release>`:

```powershell
python -B -m scripts.package_v2 --verify-run <release>/two_tower_nn
python -B -m scripts.package_v2 --verify-run <release>/matrix_factorization
```

Verification rewrites its verification report; verify manifest hashes before use.
Saved splits are sufficient to reevaluate these checkpoints. Full prepared raw
interactions and original unfiltered users are referenced by provenance only.
TF-IDF remains in release v1. V1 rating metrics are not directly comparable to
the implicit-purchase metrics in v2.
"""
    (release / "README.md").write_text(readme, encoding="utf-8")
    manifest.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat())
    manifest["files"] = {}
    for path in sorted(release.rglob("*")):
        if path.is_file() and path != release / "manifest.json":
            manifest["files"][path.relative_to(release).as_posix()] = {
                "sha256": sha256(path), "bytes": path.stat().st_size,
            }
    write_json(release / "manifest.json", manifest)
    print(f"Release complete: {release}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-run", type=Path, help="Verify one bundled model directory")
    args = parser.parse_args()
    if args.verify_run is not None:
        verify_run(args.verify_run.resolve())
    else:
        package_release()


if __name__ == "__main__":
    main()
