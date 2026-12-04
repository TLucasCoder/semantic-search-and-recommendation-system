"""Freeze current prepared inputs, retrain both models, and evaluate release v1.

Run with the project's electronics-recs Python environment. Existing releases
are never overwritten. Raw extraction is not repeated; prepared inputs are copied.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "artifacts/release/v1"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(name, *args):
    command = [sys.executable, "-m", *map(str, args)]
    print(f"Starting {name}", flush=True)
    with (RELEASE / "logs" / f"{name}.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "PYTHONUNBUFFERED": "1"})
    print(f"Finished {name}", flush=True)


def clean_numbers(value):
    if isinstance(value, dict):
        return {k: clean_numbers(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main():
    from src.data.loader import Default_metadata, Default_items, Default_users
    from src.training.train_cf import TRAINING_CONFIG, evaluate_metrics
    from src.data.loader import load_cf_split
    from src.model.cf_inference import CFRecommender
    from src.model.tfidf_inference import TFIDFSearch
    from src.evaluation.pool_tfidf import load_judgments

    RELEASE.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "data/cf", "cf", "tfidf", "evaluation/rebuild/inputs", "evaluation/results", "source"):
        (RELEASE / name).mkdir(parents=True, exist_ok=True)
    for name in ("src", "scripts", "api", "configs"):
        if (ROOT / name).is_dir():
            shutil.copytree(ROOT / name, RELEASE / "source" / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("README.md", "requirement.txt"):
        shutil.copy2(ROOT / name, RELEASE / "source" / name)
    for source, target in ((Default_metadata, "data/catalogue.jsonl"),
                           (Default_items, "data/cf/items.jsonl"),
                           (Default_users, "data/cf/users.jsonl"),
                           (Default_items.with_name("interactions.jsonl"), "data/cf/interactions.jsonl"),
                           (Default_items.with_name("summary.json"), "data/cf/preparation_summary.json"),
                           (ROOT / "data/evaluation/tfidf_queries.jsonl", "evaluation/rebuild/inputs/queries.jsonl")):
        shutil.copy2(source, RELEASE / target)
    pool = RELEASE / "evaluation/rebuild/inputs/pool.json"
    judgments = RELEASE / "evaluation/rebuild/inputs/judgments.csv"
    for path in (pool, judgments):
        shutil.copy2(ROOT / "artifacts/workspace/evaluation/tfidf_pool" / path.name, path)
    manifest = {
        "version": "v1", "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "training_config": TRAINING_CONFIG,
        "input_policy": "Snapshot existing interaction-focused 2000-product prepared data; raw extraction not repeated.",
    }
    write_json(RELEASE / "manifest.json", manifest)
    (RELEASE / "environment.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    run("train_tfidf", "src.training.train_TF-IDF", "--input", RELEASE / "data/catalogue.jsonl",
        "--output", RELEASE / "tfidf")
    try:
        load_judgments(pool, judgments, TFIDFSearch(RELEASE / "tfidf"))
    except ValueError as error:
        write_json(RELEASE / "evaluation/results/tfidf_relevance_status.json",
                   {"status": "unavailable", "reason": str(error)})
        run("evaluate_tfidf_proxy", "src.evaluation.evaluate_tfidf", "--model-dir", RELEASE / "tfidf",
            "--title-proxy", "--output", RELEASE / "evaluation/results/tfidf_proxy")
        run("build_tfidf_pool", "src.evaluation.pool_tfidf", "--queries",
            RELEASE / "evaluation/rebuild/inputs/queries.jsonl", "--run", f"v1={RELEASE / 'tfidf'}",
            "--output", RELEASE / "evaluation/rebuild/tfidf_pending_judgments")
        manifest["tfidf_relevance"] = "Awaiting judgments for current catalogue; proxy is diagnostic only."
    else:
        run("evaluate_tfidf", "src.evaluation.evaluate_tfidf", "--model-dir", RELEASE / "tfidf",
            "--pool", pool, "--judgments", judgments, "--output", RELEASE / "evaluation/results/tfidf")
        manifest["tfidf_relevance"] = "Evaluated using existing pooled judgments."
    run("train_cf", "src.training.train_cf", "--input_items", RELEASE / "data/cf/items.jsonl",
        "--input_users", RELEASE / "data/cf/users.jsonl", "--output", RELEASE / "cf")
    checkpoint = RELEASE / "cf/matrix_factorization_model.pth"
    run("evaluate_cf", "src.evaluation.evalaute_cf", "--checkpoint", checkpoint,
        "--k", TRAINING_CONFIG["ranking_k"], "--relevance-threshold", TRAINING_CONFIG["relevance_threshold"],
        "--output", RELEASE / "evaluation/results/cf_ranking.json")
    recommender = CFRecommender(checkpoint)
    _, _, test, _, _ = load_cf_split(RELEASE / "cf/split.pt")
    write_json(RELEASE / "evaluation/results/cf_ratings.json",
               clean_numbers(evaluate_metrics(recommender.model, test, report_groups=True)))
    run("complete_pooling", "scripts.complete_v1_pooling")
    manifest["pooling_supplement"] = json.loads(
        (RELEASE / "manifest.json").read_text(encoding="utf-8"))["pooling_supplement"]
    manifest.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat())
    manifest["files"] = {}
    for path in sorted(RELEASE.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            manifest["files"][path.relative_to(RELEASE).as_posix()] = {"sha256": digest, "bytes": path.stat().st_size}
    write_json(RELEASE / "manifest.json", manifest)
    print("Release complete", flush=True)


if __name__ == "__main__":
    main()
