"""Add the original pooling models and verified pooling reproduction to v1."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "artifacts/release/v1"


def main():
    from src.evaluation.pool_tfidf import artifact_sha256

    pool = json.loads((RELEASE / "evaluation/rebuild/inputs/pool.json").read_text())
    models = {"bigrams": RELEASE / "evaluation/rebuild/pooling/models/bigrams",
              "unigrams": RELEASE / "tfidf_unigrams"}
    for name, target in models.items():
        source = ROOT / "artifacts/workspace" / ("tfidf" if name == "bigrams" else "tfidf_unigrams")
        if artifact_sha256(source) != pool["artifacts"][name]:
            raise ValueError(f"Workspace {name} does not match original pooling provenance")
        if target.exists():
            raise FileExistsError(target)
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("evaluation", "__pycache__"))

    commands = {
        "rebuild_tfidf_pool": ["src.evaluation.pool_tfidf", "--queries", RELEASE / "evaluation/rebuild/inputs/queries.jsonl",
            "--run", f"bigrams={models['bigrams']}", "--run", f"unigrams={models['unigrams']}",
            "--depth", str(pool["depth"]), "--seed", str(pool["seed"]),
            "--output", RELEASE / "evaluation/rebuild/pooling/rebuilt"],
        "evaluate_tfidf_unigrams": ["src.evaluation.evaluate_tfidf", "--model-dir", models["unigrams"],
            "--pool", RELEASE / "evaluation/rebuild/inputs/pool.json", "--judgments", RELEASE / "evaluation/rebuild/inputs/judgments.csv",
            "--k", "10", "--output", RELEASE / "evaluation/results/tfidf_unigrams"],
    }
    for name, args in commands.items():
        with (RELEASE / "logs" / f"{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-m", *map(str, args)], cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    rebuilt = json.loads((RELEASE / "evaluation/rebuild/pooling/rebuilt/pool.json").read_text())
    if rebuilt != pool:
        raise ValueError("Rebuilt pool does not exactly reproduce original provenance")
    verification = {"status": "passed", "original_model_hashes_match": True,
                    "rebuilt_pool_matches_original": True, "candidate_pairs": len(pool["candidates"])}
    (RELEASE / "evaluation/results/pooling_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    (RELEASE / "evaluation/rebuild/pooling/README.md").write_text(
        "# TF-IDF pooling reproduction\n\n"
        "Original graded pool and judgments: `../inputs/pool.json` and `../inputs/judgments.csv`.\n"
        "Original unigram model: `../../../tfidf_unigrams/`. Original bigram pooling model: `models/bigrams/`.\n"
        "The original bigram model is included separately because v1/tfidf was retrained.\n"
        "Both original model hashes match the recorded pool provenance.\n\n"
        "`rebuilt/pool.json` exactly matches the original pool, including all candidates, ranks, scores, and hashes.\n"
        "`rebuilt/judgments.csv` is the reproducible blank grading sheet; completed grades remain in `../inputs/`.\n"
        "`../../results/tfidf_unigrams/` contains freshly computed unigram evaluation results.\n\n"
        "Rebuild from the repository root into a new output directory:\n\n"
        "```powershell\npython -m src.evaluation.pool_tfidf "
        "--queries artifacts/release/v1/evaluation/rebuild/inputs/queries.jsonl "
        "--run bigrams=artifacts/release/v1/evaluation/rebuild/pooling/models/bigrams "
        "--run unigrams=artifacts/release/v1/tfidf_unigrams --depth 20 --seed 42 "
        "--output artifacts/workspace/evaluation/v1_pool_rebuilt\n```\n", encoding="utf-8")
    shutil.copy2(__file__, RELEASE / "source/scripts/complete_v1_pooling.py")
    manifest_path = RELEASE / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["pooling_supplement"] = {**verification, "added_utc": datetime.now(timezone.utc).isoformat(),
                                      "unigrams_origin": "Original saved pooling model, not retrained."}
    manifest["files"] = {}
    for path in sorted(RELEASE.rglob("*")):
        if path.is_file() and path != manifest_path:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            manifest["files"][path.relative_to(RELEASE).as_posix()] = {"sha256": digest, "bytes": path.stat().st_size}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verification))


if __name__ == "__main__":
    main()
