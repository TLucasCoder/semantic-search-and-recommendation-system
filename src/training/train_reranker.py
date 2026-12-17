"""Train only the V3 MLP on frozen retrieval features using sampled BPR pairs."""

from argparse import ArgumentParser
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil

import torch
from tqdm.auto import tqdm

from src.data.loader import PROJECT_ROOT, file_sha256, load_feature_data
from src.data.reranker_features import (
    FEATURE_ORDER, FrozenFeatureExtractor, build_candidate_cache,
    feature_fingerprints, load_frozen_retrieval, normalise_popularity,
    sample_candidate_negatives, training_events,
)
from src.evaluation.evaluate_reranker import build_evaluation_cache, evaluate_cached
from src.training.models.reranker_mlp import RerankerMLP, TRAINING_CONFIG
from src.training.train_cf import bpr_loss


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_config(config):
    for name in ("epochs", "batch_size", "negative_ratio", "candidate_k", "ranking_k"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if config["ranking_k"] > config["candidate_k"]:
        raise ValueError("ranking_k must not exceed candidate_k.")
    if (not math.isfinite(config["lr"]) or config["lr"] <= 0
            or not math.isfinite(config["weight_decay"]) or config["weight_decay"] < 0
            or not 0 <= config["popularity_ratio"] <= 1
            or config["candidate_policy"] not in ("catalogue", "trained_items")):
        raise ValueError("Invalid optimiser or sampling configuration.")


def train_model(cache, validation_cache, relevant, config, *, device="cpu", on_best=None, on_epoch=None):
    """Only cached features enter this optimiser; test metrics are not accepted."""
    validate_config(config)
    torch.manual_seed(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    model = RerankerMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    best_ndcg, best_state, best_epoch, history = -math.inf, None, None, []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        active, negatives = sample_candidate_negatives(
            cache, config["negative_ratio"], config["popularity_ratio"], generator)
        order = torch.randperm(len(active), generator=generator)
        loss_total = 0.0
        for start in range(0, len(order), config["batch_size"]):
            positions = order[start:start + config["batch_size"]]
            rows = active[positions]
            positive_scores = model(cache.positive_features[rows].to(device))
            negative_scores = model(cache.features(rows, negatives[positions]).to(device))
            loss = bpr_loss(positive_scores[:, None], negative_scores)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite BPR training loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(rows)
        validation = evaluate_cached(model, validation_cache, relevant, k=config["ranking_k"],
                                     candidate_k=config["candidate_k"], batch_size=config["batch_size"])
        ndcg = validation["retrieval_plus_reranking"][f"ndcg@{config['ranking_k']}"]
        history.append({"epoch": epoch, "training_bpr_loss": loss_total / len(active),
                        "training_events": len(active), "skipped_no_eligible_negatives": len(cache.candidates) - len(active),
                        "validation": validation})
        if ndcg > best_ndcg:
            best_ndcg, best_epoch, best_state = ndcg, epoch, deepcopy(model.state_dict())
            if on_best:
                on_best(model, best_epoch, best_ndcg)
        if on_epoch:
            on_epoch(history)
        tqdm.write(f"Reranker epoch {epoch}/{config['epochs']}: BPR={loss_total / len(active):.6f}; "
                   f"validation NDCG@{config['ranking_k']}={ndcg:.6f}")
    model.load_state_dict(best_state)
    return model.eval(), {"best_epoch": best_epoch, "best_validation_ndcg": best_ndcg, "history": history}


def run_experiment(feature_dir, retrieval_checkpoint, output, *, config=None, device="cpu"):
    config = {**TRAINING_CONFIG, **(config or {})}
    validate_config(config)
    feature_dir, retrieval_checkpoint, output = Path(feature_dir), Path(retrieval_checkpoint), Path(output)
    torch.set_num_threads(1)
    fingerprints = feature_fingerprints(feature_dir)
    data = load_feature_data(feature_dir, batch_size=config["batch_size"], seed=config["seed"])
    retrieval = load_frozen_retrieval(retrieval_checkpoint, data, fingerprints, device)
    extractor = FrozenFeatureExtractor(retrieval)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(PROJECT_ROOT / "src", output / "source/src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    provenance = {"retrieval_checkpoint": str(retrieval_checkpoint.resolve()),
                  "retrieval_sha256": file_sha256(retrieval_checkpoint), "feature_files": fingerprints,
                  "feature_directory": str(feature_dir.resolve()), "feature_manifest": data.manifest}
    write_json(output / "config.json", {**config, "feature_order": FEATURE_ORDER,
                                       "architecture": [67, 64, 32, 1], "loss": "BPR"})
    write_json(output / "provenance.json", provenance)
    kwargs = {"candidate_k": config["candidate_k"], "policy": config["candidate_policy"],
              "batch_size": config["batch_size"]}
    cache_dir = output / "cache"
    cache_dir.mkdir()
    cache = build_candidate_cache(extractor, data, data.loaders["reranker_train"].dataset.tensors,
                                  training=True, **kwargs)
    torch.save(vars(cache), cache_dir / "reranker_train.pt")
    validation_cache, validation_relevant = build_evaluation_cache(extractor, data, "validation", **kwargs)
    torch.save({"cache": vars(validation_cache), "relevant": validation_relevant}, cache_dir / "validation.pt")
    # Save the serving popularity snapshot; training features used strictly prior counts instead.
    counts = torch.bincount(torch.tensor([e.item_index for e in training_events(data)]), minlength=retrieval.num_items)
    popularity = normalise_popularity(counts)

    def save_best(model, epoch, ndcg):
        temporary = output / "reranker_mlp.pth.tmp"
        torch.save({"state_dict": model.state_dict(), "config": config, "provenance": provenance,
                    "popularity": popularity, "best_epoch": epoch, "best_validation_ndcg": ndcg}, temporary)
        temporary.replace(output / "reranker_mlp.pth")

    model, training = train_model(cache, validation_cache, validation_relevant, config, device=device,
                                  on_best=save_best, on_epoch=lambda h: write_json(output / "history.json", h))
    validation = evaluate_cached(model, validation_cache, validation_relevant, k=config["ranking_k"],
                                 candidate_k=config["candidate_k"], batch_size=config["batch_size"])
    write_json(output / "validation_results.json", validation)
    del cache, validation_cache
    # Build and evaluate test only after the validation-selected weights are restored.
    test_cache, test_relevant = build_evaluation_cache(extractor, data, "test", **kwargs)
    torch.save({"cache": vars(test_cache), "relevant": test_relevant}, cache_dir / "test.pt")
    test = evaluate_cached(model, test_cache, test_relevant, k=config["ranking_k"],
                           candidate_k=config["candidate_k"], batch_size=config["batch_size"])
    write_json(output / "test_results.json", test)
    summary = {"status": "complete", "config": config, "training": training,
               "reserved_training_events": len(data.loaders["reranker_train"].dataset),
               "validation": validation, "test": test}
    write_json(output / "summary.json", summary)
    print(json.dumps({"best_epoch": training["best_epoch"], "test": test}, indent=2))
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--retrieval-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--config", type=Path, help="JSON overrides for the independent reranker settings")
    args = parser.parse_args()
    try:
        overrides = json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
        run_experiment(args.feature_dir, args.retrieval_checkpoint, args.output, config=overrides, device=args.device)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
