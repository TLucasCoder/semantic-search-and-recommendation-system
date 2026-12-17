"""Matched end-to-end evaluation; candidate misses remain relevant-item misses."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json

import torch

from src.data.reranker_features import build_candidate_cache, training_events
from src.training.metrics.common import ranking_metrics
from src.training.metrics.retrieval_rerank import RetrievalEvaluation


def evaluation_queries(data, partition):
    if partition not in ("validation", "test"):
        raise ValueError("Evaluation partition must be validation or test.")
    history = defaultdict(set)
    for event in training_events(data):
        history[event.user_index].add(event.item_index)
    queries = data.loaders[partition].dataset.tensors
    evaluation = RetrievalEvaluation(queries, history, data.manifest["num_items"])
    first = {}
    for row, user in enumerate(queries["user_indices"].tolist()):
        first.setdefault(user, row)
    rows = torch.tensor([first[user] for user in evaluation.users.tolist()])
    return {name: values[rows] for name, values in queries.items()}, evaluation.relevant


def build_evaluation_cache(extractor, data, partition, **kwargs):
    queries, relevant = evaluation_queries(data, partition)
    return build_candidate_cache(extractor, data, queries, **kwargs), relevant


@torch.no_grad()
def evaluate_cached(reranker, cache, relevant, *, k=15, candidate_k=200, batch_size=256):
    if type(k) is not int or k < 1 or type(candidate_k) is not int or candidate_k < k:
        raise ValueError("Require positive ranking k <= candidate_k.")
    if len(relevant) != len(cache.candidates):
        raise ValueError("Candidate and relevance rows must align.")
    was_training = reranker.training
    reranker.eval()
    device = next(reranker.parameters()).device
    totals = {"retrieval_only": defaultdict(float), "retrieval_plus_reranking": defaultdict(float)}
    recall = 0.0
    try:
        for start in range(0, len(relevant), batch_size):
            rows = torch.arange(start, min(start + batch_size, len(relevant)))
            scores = reranker(cache.features(rows).to(device)).cpu()
            valid = cache.candidates[rows] >= 0
            order = torch.argsort(scores.masked_fill(~valid, -torch.inf), dim=1, descending=True, stable=True)
            reranked = cache.candidates[rows].gather(1, order)
            for local, row in enumerate(rows.tolist()):
                targets = set(torch.where(relevant[row])[0].tolist())
                if not targets:
                    raise ValueError("Every evaluation user needs an unseen relevant item.")
                pool = [item for item in cache.candidates[row].tolist() if item >= 0]
                recall += len(set(pool) & targets) / len(targets)
                for name, ranked in (("retrieval_only", pool),
                                     ("retrieval_plus_reranking", [i for i in reranked[local].tolist() if i >= 0])):
                    for metric, value in ranking_metrics(ranked, targets, k).items():
                        totals[name][metric] += value
    finally:
        reranker.train(was_training)
    users = len(relevant)
    if not users:
        raise ValueError("Cannot evaluate an empty query set.")
    return {"users": users, "candidate_k": candidate_k, "ranking_k": k,
            "retrieval_recall_upper_bound": {f"recall@{candidate_k}": recall / users},
            **{name: {metric: value / users for metric, value in metrics.items()}
               for name, metrics in totals.items()}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-checkpoint", type=Path, required=True)
    parser.add_argument("--reranker-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--partition", choices=("validation", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    from src.model_inference.v3_inference import V3Recommender
    try:
        pipeline = V3Recommender.from_checkpoints(args.retrieval_checkpoint, args.reranker_checkpoint,
                                                args.feature_dir, device=args.device)
        config = pipeline.config
        cache, relevant = build_evaluation_cache(
            pipeline.extractor, pipeline.data, args.partition, candidate_k=config["candidate_k"],
            policy=config["candidate_policy"], batch_size=config["batch_size"])
        report = evaluate_cached(pipeline.reranker, cache, relevant, k=config["ranking_k"],
                                 candidate_k=config["candidate_k"], batch_size=config["batch_size"])
        report.update(partition=args.partition, candidate_policy=config["candidate_policy"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
