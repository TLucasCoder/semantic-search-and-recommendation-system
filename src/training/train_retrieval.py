"""Train and compare ID-only and feature-aware retrieval on frozen v3 data."""

from argparse import ArgumentParser
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil

import torch
from tqdm.auto import tqdm

from src.data.loader import PROJECT_ROOT, file_sha256, load_feature_data
from src.training import feature_two_tower_nn, two_tower_nn
from src.training.metrics import RetrievalEvaluation, evaluate_retrieval
from src.training.retrieval_batches import RetrievalTrainingData
from src.training.train_cf import save_model, softmax_cross_entropy_loss


MODEL_MODULES = {"nn": two_tower_nn, "feature_nn": feature_two_tower_nn}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def create_model(data, model_type, config):
    shared = {
        "num_users": data.manifest["num_users"], "num_items": data.manifest["num_items"],
        "k_factor": config["k_factor"], "global_mean": -math.log(config["negative_ratio"]),
    }
    if model_type == "feature_nn":
        model = feature_two_tower_nn.FeatureTwoTowerModel(
            **shared, hidden_dim=config["hidden_dim"], category_dim=config["category_dim"],
            id_dropout=config["id_dropout"], item_text_features=data.item_text_features,
            item_categories=data.item_categories, item_category_mask=data.item_category_mask,
            num_categories=data.manifest["category_vocabulary_size"],
            trained_user_mask=data.trained_user_mask, trained_item_mask=data.trained_item_mask)
    else:
        model = two_tower_nn.TwoTowerModel(**shared)
        model.seen_users.copy_(data.trained_user_mask)
        model.seen_items.copy_(data.trained_item_mask)
    return model


def score_candidates(model, users, candidates, histories, *, use_history):
    if use_history:
        return model.score_candidates(users, candidates, histories)
    user_vectors = model.encode_user(users)
    item_vectors = model.encode_item(candidates)
    return (model.global_mean + model.user_bias(users) + model.item_bias(candidates).squeeze(-1)
            + (user_vectors.unsqueeze(1) * item_vectors).sum(dim=-1))


def train_retriever(data, training_data, validation, test, output, model_type, data_metadata):
    module = MODEL_MODULES[model_type]
    config = deepcopy(module.TRAINING_CONFIG)
    config["batch_size"] = module.BATCH_SIZE
    if config["batch_size"] != training_data.batch_size:
        raise ValueError("Model batch size differs from the loaded feature batches.")
    torch.manual_seed(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_history = model_type == "feature_nn"
    policies = ("trained_items", "catalogue") if use_history else ("trained_items",)
    model = create_model(data, model_type, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    model.training_metadata = {
        **config, "model": model.model_type, "optimizer": "Adam", "loss": "softmax_cross_entropy",
        "training_partition": "retrieval_train", "ranking_history": "retrieval_train+reranker_train",
        "selection_metric": f"validation_recall@{config['ranking_k']}",
        "selection_candidate_policy": "trained_items", "selection_mode": "max",
        "negative_exclusion_partitions": list(data.loaders), "popularity_source": "retrieval_train",
        "sampling": "hybrid_with_replacement", "resample_every_epoch": True,
        "device": str(device), "torch_version": str(torch.__version__), "history": [],
        "training_examples": len(training_data.queries["user_indices"]),
        "trained_items": int(model.seen_items.sum()), "trained_users": int(model.seen_users.sum()),
    }
    output.mkdir()
    write_json(output / "training_config.json", config)
    best_recall = -math.inf
    best_state = None
    best_validation = None
    tqdm.write(f"Training {model_type} on {device}: {model.training_metadata['training_examples']:,} positives")
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        batches = training_data.sample_epoch(config["negative_ratio"], config["popularity_ratio"], generator)
        total_loss, examples = 0.0, 0
        for users, candidates, histories in tqdm(batches, desc=f"{model_type} epoch {epoch}/{config['epochs']}", unit="batch"):
            users, candidates, histories = users.to(device), candidates.to(device), histories.to(device)
            optimizer.zero_grad(set_to_none=True)
            scores = score_candidates(model, users, candidates, histories, use_history=use_history)
            loss = softmax_cross_entropy_loss(scores[:, 0], scores[:, 1:])
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss in {model_type}, epoch {epoch}.")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(users)
            examples += len(users)
        report = evaluate_retrieval(model, validation, use_history=use_history,
                                    k=config["ranking_k"], policies=policies)
        recall = report["trained_items"]["metrics"][f"recall@{config['ranking_k']}"]
        row = {"epoch": epoch, "train_cross_entropy_loss": total_loss / examples,
               "training_examples": examples, "validation": report}
        model.training_metadata["history"].append(row)
        if recall > best_recall:
            best_recall = recall
            best_state = deepcopy(model.state_dict())
            best_validation = report
            model.training_metadata.update(best_epoch=epoch, best_validation_recall=recall)
            save_model(model, output, data_metadata)
        ranking_k = config["ranking_k"]
        tqdm.write(f"{model_type} epoch {epoch}: CE={total_loss / examples:.4f}; validation Recall@{ranking_k}={recall:.4%}")
        if use_history:
            catalogue_recall = report["catalogue"]["metrics"][f"recall@{ranking_k}"]
            tqdm.write(f"  Full catalogue validation Recall@{ranking_k}={catalogue_recall:.4%}")
    model.load_state_dict(best_state)
    model.eval()
    save_model(model, output, data_metadata)
    write_json(output / "validation_results.json", best_validation)
    test_report = evaluate_retrieval(model, test, use_history=use_history,
                                     k=config["ranking_k"], policies=policies)
    write_json(output / "test_results.json", test_report)
    return {"config": config, "best_epoch": model.training_metadata["best_epoch"],
            "checkpoint": str((output / f"{model.checkpoint_name}.pth").resolve()),
            "validation": best_validation, "test": test_report,
            "history": model.training_metadata["history"]}


def run_experiment(feature_dir, output, models=("nn", "feature_nn")):
    torch.set_num_threads(1)
    data = load_feature_data(feature_dir, batch_size=256, seed=42)
    training_data = RetrievalTrainingData(data)
    validation = RetrievalEvaluation(data.loaders["validation"].dataset.tensors,
                                     training_data.history, data.manifest["num_items"])
    test = RetrievalEvaluation(data.loaders["test"].dataset.tensors,
                               training_data.history, data.manifest["num_items"])
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source"
    shutil.copytree(PROJECT_ROOT / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    metadata = {"feature_directory": str(feature_dir.resolve()), "feature_files": {},
                "feature_manifest": data.manifest}
    for path in sorted(feature_dir.iterdir()):
        if path.is_file():
            metadata["feature_files"][path.name] = file_sha256(path)
    write_json(output / "data.json", metadata)
    report = {
        "status": "running", "selection_candidate_policy": "trained_items", "ranking_k": 200,
        "comparison_policy": "Same retrieval window, negatives, seed, epochs, batch size, exclusions, and trained candidate catalogue.",
        "feature_manifest": data.manifest, "models": {},
    }
    for model_type in models:
        report["models"][model_type] = train_retriever(
            data, training_data, validation, test, output / model_type, model_type, metadata)
        write_json(output / "comparison.json", report)
    report["status"] = "complete"
    write_json(output / "comparison.json", report)
    summary = {}
    for name, result in report["models"].items():
        summary[name] = {"best_epoch": result["best_epoch"], "validation": result["validation"],
                         "test": result["test"]}
    print(json.dumps(summary, indent=2))
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("nn", "feature_nn", "both"), default="both")
    args = parser.parse_args()
    models = ("nn", "feature_nn") if args.model == "both" else (args.model,)
    run_experiment(args.feature_dir, args.output, models)


if __name__ == "__main__":
    main()
