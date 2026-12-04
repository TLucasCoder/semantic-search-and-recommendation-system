from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from copy import deepcopy
from itertools import islice, product
import math
import json
import torch
import torch.nn as nn
from tqdm.auto import tqdm


from src.data.loader import load_cf_data, save_cf_split, Default_items, Default_users, PROJECT_ROOT


# Edit these settings before running: python -m src.training.train_cf
TRAINING_CONFIG = {
    "epochs": 20,
    "k_factor": 32,
    "lr": 0.001,
    "weight_decay": 1e-4,
    "seed": 42,
    "ranking_k": 15,
    "relevance_threshold": 3,
}
BATCH_SIZE = 1024
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1

GRID_SEARCH_CONFIG = {
    "k_factors": (16, 32, 64),
    "lr": (0.001, 0.003),
    "weight_decays": (0.0, 1e-4, 1e-3),
}


class MatrixFactorisationTrainer(nn.Module):
    def __init__(self, num_users, num_items, k_factor=32, global_mean=0.0):
        super().__init__()
        self.register_buffer("global_mean", torch.tensor(float(global_mean)))
        self.register_buffer("seen_users", torch.zeros(num_users, dtype=torch.bool))
        self.register_buffer("seen_items", torch.zeros(num_items, dtype=torch.bool))
        self.user_embedding = nn.Embedding(num_users, k_factor)
        self.item_embedding = nn.Embedding(num_items, k_factor)
        self.num_items = num_items
        self.k = k_factor

        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_indices, item_indices):
        user_vec = self.user_embedding(user_indices)
        item_vec = self.item_embedding(item_indices)
        interaction = (user_vec * item_vec).sum(dim=1)
        return (self.global_mean + interaction +
                self.user_bias(user_indices).squeeze(-1) +
                self.item_bias(item_indices).squeeze(-1)
        )  # Dot product

    @torch.inference_mode()
    def recommend_indices(self, user_index, k=10, exclude_items=()):
        """Rank trained items, with item-bias fallback for untrained users."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer.")
        scores = self.item_bias.weight[:, 0] + self.global_mean
        if user_index is not None and self.seen_users[user_index].item():
            scores = scores + self.item_embedding.weight @ self.user_embedding.weight[user_index]
            scores += self.user_bias.weight[user_index, 0]
        eligible = self.seen_items.clone()
        eligible[list(exclude_items)] = False
        indices = torch.where(eligible & torch.isfinite(scores))[0]
        order = torch.argsort(scores[indices], descending=True, stable=True)[:k]
        ranked = indices[order]
        return ranked.tolist(), scores[ranked].tolist()

class RatingMetrics:
    """Accumulate metrics without retaining all predictions in memory."""

    def __init__(self, baseline):
        self.baseline = baseline
        self.count = 0
        self.squared_error = self.absolute_error = 0.0
        self.target_sum = self.target_squared_sum = 0.0
        self.prediction_sum = self.baseline_squared_error = 0.0
        self.prediction_min = float("inf")
        self.prediction_max = float("-inf")

    def update(self, predictions, targets):
        if targets.numel() == 0:
            return
        predictions, targets = predictions.double(), targets.double()
        errors = predictions - targets
        self.count += targets.numel()
        self.squared_error += errors.square().sum().item()
        self.absolute_error += errors.abs().sum().item()
        self.target_sum += targets.sum().item()
        self.target_squared_sum += targets.square().sum().item()
        self.prediction_sum += predictions.sum().item()
        self.prediction_min = min(self.prediction_min, predictions.min().item())
        self.prediction_max = max(self.prediction_max, predictions.max().item())
        self.baseline_squared_error += (targets - self.baseline).square().sum().item()

    def result(self):
        if not self.count:
            return {"count": 0}
        mse = self.squared_error / self.count
        variation = self.target_squared_sum - self.target_sum ** 2 / self.count
        return {
            "count": self.count, "mse": mse, "rmse": math.sqrt(mse),
            "mae": self.absolute_error / self.count,
            "r2": 1 - self.squared_error / variation
            if self.count >= 2 and variation > 0 else float("nan"),
            "prediction_mean": self.prediction_sum / self.count,
            "prediction_min": self.prediction_min,
            "prediction_max": self.prediction_max,
            "baseline_rmse": math.sqrt(self.baseline_squared_error / self.count),
        }


@torch.no_grad()
def _recommendation_metrics(model, train_loader, positives, k, threshold):
    """Validate recommendations against held-out likes, excluding training history."""
    history = defaultdict(set)
    saved_counts = getattr(train_loader.dataset, "cf_metadata", {}).get("popularity_counts")
    popularity, training_counts = Counter(saved_counts or {}), Counter()
    for users, items, _ in train_loader:
        if saved_counts is None:
            popularity.update(items.tolist())
        training_counts.update(users.tolist())
        for user, item in zip(users.tolist(), items.tolist()):
            history[user].add(item)

    trained_items = model.seen_items.tolist()
    warm_users = model.seen_users.tolist()
    popular_items = sorted((i for i, seen in enumerate(trained_items) if seen),
                           key=lambda i: (-popularity[i], i))
    totals = {name: defaultdict(Counter) for name in ("cf", "popularity")}
    counts, coverage = Counter(), defaultdict(Counter)
    discounts = [1 / math.log2(rank + 2) for rank in range(k)]

    def accumulate(rankings, relevant, eligible, groups):
        for group in groups:
            counts[group] += 1
            coverage[group].update(relevant_items=len(relevant),
                                   recommendable_relevant_items=len(eligible),
                                   recall_ceiling=min(k, len(eligible)) / len(relevant))
        for name, ranked in rankings.items():
            hits = [item in relevant for item in ranked[:k]]
            metrics = {
                f"ndcg@{k}": sum(hit * d for hit, d in zip(hits, discounts)) /
                              sum(discounts[:min(k, len(relevant))]),
                f"recall@{k}": sum(hits) / len(relevant),
                f"precision@{k}": sum(hits) / k,
                f"hit_rate@{k}": float(any(hits)),
            }
            for group in groups:
                totals[name][group].update(metrics)

    for user, items in positives.items():
        relevant = items - history[user]
        if not relevant:
            continue
        eligible = {item for item in relevant if trained_items[item]}
        ranked, _ = model.recommend_indices(user, k, history[user])
        popular = list(islice((item for item in popular_items if item not in history[user]), k))
        rankings = {"cf": ranked, "popularity": popular}
        count = training_counts[user]
        bucket = "0" if count == 0 else "1" if count == 1 else "2-4" if count < 5 else "5+"
        groups = ("all", "warm_users" if warm_users[user] else "cold_users", f"history_{bucket}")
        accumulate(rankings, relevant, eligible, groups)
        if warm_users[user] and eligible:
            accumulate(rankings, eligible, eligible, ("warm_users_warm_items",))

    def summary(name, group):
        count, covered = counts[group], coverage[group]
        relevant = covered["relevant_items"]
        return {
            "users": count,
            "metrics": {key: value / count for key, value in totals[name][group].items()} if count else None,
            "coverage": {
                "relevant_items": relevant,
                "recommendable_relevant_items": covered["recommendable_relevant_items"],
                "recommendable_relevant_fraction": covered["recommendable_relevant_items"] / relevant
                                                  if relevant else None,
                f"catalogue_recall_ceiling@{k}": covered["recall_ceiling"] / count if count else None,
            },
        }

    def model_summary(name):
        return {
            **summary(name, "all"),
            **{group: summary(name, group) for group in
               ("warm_users", "cold_users", "warm_users_warm_items")},
            "by_training_history": {bucket: summary(name, f"history_{bucket}")
                                    for bucket in ("0", "1", "2-4", "5+")},
        }

    return {"k": k, "relevance_threshold": threshold, **model_summary("cf"),
            "popularity": model_summary("popularity")}


@torch.no_grad()
def evaluate_metrics(model, data_loader, report_groups=False, train_loader=None,
                     ranking_k=10, relevance_threshold=4.0):
    """Evaluate raw ratings; warm means both user and item occurred in training.

    R2 is NaN for constant targets or fewer than two observations. Cold scores
    use the model's raw predictions, including embeddings unseen in training.
    Passing train_loader also adds recommendation metrics using only training
    history. Both rating and ranking validation run without gradients.
    """
    if train_loader is not None:
        if isinstance(ranking_k, bool) or not isinstance(ranking_k, int) or ranking_k < 1:
            raise ValueError("ranking_k must be a positive integer.")
        if not math.isfinite(relevance_threshold) or not 1 <= relevance_threshold <= 5:
            raise ValueError("relevance_threshold must be between 1 and 5.")
    device = next(model.parameters()).device
    baseline = model.global_mean.item()
    overall = RatingMetrics(baseline)
    warm, cold = RatingMetrics(baseline), RatingMetrics(baseline)
    positives = defaultdict(set)
    was_training = model.training
    model.eval()
    try:
        for user_idx, item_idx, rating in data_loader:
            user_idx, item_idx, rating = (tensor.to(device) for tensor in
                                          (user_idx, item_idx, rating))
            predictions = model(user_idx, item_idx)
            overall.update(predictions, rating)
            if report_groups:
                mask = model.seen_users[user_idx] & model.seen_items[item_idx]
                warm.update(predictions[mask], rating[mask])
                cold.update(predictions[~mask], rating[~mask])
            if train_loader is not None:
                for user, item, value in zip(user_idx.tolist(), item_idx.tolist(), rating.tolist()):
                    if value >= relevance_threshold:
                        positives[user].add(item)
        if not overall.count:
            raise ValueError("Cannot evaluate an empty dataset.")
        result = overall.result()
        if report_groups:
            result.update(warm=warm.result(), cold=cold.result())
        if train_loader is not None:
            result["recommendations"] = _recommendation_metrics(
                model, train_loader, positives, ranking_k, relevance_threshold)
        return result
    finally:
        model.train(was_training)


def evaluate_rmse(model, data_loader):
    """Return the validation metric used for checkpoint selection."""
    return evaluate_metrics(model, data_loader)["rmse"]


def train_model(train_loader, num_users, num_items, k_factor=32, epochs=15, lr=0.001,
                validation_loader=None, weight_decay=1e-5, seed=42, ranking_k=10,
                relevance_threshold=4.0, output=None, data_metadata=None):
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative.")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive.")
    if isinstance(ranking_k, bool) or not isinstance(ranking_k, int) or ranking_k < 1:
        raise ValueError("ranking_k must be a positive integer.")
    if not math.isfinite(relevance_threshold) or not 1 <= relevance_threshold <= 5:
        raise ValueError("relevance_threshold must be between 1 and 5.")
    torch.manual_seed(seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = MatrixFactorisationTrainer(
        num_users = num_users,
        num_items = num_items,
        k_factor = k_factor)
    # Read only the training partition; no validation/test statistics leak in.
    rating_sum = 0.0
    rating_count = 0
    for users, items, ratings in train_loader:
        rating_sum += ratings.double().sum().item()
        rating_count += ratings.numel()
        model.seen_users[users] = True
        model.seen_items[items] = True
    if not rating_count:
        raise ValueError("Cannot train on an empty dataset.")
    model.global_mean.fill_(rating_sum / rating_count)
    tqdm.write(f"Training mean rating: {model.global_mean.item():.4f}")
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    criterion = nn.MSELoss()
    best_rmse = float("inf")
    best_state = None
    model.training_metadata = {
        "model": "matrix_factorisation", "optimizer": "Adam", "loss": "MSELoss",
        "epochs": epochs, "k_factor": k_factor, "lr": lr, "weight_decay": weight_decay,
        "optimizer_betas": list(optimizer.defaults["betas"]), "optimizer_eps": optimizer.defaults["eps"],
        "seed": seed, "batch_size": train_loader.batch_size,
        "validation_batch_size": validation_loader.batch_size if validation_loader is not None else None,
        "num_users": num_users, "num_items": num_items,
        "device": str(device), "torch_version": str(torch.__version__),
        "ranking_k": ranking_k, "relevance_threshold": relevance_threshold,
        "selection_metric": "validation_rmse", "selection_mode": "min",
        "best_epoch": None, "best_validation_rmse": None, "history": [],
    }

    for epoch in range(epochs):
        total_loss = 0.0
        examples_seen = 0
        model.train()
        with tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", unit="batch") as progress:
            for user_idx, item_idx, rating in progress:
                user_idx = user_idx.to(device)
                item_idx = item_idx.to(device)
                rating = rating.to(device)

                optimizer.zero_grad()

                predicted = model(user_idx, item_idx)
                loss = criterion(predicted, rating)

                loss.backward()
                optimizer.step()

                batch_size = rating.numel()
                total_loss += loss.item() * batch_size
                examples_seen += batch_size
                progress.set_postfix(mse=f"{total_loss / examples_seen:.4f}")
                
        epoch_metrics = {"epoch": epoch + 1, "train_mse": total_loss / examples_seen}
        if validation_loader is not None:
            validation = evaluate_metrics(model, validation_loader, train_loader=train_loader,
                                          ranking_k=ranking_k, relevance_threshold=relevance_threshold)
            validation_rmse = validation["rmse"]
            if not math.isfinite(validation_rmse):
                raise ValueError("Validation RMSE is not finite.")
            ranking = validation["recommendations"]
            epoch_metrics.update(
                validation_rmse=validation_rmse,
                validation_recommendations=ranking)
            tqdm.write(f"Epoch {epoch + 1}/{epochs}: validation RMSE={validation_rmse:.4f}; "
                       f"recommendation metrics={ranking['metrics']} ({ranking['users']} users)")
        model.training_metadata["history"].append(epoch_metrics)
        if validation_loader is not None and validation_rmse < best_rmse:
            best_rmse = validation_rmse
            best_state = deepcopy(model.state_dict())
            model.training_metadata.update(best_epoch=epoch + 1, best_validation_rmse=best_rmse)
            if output is not None:
                save_model(model, Path(output), data_metadata)

    if best_state is not None:
        model.load_state_dict(best_state)
        tqdm.write(f"Restored best model: validation RMSE={best_rmse:.4f}")
    model.eval()
    if output is not None:
        save_model(model, Path(output), data_metadata)
    return model

def save_model(model, output: Path, data_metadata=None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    training = getattr(model, "training_metadata", {})
    checkpoint = model.state_dict() if data_metadata is None and not training else {
        "state_dict": model.state_dict(), "data": data_metadata, "training": training,
    }
    temporary = output / "matrix_factorization_model.pth.tmp"
    torch.save(checkpoint, temporary)
    json_temporary = output / "matrix_factorization_model.json.tmp"
    json_temporary.write_text(json.dumps({**training, "data": data_metadata}, indent=2,
                                         allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output / "matrix_factorization_model.pth")
    json_temporary.replace(output / "matrix_factorization_model.json")

def grid_search(train_loader, num_users, num_items, k_factors=(16, 32, 64), epochs=10,
                lr=(0.001, 0.003), validation_loader=None,
                output=PROJECT_ROOT / "artifacts/workspace/hyperparameter", seed=42,
                weight_decays=(0.0, 1e-4, 1e-3), ranking_k=10,
                relevance_threshold=4.0, data_metadata=None):
    """Save results; return the best (k, epochs, lr, weight_decay).

    results.json is a table of records ordered by ascending validation RMSE.
    Each run evaluates its best validation checkpoint, never the test set.
    """
    if validation_loader is None:
        raise ValueError("Grid search requires a validation loader.")
    k_factors, lr = tuple(k_factors), tuple(lr)
    weight_decays = tuple(weight_decays)
    if not k_factors or not lr or not weight_decays:
        raise ValueError("k_factors, lr and weight_decays must contain at least one value.")
    if epochs <= 0 or any(k <= 0 for k in k_factors):
        raise ValueError("epochs and k_factors must be positive.")
    if any(not math.isfinite(value) or value <= 0 for value in lr):
        raise ValueError("Learning rates must be finite and positive.")
    if any(not math.isfinite(value) or value < 0 for value in weight_decays):
        raise ValueError("Weight decays must be finite and nonnegative.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    best_rmse = float("inf")
    best_params = None

    for k_factor in k_factors:
        for lr_val, decay in product(lr, weight_decays):
            trained_model = train_model(train_loader, num_users, num_items, k_factor=k_factor,
                                        epochs=epochs, lr=lr_val, validation_loader=validation_loader,
                                        weight_decay=decay, seed=seed, ranking_k=ranking_k,
                                        relevance_threshold=relevance_threshold)
            metrics = evaluate_metrics(trained_model, validation_loader)
            validation_rmse = metrics["rmse"]
            if not math.isfinite(validation_rmse):
                raise ValueError("Validation RMSE is not finite.")
            results.append({
                "k_factor": k_factor, 
                "epochs": epochs, 
                "lr": lr_val,
                "weight_decay": decay,
                "seed": seed,
                "best_epoch": trained_model.training_metadata["best_epoch"],
                **{f"validation_{name}": value if math.isfinite(value) else None
                   for name, value in metrics.items()},
            })
            results.sort(key=lambda row: row["validation_rmse"])
            # Replace atomically so an interrupted write preserves the prior table.
            temporary = output / "results.json.tmp"
            temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")
            temporary.replace(output / "results.json")
            if validation_rmse < best_rmse:
                best_rmse = validation_rmse
                best_params = (k_factor, epochs, lr_val, decay)
                save_model(trained_model, output, data_metadata)
            del trained_model

    tqdm.write(f"Best parameters: {best_params}; validation RMSE={best_rmse:.4f}")
    tqdm.write(f"Results saved to {output / 'results.json'}")
    return best_params

def main() -> None:
    parser = ArgumentParser()
    parser.add_argument('--input_items', type=str, default=Default_items,
                        help='Path to the input items file')
    parser.add_argument('--input_users', type=str, default=Default_users,
                        help='Path to the input users file')
    parser.add_argument('--input_interactions', type=Path,
                        help='Prepared interactions.jsonl (defaults to the input items directory)')
    parser.add_argument('--grid_search', action='store_true',
                        help='Save a validation hyperparameter results table and exit')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / "artifacts/workspace/matrix_factorization")
    parser.add_argument('--split_path', type=Path,
                        help='Save partitions here (default: <output>/split.pt)')
    parser.add_argument('--prepare_split_only', action='store_true',
                        help='Save the split and exit without training')
    args = parser.parse_args()
    try:
        train_loader, validation_loader, test_loader, num_users, num_items = load_cf_data(
            input_items=args.input_items,
            input_users=args.input_users,
            input_interactions=args.input_interactions,
            train_ratio=TRAIN_RATIO,
            val_ratio=VAL_RATIO,
            batch_size=BATCH_SIZE,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Chronological split: {len(train_loader.dataset)} train, "
          f"{len(validation_loader.dataset)} validation, {len(test_loader.dataset)} test")
    split_path = args.split_path if args.split_path is not None else args.output / "split.pt"
    data_metadata = save_cf_split(
        (train_loader, validation_loader, test_loader, num_users, num_items), split_path,
        args.input_users, args.input_items, TRAIN_RATIO, VAL_RATIO)
    print(f"Saved split to {split_path}")
    if args.prepare_split_only:
        return

    # Only the training partition contributes to gradient updates.
    if args.grid_search:
        grid_search(train_loader, num_users, num_items, epochs=TRAINING_CONFIG["epochs"],
                    validation_loader=validation_loader, output=args.output,
                    seed=TRAINING_CONFIG["seed"], ranking_k=TRAINING_CONFIG["ranking_k"],
                    relevance_threshold=TRAINING_CONFIG["relevance_threshold"],
                    data_metadata=data_metadata, **GRID_SEARCH_CONFIG)
        return

    model = train_model(train_loader, num_users, num_items, validation_loader=validation_loader,
                        output=args.output, data_metadata=data_metadata, **TRAINING_CONFIG)
    test_metrics = evaluate_metrics(model, test_loader, report_groups=True)
    for label, metrics in (("All test interactions", test_metrics),
                           ("Warm: user and item seen in training", test_metrics["warm"]),
                           ("Cold: user or item unseen in training", test_metrics["cold"])):
        if not metrics["count"]:
            print(f"{label}: 0 ratings (metrics unavailable)")
            continue
        print(f"{label} ({metrics['count']} ratings): "
              f"RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, "
              f"MSE={metrics['mse']:.4f}, R2={metrics['r2']:.4f}\n"
              f"  Prediction mean={metrics['prediction_mean']:.4f}, "
              f"range=[{metrics['prediction_min']:.4f}, {metrics['prediction_max']:.4f}], "
              f"training-mean baseline RMSE={metrics['baseline_rmse']:.4f}")


if __name__ == "__main__":
    main()
