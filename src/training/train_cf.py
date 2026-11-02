from argparse import ArgumentParser
from pathlib import Path
from copy import deepcopy
from itertools import product
import math
import json
import torch
import torch.nn as nn
from tqdm.auto import tqdm


from src.data.loader import load_cf_data, save_cf_split, Default_items, Default_users, PROJECT_ROOT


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
def evaluate_metrics(model, data_loader, report_groups=False):
    """Evaluate raw ratings; warm means both user and item occurred in training.

    R2 is NaN for constant targets or fewer than two observations. Cold scores
    use the model's raw predictions, including embeddings unseen in training.
    """
    device = next(model.parameters()).device
    baseline = model.global_mean.item()
    overall = RatingMetrics(baseline)
    warm, cold = RatingMetrics(baseline), RatingMetrics(baseline)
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
    finally:
        model.train(was_training)
    if not overall.count:
        raise ValueError("Cannot evaluate an empty dataset.")
    result = overall.result()
    if report_groups:
        result.update(warm=warm.result(), cold=cold.result())
    return result


def evaluate_rmse(model, data_loader):
    """Return the validation metric used for checkpoint selection."""
    return evaluate_metrics(model, data_loader)["rmse"]


def train_model(train_loader, num_users, num_items, k_factor=32, epochs=10, lr=0.001,
                validation_loader=None, weight_decay=1e-4):
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative.")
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
                
        if validation_loader is not None:
            validation_rmse = evaluate_rmse(model, validation_loader)
            if not math.isfinite(validation_rmse):
                raise ValueError("Validation RMSE is not finite.")
            tqdm.write(f"Epoch {epoch + 1}/{epochs}: validation RMSE={validation_rmse:.4f}")
            if validation_rmse < best_rmse:
                best_rmse = validation_rmse
                best_state = deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
        tqdm.write(f"Restored best model: validation RMSE={best_rmse:.4f}")
    model.eval()
    return model

def save_model(model, output: Path, data_metadata=None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = model.state_dict() if data_metadata is None else {
        "state_dict": model.state_dict(), "data": data_metadata,
    }
    torch.save(checkpoint, output/"matrix_factorization_model.pth")

def grid_search(train_loader, num_users, num_items, k_factors=(16, 32, 64), epochs=10,
                lr=(0.001, 0.003), validation_loader=None,
                output=PROJECT_ROOT / "data/MF/hyperparameter", seed=42,
                weight_decays=(0.0, 1e-4, 1e-3)):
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
            # Reset initialization and default DataLoader shuffle randomness.
            torch.manual_seed(seed)
            trained_model = train_model(train_loader, num_users, num_items, k_factor=k_factor,
                                        epochs=epochs, lr=lr_val, validation_loader=validation_loader,
                                        weight_decay=decay)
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
    parser.add_argument('--train_ratio', type=float, default=0.8)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--batch_size', type=int, default=1024,
                        help='Number of interactions per training/evaluation batch')
    parser.add_argument('--grid_search', action='store_true',
                        help='Save a validation hyperparameter results table and exit')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / "artifacts/matrix_factorization")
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
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            batch_size=args.batch_size,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Chronological split: {len(train_loader.dataset)} train, "
          f"{len(validation_loader.dataset)} validation, {len(test_loader.dataset)} test")
    split_path = args.split_path if args.split_path is not None else args.output / "split.pt"
    data_metadata = save_cf_split(
        (train_loader, validation_loader, test_loader, num_users, num_items), split_path,
        args.input_users, args.input_items, args.train_ratio, args.val_ratio)
    print(f"Saved split to {split_path}")
    if args.prepare_split_only:
        return

    # Only the training partition contributes to gradient updates.
    if args.grid_search:
        grid_search(train_loader, num_users, num_items, epochs=args.epochs,
                    validation_loader=validation_loader)
        return

    model = train_model(train_loader, num_users, num_items, k_factor=32,
                        epochs=args.epochs, validation_loader=validation_loader)

    
    save_model(model, args.output, data_metadata)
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
