from argparse import ArgumentParser
from pathlib import Path
from copy import deepcopy
import math
import torch
import torch.nn as nn
from tqdm.auto import tqdm


from src.data.loader import load_cf_data, Default_items, Default_users


class MatrixFactorisationTrainer(nn.Module):
    def __init__(self, num_users, num_items, k_factor=32):
        super().__init__()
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
        return (interaction +
                self.user_bias(user_indices).squeeze(-1) +
                self.item_bias(item_indices).squeeze(-1)
        )  # Dot product

@torch.no_grad()
def evaluate_metrics(model, data_loader):
    """Compute rating prediction metrics, weighted by interaction count.

    R-squared is undefined (NaN) for constant targets or fewer than two ratings.
    Predictions are evaluated as returned by the model, without clipping.
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    target_sum = 0.0
    target_squared_sum = 0.0
    count = 0
    try:
        for user_idx, item_idx, rating in data_loader:
            user_idx = user_idx.to(device)
            item_idx = item_idx.to(device)
            rating = rating.to(device)
            predictions = model(user_idx, item_idx)

            targets = rating.double()
            errors = predictions.double() - targets
            squared_error += errors.square().sum().item()
            absolute_error += errors.abs().sum().item()
            target_sum += targets.sum().item()
            target_squared_sum += targets.square().sum().item()
            count += rating.numel()
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    mse = squared_error / count
    total_variation = target_squared_sum - target_sum ** 2 / count
    return {
        "rmse": math.sqrt(mse),
        "mae": absolute_error / count,
        "mse": mse,
        "r2": 1 - squared_error / total_variation
        if count >= 2 and total_variation > 0 else float("nan"),
        "count": count,
    }


def evaluate_rmse(model, data_loader):
    """Return the validation metric used for checkpoint selection."""
    return evaluate_metrics(model, data_loader)["rmse"]


def train_model(train_loader, num_users, num_items, k_factor=32, epochs=20, lr=0.001,
                validation_loader=None):
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = MatrixFactorisationTrainer(
        num_users = num_users,
        num_items = num_items,
        k_factor = k_factor)
    model.to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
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

def save_model(model, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output/"matrix_factorization_model.pth")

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

    # Only the training partition contributes to gradient updates.
    model = train_model(train_loader, num_users, num_items, k_factor=32,
                        validation_loader=validation_loader)
    save_model(model, Path("artifacts/matrix_factorization"))
    test_metrics = evaluate_metrics(model, test_loader)
    print(f"Test metrics ({test_metrics['count']} ratings): "
          f"RMSE={test_metrics['rmse']:.4f}, MAE={test_metrics['mae']:.4f}, "
          f"MSE={test_metrics['mse']:.4f}, R²={test_metrics['r2']:.4f}")
    

if __name__ == "__main__":
    main()
