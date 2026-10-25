from collections import defaultdict, Counter
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import json
import torch
import torch.nn as nn
import joblib


from src.data.loader import data_loader, PROJECT_ROOT, Default_metadata, Default_items, Default_users


def split_interactions(interactions, train_ratio=0.8, val_ratio=0.1):
    """Split globally by time, keeping equal timestamps in the same partition.

    The test fraction is the remainder. Sparse users/items may appear only in
    held-out data; evaluate those separately from warm-start CF predictions.
    """
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1
            and train_ratio + val_ratio < 1):
        raise ValueError("Ratios must be positive and sum to less than 1.")
    
    ordered = sorted(interactions, key=lambda row: row["timestamp"])
    train_end = int(len(ordered) * train_ratio)
    val_end = int(len(ordered) * (train_ratio + val_ratio))

    # Move boundaries forward so one timestamp cannot leak across splits.
    def boundary(index):
        while 0 < index < len(ordered) and ordered[index - 1]["timestamp"] == ordered[index]["timestamp"]:
            index += 1
        return index

    train_end, val_end = boundary(train_end), boundary(val_end)
    train, validation, test = ordered[:train_end], ordered[train_end:val_end], ordered[val_end:]
    if not train or not validation or not test:
        raise ValueError("Not enough distinct timestamps/data for three nonempty splits.")
    return train, validation, test


def interaction_examples(rows):
    """Convert prepared interaction records into the trainer's labeled tuples."""
    return [(row["user_index"], row["item_index"], row["rating"]) for row in rows]


class MatrixFactorisationTrainer(nn.Module):
    def __init__(self, num_user, num_items, k=32):
        super().__init__()
        self.user_embedding = nn.Embedding(num_user, k)
        self.item_embedding = nn.Embedding(num_items, k)
        self.num_items = num_items
        self.k = k
    def forward(self, user_indices, item_indices):
        user_vec = self.user_embedding(user_indices)
        item_vec = self.item_embedding(item_indices)
        return (user_vec * item_vec).sum(dim=1)  # Dot product

def train_model(train_loader, num_user, num_items, k=32, epochs=20, lr=0.001):
    model = MatrixFactorisationTrainer(num_user, num_items, k)
    optimizer = torch.optim.SGD(
        model.parameters(), 
        lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        for user_idx, item_idx, rating in train_loader:
            user_idx = torch.tensor([user_idx])
            item_idx = torch.tensor([item_idx])
            rating = torch.tensor([rating], dtype=torch.float32)

            optimizer.zero_grad()
            predicted = model.forward(user_idx, item_idx)
            loss = criterion(predicted, rating)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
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
    args = parser.parse_args()
    input_items_path = Path(args.input_items)
    
    if not input_items_path.exists():
        print(f"Error: The specified input items file does not exist: {input_items_path}")
        return
    
    interactions_path = args.input_interactions or input_items_path.with_name("interactions.jsonl")
    def read_rows(path):
        with Path(path).open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]

    try:
        interactions = read_rows(interactions_path)
        train, validation, test = split_interactions(interactions, args.train_ratio, args.val_ratio)
        users = read_rows(args.input_users)
        items = read_rows(input_items_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    train_loader = interaction_examples(train)
    validation_loader = interaction_examples(validation)
    test_loader = interaction_examples(test)
    print(f"Chronological split: {len(train_loader)} train, "
          f"{len(validation_loader)} validation, {len(test_loader)} test")
    # Only the training partition contributes to gradient updates.
    train_model(train_loader, max(row["user_index"] for row in users) + 1,
                max(row["item_index"] for row in items) + 1)
    
if __name__ == "__main__":
    main()
