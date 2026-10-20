from collections import defaultdict, Counter
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import json
import torch
import torch.nn as nn


from src.data.loader import data_loader, PROJECT_ROOT, Default_metadata, Default_items, Default_users

class MatrixFactorisationTrainer:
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

def main() -> None:
    parser = ArgumentParser()
    parser.add_argument('--input_items', type=str, default=Default_items,  
                        required=True, help='Path to the input items file')
    parser.add_argument('--input_users', type=str, default=Default_users,
                        required=True, help='Path to the input users file')
    args = parser.parse_args()
    input_items_path = Path(args.input_items)
    
    if not input_items_path.exists():
        print(f"Error: The specified input items file does not exist: {input_items_path}")
        return
    
    data = data_loader(input_items_path)

    print(f"Loaded {len(data)} items from {input_items_path}")
    train_model(data, )
    
if __name__ == "__main__":
    main()