from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from copy import deepcopy
from itertools import islice, product
import math
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


from src.data.loader import load_cf_data, save_cf_split, Default_items, Default_users, PROJECT_ROOT


# Edit these settings before running: python -m src.training.train_cf
TRAINING_CONFIG = {
    "epochs": 10,
    "k_factor": 32,
    "lr": 0.001,
    "weight_decay": 1e-6,
    "seed": 42,
    "ranking_k": 15,
    "negative_ratio": 4,
    "popularity_ratio": 0.2,  # 0 = uniform, 1 = popularity, values between mix both.
}
BATCH_SIZE = 1024
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1

GRID_SEARCH_CONFIG = {
    "k_factors": (16, 32, 64),
    "lr": (0.001, 0.003),
    "weight_decays": (0.0, 1e-6, 1e-5),
}


def observed_items_by_user(*loaders):
    """Collect purchases for exclusion only, including held-out observations."""
    observed = defaultdict(set)
    for loader in loaders:
        if loader is None:
            continue
        for users, items, labels in loader:
            if not torch.all(labels == 1):
                raise ValueError("Observed loaders must contain only positive implicit labels (1).")
            for user, item in zip(users.tolist(), items.tolist()):
                observed[user].add(item)
    return observed


def _validate_popularity_ratio(popularity_ratio):
    if (isinstance(popularity_ratio, bool) or not isinstance(popularity_ratio, (int, float))
            or not math.isfinite(popularity_ratio) or not 0 <= popularity_ratio <= 1):
        raise ValueError("popularity_ratio must be a finite number between 0 and 1.")


def sample_negative_interactions(train_loader, num_items, observed_items=None,
                                 negative_ratio=4, generator=None, pairwise=False,
                                 popularity_ratio=0.5):
    """Mix popularity-weighted and uniform negatives using popularity_ratio.

    Sample with replacement, per user, to guarantee the requested ratio even
    for dense histories. Pass all split observations to avoid false negatives.
    Popularity is the item frequency in training positives only. Round the
    popularity draw count randomly to preserve the requested fraction in
    expectation. A ratio of 0 is uniform; 1 is popularity only. Fall back to uniform
    when all unobserved items have zero training popularity.
    The source loader and its tensors are never modified.
    With pairwise=True, return (user, positive_item, negative_item) triples,
    pairing every observed record with exactly negative_ratio sampled items.
    """
    _validate_popularity_ratio(popularity_ratio)
    if isinstance(negative_ratio, bool) or not isinstance(negative_ratio, int) or negative_ratio < 1:
        raise ValueError("negative_ratio must be a positive integer.")
    if isinstance(num_items, bool) or not isinstance(num_items, int) or num_items < 1:
        raise ValueError("num_items must be a positive integer.")
    if isinstance(train_loader.dataset, TensorDataset):
        users, items, labels = (tensor.cpu() for tensor in train_loader.dataset.tensors)
    else:
        batches = list(train_loader)
        if not batches:
            raise ValueError("Cannot sample an empty training dataset.")
        users, items, labels = (torch.cat(columns).cpu() for columns in zip(*batches))
    if not len(users):
        raise ValueError("Cannot sample an empty training dataset.")
    if not torch.all(labels == 1):
        raise ValueError("Training observations must have implicit labels of 1.")
    if torch.any((items < 0) | (items >= num_items)):
        raise ValueError("Observed item index is outside the catalogue.")
    popularity = torch.bincount(items, minlength=num_items).to(torch.float32)
    observed = defaultdict(set)
    positives_by_user = defaultdict(list)
    for user, item in zip(users.tolist(), items.tolist()):
        observed[user].add(item)
        positives_by_user[user].append(item)
    for user, excluded in (observed_items or {}).items():
        observed[user].update(excluded)
    negative_users, negative_items, paired_positives = [], [], []
    for user, count in sorted(Counter(users.tolist()).items()):
        blocked = torch.tensor(sorted(observed[user]), dtype=torch.long)
        if blocked.numel() and (blocked[0] < 0 or blocked[-1] >= num_items):
            raise ValueError("Observed item index is outside the catalogue.")
        available = num_items - len(blocked)
        if not available:
            raise ValueError(f"User {user} has no unobserved items; cannot sample negatives at the requested ratio.")
        total = count * negative_ratio
        expected_popularity_count = total * popularity_ratio
        popularity_count = math.floor(expected_popularity_count)
        remainder = expected_popularity_count - popularity_count
        if remainder:
            popularity_count += int(torch.rand((), generator=generator).item() < remainder)
        if popularity_count:
            weights = popularity.clone()
            weights[blocked] = 0
            if not weights.any():
                popularity_count = 0
        # Preserve uniform complement sampling without rejection loops, even
        # for dense histories. Both components exclude all known purchases.
        ranks = torch.randint(available, (total - popularity_count,), generator=generator)
        offsets = blocked - torch.arange(len(blocked))
        sampled = ranks + torch.searchsorted(offsets, ranks, right=True)
        if popularity_count:
            popular = torch.multinomial(weights, popularity_count, replacement=True, generator=generator)
            sampled = torch.cat((sampled, popular))
            # Mix the components before pairing negatives with positive records.
            sampled = sampled[torch.randperm(total, generator=generator)]
        negative_users.append(torch.full_like(sampled, user))
        negative_items.append(sampled)
        if pairwise:
            paired_positives.append(torch.tensor(positives_by_user[user], dtype=torch.long)
                                    .repeat_interleave(negative_ratio))
    if pairwise:
        dataset = TensorDataset(torch.cat(negative_users), torch.cat(paired_positives), torch.cat(negative_items))
    else:
        dataset = TensorDataset(
            torch.cat((users, *negative_users)), torch.cat((items, *negative_items)),
            torch.cat((torch.ones(len(users)), torch.zeros(len(users) * negative_ratio))),
        )
    return DataLoader(dataset, batch_size=train_loader.batch_size, shuffle=True, generator=generator)


def bpr_loss(positive_scores, negative_scores):
    """Mean -log(sigmoid(positive - negative)), using stable softplus."""
    return nn.functional.softplus(negative_scores - positive_scores).mean()


class BiasOnlyTrainer(nn.Module):
    """Global log-odds offset plus user/item biases, without latent factors."""

    model_type = "bias_only"
    checkpoint_name = "bias_only_model"

    def __init__(self, num_users, num_items, global_mean=0.0):
        super().__init__()
        self.register_buffer("global_mean", torch.tensor(float(global_mean)))
        self.register_buffer("seen_users", torch.zeros(num_users, dtype=torch.bool))
        self.register_buffer("seen_items", torch.zeros(num_items, dtype=torch.bool))
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.num_items = num_items
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_indices, item_indices):
        return (self.global_mean + self.user_bias(user_indices).squeeze(-1)
                + self.item_bias(item_indices).squeeze(-1))

    def _item_scores(self, user_index):
        scores = self.item_bias.weight[:, 0] + self.global_mean
        if user_index is not None and self.seen_users[user_index].item():
            scores = scores + self.user_bias.weight[user_index, 0]
        return scores

    @torch.inference_mode()
    def recommend_indices(self, user_index, k=10, exclude_items=()):
        """Rank items with positive training observations; mask prior history."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer.")
        scores = self._item_scores(user_index)
        eligible = self.seen_items.clone()
        eligible[list(exclude_items)] = False
        indices = torch.where(eligible & torch.isfinite(scores))[0]
        order = torch.argsort(scores[indices], descending=True, stable=True)[:k]
        ranked = indices[order]
        return ranked.tolist(), scores[ranked].tolist()


class MatrixFactorisationTrainer(BiasOnlyTrainer):
    """Add a user/item embedding dot product to the bias-only score.

    global_mean retains its checkpoint key but stores a log-odds offset.
    Seen masks represent observed training purchases, never sampled negatives.
    """

    model_type = "matrix_factorisation"
    checkpoint_name = "matrix_factorization_model"

    def __init__(self, num_users, num_items, k_factor=32, global_mean=0.0):
        super().__init__(num_users, num_items, global_mean)
        self.user_embedding = nn.Embedding(num_users, k_factor)
        self.item_embedding = nn.Embedding(num_items, k_factor)
        self.k = k_factor
        self.use_embeddings = True
        nn.init.normal_(self.user_embedding.weight, std=0.06)
        nn.init.normal_(self.item_embedding.weight, std=0.06)

    def forward(self, user_indices, item_indices):
        if not self.use_embeddings:
            return super().forward(user_indices, item_indices)
        interaction = (self.user_embedding(user_indices) * self.item_embedding(item_indices)).sum(dim=1)
        return super().forward(user_indices, item_indices) + interaction

    def _item_scores(self, user_index):
        scores = super()._item_scores(user_index)
        if self.use_embeddings and user_index is not None and self.seen_users[user_index].item():
            scores = scores + self.item_embedding.weight @ self.user_embedding.weight[user_index]
        return scores


def model_from_state(state):
    """Restore either model while preserving compatibility with existing MF weights."""
    num_users = state["user_bias.weight"].shape[0]
    num_items = state["item_bias.weight"].shape[0]
    if "user_embedding.weight" in state:
        model = MatrixFactorisationTrainer(num_users, num_items, state["user_embedding.weight"].shape[1])
    else:
        model = BiasOnlyTrainer(num_users, num_items)
    model.load_state_dict(state)
    return model


class BinaryInteractionMetrics:
    """Accumulate unweighted binary loss and probability diagnostics."""

    def __init__(self):
        self.count = 0
        self.loss = self.squared_error = self.probability_sum = 0.0

    def update(self, logits, targets):
        if not torch.all((targets == 0) | (targets == 1)):
            raise ValueError("Interaction labels must be binary (0 or 1).")
        self.count += targets.numel()
        self.loss += nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="sum").item()
        probabilities = logits.sigmoid()
        self.squared_error += (probabilities - targets).square().sum().item()
        self.probability_sum += probabilities.sum().item()

    def result(self):
        if not self.count:
            return {"count": 0}
        return {"count": self.count, "bce": self.loss / self.count,
                "brier_score": self.squared_error / self.count,
                "prediction_mean": self.probability_sum / self.count}


@torch.no_grad()
def _recommendation_metrics(model, train_loader, positives, k):
    """Validate recommendations against held-out purchases, excluding training history."""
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

    return {"k": k, "interaction_type": "implicit", **model_summary("cf"),
            "popularity": model_summary("popularity")}


@torch.no_grad()
def evaluate_metrics(model, data_loader, report_groups=False, train_loader=None, ranking_k=10):
    """Evaluate binary labels and optionally full-catalogue purchase rankings.

    Saved validation/test splits contain positives only, so their BCE describes
    observed purchases only. Checkpoint selection uses ranking NDCG instead.
    """
    if isinstance(ranking_k, bool) or not isinstance(ranking_k, int) or ranking_k < 1:
        raise ValueError("ranking_k must be a positive integer.")
    device = next(model.parameters()).device
    overall, warm, cold = (BinaryInteractionMetrics() for _ in range(3))
    positives = defaultdict(set)
    was_training = model.training
    model.eval()
    try:
        for user_idx, item_idx, labels in data_loader:
            user_idx, item_idx, labels = (tensor.to(device) for tensor in (user_idx, item_idx, labels))
            predictions = model(user_idx, item_idx)
            overall.update(predictions, labels)
            if report_groups:
                mask = model.seen_users[user_idx] & model.seen_items[item_idx]
                warm.update(predictions[mask], labels[mask])
                cold.update(predictions[~mask], labels[~mask])
            if train_loader is not None:
                for user, item, value in zip(user_idx.tolist(), item_idx.tolist(), labels.tolist()):
                    if value == 1:
                        positives[user].add(item)
        if not overall.count:
            raise ValueError("Cannot evaluate an empty dataset.")
        result = overall.result()
        if report_groups:
            result.update(warm=warm.result(), cold=cold.result())
        if train_loader is not None:
            result["recommendations"] = _recommendation_metrics(model, train_loader, positives, ranking_k)
        return result
    finally:
        model.train(was_training)


def evaluate_without_embeddings(model, data_loader, report_groups=False, train_loader=None, ranking_k=10):
    """Evaluate the same learned MF biases with the latent dot product disabled.

    Restore the embedding flag even if evaluation fails. No weights, gradients,
    or optimizer state are changed by this comparison.
    """
    previous = model.use_embeddings
    model.use_embeddings = False
    try:
        return evaluate_metrics(model, data_loader, report_groups=report_groups,
                                train_loader=train_loader, ranking_k=ranking_k)
    finally:
        model.use_embeddings = previous


@torch.no_grad()
def embedding_probe(model):
    """Report shared bias diagnostics, plus latent norms for MF models only."""
    diagnostics = {"item_bias_std": model.item_bias.weight.std(unbiased=False).item()}
    if not isinstance(model, MatrixFactorisationTrainer):
        return diagnostics

    u_emb = model.user_embedding.weight
    i_emb = model.item_embedding.weight

    diagnostics.update({
        "user_norm": u_emb.norm(dim=1).mean().item(),
        "item_norm": i_emb.norm(dim=1).mean().item(),
        "warm_user_norm": u_emb[model.seen_users]
            .norm(dim=1).mean().item() if model.seen_users.any().item() else None,
        "warm_item_norm": i_emb[model.seen_items]
            .norm(dim=1).mean().item() if model.seen_items.any().item() else None,
    })
    return diagnostics

def evaluate_test(checkpoint, train_loader, test_loader, output_path, ranking_k=15):
    """Evaluate the selected checkpoint with the same method as validation.

    Keep ranking diagnostics under recommendations, including coverage and
    warm/cold groups. As in validation, exclude only observed training history.
    """
    checkpoint, output_path = Path(checkpoint), Path(output_path)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = model_from_state(saved["state_dict"])
    result = evaluate_metrics(model, test_loader, report_groups=True,
                              train_loader=train_loader, ranking_k=ranking_k)
    result.update(bce_scope="observed_test_purchases", ranking_history="train",
                  training_loss=saved.get("training", {}).get("loss"),
                  checkpoint=str(checkpoint.resolve()))
    if saved.get("data") is not None:
        result["split_path"] = saved["data"]["split_path"]
    result["without_embeddings"] = evaluate_without_embeddings(
        model, test_loader, report_groups=True, train_loader=train_loader, ranking_k=ranking_k)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2, allow_nan=False)
    output_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"Saved test results to {output_path}.")
    return result


def train_model(train_loader, num_users, num_items, k_factor=32, epochs=15, lr=0.001,
                validation_loader=None, weight_decay=1e-5, seed=42, ranking_k=10,
                negative_ratio=4, output=None, data_metadata=None, test_loader=None,
                model_type="matrix_factorisation", popularity_ratio=0.5):
    _validate_popularity_ratio(popularity_ratio)
    if model_type not in ("matrix_factorisation", "bias_only"):
        raise ValueError("model_type must be matrix_factorisation or bias_only.")
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative.")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive.")
    if isinstance(ranking_k, bool) or not isinstance(ranking_k, int) or ranking_k < 1:
        raise ValueError("ranking_k must be a positive integer.")
    if isinstance(negative_ratio, bool) or not isinstance(negative_ratio, int) or negative_ratio < 1:
        raise ValueError("negative_ratio must be a positive integer.")
    torch.manual_seed(seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = (BiasOnlyTrainer(num_users, num_items) if model_type == "bias_only"
             else MatrixFactorisationTrainer(num_users, num_items, k_factor))
    # Held-out pairs are used only to exclude known purchases from negatives.
    observed = observed_items_by_user(train_loader, validation_loader, test_loader)
    generator = torch.Generator().manual_seed(seed)
    positive_count = 0
    for users, items, labels in train_loader:
        positive_count += labels.numel()
        model.seen_users[users] = True
        model.seen_items[items] = True
    if not positive_count:
        raise ValueError("Cannot train on an empty dataset.")
    # Preserve the existing offset; it cancels in same-user BPR score differences.
    model.global_mean.fill_(-math.log(negative_ratio))
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    best_ndcg = float("-inf")
    best_state = None
    model.training_metadata = {
        "model": model_type, "optimizer": "Adam", "loss": "BPR",
        "loss_formula": "mean(softplus(negative_score - positive_score))",
        "evaluation_diagnostic": "observed_positive_BCE",
        "interaction_type": "implicit", "negative_ratio": negative_ratio,
        "negative_sampling": ("uniform_with_replacement" if popularity_ratio == 0 else
                              "popularity_with_replacement" if popularity_ratio == 1 else
                              "hybrid_with_replacement"),
        "popularity_ratio": popularity_ratio,
        "negative_sampling_popularity_fraction": popularity_ratio,
        "negative_sampling_popularity_source": "training_positive_counts",
        "resample_every_epoch": True,
        "negative_exclusion_partitions": ["train"] + (["validation"] if validation_loader is not None else [])
                                         + (["test"] if test_loader is not None else []),
        "epochs": epochs, "k_factor": k_factor if model_type == "matrix_factorisation" else None,
        "lr": lr, "weight_decay": weight_decay,
        "optimizer_betas": list(optimizer.defaults["betas"]), "optimizer_eps": optimizer.defaults["eps"],
        "seed": seed, "batch_size": train_loader.batch_size,
        "validation_batch_size": validation_loader.batch_size if validation_loader is not None else None,
        "num_users": num_users, "num_items": num_items,
        "device": str(device), "torch_version": str(torch.__version__),
        "ranking_k": ranking_k,
        "selection_metric": f"validation_ndcg@{ranking_k}", "selection_mode": "max",
        "best_epoch": None, "best_validation_ndcg": None, "history": [],
    }
    model.training_metadata["initial_embeddings"] = embedding_probe(model)

    tqdm.write(str(model.training_metadata["initial_embeddings"]))

    for epoch in range(epochs):
        total_loss = 0.0
        examples_seen = 0
        model.train()
        epoch_loader = sample_negative_interactions(
            train_loader, num_items, observed, negative_ratio, generator, pairwise=True,
            popularity_ratio=popularity_ratio)
        with tqdm(epoch_loader, desc=f"{model_type} epoch {epoch + 1}/{epochs}", unit="batch") as progress:
            for user_idx, positive_idx, negative_idx in progress:
                user_idx = user_idx.to(device)
                positive_idx = positive_idx.to(device)
                negative_idx = negative_idx.to(device)

                optimizer.zero_grad()

                positive_scores = model(user_idx, positive_idx)
                negative_scores = model(user_idx, negative_idx)
                loss = bpr_loss(positive_scores, negative_scores)

                loss.backward()
                optimizer.step()

                batch_size = user_idx.numel()
                total_loss += loss.item() * batch_size
                examples_seen += batch_size
                progress.set_postfix(bpr=f"{total_loss / examples_seen:.4f}")
                
        epoch_metrics = {"epoch": epoch + 1, "train_bpr_loss": total_loss / examples_seen,
                         "training_pairs": examples_seen,
                         "positive_examples": positive_count, "negative_examples": positive_count * negative_ratio}

        probe = embedding_probe(model)
        epoch_metrics.update(probe)

        if validation_loader is not None:
            validation = evaluate_metrics(model, validation_loader, train_loader=train_loader,
                                          ranking_k=ranking_k)
            ranking = validation["recommendations"]
            if not ranking["users"]:
                raise ValueError("Validation has no unseen observed purchases for checkpoint selection.")
            validation_ndcg = ranking["metrics"][f"ndcg@{ranking_k}"]
            if not math.isfinite(validation_ndcg):
                raise ValueError("Validation NDCG is not finite.")
            epoch_metrics.update(validation_bce=validation["bce"], validation_ndcg=validation_ndcg,
                                 validation_recommendations=ranking)
            if model_type == "matrix_factorisation":
                without_embeddings = evaluate_without_embeddings(
                    model, validation_loader, train_loader=train_loader, ranking_k=ranking_k)
                epoch_metrics["validation_without_embeddings"] = without_embeddings
            tqdm.write(f"{model_type} epoch {epoch + 1}/{epochs}: validation NDCG@{ranking_k}={validation_ndcg:.4f}; "
                       f"CF metrics={ranking['metrics']} ({ranking['users']} users)")
            if model_type == "matrix_factorisation":
                tqdm.write(f"  Validation without embeddings: BCE={without_embeddings['bce']:.4f}; "
                           f"metrics={without_embeddings['recommendations']['metrics']}")
            popularity = ranking["popularity"]
            tqdm.write(f"  Validation popularity baseline: {popularity['metrics']} "
                       f"({popularity['users']} users)")
        model.training_metadata["history"].append(epoch_metrics)
        if validation_loader is not None and validation_ndcg > best_ndcg:
            best_ndcg = validation_ndcg
            best_state = deepcopy(model.state_dict())
            model.training_metadata.update(best_epoch=epoch + 1, best_validation_ndcg=best_ndcg)
            if output is not None:
                save_model(model, Path(output), data_metadata)

    if best_state is not None:
        model.load_state_dict(best_state)
        tqdm.write(f"Restored best {model_type}: validation NDCG@{ranking_k}={best_ndcg:.4f}")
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
    name = model.checkpoint_name
    temporary = output / f"{name}.pth.tmp"
    torch.save(checkpoint, temporary)
    json_temporary = output / f"{name}.json.tmp"
    json_temporary.write_text(json.dumps({**training, "data": data_metadata}, indent=2,
                                         allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output / f"{name}.pth")
    json_temporary.replace(output / f"{name}.json")

def grid_search(train_loader, num_users, num_items, k_factors=(16, 32, 64), epochs=10,
                lr=(0.001, 0.003), validation_loader=None,
                output=PROJECT_ROOT / "artifacts/workspace/hyperparameter", seed=42,
                weight_decays=(0.0, 1e-4, 1e-3), ranking_k=10,
                negative_ratio=4, data_metadata=None, test_loader=None, popularity_ratio=0.5):
    """Save results; return the best (k, epochs, lr, weight_decay).

    results.json is a table of records ordered by descending validation NDCG.
    Test observations are used only as negative exclusions, never for metrics.
    """
    _validate_popularity_ratio(popularity_ratio)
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
    best_ndcg = float("-inf")
    best_params = None

    for k_factor in k_factors:
        for lr_val, decay in product(lr, weight_decays):
            trained_model = train_model(train_loader, num_users, num_items, k_factor=k_factor,
                                        epochs=epochs, lr=lr_val, validation_loader=validation_loader,
                                        weight_decay=decay, seed=seed, ranking_k=ranking_k,
                                        negative_ratio=negative_ratio, test_loader=test_loader,
                                        popularity_ratio=popularity_ratio)
            metrics = evaluate_metrics(trained_model, validation_loader, train_loader=train_loader,
                                       ranking_k=ranking_k)
            validation_ndcg = metrics.pop("recommendations")["metrics"][f"ndcg@{ranking_k}"]
            results.append({
                "k_factor": k_factor, 
                "epochs": epochs, 
                "lr": lr_val,
                "weight_decay": decay,
                "seed": seed,
                "popularity_ratio": popularity_ratio,
                "best_epoch": trained_model.training_metadata["best_epoch"],
                "validation_ndcg": validation_ndcg,
                **{f"validation_{name}": value if math.isfinite(value) else None
                   for name, value in metrics.items()},
            })
            results.sort(key=lambda row: row["validation_ndcg"], reverse=True)
            # Replace atomically so an interrupted write preserves the prior table.
            temporary = output / "results.json.tmp"
            temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")
            temporary.replace(output / "results.json")
            if validation_ndcg > best_ndcg:
                best_ndcg = validation_ndcg
                best_params = (k_factor, epochs, lr_val, decay)
                save_model(trained_model, output, data_metadata)
            del trained_model

    tqdm.write(f"Best parameters: {best_params}; validation NDCG={best_ndcg:.4f}")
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
                        help='Select hyperparameters on validation, then evaluate the best checkpoint on test')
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
                    negative_ratio=TRAINING_CONFIG["negative_ratio"], test_loader=test_loader,
                    popularity_ratio=TRAINING_CONFIG["popularity_ratio"],
                    data_metadata=data_metadata, **GRID_SEARCH_CONFIG)
    else:
        train_model(train_loader, num_users, num_items, validation_loader=validation_loader,
                    output=args.output, data_metadata=data_metadata, test_loader=test_loader, **TRAINING_CONFIG)

    evaluate_test(args.output / "matrix_factorization_model.pth", train_loader, test_loader,
                  args.output / "test_results.json", ranking_k=TRAINING_CONFIG["ranking_k"])


if __name__ == "__main__":
    main()
