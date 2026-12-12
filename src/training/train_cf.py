"""CF sampling, retrieval training, and grid search."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable
from itertools import product
import math
import json
import shutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


from src.data.loader import (
    load_cf_data, save_cf_split, load_feature_data, file_sha256,
    Default_items, Default_users, PROJECT_ROOT,
)
from src.training.metrics import conventional as conventional_metrics
from src.training.metrics import retrieval_rerank as retrieval_rerank_metrics
from src.training.metrics.conventional import (
    BinaryInteractionMetrics, _recommendation_metrics, evaluate_test,
)
from src.training.models import matrix_factorisation, two_tower_nn, feature_two_tower_nn
from src.training.retrieval_batches import InteractionTrainingData, RetrievalTrainingData
# Keep existing imports working.
from src.training.models.matrix_factorisation import (
    BATCH_SIZE, TRAINING_CONFIG, GRID_SEARCH_CONFIG,
    BiasOnlyTrainer, MatrixFactorisationTrainer, embedding_probe, model_from_state,
)
from src.training.models.two_tower_nn import TwoTowerModel

# Shared splits; model settings live in each model module.
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
_DEFAULT = object()


def observed_items_by_user(*loaders):
    """Collect all purchases for negative exclusions."""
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
                                 popularity_ratio=0.5, *, grouped=False):
    """Sample mixed uniform/popularity negatives with replacement.

    Exclude purchases from all splits; use training counts for popularity.
    Fall back to uniform when eligible popularity is zero. Grouped mode
    returns one negative vector per positive; pairwise mode returns triples.
    """
    _validate_popularity_ratio(popularity_ratio)
    if pairwise and grouped:
        raise ValueError("pairwise and grouped sampling are mutually exclusive.")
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
        # Sample unobserved items without rejection loops.
        ranks = torch.randint(available, (total - popularity_count,), generator=generator)
        offsets = blocked - torch.arange(len(blocked))
        sampled = ranks + torch.searchsorted(offsets, ranks, right=True)
        if popularity_count:
            popular = torch.multinomial(weights, popularity_count, replacement=True, generator=generator)
            sampled = torch.cat((sampled, popular))
            # Shuffle before pairing with positives.
            sampled = sampled[torch.randperm(total, generator=generator)]
        negative_users.append(torch.full_like(sampled, user))
        negative_items.append(sampled)
        if pairwise:
            paired_positives.append(torch.tensor(positives_by_user[user], dtype=torch.long)
                                    .repeat_interleave(negative_ratio))
        elif grouped:
            paired_positives.append(torch.tensor(positives_by_user[user], dtype=torch.long))
    if grouped:
        dataset = TensorDataset(
            torch.cat(negative_users).reshape(-1, negative_ratio)[:, 0],
            torch.cat(paired_positives),
            torch.cat(negative_items).reshape(-1, negative_ratio),
        )
    elif pairwise:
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


def softmax_cross_entropy_loss(positive_scores, negative_scores):
    """Classify the positive against its sampled negatives using raw logits."""
    if (positive_scores.ndim != 1 or negative_scores.ndim != 2
            or positive_scores.shape[0] != negative_scores.shape[0]
            or not positive_scores.numel() or negative_scores.shape[1] < 1):
        raise ValueError("Expected positive scores [batch] and negative scores [batch, negatives].")
    logits = torch.cat((positive_scores.unsqueeze(1), negative_scores), dim=1)
    targets = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
    return nn.functional.cross_entropy(logits, targets)


def evaluate_metrics(model, data_loader, report_groups=False, train_loader=None, ranking_k=10):
    """Forward to the shared evaluator."""
    return conventional_metrics.evaluate_metrics(
        model, data_loader, report_groups=report_groups, train_loader=train_loader,
        ranking_k=ranking_k, recommendation_metrics=_recommendation_metrics)


def evaluate_without_embeddings(model, data_loader, report_groups=False, train_loader=None, ranking_k=10):
    """Forward to the MF comparison."""
    return conventional_metrics.evaluate_without_embeddings(
        model, data_loader, report_groups=report_groups, train_loader=train_loader,
        ranking_k=ranking_k, evaluator=evaluate_metrics)


@dataclass(frozen=True)
class ModelBackend:
    """Model hooks and settings for the shared training loop.

    Feature factories also receive the prepared item features.
    """

    create_model: Callable
    evaluate: Callable | None
    diagnostics: Callable
    training_config: dict
    grid_search_config: dict
    checkpoint_name: str
    display_name: str
    batch_size: int | None = None
    compare: Callable | None = None
    comparison_name: str = "without_embeddings"
    uses_k_factor: bool = True
    uses_history: bool = False


MODEL_BACKENDS = {
    "matrix_factorisation": ModelBackend(
        create_model=MatrixFactorisationTrainer,
        evaluate=lambda *args, **kwargs: evaluate_metrics(*args, **kwargs),
        diagnostics=lambda model: embedding_probe(model),
        training_config=matrix_factorisation.TRAINING_CONFIG,
        grid_search_config=matrix_factorisation.GRID_SEARCH_CONFIG,
        checkpoint_name=MatrixFactorisationTrainer.checkpoint_name,
        display_name="MF (matrix factorisation)",
        compare=lambda *args, **kwargs: evaluate_without_embeddings(*args, **kwargs),
    ),
    "bias_only": ModelBackend(
        create_model=lambda num_users, num_items, k_factor, global_mean: BiasOnlyTrainer(
            num_users, num_items, global_mean),
        evaluate=lambda *args, **kwargs: evaluate_metrics(*args, **kwargs),
        diagnostics=lambda model: embedding_probe(model),
        training_config=matrix_factorisation.BIAS_ONLY_TRAINING_CONFIG,
        grid_search_config=matrix_factorisation.BIAS_ONLY_GRID_SEARCH_CONFIG,
        checkpoint_name=BiasOnlyTrainer.checkpoint_name,
        display_name="Bias only",
        uses_k_factor=False,
    ),
    "two_tower_nn": ModelBackend(
        create_model=lambda num_users, num_items, k_factor, global_mean: TwoTowerModel(
            num_users, num_items, k_factor, global_mean=global_mean),
        evaluate=lambda *args, **kwargs: evaluate_metrics(*args, **kwargs),
        diagnostics=two_tower_nn.embedding_probe,
        training_config=two_tower_nn.TRAINING_CONFIG,
        grid_search_config=two_tower_nn.GRID_SEARCH_CONFIG,
        checkpoint_name=TwoTowerModel.checkpoint_name,
        display_name="NN (two-tower)",
        batch_size=two_tower_nn.BATCH_SIZE,
    ),
    "feature_two_tower": ModelBackend(
        create_model=lambda num_users, num_items, k_factor, global_mean, **options:
            feature_two_tower_nn.FeatureTwoTowerModel(
                num_users, num_items, k_factor=k_factor, global_mean=global_mean, **options),
        evaluate=None,
        diagnostics=two_tower_nn.embedding_probe,
        training_config=feature_two_tower_nn.TRAINING_CONFIG,
        grid_search_config={},
        checkpoint_name=feature_two_tower_nn.FeatureTwoTowerModel.checkpoint_name,
        display_name="V3 (feature-aware two-tower)",
        batch_size=feature_two_tower_nn.BATCH_SIZE,
        uses_history=True,
    ),
}


MODEL_ALIASES = {"mf": "matrix_factorisation", "nn": "two_tower_nn",
                 "feature_nn": "feature_two_tower", "v3": "feature_two_tower"}


def create_training_model(backend, num_users, num_items, k_factor, global_mean, retrieval_data=None):
    options = {}
    if backend.uses_history:
        if retrieval_data is None:
            raise ValueError("The feature-aware model requires prepared feature data.")
        data = retrieval_data.feature_data
        config = backend.training_config
        options = {
            "hidden_dim": config["hidden_dim"], "category_dim": config["category_dim"],
            "id_dropout": config["id_dropout"], "item_text_features": data.item_text_features,
            "item_categories": data.item_categories, "item_category_mask": data.item_category_mask,
            "num_categories": data.manifest["category_vocabulary_size"],
            "trained_user_mask": data.trained_user_mask, "trained_item_mask": data.trained_item_mask,
        }
    return backend.create_model(num_users, num_items, k_factor, global_mean, **options)


def evaluate_training_validation(model, backend, validation_loader, train_loader, ranking_k,
                                 retrieval_evaluation=None):
    if retrieval_evaluation is None:
        return backend.evaluate(model, validation_loader, train_loader=train_loader, ranking_k=ranking_k)
    policies = ("trained_items", "catalogue") if backend.uses_history else ("trained_items",)
    reports = retrieval_rerank_metrics.evaluate_retrieval(
        model, retrieval_evaluation, use_history=backend.uses_history, k=ranking_k, policies=policies)
    return {"recommendations": reports["trained_items"], "candidate_policies": reports}


def train_model(train_loader, num_users, num_items, k_factor=None, epochs=None, lr=None,
                validation_loader=None, weight_decay=None, seed=None, ranking_k=None,
                negative_ratio=None, output=None, data_metadata=None, test_loader=None,
                model_type="matrix_factorisation", popularity_ratio=_DEFAULT, retrieval_data=None):
    """Train one model through its batch handler and validation protocol."""
    model_type = MODEL_ALIASES.get(model_type, model_type)
    if model_type not in MODEL_BACKENDS:
        raise ValueError(f"model_type must be one of: {', '.join(MODEL_BACKENDS)}.")
    backend = MODEL_BACKENDS[model_type]
    if retrieval_data is not None and model_type not in ("two_tower_nn", "feature_two_tower"):
        raise ValueError("Prepared feature batches support NN and feature-aware NN training.")
    config = backend.training_config
    k_factor = config["k_factor"] if k_factor is None else k_factor
    epochs = config["epochs"] if epochs is None else epochs
    lr = config["lr"] if lr is None else lr
    weight_decay = config["weight_decay"] if weight_decay is None else weight_decay
    seed = config["seed"] if seed is None else seed
    ranking_k = config["ranking_k"] if ranking_k is None else ranking_k
    negative_ratio = config["negative_ratio"] if negative_ratio is None else negative_ratio
    popularity_ratio = config["popularity_ratio"] if popularity_ratio is _DEFAULT else popularity_ratio
    _validate_popularity_ratio(popularity_ratio)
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
    # Shared user offsets cancel in the candidate softmax.
    model = create_training_model(backend, num_users, num_items, k_factor,
                                  -math.log(negative_ratio), retrieval_data)
    # Held-out purchases only exclude negatives.
    if retrieval_data is None:
        observed = observed_items_by_user(train_loader, validation_loader, test_loader)
        training_data = InteractionTrainingData(train_loader, num_items, observed, sample_negative_interactions)
    else:
        training_data = retrieval_data
    retrieval_validation = None
    if retrieval_data is not None and validation_loader is not None:
        retrieval_validation = retrieval_rerank_metrics.RetrievalEvaluation(
            validation_loader.dataset.tensors, retrieval_data.history, num_items)
    generator = torch.Generator().manual_seed(seed)
    if retrieval_data is not None:
        data = retrieval_data.feature_data
        positive_count = len(retrieval_data.queries["user_indices"])
        model.seen_users.copy_(data.trained_user_mask)
        model.seen_items.copy_(data.trained_item_mask)
    else:
        positive_count = 0
        for users, items, labels in train_loader:
            positive_count += labels.numel()
            model.seen_users[users] = True
            model.seen_items[items] = True
    if not positive_count:
        raise ValueError("Cannot train on an empty dataset.")
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )
    best_recall = float("-inf")
    best_state = None
    model.training_metadata = {
        "model": model_type, "optimizer": "Adam", "loss": "softmax_cross_entropy",
        "loss_formula": "mean(logsumexp([positive_score, negative_scores...]) - positive_score)",
        "loss_scope": "sampled_candidates", "candidates_per_positive": negative_ratio + 1,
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
        "epochs": epochs, "k_factor": k_factor if backend.uses_k_factor else None,
        "lr": lr, "weight_decay": weight_decay,
        "optimizer_betas": list(optimizer.defaults["betas"]), "optimizer_eps": optimizer.defaults["eps"],
        "seed": seed, "batch_size": train_loader.batch_size,
        "validation_batch_size": validation_loader.batch_size if validation_loader is not None else None,
        "num_users": num_users, "num_items": num_items,
        "device": str(device), "torch_version": str(torch.__version__),
        "ranking_k": ranking_k,
        "selection_metric": f"validation_recall@{ranking_k}", "selection_mode": "max",
        "best_epoch": None, "best_validation_recall": None, "history": [],
    }
    model.training_metadata["initial_embeddings"] = backend.diagnostics(model)
    if retrieval_data is not None:
        model.training_metadata.update(
            training_partition="retrieval_train", ranking_history="retrieval_train+reranker_train",
            selection_candidate_policy="trained_items", training_examples=positive_count,
            negative_exclusion_partitions=list(retrieval_data.feature_data.loaders),
            negative_sampling_popularity_source="retrieval_train",
            evaluation_diagnostic="ranking_only",
            trained_items=int(model.seen_items.sum()), trained_users=int(model.seen_users.sum()))
    if backend.uses_history:
        for name in ("hidden_dim", "category_dim", "id_dropout"):
            model.training_metadata[name] = config[name]

    tqdm.write(f"Training model: {backend.display_name} on {device}")
    tqdm.write(str(model.training_metadata["initial_embeddings"]))

    for epoch in range(epochs):
        total_loss = 0.0
        examples_seen = 0
        model.train()
        epoch_loader = training_data.sample_epoch(negative_ratio, popularity_ratio, generator)
        with tqdm(epoch_loader, desc=f"{backend.display_name} epoch {epoch + 1}/{epochs}", unit="batch") as progress:
            for batch in progress:
                optimizer.zero_grad()
                positive_scores, negative_scores = training_data.score_batch(
                    model, batch, device, use_history=backend.uses_history)
                loss = softmax_cross_entropy_loss(positive_scores, negative_scores)
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite training loss in {model_type}, epoch {epoch + 1}.")
                loss.backward()
                optimizer.step()

                batch_size = positive_scores.numel()
                total_loss += loss.item() * batch_size
                examples_seen += batch_size
                progress.set_postfix(ce=f"{total_loss / examples_seen:.4f}")
                
        epoch_metrics = {"epoch": epoch + 1, "train_cross_entropy_loss": total_loss / examples_seen,
                         "training_examples": examples_seen,
                         "training_candidates": examples_seen * (negative_ratio + 1),
                         "positive_examples": positive_count, "negative_examples": positive_count * negative_ratio}

        probe = backend.diagnostics(model)
        epoch_metrics.update(probe)

        if validation_loader is not None:
            validation = evaluate_training_validation(
                model, backend, validation_loader, train_loader, ranking_k, retrieval_validation)
            ranking = validation["recommendations"]
            if not ranking["users"]:
                raise ValueError("Validation has no unseen observed purchases for checkpoint selection.")
            validation_recall = ranking["metrics"][f"recall@{ranking_k}"]
            if not math.isfinite(validation_recall):
                raise ValueError("Validation recall is not finite.")
            epoch_metrics.update(validation_recall=validation_recall,
                                 validation_ndcg=ranking["metrics"][f"ndcg@{ranking_k}"],
                                 validation_recommendations=ranking)
            if "bce" in validation:
                epoch_metrics["validation_bce"] = validation["bce"]
            if "candidate_policies" in validation:
                epoch_metrics["validation"] = validation["candidate_policies"]
            if backend.compare is not None:
                comparison = backend.compare(
                    model, validation_loader, train_loader=train_loader, ranking_k=ranking_k)
                epoch_metrics[f"validation_{backend.comparison_name}"] = comparison
            tqdm.write(f"{model_type} epoch {epoch + 1}/{epochs}: validation Recall@{ranking_k}={validation_recall:.4f}; "
                       f"CF metrics={ranking['metrics']} ({ranking['users']} users)")
            if backend.compare is not None:
                label = backend.comparison_name.replace("_", " ")
                tqdm.write(f"  Validation {label}: BCE={comparison['bce']:.4f}; "
                           f"metrics={comparison['recommendations']['metrics']}")
            if "popularity" in ranking:
                popularity = ranking["popularity"]
                tqdm.write(f"  Validation popularity baseline: {popularity['metrics']} "
                           f"({popularity['users']} users)")
            if backend.uses_history:
                catalogue = validation["candidate_policies"]["catalogue"]["metrics"]
                tqdm.write(f"  Full catalogue validation: {catalogue}")
        model.training_metadata["history"].append(epoch_metrics)
        if validation_loader is not None and validation_recall > best_recall:
            best_recall = validation_recall
            best_state = deepcopy(model.state_dict())
            model.training_metadata.update(best_epoch=epoch + 1, best_validation_recall=best_recall)
            if retrieval_data is not None:
                model.validation_results = validation["candidate_policies"]
            if output is not None:
                save_model(model, Path(output), data_metadata)

    if best_state is not None:
        model.load_state_dict(best_state)
        tqdm.write(f"Restored best {model_type}: validation Recall@{ranking_k}={best_recall:.4f}")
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

def grid_search(train_loader, num_users, num_items, k_factors=None, epochs=None,
                lr=None, validation_loader=None,
                output=PROJECT_ROOT / "artifacts/workspace/hyperparameter", seed=None,
                weight_decays=None, ranking_k=None,
                negative_ratio=None, data_metadata=None, test_loader=None, popularity_ratio=_DEFAULT,
                model_type="matrix_factorisation"):
    """Save results by validation recall; return (k, epochs, lr, weight_decay).

    Test purchases only exclude negatives.
    """
    model_type = MODEL_ALIASES.get(model_type, model_type)
    if model_type not in MODEL_BACKENDS:
        raise ValueError(f"model_type must be one of: {', '.join(MODEL_BACKENDS)}.")
    backend = MODEL_BACKENDS[model_type]
    config = backend.training_config
    grid_config = backend.grid_search_config
    k_factors = grid_config["k_factors"] if k_factors is None else k_factors
    epochs = config["epochs"] if epochs is None else epochs
    lr = grid_config["lr"] if lr is None else lr
    weight_decays = grid_config["weight_decays"] if weight_decays is None else weight_decays
    seed = config["seed"] if seed is None else seed
    ranking_k = config["ranking_k"] if ranking_k is None else ranking_k
    negative_ratio = config["negative_ratio"] if negative_ratio is None else negative_ratio
    popularity_ratio = config["popularity_ratio"] if popularity_ratio is _DEFAULT else popularity_ratio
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
    best_recall = float("-inf")
    best_params = None

    for k_factor in k_factors:
        for lr_val, decay in product(lr, weight_decays):
            trained_model = train_model(train_loader, num_users, num_items, k_factor=k_factor,
                                        epochs=epochs, lr=lr_val, validation_loader=validation_loader,
                                        weight_decay=decay, seed=seed, ranking_k=ranking_k,
                                        negative_ratio=negative_ratio, test_loader=test_loader,
                                        popularity_ratio=popularity_ratio, model_type=model_type)
            metrics = backend.evaluate(trained_model, validation_loader, train_loader=train_loader,
                                       ranking_k=ranking_k)
            ranking = metrics.pop("recommendations")["metrics"]
            validation_recall = ranking[f"recall@{ranking_k}"]
            if not math.isfinite(validation_recall):
                raise ValueError("Validation recall is not finite.")
            results.append({
                "k_factor": k_factor, 
                "epochs": epochs, 
                "lr": lr_val,
                "weight_decay": decay,
                "seed": seed,
                "popularity_ratio": popularity_ratio,
                "best_epoch": trained_model.training_metadata["best_epoch"],
                "validation_recall": validation_recall,
                "validation_ndcg": ranking[f"ndcg@{ranking_k}"],
                **{f"validation_{name}": value if math.isfinite(value) else None
                   for name, value in metrics.items()},
            })
            results.sort(key=lambda row: row["validation_recall"], reverse=True)
            # Replace atomically to preserve earlier results.
            temporary = output / "results.json.tmp"
            temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")
            temporary.replace(output / "results.json")
            if validation_recall > best_recall:
                best_recall = validation_recall
                best_params = (k_factor, epochs, lr_val, decay)
                save_model(trained_model, output, data_metadata)
            del trained_model

    tqdm.write(f"Best parameters: {best_params}; validation Recall@{ranking_k}={best_recall:.4f}")
    tqdm.write(f"Results saved to {output / 'results.json'}")
    return best_params

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_feature_experiment(feature_dir, output, models=("feature_nn",)):
    """Use the shared trainer on frozen features and optional matched NN runs."""
    training_fields = ("epochs", "k_factor", "lr", "weight_decay", "seed", "ranking_k",
                       "negative_ratio", "popularity_ratio")
    first_backend = MODEL_BACKENDS[MODEL_ALIASES.get(models[0], models[0])]
    first_config = first_backend.training_config
    for name in models:
        backend = MODEL_BACKENDS[MODEL_ALIASES.get(name, name)]
        if backend.batch_size != first_backend.batch_size:
            raise ValueError("Matched runs must use the same batch size.")
        for field in training_fields:
            if backend.training_config[field] != first_config[field]:
                raise ValueError(f"Matched runs must use the same {field}.")
    torch.set_num_threads(1)
    data = load_feature_data(feature_dir, batch_size=first_backend.batch_size, seed=first_config["seed"])
    training_data = RetrievalTrainingData(data, sample_negative_interactions)
    test = retrieval_rerank_metrics.RetrievalEvaluation(
        data.loaders["test"].dataset.tensors, training_data.history, data.manifest["num_items"])
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(PROJECT_ROOT / "src", output / "source/src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    metadata = {"feature_directory": str(feature_dir.resolve()), "feature_files": {},
                "feature_manifest": data.manifest}
    for path in sorted(feature_dir.iterdir()):
        if path.is_file():
            metadata["feature_files"][path.name] = file_sha256(path)
    write_json(output / "data.json", metadata)
    report = {
        "status": "running", "selection_candidate_policy": "trained_items", "ranking_k": first_config["ranking_k"],
        "comparison_policy": "Same retrieval window, negatives, seed, epochs, batch size, exclusions, and trained candidate catalogue.",
        "feature_manifest": data.manifest, "models": {},
    }
    for name in models:
        model_type = MODEL_ALIASES.get(name, name)
        backend = MODEL_BACKENDS[model_type]
        config = {}
        for field in training_fields:
            config[field] = backend.training_config[field]
        model_output = output / name
        model = train_model(
            training_data.positive_loader, data.manifest["num_users"], data.manifest["num_items"],
            validation_loader=data.loaders["validation"], test_loader=data.loaders["test"],
            output=model_output, data_metadata=metadata, model_type=model_type,
            retrieval_data=training_data, **config)
        policies = ("trained_items", "catalogue") if backend.uses_history else ("trained_items",)
        test_results = retrieval_rerank_metrics.evaluate_retrieval(
            model, test, use_history=backend.uses_history, k=config["ranking_k"], policies=policies)
        config["batch_size"] = backend.batch_size
        if backend.uses_history:
            for field in ("hidden_dim", "category_dim", "id_dropout"):
                config[field] = backend.training_config[field]
        write_json(model_output / "training_config.json", config)
        write_json(model_output / "validation_results.json", model.validation_results)
        write_json(model_output / "test_results.json", test_results)
        report["models"][name] = {
            "config": config, "best_epoch": model.training_metadata["best_epoch"],
            "checkpoint": str((model_output / f"{model.checkpoint_name}.pth").resolve()),
            "validation": model.validation_results, "test": test_results,
            "history": model.training_metadata["history"],
        }
        write_json(output / "comparison.json", report)
    report["status"] = "complete"
    write_json(output / "comparison.json", report)
    print(f"Saved experiment results to {output / 'comparison.json'}")
    return report


def main() -> None:
    parser = ArgumentParser(description="Train MF, ID-only NN, or feature-aware NN.")
    parser.add_argument('--model', '--model_type', type=str.lower, default='mf',
                        choices=('mf', 'nn', 'feature_nn', 'v3', 'matrix_factorisation',
                                 'two_tower_nn', 'feature_two_tower'),
                        help='Train MF (default), ID-only NN, or feature-aware NN (v3)')
    parser.add_argument('--feature-dir', '--feature_dir', type=Path,
                        help='Prepared feature bundle; required for v3, optional for a matched NN run')
    parser.add_argument('--compare-nn', action='store_true',
                        help='Train v3 and a matched ID-only NN on the same feature bundle')
    parser.add_argument('--input_items', type=str, default=Default_items,
                        help='Path to the input items file')
    parser.add_argument('--input_users', type=str, default=Default_users,
                        help='Path to the input users file')
    parser.add_argument('--input_interactions', type=Path,
                        help='Prepared interactions.jsonl (defaults to the input items directory)')
    parser.add_argument('--grid_search', action='store_true',
                        help='Select hyperparameters on validation, then evaluate the best checkpoint on test')
    parser.add_argument('--output', type=Path,
                        help='Output directory (defaults to a separate directory for each model)')
    parser.add_argument('--split_path', type=Path,
                        help='Save partitions here (default: <output>/split.pt)')
    parser.add_argument('--prepare_split_only', action='store_true',
                        help='Save the split and exit without training')
    args = parser.parse_args()
    model_type = MODEL_ALIASES.get(args.model, args.model)
    backend = MODEL_BACKENDS[model_type]
    config = backend.training_config
    if backend.uses_history and args.feature_dir is None:
        parser.error('--model feature_nn requires --feature-dir with a prepared feature bundle')
    if args.compare_nn and not backend.uses_history:
        parser.error('--compare-nn requires --model feature_nn (or v3)')
    if args.feature_dir is not None:
        if model_type not in ('two_tower_nn', 'feature_two_tower'):
            parser.error('--feature-dir supports --model nn or feature_nn')
        if args.grid_search or args.prepare_split_only or args.split_path is not None:
            parser.error('Feature bundles already contain frozen splits; split preparation and grid search are unsupported')
        if (args.input_interactions is not None or Path(args.input_items) != Default_items
                or Path(args.input_users) != Default_users):
            parser.error('--feature-dir uses bundled inputs; remove --input_items, --input_users, and --input_interactions overrides')
        output = args.output or PROJECT_ROOT / "artifacts/workspace/v3/experiments" / model_type
        if args.compare_nn:
            models = ('nn', 'feature_nn')
        elif backend.uses_history:
            models = ('feature_nn',)
        else:
            models = ('nn',)
        try:
            run_feature_experiment(args.feature_dir, output, models)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if args.output is None:
        args.output = PROJECT_ROOT / "artifacts/workspace" / backend.checkpoint_name.removesuffix("_model")
    try:
        train_loader, validation_loader, test_loader, num_users, num_items = load_cf_data(
            input_items=args.input_items,
            input_users=args.input_users,
            input_interactions=args.input_interactions,
            train_ratio=TRAIN_RATIO,
            val_ratio=VAL_RATIO,
            batch_size=backend.batch_size if backend.batch_size is not None else BATCH_SIZE,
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

    # Train on the training split only.
    if args.grid_search:
        grid_search(train_loader, num_users, num_items, epochs=config["epochs"],
                    validation_loader=validation_loader, output=args.output,
                    seed=config["seed"], ranking_k=config["ranking_k"],
                    negative_ratio=config["negative_ratio"], test_loader=test_loader,
                    popularity_ratio=config["popularity_ratio"], model_type=model_type,
                    data_metadata=data_metadata, **backend.grid_search_config)
    else:
        train_model(train_loader, num_users, num_items, validation_loader=validation_loader,
                    output=args.output, data_metadata=data_metadata, test_loader=test_loader,
                    model_type=model_type, **config)

    evaluate_test(args.output / f"{backend.checkpoint_name}.pth", train_loader, test_loader,
                  args.output / "test_results.json", ranking_k=config["ranking_k"])


if __name__ == "__main__":
    main()
