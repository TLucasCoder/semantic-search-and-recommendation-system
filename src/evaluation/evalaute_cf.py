"""Evaluate a saved MF or NN checkpoint on its recorded test split."""

import argparse
import json
from pathlib import Path

from src.training.metrics.conventional import evaluate_metrics, evaluate_recommendations as evaluate
from src.training.metrics.common import ranking_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "artifacts/workspace/matrix_factorization_min15/matrix_factorization_model.pth"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/workspace/evaluation/cf_results.json"


def saving_result(result, indent=2, output_path=None):
    output_path = Path(output_path) if output_path is not None else DEFAULT_OUTPUT
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=indent, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=indent))
    print(f"Saved evaluation results to {output_path}.")


def evaluate_checkpoint(checkpoint, output_path=None, *, input_users=None, input_items=None,
                        split_path=None, batch_size=1024, k=15):
    """Display and save test loss and rankings for the selected checkpoint.

    Use its verified observed-only split. BCE covers observed test purchases;
    ranking excludes both training and validation history. Call after training
    or grid search has finished selecting the best validation checkpoint.
    """
    from src.data.loader import load_cf_split
    from src.model.cf_inference import CFRecommender

    checkpoint = Path(checkpoint)
    recommender = CFRecommender(checkpoint, input_users, input_items)
    metadata = recommender.data_metadata
    if metadata is None:
        raise ValueError("This checkpoint has no saved split identity; its original split cannot be verified.")
    split_path = Path(split_path if split_path is not None else metadata["split_path"])
    train, validation, test, num_users, num_items = load_cf_split(
        split_path, batch_size, expected_sha256=metadata["split_sha256"])
    if (len(recommender.users), len(recommender.items)) != (num_users, num_items):
        raise ValueError("Dataset mappings do not match the checkpoint.")
    result = evaluate_metrics(recommender.model, test, report_groups=True)
    result.update(evaluate(recommender, train, validation, test, k))
    result.update(bce_scope="observed_test_purchases", checkpoint=str(checkpoint.resolve()),
                  split_path=str(split_path.resolve()))
    saving_result(result, output_path=output_path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input_items", type=Path, help="Override items mapping; fingerprint must match")
    parser.add_argument("--input_users", type=Path, help="Override users mapping; fingerprint must match")
    parser.add_argument("--split_path", type=Path, help="Override saved split; fingerprint must match")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        evaluate_checkpoint(args.checkpoint, args.output, input_users=args.input_users,
                            input_items=args.input_items, split_path=args.split_path,
                            batch_size=args.batch_size, k=args.k)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
