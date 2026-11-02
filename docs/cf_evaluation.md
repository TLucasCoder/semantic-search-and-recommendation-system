# CF ranking evaluation

Training saves `split.pt` beside the checkpoint. It contains the train,
validation and test tensors. The checkpoint records the split fingerprint,
mapping paths and fingerprints, dimensions, and split ratios. Evaluation loads
these saved partitions directly; it never reads or splits raw interactions.

```powershell
python -m src.training.train_cf --output artifacts/matrix_factorization_verified
python -m src.evaluation.evalaute_cf --checkpoint artifacts/matrix_factorization_verified/matrix_factorization_model.pth --relevance-thresholds 3 4 5 --output artifacts/evaluation/cf_diagnostics.json
```

Pass the training input paths if using a dataset other than the loader defaults.
Edit `TRAINING_CONFIG`, `BATCH_SIZE`, `TRAIN_RATIO`, and `VAL_RATIO` near the top
of `train_cf.py` to change hyperparameters. `GRID_SEARCH_CONFIG` defines the
search candidates. Training hyperparameters are no longer command-line flags.
`--split_path` selects where training saves the split. Add
`--prepare_split_only` to save it without training or creating a checkpoint.
Training creates the split once per run; subsequent evaluations reuse it.

Each epoch evaluates validation rating RMSE and recommendation metrics
(NDCG, recall, precision and hit rate), including popularity and history groups.
Training uses its own `@torch.no_grad()` `evaluate_metrics()` and local ranking
metric calculations in `train_cf.py`. It does not call the offline evaluator.
The previous model mode is restored after validation, including on failure.
Calls without `train_loader` retain the original rating-only behaviour.
Recommendation targets are validation ratings; only training history is excluded.
The test partition is never used for epoch or hyperparameter selection.

The **lowest validation RMSE** selects the checkpoint. Ranking metrics are
diagnostics and do not override RMSE selection. A better checkpoint is saved
immediately, and its weights are restored at the end of training.

`matrix_factorization_model.json` is saved alongside the model. It records
requested `epochs`, selected `best_epoch`, `best_validation_rmse`, learning rate
(`lr`), weight decay, factors, batch sizes, seed, Adam settings, ranking cutoff,
relevance threshold, environment, data identity and per-epoch metric history.
The final history includes epochs after the selected checkpoint. Grid search
saves its overall best model and matching JSON, plus the results table.

```powershell
python -m src.training.train_cf
```

Evaluation verifies both mapping fingerprints and the saved split fingerprint.
`--input_users`, `--input_items` and `--split_path` can override recorded paths
when files move, provided their contents match. Changing evaluation batch size
with `--batch_size` does not change partition membership.

Legacy checkpoints still load for inference, but verified evaluation rejects
them because they do not record their original data identity. Creating a split
today cannot prove that an older checkpoint trained on it. Use a new output
directory when creating a new verified run to preserve the earlier checkpoint.

For a checkpoint created with the default training output path:

```powershell
python -m src.evaluation.evalaute_cf --relevance-thresholds 3 4 5 --output artifacts/evaluation/cf_diagnostics.json
```

The default remains a single threshold of 4. `--relevance-threshold 3.5` selects
one different threshold. `--output` lets you preserve previous reports.
Multiple thresholds reuse each user's ranked list; CF is called once per user
with any qualifying target, rather than once per threshold.

## What relevance means

The relevance threshold applies to the **user's actual held-out rating**,
not the predicted score or the product's average rating. At threshold 4,
ratings 4 and 5 are equally relevant; lower ratings are not positive targets.
This asks whether the system discovers products the user would rate at least 4.
It does not establish that everyone dislikes a rating of 3.

Compare 3, 4 and 5 as different definitions of a successful recommendation.
Each threshold can include different users, because a user needs at least one
qualifying target to enter its macro-average. Check `users`, history groups and
rating histograms alongside scores. Do not pick a definition just because it
produces the largest test score.

Threshold 1 counts every reviewed product, including 1-star reviews. That
measures retrieval of future reviewed products, rather than retrieval of liked
products. Binary threshold metrics discard differences between ratings above
the threshold. A graded NDCG would require an explicit rating-to-gain definition;
this evaluator keeps the existing binary metric for comparability.

## Why previously reviewed products are excluded

The loader splits **interaction records**, not the catalogue that CF scores.
For a user with training review A and test review B, A still exists in the
scored catalogue. Excluding A keeps the recommendation list focused on new
products and leaves B eligible as a test target. A can still be recommended
to other users who have not reviewed it.

Exclusions use that user's training and validation history, including low-rated
products. Validation reviews precede the test period, even though this checkpoint
was fitted only on training reviews. Test reviews are never used as exclusions.
Repeated purchases would be a different task requiring a separate protocol;
the prepared dataset already deduplicates user/product pairs.

## Reading the report

`thresholds` contains one report per cutoff. Each report compares CF and the
training-count popularity baseline using identical candidates and cohorts.

- Top-level metrics: all users with a relevant unseen test product. Relevant
  products absent from checkpoint training remain in denominators as misses.
- `warm_users` / `cold_users`: whether the user occurred in checkpoint training,
  regardless of their test products. A validation-only user is still cold.
- `warm_users_warm_items`: warm users with at least one relevant trained product,
  scored against only their relevant trained products. Recommendation lists
  stay the same. This is an additional diagnostic with a different cohort and
  denominator, not a replacement for full results.
- `by_training_history`: evaluated users grouped into 0, 1, 2–4 and 5+ training
  interactions. Validation interactions do not increase these counts.
- `coverage.recommendable_relevant_fraction`: the fraction of relevant target
  products seen in checkpoint training, pooled across users. It measures
  catalogue eligibility, not whether a ranker actually recommends the products.
- `coverage.catalogue_recall_ceiling@K`: mean best possible recall given eligible
  targets and K slots. This accounts for cold products and users with more than
  K relevant targets. It is an upper bound from catalogue eligibility.
- `diagnostics`: all test users and rating records, training-history counts,
  and overlaps with prior history, including users omitted by a threshold.

Precision always divides by K, including when fewer candidates are returned.
Users without qualifying targets are omitted from that cutoff; empty cohorts
report `users: 0` and `metrics: null` rather than misleading zero averages.
