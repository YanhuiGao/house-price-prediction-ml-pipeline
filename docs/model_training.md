# Comparing candidates without looking ahead

[Input pipelines](../src/model_pipelines.py) · [Validation code](../src/validate_models.py) · [Selection rules](../src/select_model.py)

Split the cleaned rows with seed 1234, first reserving 30%, then dividing that reserve in half. The 1,304 development rows supply all training folds. The 279 validation rows check the decision. The 280 test rows measure the selected model and two constant predictors.

## Two questions

Five shuffled groups measure performance on similar historical sales. In each outer training group, five inner folds can choose settings. Outer errors measure how that choice generalizes. The fixed recipe provides a reference for each family.

For a later market, sort by sale year. The first three historical blocks across 2001–06 provide early tuning data. At each cutoff the search can see only completed blocks. The expanding training sample then predicts the next window.

| Forecast window | Earlier training sales | Evaluated sales | Forest MAE |
|---|---:|---:|---:|
| 2007–09 | 585 | 238 | $78,289 |
| 2010–12 | 823 | 269 | $67,901 |
| 2013–16 | 1,092 | 212 | $65,655 |

Weight each window MAE by its evaluated count and divide the sum by 719. The result is $70,677. Shuffled folds include earlier properties as evaluation cases, so a difference between these two errors can also reflect sample composition.

## Fit and save

We score 15 configurations on 36 splits. These comprise ordinary least squares, four settings each for the tree, forest and neural network, and two constant baselines. The [settings](../reports/study.json) fix the search space. Within each fit, the encoder learns the categories available in training. The linear and neural models standardize inputs. The neural model also scales price and reverses that transform at prediction time.

Rank by pooled forward MAE, then five-fold MAE. The [policy scores](../reports/policies.csv) include the searches even when the fixed recipe wins. Selecting a policy on these windows gives an optimistic estimate of its future performance. Reserve separate sales for evaluation.

The forest uses 200 trees, depth at most 20, at least 20 examples per leaf and all features available for each split. Joblib saves the fitted encoder and estimator together. The application uses the [packaged pipeline](../models/listing_forest.joblib). Reproduction writes to a separate output directory.
