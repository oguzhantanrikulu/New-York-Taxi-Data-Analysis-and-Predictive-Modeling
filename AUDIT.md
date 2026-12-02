# Historical analysis audit — 3 December 2026

## Preservation and scope

Inspected the saved notebook (186 cells, 94 code cells) and Python export. Notebook language metadata is Python 3.6.4. Both original files and their saved outputs remain byte-for-byte unchanged. The only new executable analysis is the separately dated hour-classification reconstruction, tested on synthetic inputs.

The numbered positions below refer to the zero-based cell positions used by the inspection export; visual notebook counts may be one higher.

## Findings

### Weekend metric naming

The section around cells 89–93 computes `trip_distance` means for weekend subsets, although nearby headings say trip time. This is a semantic/reporting error, not a duration calculation. No corrected duration estimate has been produced.

### Day/night predicate and labels

Cells 182–184 use:

```python
(hour > 18) | (hour < 6)
(hour <= 18) | (hour >= 6)
```

The second expression is true for every integer hour 0–23. For hour < 6, its first term holds; for hour > 18, its second holds; for 6–18, both hold. The first expression is assigned to `during_day` even though it selects late/early hours, and plotted labels do not resolve the partition defect. The historical graph cannot substantiate the README's former claim about fewer night rides. Hour 18 also needs an explicit boundary convention.

The separate reconstruction uses day `[6,18)` and night as its exact complement. Four tests cover boundary cases, all 24 possible hours, repeated-input counts and invalid values. This fixes a logical rule, not the empirical dataset result. Date extraction, timezone conversion, missing timestamps and grouping across multiple years would require a full data-specific reconstruction. In particular, grouping by day-of-year can mix years unless the intended aggregation explicitly permits it.

### Model preprocessing and evaluation

Around cells 140–161, the full `df_loc_all` includes `fare_amount` and `tolls_amount`. Two z-score filters are fitted/applied before `train_test_split`; the eventual target is their sum. This makes preprocessing/test selection dependent on the complete dataset and on target values. Its evaluation population and resulting score cannot be treated as an untouched holdout.

Cell 169 calls `cross_val_score` on `X_test, y_test`. Cross-validation clones/refits estimators on portions of that nominal test data; it does not measure the fixed model previously fitted on `X_train`. The two results have different evaluation semantics. No historical score is relabelled as a valid confirmatory score in this audit.

### Missing reproducibility and rights evidence

The sample data snapshots, map asset, exact library versions and data/code licenses are not established in this checkout. Kaggle URLs are provenance leads, not proof that the required immutable files are available. Broken README links to a former repository name were replaced with links to existing local files. The existing separate branch that fixed links is preserved.

## Optional future reconstruction

1. Recover the exact source files and usage terms; record SHA256, schema, timestamp timezone and executed software environment. Preserve originals.
2. Define the target and prediction-time feature availability. Split before fitting transformations. Use only training data to choose filtering/scaling parameters; report any explicitly justified target-based cohort selection separately.
3. Use training-only cross-validation for development. Freeze choices, then evaluate the fitted model once on independent held-out data. Consider a time-based split if the intended question is forward forecasting.
4. Recompute descriptive duration/count analyses using correct columns, explicit timezone/boundaries and date grouping that preserves year where required.
5. Save predictions and a run manifest in a separate dated reconstruction directory; do not overwrite notebook outputs or present new work as historical evidence.

Acceptance: four existing hour-rule tests pass; original files retain their hashes; data and environment are identified; preprocessing and selection do not learn from held-out examples; model metrics can be traced to saved predictions; new versus historical results are visibly separate. No full modelling rebuild was carried out in this pass.
