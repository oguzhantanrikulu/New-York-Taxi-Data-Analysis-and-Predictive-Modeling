# Historical NYC Taxi Analysis and Fare-Modelling Notebook

An early Kaggle/Jupyter project exploring NYC taxi sample data labelled 2009–2012, with data joins, descriptive analysis, maps and an exploratory linear fare model. The archive is retained for historical continuity; known analytical and validation errors are documented below.

[Original notebook](FinalCode_v2.0.ipynb) · [Original Python export](FinalCode_v2.0%28SOURCE-CODE%29.py) · [3 December 2026 audit](AUDIT.md)

## Contents and evidence

The saved notebook has 186 cells, including 94 code cells. It loads annual sample JSON files plus vendor/payment CSV lookups, analyses distance, vendor amounts, cash payments and tips, plots pickup/drop-off coordinates, and fits a linear regression for fare plus tolls from coordinate-derived features.

Notebook metadata records **Python 3.6.4**. The old README's “minimum Python 2.6” requirement was incorrect. Neither that metadata nor the preserved source establishes a current, fully reproducible environment. No new taxi-data run or model-performance claim is made in this maintenance pass.

## Known limitations of the historical analysis

- Sections described as average weekend trip **time** actually take the mean of `trip_distance`; those values are distances, not durations.
- The day/night condition `(hour <= 18) OR (hour >= 6)` includes every valid hour. The corresponding variable names and plot labels are inconsistent. The historical figure does not prove that there are fewer rides at night.
- Target-inclusive z-score filtering is applied to the full dataset before the train/test split. The held-out sample therefore influences preprocessing and selection, and filtering also depends on fare/tolls values.
- `cross_val_score(r, X_test, y_test, cv=3)` refits models within the nominal test partition. It is not independent validation of the model already trained on `X_train`.
- Coordinate differences are exploratory features, not a validated road-distance or routing model. Reported associations and predictions should not be treated as production fare estimates.

The original notebook and Python export have not been silently repaired or re-executed. [AUDIT.md](AUDIT.md) identifies the relevant code and a defensible reconstruction path.

## Small, separately dated correction

`reconstruction/time_of_day.py` is a **historical reconstruction dated 2026-12-03**, not code claimed to have existed during the original project. It defines day as **06:00 inclusive to 18:00 exclusive**, night as the complement, rejects invalid hours, and counts each valid input exactly once. Callers must provide hours in the intended local timezone. This is a chosen analysis convention, not an astronomical daylight calculation.

Run the four standard-library tests from the repository root with Python 3.9 or newer; CI uses Python 3.12:

```bash
python -m unittest discover -s tests -v
```

The tests cover the 06:00/18:00 boundaries, exhaustive disjoint partition of all 24 hours, count preservation and invalid inputs. They use synthetic hours and do not recompute historical ride counts or establish whether day or night has more rides.

## Data and reproduction

Historical inputs are referenced under `../input/nytaxi/`, including annual sample trip JSON files, lookup CSVs and `MapNY.jpg`. They are not bundled here. The original [Kaggle dataset reference](https://www.kaggle.com/oguzhantanrikulu/nytaxi) and [notebook reference](https://www.kaggle.com/oguzhantanrikulu/notebook81c11a26b9) are provenance leads; current availability, exact snapshot and data-use terms still need verification.

A complete rerun requires recovery of those files, their schemas/hashes, the dependency environment and execution order. Do not substitute an arbitrary modern NYC dataset and call its results a reproduction of this notebook. No repository-wide code license has been established; verify code and dataset rights separately.

Keep this project as supporting historical evidence of EDA and early regression work. Correcting the whole modelling study is lower priority than the current research and applied-AI portfolio.
