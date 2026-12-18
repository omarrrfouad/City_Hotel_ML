# City Hotel Booking Demand

CSE382 · Predict ADR and cancellation risk, then explore booking segments from City Hotel H2 only.

[GitHub repository](https://github.com/omarrrfouad/City_Hotel_ML) · [Field audit](LEAKAGE.md) · [Milestone 1](MILESTONE1.md) · [Final report](REPORT.md) · [PDF report](REPORT.pdf)

**Submitted commit SHA** — The packaging script inserts the full Git commit ID in the ZIP copy of this README.

## Setup

Use Python 3.12. Run commands from the project directory. The tested environment uses Python 3.12.14. In Windows PowerShell run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If the workspace already contains the prepared environment, use `.\.venv\Scripts\python.exe` in place of `python` and skip setup. On macOS or Linux create the environment with `python3.12 -m venv .venv` and run `source .venv/bin/activate` before installing.

The ZIP includes `data/H2.csv`. For a fresh Git clone, save the [course H2 mirror](https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv) at that path. Use the original 79,330 × 31 file. H1 and combined hotel data are unsupported. The tested file SHA-256 is `6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`. Source and definitions are from [António, de Almeida and Nunes, 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/).

## Two-person Milestone 1

Omar Fouad checks the data and plots with `python main.py analyze`. Ali Alaa can reproduce the entire initial stage, including EDA, in one command.

```bash
python main.py milestone1
python -m unittest discover -s tests -v
```

Read `MILESTONE1.md` alongside `outputs/m1_*.csv`. Only Ridge, logistic regression and K-Means run. This stage does not score supervised test rows or change final artifacts. The deployment test skips until both bundles exist. See [Team](#team) for responsibilities.

## Full workflow

Run the commands sequentially. `tune` includes the baseline comparisons, grid searches and PCA/LDA experiments. `train` is an optional baseline-only run that saves separate comparison tables. Omit `evaluate` until all decisions are fixed.

```bash
python main.py milestone1
python main.py train
python main.py tune
python main.py cluster
python -m unittest discover -s tests -v
python main.py evaluate
python main.py predict --input examples/booking.json
```

The split and CV folds are reconstructed from identical input profiles with seed 42. Keep the source file, seed and feature definitions unchanged between training and evaluation. Use `--task regression` or `--task classification` with `train`, `tune`, `evaluate` or `predict` to run one task. The default is both. `python main.py --help` lists the commands.

## Desktop demo

Run `python main.py tune` once if the saved pipelines are missing. Launch the form with `python app.py` or double-click `Start City Hotel.cmd` on Windows. The form requires Python with Tkinter support.

Choose a group, direct, family, default or last-minute booking from **Sample booking**. Edit any of the 15 fields and select **Predict** to see the nightly rate, cancellation decision and estimated probability. **Reset sample** restores the selected preset. Compare samples 4 and 5 to change only the lead time from 45 to 5 days.

## CLI demo

Once the models exist, the following commands read saved results or pipelines. No retraining or CSV input from H2 is required.

```bash
python main.py show
python main.py show quality
python main.py show regression_cv
python main.py show adr_sensitivity_5400
python main.py show classification_search
python main.py show classification_test
python main.py show clustering
python main.py show cluster_profiles
python main.py predict --input examples/booking.json
```

Copy `examples/booking.json`, edit the 15 fields and pass the new file to `--input`. Use full English months, nonnegative integer counts and exact H2 category codes. `Children` and `Country` accept JSON `null`. Omit outcomes, payment details and other extra keys. The example falls within the 2015–2017 training era. Later years are outside that period. The probability is a model estimate for class 1.

## Where to look

| Path | Purpose |
|---|---|
| `src/config.py`, `data.py`, `features.py`, `eda.py` | Paths and seed, verification, grouped splits, source allowlists and plots |
| `src/preprocessing.py`, `dim_reduction.py` | Numeric and categorical transforms, PCA and LDA |
| `src/regression.py`, `classification.py` | Three families, metrics and parameter grids per supervised task |
| `src/tuning.py`, `evaluation.py`, `inference.py` | CV comparison, selection, frozen evaluation and live predictions |
| `src/clustering.py` | Independent clustering, count search, profiles and figures |
| `outputs/` | Regenerated CSV tables and PNG plots. Inspect full CSVs for standard deviations, hyperparameters and timings. |
| `artifacts/` | Local joblib models. `tune` creates two winner pipelines and two candidate bundles containing fitted reducers. `cluster` creates the segmentation bundle. Only load trusted files. |

## Team

| Member | Milestone 1 | Milestone 2 |
|---|---|---|
| **Omar Fouad** | Data verification, EDA, feature selection, preliminary leakage audit and K-Means baseline | Data cleaning, EDA, feature selection, train/test and CV verification, leakage audit and reporting |
| **Ali Alaa** | Preprocessing, train/test splitting, cross-validation and supervised baselines | Regression models, hyperparameter tuning, evaluation and model selection |
| **Abdullah Zaky** | — | Preprocessing pipelines, PCA, LDA, dimensionality reduction comparisons, application and saved model inference |
| **Ali Koura** | — | Classification models, hyperparameter tuning, evaluation and confusion matrices |
| **Mark Sameh** | — | Clustering algorithms, parameter optimization, internal evaluation metrics, visualization and cluster interpretation |


## Packaging

The figures and tables linked from the reports are generated locally and included in the submission ZIP. Run the full workflow above to recreate them after cloning.

After committing the relevant version and generating its results, build the appropriate local archive with `python package.py 1` or `python package.py 2`. The script inserts the local SHA in the archived README. It includes H2, source, tests, the applicable reports and results. It excludes Git metadata, environments and fitted objects. It neither commits nor pushes. For a genuine milestone submission use the corresponding commit and its regenerated results. A later reconstruction cannot establish earlier contributions.

Keep `artifacts/` on the demonstration machine. If starting from a ZIP, run `python main.py tune` and `python main.py cluster` locally first. The included result tables allow inspection without repeating the final evaluation.
