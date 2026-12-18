# City Hotel Booking Demand · Final report

**The two tuned random forests won on grouped cross-validation.** The deployed rate model missed by 11.94 ADR units on average on the holdout. The cancellation model identified 4,206 of 6,453 canceled bookings, with 913 false alerts. The clearest segmentation distinction was whether children were included in the party.

## Data and method

H2 contains 79,330 bookings due to arrive from July 2015 through August 2017. All 31 source labels remain intact. No other hotel supplied data. The [source checks](outputs/quality.csv) count 25,902 repetitions after the first occurrence, 331 zero-night stays, 167 zero-guest records and 1,208 zero rates. We retained these rows because the extract lacks a unique booking ID or a reliable rule for classifying mistakes.

The [schema](outputs/schema.csv) shows 75,641 missing Company values and 8,131 missing Agent values. Both identifiers were excluded. Country has 24 missing values and Children has four. The loader strips padding and reads NULLs. Each supervised fit imputes numeric medians and a missing category, standardizes numeric fields, and one-hot encodes categories. Levels below 0.5% of the fitting rows share a bin, particularly useful for the 166 countries. An unseen category contributes zeros for that field.

[Training summaries](outputs/train_numeric.csv) show a mean ADR of 104.92, a median of 99.22 and 2,730 rates outside 1.5-IQR fences. Lead time has skewness 1.41 and ranges from 0 to 629 days. We flag extremes for interpretation and keep their original values. In clustering, a logarithmic transformation reduces the influence of long stays and very early bookings.

![Booking distributions in the development partition](outputs/distributions.png)

## Leakage audit

The [complete field audit](LEAKAGE.md) is part of this report. Regression estimates recorded ADR before quoting. Classification estimates eventual IsCanceled at entry. The 15 available fields describe the planned trip, party, product and sales context. Both targets, status and its date, assigned room, accumulated changes, payment history, waiting time, late requests, identifiers and uncertain guest history are excluded. A separate clustering representation uses six request attributes and no outcomes.

The [original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) describes a pre-arrival extraction point. The supplied fields can reflect amendments, so historical scores cannot establish performance on an immutable booking-entry stream. Identical profiles share a partition, including when labels differ. Related reservations with different inputs can still cross the split. A future deployment would need a later-period evaluation with true entry-time records.

Seed 42 sets aside 10,000 of 49,999 distinct input profiles, yielding 15,818 test bookings. [Three grouped folds](outputs/folds.csv) cover the other 63,512. Preprocessing and reductions are fitted inside each fold. GridSearchCV compares the same splits for each configuration. A lower mean absolute error favors typical price accuracy, while higher positive-class F1 balances missed cancellations with false alerts. The default classifier decision rule remains fixed. The best mean CV score in each task determines deployment, including baseline and reduction candidates. Each frozen candidate was refitted on all training data before the final comparison.

## Search spaces and model selection

Each task tests nine grid configurations in addition to the baselines and reduction runs. The forests use 40 trees to keep the classroom demo practical. Values in braces form a Cartesian grid within a row.

| Family | Untuned setting | Search | Best by CV |
|---|---|---|---|
| Ridge | α = 1 | α ∈ {0.1, 10, 100} | 10 |
| Logistic | C = 1 | C ∈ {0.1, 1, 10} | 0.1 |
| Both trees | Unlimited depth, leaf minimum 1 | Depth ∈ {10, 20}, leaf minimum ∈ {2, 10} | Depth 20, leaf minimum 10 for both |
| Regression forest | Depth 16, feature fraction 0.5 | Depth 18, feature fraction ∈ {0.3, 0.6} | 18 and 0.6 |
| Classification forest | Depth 16, square root of feature count | Depth ∈ {12, 24}, feature fraction 0.25 | 24 and 0.25 |

The [regression search](outputs/regression_search.csv) and [classification search](outputs/classification_search.csv) record every trial, validation mean, standard deviation and fit time. Below, fit time is the mean seconds per CV fit for the displayed configuration. The [regression comparison](outputs/regression_cv.csv) and [classification comparison](outputs/classification_cv.csv) also report search and full refit times. Timing varies by machine.

### A · ADR

| Model | CV MAE | CV RMSE | CV R² | Fit s | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ridge | 17.17 | 24.45 | .615 | .22 | 17.71 | 49.09 | .269 |
| Ridge tuned | 17.15 | 24.42 | .616 | .24 | 17.71 | 49.09 | .269 |
| Tree | 14.93 | 26.39 | .551 | .43 | 13.57 | 49.03 | .271 |
| Tree tuned | 14.54 | 23.19 | .653 | .37 | 13.99 | 47.73 | .309 |
| Forest | 12.97 | 20.12 | .739 | .68 | 12.65 | 46.49 | .345 |
| **Forest tuned** | **12.51** | 19.81 | .747 | .82 | **11.94** | 46.25 | .351 |
| Ridge + PCA | 19.68 | 28.18 | .489 | .29 | 20.36 | 51.05 | .210 |

The forest reduced mean validation error by 4.66 units compared with Ridge. The advantage is consistent with rates depending on combinations of season, room grade and party size. On the holdout, a single recorded ADR of 5,400 received a prediction of 77.45. Its squared residual accounts for **83.72% of total squared error**. This explains why RMSE rose to 46.25 and R² fell even as MAE improved. The diagnostic was computed after selection. All official results include this booking. [Full regression results](outputs/regression_test.csv)

#### ADR sensitivity check

The flagged booking was a canceled one-night stay for two adults. Its recorded rate was over ten times the next highest rate of 510. H2 cannot confirm a recording error. We therefore kept the full holdout as the primary benchmark and excluded this single row in a second evaluation. The filter applies after the grouped split, preserving every training row and all zero-night bookings.

| Tuned forest | Test rows | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Full holdout | 15,818 | 11.94 | 46.25 | .3511 |
| Excluding ADR 5,400 | 15,817 | 11.60 | 18.66 | .7717 |

The same predictions produced both results. Squaring errors gives the extreme miss much more influence on RMSE than on MAE. The filtered scores describe a narrower group and cannot establish how well the model handles future extreme rates. [Compare all seven regression configurations](outputs/adr_sensitivity_5400.csv).

### B · IsCanceled

| Model | CV F1 | Fit s | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic | .6634 | .35 | .7610 | .7477 | .6251 | .6810 | .8279 |
| Logistic tuned | .6634 | .29 | .7596 | .7452 | .6241 | .6793 | .8277 |
| Tree | .6716 | .38 | .7546 | .6991 | .6997 | .6994 | .7519 |
| Tree tuned | .6756 | .39 | .7725 | .7730 | .6262 | .6919 | .8524 |
| Forest | .6857 | .44 | .7942 | .8603 | .5917 | .7011 | .8836 |
| **Forest tuned** | **.7042** | .52 | **.8002** | .8216 | .6518 | **.7269** | .8874 |
| Logistic + PCA | .6500 | .38 | .7567 | .7500 | .6056 | .6701 | .8198 |
| Logistic + LDA | .6637 | .39 | .7564 | .7380 | .6244 | .6765 | .8244 |

The selected forest traded some precision for recall compared with the untuned forest. Its validation recall rose from .573 to .622. On the holdout it still missed 2,247 cancellations, so a negative prediction leaves meaningful risk. Individual probabilities have not been calibrated separately.

| Selected forest | Predicted kept | Predicted canceled |
|---|---:|---:|
| Actual kept | 8,452 | 913 |
| Actual canceled | 2,247 | 4,206 |

[Validation results](outputs/classification_cv.csv) include all five metrics. [Test results](outputs/classification_test.csv) include each confusion matrix in TN, FP, FN, TP order.

### Confusion matrices for all eight classifiers

Each panel covers the same 15,818 held-out bookings. Rows show actual outcomes and columns show predictions. Cancellation is the positive class. Teal marks correct predictions (TN and TP), and orange marks errors (FP and FN). Darker shades indicate larger counts on a shared scale.

- **TN** means a kept booking correctly predicted as kept. **TP** means a cancellation correctly flagged.
- **FP** means a false cancellation alert. **FN** means a missed cancellation.

![Logistic regression baseline and tuned confusion matrices](outputs/confusion_logistic.png)

![Decision tree baseline and tuned confusion matrices](outputs/confusion_decision_tree.png)

![Random forest baseline and tuned confusion matrices](outputs/confusion_random_forest.png)

Tuning the forest caught **388 more cancellations** and raised **293 more false alerts** than the baseline forest. The tuned tree moved in the opposite direction, reducing false alerts by 756 while missing 474 more cancellations.

![Logistic regression confusion matrices with PCA and LDA](outputs/confusion_reduction.png)


### Additional Classification Analysis - MS2

The tuned Random Forest was selected using the highest mean
cross-validation F1-score of 0.7042.

On the held-out test set of 15,818 bookings, it achieved:

| Metric | Result |
|---|---:|
| Accuracy | 80.02% |
| Precision | 82.16% |
| Recall | 65.18% |
| F1-score | 72.69% |
| ROC-AUC | 88.74% |

Compared with the baseline Random Forest, tuning detected
388 additional cancellations but generated 293 additional
false alerts. Approximately 34.82% of actual cancellations
were still missed.

The tuned model provides a better balance between precision
and recall, although the baseline model has higher precision.

Additional evaluation visualizations:

- ROC curve comparison of the three tuned classifiers.
- Random Forest feature importance for the top 12 features.
- Baseline versus tuned cross-validation F1-score comparison.

Feature importance describes model behavior, not causal effects.

The visualizations are generated locally in the outputs directory
by running classification evaluation.

Classification tests verify metric calculations against
scikit-learn, zero-division handling, model selection,
and consistency of saved-model predictions.

### PCA and LDA

The original training representation has 67 columns. Full-SVD PCA retains the smallest set capturing 95% of variance, a fixed compression rule independent of the test scores. The full refit retained 28 components (95.02%). The first 27 explained 94.49%. [Regression variance](outputs/regression_pca_variance.csv) and [classification variance](outputs/classification_pca_variance.csv) agree because the training inputs match.

Holding the linear estimators fixed, PCA raised Ridge CV MAE from 17.17 to 19.68 and lowered logistic F1 from .6634 to .6500. Variance alone does not measure predictive value. LDA can learn one discriminant axis for two classes. Its logistic F1 of .6637 was close to the original .6634, a difference small compared with the original fold standard deviation of .0191. Neither reduction won selection.

## C · Booking segments

Lead time and planned weekend and weekday nights capture timing and length. Adults and children describe the party. Market segment distinguishes sales routes. We imputed numeric medians, applied `log1p` to the first three counts, standardized all five numeric fields and one-hot encoded market segment after mode imputation. No target or supervised transformation entered this analysis.

K-Means with ten starts and a diagonal Gaussian mixture each fit 79,330 rows. Ward linkage uses 2,000 uniformly sampled bookings without replacement to bound quadratic cost. All three use those same 2,000 rows for internal scoring. We compared counts 2 through 6 to cover coarse splits and smaller, interpretable subgroups. Three was the baseline. The highest silhouette wins, breaking ties by lower Davies–Bouldin (DB). These scores describe in-sample structure. They do not measure generalization.

| Algorithm | Baseline silhouette | Baseline DB | Best count | Best silhouette | DB at selection |
|---|---:|---:|---:|---:|---:|
| K-Means | .242 | 1.574 | 3 | .242 | 1.574 |
| Gaussian mixture | .164 | 2.281 | 2 | .259 | 2.506 |
| Ward | .254 | 1.634 | 2 | .414 | 1.134 |

The [15 trials](outputs/clustering_search.csv) show that K-Means kept its original count, with five clusters close behind at .240. The mixture improved silhouette while DB worsened. Ward's strongest split isolates just 124 sampled bookings (6.2%) averaging 1.46 children from 1,876 with none. Standardizing a sparse count makes this distinction prominent. A high score alone does not imply balanced customer groups.

![Common scoring sample projected onto two principal components](outputs/cluster_pca.png)

The two displayed axes explain 43.2% of variance together. The algorithms fitted the full prepared space. Colors and IDs are local to each panel.

**K-Means offers a useful full-hotel summary** because it separates booking horizon as well as party composition. Its [profiles](outputs/cluster_profiles.csv) use original booking units.

| Group | Bookings | Interpretation |
|---|---:|---|
| 0 | 51,552 (65.0%) | Earlier plans, averaging 142 days ahead, 2.06 adults and 3.36 nights. |
| 1 | 22,685 (28.6%) | Shorter trips, averaging 41 days ahead, 1.37 adults and 2.01 nights. |
| 2 | 5,093 (6.4%) | Parties averaging 1.42 children. Online travel agents account for 78.3%. |

The mixture instead separates a smaller group of 10,418 bookings, 58.5% direct and averaging 67 days ahead, from 68,912 bookings averaging 116 days ahead. Ward's upper merges below show that the last two merge distances are close. The two-group decision comes from the scores, while the branch colors illustrate the tree.

![Ward tree with the final 25 subtrees](outputs/cluster_dendrogram.png)

## Reproduction and team

The desktop form (`python app.py`) starts with an editable booking. It uses the same validation and saved pipelines as the CLI. For the sample with 45 days of lead time, it predicts €139.36 per night and a 59.7% cancellation probability. Changing only the lead time to five days gives €149.21 and 34.3%. This illustrates how the models respond to an input change without establishing a causal effect.

Follow the [README](README.md) for setup, exact commands, the roster and numbered responsibilities. The saved supervised pipelines include fitted imputers, encoders, scalers and estimators. Candidate bundles retain fitted PCA and LDA variants. The independent clustering bundle stores preparation, projection, sample positions and selected estimators. The CLI loads saved winners for new requests and has no training fallback.


### Additional Clustering Analysis - MS2

Three clustering algorithms (K-Means, Gaussian Mixture and Agglomerative
Ward) were each evaluated for K = 2 to 6, giving 15 configurations. Only
unsupervised features were used; ADR and IsCanceled were excluded.

| K | K-Means silhouette | GMM silhouette | Agglomerative silhouette |
|---|---:|---:|---:|
| 2 | 0.216 | 0.259 | 0.414 |
| 3 | 0.242 | 0.164 | 0.254 |
| 4 | 0.229 | 0.191 | 0.194 |
| 5 | 0.240 | 0.168 | 0.218 |
| 6 | 0.240 | 0.133 | 0.230 |

Agglomerative clustering with K = 2 achieved the best internal scores
(silhouette 0.414, Davies-Bouldin 1.134). K-Means peaked at K = 3
(silhouette 0.242, Davies-Bouldin 1.574), which also gives the most
interpretable customer groups: Early planners (64.98%), Short-notice
travelers (28.60%) and Families with children (6.42%).

Agglomerative results are based on a random sample of 2,000 bookings
because the dendrogram and Ward linkage are costly on the full dataset,
so its scores are not directly comparable with the full-data models.
PCA is used only to visualise the clusters in two dimensions.

Additional figures are generated locally in the outputs directory:
Silhouette vs K, Davies-Bouldin vs K, and the K-Means cluster size
distribution.

Silhouette and Davies-Bouldin are internal measures. They show how
well separated the clusters are, not whether the segments are useful
for business decisions.