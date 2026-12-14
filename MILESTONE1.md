# Milestone 1 · Data preparation and baselines

Run `python main.py milestone1` from the project root. This workflow writes only source checks, training EDA, fold counts and the three `m1_*.csv` tables. It leaves deployed pipelines and supervised test scores alone.

## Data and preprocessing

The file contains 79,330 City Hotel bookings with 31 original fields. There are 25,902 exact repetitions after the first copy. They could represent different rooms in the same group. We retained all rows and grouped matching input profiles before splitting. The source contains 331 zero-night bookings, 167 with a recorded party size of zero and 1,208 zero ADRs. The available fields cannot distinguish complimentary rates, administrative entries and errors reliably.

Missing values occur in Company (75,641), Agent (8,131), Country (24) and Children (4). The first two are identifiers. The pipeline imputes the latter two with a category and the fold median respectively. Numeric features are standardized. The encoder pools rare training categories and tolerates unseen values. The [schema](outputs/schema.csv) lists types, missing counts and cardinalities. The [training summary](outputs/train_numeric.csv) reports ranges, skew and counts outside 1.5-IQR fences.

Training lead time averages 109.3 days against a 74-day median. Bookings made far in advance create a right tail. The 2,730 flagged training rates include plausible extremes, so the fences serve as diagnostics. When the interquartile range is zero, even ordinary nonzero counts can be flagged.

![Training distributions](outputs/distributions.png)

## Preliminary leakage audit

Both forecasts use the requested stay, original room and meal, party and sales context at booking entry. ADR is estimated before quoting. Cancellation is estimated before any subsequent event. Neither model sees the other target, status, dates of outcomes, payments, changes, later requests, assignments or uncertain prior outcomes. Clustering uses only the horizon, requested nights, adult and child counts and market segment. The [field-by-field audit](LEAKAGE.md) discusses the limits of reconstructing entry-time information from the published snapshot.

Three grouped validation folds cover 63,512 training rows. Their cancellation rates range from 40.81% to 43.31%. The remaining 15,818 supervised test rows receive no predictions in this workflow. Clustering is a separate analysis of all H2 requests.

## Initial results

| Untuned model | Evidence | Interpretation |
|---|---|---|
| [Ridge](outputs/m1_regression.csv) | MAE 17.17, RMSE 24.45, R² 0.615 | Larger misses raise RMSE. A tree can test for interactions between room grade and season. |
| [Logistic regression](outputs/m1_classification.csv) | Accuracy 0.744, precision 0.740, recall 0.602, F1 0.663, ROC-AUC 0.818 | The classifier misses about four of every ten cancellations. Use F1 to balance detection with false alerts. |
| [K-Means](outputs/m1_clustering.csv) | Three groups, silhouette 0.242, Davies–Bouldin 1.574 | The modest separation motivates testing other counts and shapes. |

Supervised figures are means over validation folds. K-Means fits all 79,330 bookings with ten starts. Its scores use a fixed random sample of 2,000 for manageable distance calculations. The clustering pipeline log-transforms the horizon and night counts, scales numeric inputs and one-hot encodes market segment.

## Two-person workflow and handoff

The numbers below identify proposed responsibilities. The [team roster](README.md#team) is separate pending confirmation of individual work and GitHub handles.

| Role | Initial work and checks |
|---|---|
| Member 1 | Set up GitHub and the environment, verify H2, inspect EDA and review the feature audit. Run `python main.py analyze`. |
| Member 2 | Check grouped folds, preprocessing and baseline scores. Run `python main.py milestone1` and review the report with Member 1. |

For the next milestone, Member 3 can lead regression and PCA, Member 4 classification and LDA, and Member 5 clustering and profiles. Members 1 and 2 can integrate the CLI, review leakage, test artifact reloads and assemble the report. Compare all three families per task, tune on training folds or internal clustering scores, lock selections, then evaluate once. Record actual commits before claiming individual credit.
