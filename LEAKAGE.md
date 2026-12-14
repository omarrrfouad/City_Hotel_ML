# Leakage audit

## Prediction points

**A · ADR** estimates the recorded daily rate once the guest has described a proposed reservation and before a rate is quoted. The label may reflect subsequent transactions. A prediction is a historical estimate, not a recommended selling price.

**B · IsCanceled** predicts eventual cancellation (1) at reservation entry, before payments, amendments, assignment or a change of status. The classifier uses the same information as A. Even a quoted price would be distinct from the recorded ADR.

**C · Segmentation** groups booking requests by planned trip, party and channel. It describes bookings. A row does not uniquely identify a guest.

The [dataset authors, Table 1 and extraction method](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) describe a pre-arrival reference time and the use of booking logs and transactions. H2 lacks immutable booking-entry snapshots. We assume the supplied dates, requested stay, party, product, geography and channels approximate the original request. Any could change later, including lead time after rescheduling. Cancellations may already have occurred by the extraction point. These results estimate performance under that assumption. A production study would need entry-time snapshots, timestamped labels and a later time window.

## Decisions for all 31 fields

The allowlists in `src/features.py` and `src/clustering.py` control inclusion. The same exclusions protect regression from settlement effects and classification from cancellation proxies. The last column explains each narrower clustering choice.

| H2 fields | Regression and classification | Clustering |
|---|---|---|
| LeadTime | Include the planned booking horizon. It affects offer context and time available to cancel. | Include to distinguish advance and late requests. |
| ArrivalDateYear, ArrivalDateMonth, ArrivalDateDayOfMonth | Include the requested date for seasonality and price or demand changes. Month is categorical. | Omit to avoid grouping by calendar period. |
| ArrivalDateWeekNumber | Omit as overlapping date information. | Omit calendar detail. |
| StaysInWeekendNights, StaysInWeekNights | Include requested nights for stay length and weekday mix. Never reconstruct prices from transactions. | Include to describe trip duration and mix. |
| Adults, Children | Include intended occupancy for room needs and party context. | Include for party size and composition. |
| Babies | Include requested occupancy, keeping it separate from children. | Omit because rare large counts can dominate scaled distances. |
| Meal, ReservedRoomType | Include requested package and room grade, both part of the offer. | Omit product detail to focus on trip patterns. |
| Country | Include the stated origin as travel context. It can proxy demographics, so monitor uneven errors and avoid causal interpretations. | Omit to avoid nationality-based segments. |
| MarketSegment | Include the initial sales route, which reflects available terms and customer mix. | Include one sales grouping to distinguish booking routes. |
| DistributionChannel, CustomerType | Include the initial channel and booking relationship for contract and group context. | Omit related labels to avoid repeatedly weighting market information. |
| Agent, Company | Omit sparse identifiers. Memorizing a particular intermediary could inflate same-period scores. | Omit to prevent ID-driven groups. |
| IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled | Omit. The CSV cannot establish which linked bookings had resolved when this request was entered. | Omit uncertain prior outcomes and profile matching. |
| AssignedRoomType | Omit. A later assignment or change from the requested room may reveal fulfillment. | Omit fulfillment. |
| BookingChanges, DaysInWaitingList | Omit accumulated amendments and eventual delay to confirmation, both dependent on later events. | Omit later workflow history. |
| DepositType | Omit. The published category uses payments before arrival or cancellation and can reflect stay cost or early termination. | Omit payment behavior. |
| RequiredCarParkingSpaces, TotalOfSpecialRequests | Omit. These counts may accumulate later and encode how long a reservation remained active. | Omit uncertain request timing. |
| ReservationStatus, ReservationStatusDate | Omit the actual outcome and its timestamp. Comparing that date to arrival could reconstruct cancellation. | Omit both outcome signals. |
| ADR | Target for A only. Never supply a transaction-derived rate to B. | Omit price labels. |
| IsCanceled | Target for B only. Cancellation changes settlement and remains unknown at quote time. | Omit cancellation labels. |

## Separation and remaining risks

1. The loader verifies dimensions, names, year counts and targets, trims padded strings and reads NULL as missing. It learns no statistics. Quality counts describe the source. Numeric summaries, distribution plots and supervised experiments use the training partition.
2. Hash the 15 cleaned input fields without row numbers or labels. Seed 42 assigns 20% of the 49,999 distinct profiles to the test set. This leaves 39,999 training profiles (63,512 rows) and 10,000 test profiles (15,818 rows). Duplicate bookings retain their weight because H2 lacks a unique booking ID. The split prevents identical input profiles crossing partitions. Similar records and the same guest under different profiles may still cross. The split measures same-period generalization.
3. Three grouped folds inside training keep profiles intact. Each fit learns numeric medians and standardization, categorical imputation and one-hot levels, then any PCA or LDA, then the estimator. LDA sees only fitting-fold labels. Validation or live categories unseen during fitting map to all zeros for that field. Rare training levels below 0.5% share a bin to limit sparse country effects. Missing categories get the label `Missing` before pooling. Literal `Undefined` stays a source category.
4. Freeze winners by mean validation MAE and F1. Score all candidates on the full test set. We identified ADR 5,400 after inspecting the holdout, so the separate filtered comparison is a sensitivity check only. It cannot inform training, model selection or live predictions, where the true rate is unknown.
5. Clustering fits a separate representation on the booking population and selects counts using internal scores. It never uses outcome labels, status filters or supervised reductions. Cluster outputs never enter the supervised pipelines.
