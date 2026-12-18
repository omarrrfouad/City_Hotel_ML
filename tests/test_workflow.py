"""Run with python -m unittest discover -s tests."""

import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.clustering import CLUSTER_FEATURES
from src.config import ARTIFACTS, ROOT
from src.data import adr_inliers, load_h2, split_bookings
from src.features import FEATURES
from src.inference import predict, read_booking
from src.preprocessing import build_pipeline


EXAMPLE = ROOT / "examples" / "booking.json"


class BookingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_h2()
        cls.train, cls.test, cls.folds = split_bookings(cls.data)

    def test_adr_filter_preserves_split_and_zero_rates(self):
        self.assertTrue(adr_inliers(self.train.ADR).all())
        filtered = self.test.loc[adr_inliers(self.test.ADR)]
        self.assertEqual(len(filtered), len(self.test) - 1)
        self.assertEqual(filtered.ADR.eq(0).sum(), self.test.ADR.eq(0).sum())
        self.assertEqual(self.test.ADR.max(), 5400)

    def test_h2_and_feature_limits(self):
        self.assertEqual(self.data.shape, (79330, 31))
        self.assertEqual(self.data.Company.isna().sum(), 75641)
        self.assertEqual(self.data.Meal.iloc[0], "HB")
        excluded = {
            "IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate",
            "AssignedRoomType", "BookingChanges", "DepositType", "DaysInWaitingList",
            "TotalOfSpecialRequests", "RequiredCarParkingSpaces", "Agent", "Company",
            "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
        }
        self.assertTrue(excluded.isdisjoint(FEATURES))
        self.assertTrue(set(CLUSTER_FEATURES) <= set(FEATURES))

    def test_no_shared_profiles(self):
        train = pd.util.hash_pandas_object(self.train[FEATURES], index=False)
        test = pd.util.hash_pandas_object(self.test[FEATURES], index=False)
        self.assertTrue(set(train).isdisjoint(test))
        seen = []
        for fit, valid in self.folds:
            self.assertTrue(set(train.iloc[fit]).isdisjoint(train.iloc[valid]))
            seen.extend(valid)
        self.assertEqual(sorted(seen), list(range(len(train))))

    def test_fit_only_on_training_rows(self):
        sample = self.train.iloc[:500]
        model = build_pipeline(Ridge()).fit(sample[FEATURES], sample.ADR)
        prep = model.named_steps["prepare"]
        numbers = prep.named_transformers_["numbers"]
        self.assertAlmostEqual(numbers[-1].mean_[0], sample.LeadTime.mean())
        row = read_booking(EXAMPLE)
        row.loc[0, ["Country", "Children"]] = ["XYZ", np.nan]
        self.assertTrue(np.isfinite(model.predict(row)).all())

    def test_live_input(self):
        values = json.loads(EXAMPLE.read_text())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "booking.json"
            for change in [{"ADR": 1}, {"LeadTime": -1}, {"ArrivalDateDayOfMonth": 32}]:
                path.write_text(json.dumps({**values, **change}))
                with self.assertRaises(ValueError):
                    read_booking(path)
            path.write_text(json.dumps({**values, "Country": None, "Children": None}))
            self.assertEqual(read_booking(path).isna().sum().sum(), 2)

    def test_desktop_form_matches_json(self):
        import tkinter as tk
        from app import FIELDS, form_booking

        sample = json.loads(EXAMPLE.read_text())
        interpreter = tk.Tcl()
        fields = {key: tk.StringVar(interpreter, value=sample[key]) for key, _, _ in FIELDS}
        pd.testing.assert_frame_equal(form_booking(fields), read_booking(EXAMPLE))
        fields["Adults"].set("-1")
        with self.assertRaises(ValueError):
            form_booking(fields)

    def test_inference_never_fits(self):
        sample = self.train.iloc[:100]
        model = build_pipeline(Ridge()).fit(sample[FEATURES], sample.ADR)
        row = read_booking(EXAMPLE)
        with TemporaryDirectory() as directory, patch("src.inference.ARTIFACTS", Path(directory)):
            joblib.dump(model, Path(directory) / "regression.joblib")
            with patch("sklearn.pipeline.Pipeline.fit", side_effect=AssertionError):
                self.assertAlmostEqual(predict(row, "regression"), model.predict(row)[0])


@unittest.skipUnless((ARTIFACTS / "classification_candidates.joblib").exists()
                     and (ARTIFACTS / "regression_candidates.joblib").exists(), "Run tune first")
class DeploymentTests(unittest.TestCase):
    def test_winners_and_reducers(self):
        row = read_booking(EXAMPLE)
        for task in ["regression", "classification"]:
            bundle = joblib.load(ARTIFACTS / f"{task}_candidates.joblib")
            cv = pd.DataFrame(bundle["cv"]).set_index("candidate")
            winner = cv.cv_mae_mean.idxmin() if task == "regression" else cv.cv_f1_mean.idxmax()
            self.assertEqual(cv.index[cv.selected].item(), winner)
            deployed = joblib.load(ARTIFACTS / f"{task}.joblib")
            np.testing.assert_allclose(deployed.predict(row), bundle["pipelines"][winner].predict(row))
            for name, pipeline in bundle["pipelines"].items():
                if name.endswith("_pca"):
                    ratio = pipeline.named_steps["reduce"].explained_variance_ratio_
                    self.assertGreaterEqual(ratio.sum(), 0.95)
                    self.assertLess(ratio[:-1].sum(), 0.95)
                if name.endswith("_lda"):
                    self.assertEqual(pipeline[:-1].transform(row).shape, (1, 1))


class ClassificationMetricsTests(unittest.TestCase):

    def test_classification_metrics_match_sklearn(self):
        from src.classification import metrics_from_counts
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score
        )

        tn, fp, fn, tp = 8452, 913, 2247, 4206
        actual = [0] * (tn + fp) + [1] * (fn + tp)
        predicted = [0] * tn + [1] * fp + [0] * fn + [1] * tp

        metrics = metrics_from_counts(tn, fp, fn, tp)

        self.assertAlmostEqual(
            metrics["accuracy"], accuracy_score(actual, predicted)
        )
        self.assertAlmostEqual(
            metrics["precision"], precision_score(actual, predicted)
        )
        self.assertAlmostEqual(
            metrics["recall"], recall_score(actual, predicted)
        )
        self.assertAlmostEqual(
            metrics["f1"], f1_score(actual, predicted)
        )

    def test_classification_metrics_zero_division(self):
        from src.classification import metrics_from_counts

        metrics = metrics_from_counts(0, 0, 0, 0)
        self.assertTrue(all(value == 0.0 for value in metrics.values()))

        metrics = metrics_from_counts(10, 0, 5, 0)
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["f1"], 0.0)

    @unittest.skipUnless(
        (ARTIFACTS / "classification_candidates.joblib").exists()
        and (ARTIFACTS / "classification.joblib").exists(),
        "Run classification tune first"
    )
    def test_classification_winner(self):
        bundle = joblib.load(
            ARTIFACTS / "classification_candidates.joblib"
        )
        cv = pd.DataFrame(bundle["cv"]).set_index("candidate")
        winner = cv.cv_f1_mean.idxmax()

        self.assertEqual(cv.index[cv.selected].item(), winner)

        deployed = joblib.load(ARTIFACTS / "classification.joblib")
        row = read_booking(EXAMPLE)

        np.testing.assert_allclose(
            deployed.predict_proba(row),
            bundle["pipelines"][winner].predict_proba(row)
        )

class TestClusteringOutputs(unittest.TestCase):
    def test_kmeans_profiles_cover_all_bookings(self):
        path = Path("outputs/cluster_profiles.csv")
        if not path.exists():
            self.skipTest("Run main.py cluster first")
        df = pd.read_csv(path)
        kmeans = df[df["algorithm"] == "K-Means"]
        self.assertEqual(int(kmeans["bookings"].sum()), 79330)

    def test_additional_figures_exist(self):
        if not Path("outputs/clustering.csv").exists():
            self.skipTest("Run main.py cluster first")
        for name in ["cluster_silhouette_vs_k.png",
                     "cluster_davies_bouldin_vs_k.png",
                     "cluster_size_distribution.png"]:
            self.assertTrue(Path("outputs", name).exists(), name)