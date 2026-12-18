"""Build a local course archive from a clean Git checkout and its regenerated results."""

import argparse
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

from src.config import DATA, OUTPUTS, ROOT


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def build(milestone):
    if git("status", "--porcelain"):
        raise SystemExit("Commit the source and report changes before packaging.")
    sha = git("rev-parse", "HEAD")
    files = [ROOT / name for name in [
        ".gitignore", "main.py", "app.py", "Start City Hotel.cmd", "requirements.txt", "package.py",
        "examples/booking.json", "LEAKAGE.md", "MILESTONE1.md",
    ]]
    files.extend((ROOT / "src").glob("*.py"))
    files.extend((ROOT / "tests").glob("*.py"))
    files.append(DATA)
    files.extend(OUTPUTS / name for name in [
        "schema.csv", "quality.csv", "train_numeric.csv", "folds.csv", "distributions.png",
        "m1_classification.csv", "m1_regression.csv", "m1_clustering.csv",
    ])
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if milestone == 1:
        readme = readme.replace(" · [Final report](REPORT.md) · [PDF report](REPORT.pdf)", "")
    else:
        files.extend([ROOT / "REPORT.md", ROOT / "REPORT.pdf"])
        for task in ["regression", "classification"]:
            for table in ["cv", "test", "search", "pca_variance"]:
                files.append(OUTPUTS / f"{task}_{table}.csv")
            baseline = OUTPUTS / f"{task}_baselines.csv"
            if baseline.exists():
                files.append(baseline)
        files.extend(OUTPUTS / name for name in [
            "clustering.csv", "clustering_search.csv", "cluster_profiles.csv",
            "classification_roc_curves.png", "classification_feature_importance.png",
            "classification_performance.png", "cluster_silhouette_vs_k.png",
            "cluster_davies_bouldin_vs_k.png", "cluster_size_distribution.png",
            "cluster_pca.png", "cluster_dendrogram.png",
            "adr_sensitivity_5400.csv",
            "confusion_logistic.png", "confusion_decision_tree.png",
            "confusion_random_forest.png", "confusion_reduction.png",
        ])

    for path in files:
        if not path.is_file():
            raise SystemExit(f"Missing {path.name}. Run the milestone commands in README.md.")
    header = f"**Submitted commit SHA** — {sha}"
    lines = [header if line.startswith("**Submitted commit SHA**") else line
             for line in readme.splitlines()]
    target = ROOT / f"City_Hotel_ML_M{milestone}.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("README.md", "\n".join(lines) + "\n")
        for path in files:
            archive.write(path, path.relative_to(ROOT))
    print(f"Built {target.name} from {sha}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("milestone", type=int, choices=[1, 2])
    build(parser.parse_args().milestone)
