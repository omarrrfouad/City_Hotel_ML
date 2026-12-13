"""Project paths are independent of the directory used to launch the CLI."""

from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "H2.csv"
OUTPUTS = ROOT / "outputs"
ARTIFACTS = ROOT / "artifacts"
TARGETS = {"regression": "ADR", "classification": "IsCanceled"}
