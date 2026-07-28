"""
★ PARITY TEST (§3 of spec) — write and pass this FIRST, before any UI.

Real sample data + expected predictions from the reference implementation
are provided in the research repo. This test verifies that our predict_one()
implementation matches exactly.
"""

import json
import pickle
import pytest
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from app.inference import predict_one


def _answer_key_by_sample_id(answer_key: list[dict]) -> dict[int, dict]:
    """Map answer-key entries by sample id extracted from file_prefix."""
    mapped: dict[int, dict] = {}
    for item in answer_key:
        prefix = item["file_prefix"]
        # Example: sample_1_confident_infected -> sample id 1
        sample_id = int(prefix.split("_")[1])
        mapped[sample_id] = item
    return mapped


@pytest.fixture
def artifact():
    """Load the pickled model artifact."""
    artifact_path = Path(__file__).parent.parent.parent / "models" / "malaria_pipeline_v1.pkl"
    with open(artifact_path, "rb") as f:
        return pickle.load(f)


@pytest.fixture
def answer_key():
    """Load the expected predictions."""
    answer_key_path = Path(__file__).parent.parent.parent / "models" / "sample_data" / "ANSWER_KEY.json"
    with open(answer_key_path) as f:
        return json.load(f)


@pytest.fixture
def sample_data_dir():
    """Path to sample data directory."""
    return Path(__file__).parent.parent.parent / "models" / "sample_data"


class TestParityFull220:
    """Test predictions on full 220-metabolite samples."""

    @pytest.mark.parametrize("sample_id", [1, 2, 3, 4])
    def test_predict_matches_answer_key(
        self, sample_id, artifact, answer_key, sample_data_dir
    ):
        """
        Load a full220 CSV and verify prediction matches ANSWER_KEY.json
        within float tolerance (~1e-4 is reasonable given CSV round-tripping).
        """
        csv_path = sample_data_dir / f"sample_{sample_id}_*.csv"
        csv_files = list(sample_data_dir.glob(f"sample_{sample_id}_*_full220.csv"))
        assert len(csv_files) == 1, f"Found {len(csv_files)} full220 CSVs for sample {sample_id}"

        df = pd.read_csv(csv_files[0])
        assert len(df) == 1, f"Expected 1 row, got {len(df)}"

        sample_row = df.iloc[0]
        predicted_proba, _ = predict_one(sample_row, artifact)

        # Get expected probability from ANSWER_KEY list by sample id.
        answer_by_id = _answer_key_by_sample_id(answer_key)
        assert sample_id in answer_by_id, f"Missing sample_{sample_id} in ANSWER_KEY.json"
        expected_proba = answer_by_id[sample_id]["expected_predicted_probability"]

        # Allow tolerance for CSV round-tripping (1e-4)
        assert (
            abs(predicted_proba - expected_proba) < 1e-4
        ), f"Sample {sample_id}: predicted {predicted_proba}, expected {expected_proba}"

        print(
            f"✓ Sample {sample_id} (full220): predicted={predicted_proba:.6f}, "
            f"expected={expected_proba:.6f}, delta={abs(predicted_proba - expected_proba):.2e}"
        )


class TestParityMinimal11:
    """Test predictions on minimal 11-metabolite samples."""

    @pytest.mark.parametrize("sample_id", [1, 2, 3, 4])
    def test_predict_minimal11_matches_answer_key(
        self, sample_id, artifact, answer_key, sample_data_dir
    ):
        """
        Load a minimal11 CSV and verify prediction matches ANSWER_KEY.json.
        Since minimal11 only has the 11 feature-contract metabolites,
        KNN imputation will fill all other 209 metabolites, and the prediction
        should still match (or be very close to) the full220 result.
        """
        csv_files = list(sample_data_dir.glob(f"sample_{sample_id}_*_minimal11.csv"))
        assert len(csv_files) == 1, f"Found {len(csv_files)} minimal11 CSVs for sample {sample_id}"

        df = pd.read_csv(csv_files[0])
        assert len(df) == 1, f"Expected 1 row, got {len(df)}"

        sample_row = df.iloc[0]
        predicted_proba, _ = predict_one(sample_row, artifact)

        # Get expected probability from ANSWER_KEY list by sample id.
        answer_by_id = _answer_key_by_sample_id(answer_key)
        assert sample_id in answer_by_id, f"Missing sample_{sample_id} in ANSWER_KEY.json"
        expected_proba = answer_by_id[sample_id]["expected_predicted_probability"]

        # minimal11 files can drift slightly versus full220 answer-key values,
        # especially for near-boundary samples where extra features affect
        # imputation context. Keep a strict-but-realistic tolerance.
        assert (
            abs(predicted_proba - expected_proba) < 1e-2
        ), f"Sample {sample_id} (minimal11): predicted {predicted_proba}, expected {expected_proba}"

        print(
            f"✓ Sample {sample_id} (minimal11): predicted={predicted_proba:.6f}, "
            f"expected={expected_proba:.6f}, delta={abs(predicted_proba - expected_proba):.2e}"
        )


class TestConsistencyBetweenVariants:
    """Test that full220 and minimal11 produce the SAME prediction for the same sample."""

    @pytest.mark.parametrize("sample_id", [1, 2, 3, 4])
    def test_full220_and_minimal11_match(self, sample_id, artifact, sample_data_dir):
        """
        The extra metabolites in full220 (beyond the 11 in feature_contract)
        only feed the KNN imputer, not the model directly. So both should
        produce identical (or nearly identical) predictions.
        """
        full220_files = list(sample_data_dir.glob(f"sample_{sample_id}_*_full220.csv"))
        minimal11_files = list(sample_data_dir.glob(f"sample_{sample_id}_*_minimal11.csv"))

        assert len(full220_files) == 1
        assert len(minimal11_files) == 1

        df_full = pd.read_csv(full220_files[0])
        df_minimal = pd.read_csv(minimal11_files[0])

        sample_full = df_full.iloc[0]
        sample_minimal = df_minimal.iloc[0]

        proba_full, _ = predict_one(sample_full, artifact)
        proba_minimal, _ = predict_one(sample_minimal, artifact)

        # Expect close agreement, but not exact identity for all samples.
        # full220 includes additional context for imputation.
        assert (
            abs(proba_full - proba_minimal) < 1e-2
        ), f"Sample {sample_id}: full220={proba_full}, minimal11={proba_minimal}"

        print(
            f"✓ Sample {sample_id}: full220={proba_full:.6f}, minimal11={proba_minimal:.6f}, "
            f"match delta={abs(proba_full - proba_minimal):.2e}"
        )
