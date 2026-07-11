"""Automated preprocessing for the Breast Cancer Wisconsin Diagnostic dataset.

This module mirrors the manual preprocessing steps in
Eksperimen_Michael_Dimas_Chrispradipta.ipynb.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "diagnosis"
TARGET_MAPPING = {"benign": 0, "malignant": 1}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def load_raw_data(input_path: str | Path) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    logging.info("Loading raw dataset from %s", path)
    return pd.read_csv(path)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [
        re.sub(r"_+", "_", re.sub(r"[^0-9a-zA-Z]+", "_", col.strip().lower())).strip("_")
        for col in cleaned.columns
    ]
    logging.info("Column names cleaned using snake_case format")
    return cleaned


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Required target column '{TARGET_COLUMN}' is missing")
    if df.empty:
        raise ValueError("Dataset is empty")
    missing = df.isna().sum()
    if missing.sum() > 0:
        raise ValueError(f"Missing values found: {missing[missing > 0].to_dict()}")
    invalid_targets = set(df[TARGET_COLUMN].astype(str).str.lower().unique()) - set(TARGET_MAPPING)
    if invalid_targets:
        raise ValueError(f"Unexpected diagnosis labels: {sorted(invalid_targets)}")
    duplicated = int(df.duplicated().sum())
    if duplicated:
        logging.info("Removing %d duplicate rows", duplicated)
        df = df.drop_duplicates().reset_index(drop=True)
    feature_columns = [c for c in df.columns if c != TARGET_COLUMN]
    non_numeric = [c for c in feature_columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns found: {non_numeric}")
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    processed = df.copy()
    processed[TARGET_COLUMN] = processed[TARGET_COLUMN].astype(str).str.lower()
    processed["target"] = processed[TARGET_COLUMN].map(TARGET_MAPPING).astype(int)
    processed = processed.drop(columns=[TARGET_COLUMN])
    logging.info("Encoded target: benign=0, malignant=1")
    return processed


def split_and_scale_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
    X_all_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)
    train_df = X_train_scaled.copy()
    train_df["target"] = y_train.values
    test_df = X_test_scaled.copy()
    test_df["target"] = y_test.values
    full_df = X_all_scaled.copy()
    full_df["target"] = y.values
    logging.info("Split complete: train=%s, test=%s", train_df.shape, test_df.shape)
    return full_df, train_df, test_df


def save_outputs(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(output / "breast_cancer_preprocessed.csv", index=False)
    train_df.to_csv(output / "train.csv", index=False)
    test_df.to_csv(output / "test.csv", index=False)
    logging.info("Saved preprocessing outputs to %s", output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Breast Cancer Wisconsin data.")
    parser.add_argument("--input", default="breast_cancer_raw/breast_cancer_raw.csv")
    parser.add_argument("--output", default="breast_cancer_preprocessing")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    configure_logging()
    try:
        raw = load_raw_data(args.input)
        clean = clean_column_names(raw)
        valid = validate_data(clean)
        processed = preprocess_data(valid)
        full_df, train_df, test_df = split_and_scale_data(processed, args.test_size, args.random_state)
        save_outputs(full_df, train_df, test_df, args.output)
    except Exception:
        logging.exception("Preprocessing failed")
        raise


if __name__ == "__main__":
    main()
