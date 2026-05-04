from __future__ import annotations

from pathlib import Path

import pandas as pd


SUBMISSION_PATH = Path("submission.csv")
TEST_PATH = Path("data/test.csv")
SAMPLE_SUBMISSION_PATH = Path("data/sample_submission.csv")
EXPECTED_COLUMNS = ["id", "finishing_position"]


def validate_submission(
    submission_path: Path = SUBMISSION_PATH,
    test_path: Path = TEST_PATH,
    sample_submission_path: Path = SAMPLE_SUBMISSION_PATH,
) -> list[str]:
    errors: list[str] = []

    if not submission_path.exists():
        return [f"submission.csv not found at {submission_path}"]
    if not test_path.exists():
        return [f"test.csv not found at {test_path}"]
    if not sample_submission_path.exists():
        return [f"sample_submission.csv not found at {sample_submission_path}"]

    submission = pd.read_csv(submission_path)
    test = pd.read_csv(test_path)
    sample_submission = pd.read_csv(sample_submission_path)

    if list(submission.columns) != EXPECTED_COLUMNS:
        errors.append(f"Invalid columns. Expected exactly {EXPECTED_COLUMNS}, got {list(submission.columns)}")
        return errors

    if list(sample_submission.columns) != EXPECTED_COLUMNS:
        errors.append(
            f"Unexpected sample_submission columns. Expected {EXPECTED_COLUMNS}, got {list(sample_submission.columns)}"
        )

    if len(submission) != len(test):
        errors.append(f"Row count mismatch: submission has {len(submission)} rows, test has {len(test)} rows")

    if submission.isna().any().any():
        errors.append(f"Null values found: {submission.isna().sum()[lambda s: s > 0].to_dict()}")

    if submission["id"].duplicated().any():
        duplicated = submission.loc[submission["id"].duplicated(keep=False), "id"].head(10).tolist()
        errors.append(f"Duplicate id values found. Sample: {duplicated}")

    missing_ids = set(test["id"]) - set(submission["id"])
    extra_ids = set(submission["id"]) - set(test["id"])
    if missing_ids:
        errors.append(f"Missing id values from submission. Sample: {sorted(missing_ids)[:10]}")
    if extra_ids:
        errors.append(f"Extra id values not present in test.csv. Sample: {sorted(extra_ids)[:10]}")

    if not submission["id"].reset_index(drop=True).equals(test["id"].reset_index(drop=True)):
        errors.append("Submission id order does not match test.csv order")

    if not pd.api.types.is_numeric_dtype(submission["finishing_position"]):
        errors.append(f"finishing_position must be numeric, got {submission['finishing_position'].dtype}")
        return errors

    invalid_range = submission.loc[~submission["finishing_position"].between(1, 20), EXPECTED_COLUMNS]
    if len(invalid_range):
        errors.append(f"Invalid finishing_position outside [1, 20]. Sample: {invalid_range.head(10).to_dict('records')}")

    non_integer_positions = submission.loc[
        submission["finishing_position"].notna() & (submission["finishing_position"] % 1 != 0),
        EXPECTED_COLUMNS,
    ]
    if len(non_integer_positions):
        errors.append(
            "Non-integer finishing_position values found. "
            f"Sample: {non_integer_positions.head(10).to_dict('records')}"
        )

    merged = test[["id", "raceId", "driverId"]].merge(submission, on="id", how="left", validate="one_to_one")
    if merged["finishing_position"].isna().any():
        errors.append("Some test rows did not receive predictions after id merge")

    for race_id, race_df in merged.groupby("raceId", sort=True):
        positions = race_df["finishing_position"]
        duplicate_positions = positions[positions.duplicated()].dropna().astype(int).unique().tolist()
        if duplicate_positions:
            errors.append(f"RaceId {race_id} has duplicate finishing positions: {duplicate_positions}")

        expected_positions = set(range(1, len(race_df) + 1))
        actual_positions = set(positions.dropna().astype(int).tolist())
        missing_positions = sorted(expected_positions - actual_positions)
        extra_positions = sorted(actual_positions - expected_positions)
        if missing_positions:
            errors.append(f"RaceId {race_id} is missing rank number(s): {missing_positions}")
        if extra_positions:
            errors.append(f"RaceId {race_id} has non-sequential/out-of-race rank number(s): {extra_positions}")

    return errors


def main() -> None:
    errors = validate_submission()
    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print(f"* {error}")
        raise SystemExit(1)

    print("SUBMISSION VALID")


if __name__ == "__main__":
    main()
