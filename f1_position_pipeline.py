from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.metrics import mean_absolute_error


DATA_DIR = Path("data")
TARGET = "finishing_position"
ID_COLS = ["raceId", "driverId"]
RANDOM_STATE = 42


"""
Latest verified local run output:

Engineered feature count: 54

Validation metrics
  train_continuous_mae: 4.35171
  valid_continuous_mae: 3.31135
  train_ranked_mae: 4.83110
  valid_ranked_mae: 3.46098

Submission is VALID
Wrote submission.csv
"""


def load_data(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load competition files and print a compact inspection."""
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample_submission = pd.read_csv(data_dir / "sample_submission.csv")

    print("Data inspection")
    for name, df in [("train", train), ("test", test), ("sample_submission", sample_submission)]:
        print(f"  {name}: shape={df.shape}")
        nulls = df.isna().sum()
        nulls = nulls[nulls > 0].sort_values(ascending=False)
        print(f"    null columns={len(nulls)}")
        if len(nulls):
            print(f"    top nulls={nulls.head(10).to_dict()}")

    return train, test, sample_submission


def _weighted_recent(values: pd.Series) -> float:
    """Weighted average for the last up-to-3 prior finishes; most recent gets highest weight."""
    arr = values.dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return np.nan
    weights = np.array([0.2, 0.3, 0.5])[-arr.size :]
    weights = weights / weights.sum()
    return float(np.dot(arr, weights))


def add_race_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features that only use rows from the same race and no target information."""
    df = df.copy()

    race = df.groupby("raceId", sort=False)
    max_grid = race["grid"].transform("max").replace(0, np.nan)
    df["race_driver_count"] = race["driverId"].transform("count")
    df["grid_normalized"] = df["grid"] / max_grid

    pole_time = race["best_qual_ms"].transform("min")
    df["qualifying_rank_per_race"] = race["best_qual_ms"].rank(method="min", ascending=True, na_option="bottom")
    df["qualifying_gap_from_pole"] = df["best_qual_ms"] - pole_time
    for col in ["q1_ms", "q2_ms", "q3_ms"]:
        session_best = race[col].transform("min")
        df[f"{col}_gap_from_fastest"] = df[col] - session_best

    # Championship context, normalized within the race grid.
    max_driver_points = race["prev_championship_points"].transform("max").replace(0, np.nan)
    max_constructor_points = race["prev_constructor_points"].transform("max").replace(0, np.nan)
    max_champ_pos = race["prev_championship_position"].transform("max").replace(0, np.nan)
    df["prev_championship_points_norm"] = df["prev_championship_points"] / max_driver_points
    df["prev_constructor_points_norm"] = df["prev_constructor_points"] / max_constructor_points
    df["prev_championship_position_norm"] = df["prev_championship_position"].replace(0, np.nan) / max_champ_pos

    # Teammate features: compare a driver with the other car(s) for the same constructor in the same race.
    team_race = df.groupby(["raceId", "constructorId"], sort=False)
    team_count = team_race["driverId"].transform("count")
    for col in ["grid", "best_qual_ms", "prev_championship_points", "rolling_avg_position"]:
        team_sum = team_race[col].transform("sum")
        team_mean = team_race[col].transform("mean")
        teammate_mean = (team_sum - df[col]) / (team_count - 1)
        teammate_mean = teammate_mean.where(team_count > 1, team_mean)
        df[f"teammate_{col}_mean"] = teammate_mean
        df[f"{col}_vs_teammate"] = df[col] - teammate_mean

    return df


def add_historical_features(combined: pd.DataFrame) -> pd.DataFrame:
    """
    Add chronology-safe driver and constructor history.

    Targets are shifted before rolling, so a row never uses its own finish. Test rows have
    missing targets and therefore use only the training history that came before them.
    """
    combined = combined.copy()
    combined["_orig_order"] = np.arange(len(combined))
    combined = combined.sort_values(["year", "round", "raceId", "driverId", "_orig_order"]).reset_index(drop=True)

    driver_group = combined.groupby("driverId", sort=False)[TARGET]
    constructor_group = combined.groupby("constructorId", sort=False)[TARGET]

    combined["driver_finish_last_race"] = driver_group.shift(1)
    combined["driver_avg_finish_last_3"] = driver_group.transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    combined["driver_weighted_recent_finish_last_3"] = driver_group.transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).apply(_weighted_recent, raw=False)
    )
    combined["weighted_recent_performance_last_3"] = combined["driver_weighted_recent_finish_last_3"]
    combined["driver_avg_finish_last_5"] = driver_group.transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )

    combined["constructor_avg_finish_last_5"] = constructor_group.transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    combined["constructor_finish_last_race"] = constructor_group.shift(1)

    combined = combined.sort_values("_orig_order").drop(columns=["_orig_order"]).reset_index(drop=True)
    return combined


def build_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Engineer all features on train/test together without using test labels."""
    train = train.copy()
    test = test.copy()
    train["_is_train"] = 1
    test["_is_train"] = 0
    test[TARGET] = np.nan

    combined = pd.concat([train, test], ignore_index=True, sort=False)
    combined = add_race_relative_features(combined)
    combined = add_historical_features(combined)

    # Helpful interactions for track and race context.
    combined["track_turn_density"] = combined["number_of_turns"] / combined["track_length_km"].replace(0, np.nan)
    combined["grid_x_track_length"] = combined["grid_normalized"] * combined["track_length_km"]
    combined["age_x_recent_form"] = combined["driver_age"] * combined["rolling_avg_position"]

    drop_cols = {"id", TARGET, "_is_train"}
    feature_cols = [
        col
        for col in combined.columns
        if col not in drop_cols and pd.api.types.is_numeric_dtype(combined[col])
    ]

    engineered_train = combined.loc[combined["_is_train"] == 1].drop(columns=["_is_train"]).reset_index(drop=True)
    engineered_test = combined.loc[combined["_is_train"] == 0].drop(columns=["_is_train", TARGET]).reset_index(drop=True)

    return engineered_train, engineered_test, feature_cols


def make_model(n_estimators: int = 4000) -> LGBMRegressor:
    return LGBMRegressor(
        objective="mae",
        metric="mae",
        n_estimators=n_estimators,
        learning_rate=0.025,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )


def scores_to_race_positions(frame: pd.DataFrame, score_col: str = "score") -> pd.Series:
    """Rank lower predicted scores as better positions within each race."""
    ranked = frame[["raceId", "driverId", score_col]].copy()
    ranked["_tie_break_grid"] = frame.get("grid", pd.Series(np.arange(len(frame)), index=frame.index))
    ranked["_row_order"] = np.arange(len(ranked))
    ranked = ranked.sort_values(["raceId", score_col, "_tie_break_grid", "driverId", "_row_order"])
    ranked["ranked_position"] = ranked.groupby("raceId").cumcount() + 1
    return ranked.sort_values("_row_order")["ranked_position"].astype(int).reset_index(drop=True)


def validate_submission(submission_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Raise ValueError if the generated submission violates competition constraints."""
    expected_cols = ["raceId", "driverId", "finishing_position"]
    if list(submission_df.columns) != expected_cols:
        raise ValueError(f"Invalid columns. Expected exactly {expected_cols}, got {list(submission_df.columns)}")
    if len(submission_df) != len(test_df):
        raise ValueError(f"Row count mismatch. submission={len(submission_df)}, test={len(test_df)}")
    if submission_df[expected_cols].isna().any().any():
        raise ValueError("Submission contains null values")
    if submission_df.duplicated(["raceId", "driverId"]).any():
        raise ValueError("Submission contains duplicate (raceId, driverId) rows")
    if not submission_df["finishing_position"].between(1, 20).all():
        raise ValueError("finishing_position must be in the range 1-20")

    test_keys = test_df[["raceId", "driverId"]].reset_index(drop=True)
    submission_keys = submission_df[["raceId", "driverId"]].reset_index(drop=True)
    if not submission_keys.equals(test_keys):
        raise ValueError("Submission raceId/driverId rows must match test.csv rows exactly and in order")

    duplicate_positions = submission_df.groupby("raceId")["finishing_position"].apply(lambda s: s.duplicated().any())
    if duplicate_positions.any():
        bad_races = duplicate_positions[duplicate_positions].index.tolist()[:10]
        raise ValueError(f"Duplicate positions found within race(s): {bad_races}")

    print("Submission is VALID")


def train_validate(
    train: pd.DataFrame,
    feature_cols: Iterable[str],
) -> tuple[LGBMRegressor, dict[str, float]]:
    """Time-based validation: train <= 2018, validate 2019-2022."""
    train_mask = train["year"] <= 2018
    valid_mask = train["year"].between(2019, 2022)
    features = list(feature_cols)

    x_train = train.loc[train_mask, features]
    y_train = train.loc[train_mask, TARGET]
    x_valid = train.loc[valid_mask, features]
    y_valid = train.loc[valid_mask, TARGET]

    model = make_model()
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_valid, y_valid)],
        callbacks=[early_stopping(stopping_rounds=150, verbose=False), log_evaluation(period=200)],
    )

    train_scores = model.predict(x_train, num_iteration=model.best_iteration_)
    valid_scores = model.predict(x_valid, num_iteration=model.best_iteration_)

    train_eval = train.loc[train_mask, ["raceId", "driverId", "grid"]].copy()
    valid_eval = train.loc[valid_mask, ["raceId", "driverId", "grid"]].copy()
    train_eval["score"] = train_scores
    valid_eval["score"] = valid_scores

    train_ranked = scores_to_race_positions(train_eval)
    valid_ranked = scores_to_race_positions(valid_eval)

    metrics = {
        "train_continuous_mae": mean_absolute_error(y_train, train_scores),
        "valid_continuous_mae": mean_absolute_error(y_valid, valid_scores),
        "train_ranked_mae": mean_absolute_error(y_train, train_ranked),
        "valid_ranked_mae": mean_absolute_error(y_valid, valid_ranked),
    }

    return model, metrics


def train_final_model(train: pd.DataFrame, feature_cols: Iterable[str], best_iteration: int | None) -> LGBMRegressor:
    """Refit on all labeled data before producing the final test submission."""
    n_estimators = int(best_iteration or 1500)
    final_model = make_model(n_estimators=max(n_estimators, 200))
    final_model.fit(train[list(feature_cols)], train[TARGET])
    return final_model


def make_submission(model: LGBMRegressor, test: pd.DataFrame, feature_cols: Iterable[str], output_path: Path) -> pd.DataFrame:
    test_scores = model.predict(test[list(feature_cols)])
    pred_frame = test[["raceId", "driverId", "grid"]].copy()
    pred_frame["score"] = test_scores
    positions = scores_to_race_positions(pred_frame)
    submission = test[["raceId", "driverId"]].copy()
    submission["finishing_position"] = positions.astype(int)
    submission.to_csv(output_path, index=False)
    return submission


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    train_raw, test_raw, _ = load_data()

    # Validation features mask all holdout targets before historical rolling features are built.
    # This keeps the 2019-2022 validation block fully unseen by driver/constructor history.
    train_for_validation = train_raw.copy()
    train_for_validation.loc[train_for_validation["year"] > 2018, TARGET] = np.nan
    validation_train, _, validation_feature_cols = build_features(train_for_validation, test_raw)
    validation_train[TARGET] = train_raw[TARGET]

    # Final features may use every available training label, then predict 2023-2024 test rows.
    train, test, feature_cols = build_features(train_raw, test_raw)
    if feature_cols != validation_feature_cols:
        raise RuntimeError("Validation and final feature columns diverged unexpectedly")
    print(f"Engineered feature count: {len(feature_cols)}")

    validation_model, metrics = train_validate(validation_train, feature_cols)
    print("Validation metrics")
    for key, value in metrics.items():
        print(f"  {key}: {value:.5f}")

    final_model = train_final_model(train, feature_cols, validation_model.best_iteration_)
    submission = make_submission(final_model, test, feature_cols, Path("submission.csv"))
    validate_submission(submission, test_raw)
    print("Wrote submission.csv")


if __name__ == "__main__":
    main()
