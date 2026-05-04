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
FEATURE_EXCLUDE_FROM_MODEL = {
    # Engineered for audit/experimentation, but they hurt the strict 2019-2022 holdout ranking.
    "avg_finish_vs_teammate_last5",
    "avg_position_change_last5",
    "weighted_position_change_last3",
    "constructor_position_change_last3",
    "circuit_avg_position_change",
    "circuit_abs_position_change",
}
ENSEMBLE_WEIGHTS = {
    "rankpct": 0.4493584427775144,
    "l2": 0.25233400320898963,
    "log": 0.08009150692754359,
    "y2000": 0.12536156024317544,
    "base": 0.09285448684277679,
}


MODEL_CONFIGS = {
    "rankpct": {
        "params": {
            "objective": "mae",
            "learning_rate": 0.025,
            "num_leaves": 31,
            "min_child_samples": 20,
            "reg_lambda": 2.0,
            "colsample_bytree": 0.85,
            "subsample": 0.85,
        },
        "target": "rankpct",
        "min_year": None,
    },
    "l2": {
        "params": {
            "objective": "regression",
            "metric": "mae",
            "learning_rate": 0.025,
            "num_leaves": 31,
            "min_child_samples": 20,
            "reg_lambda": 2.0,
            "colsample_bytree": 0.85,
            "subsample": 0.85,
        },
        "target": "position",
        "min_year": None,
    },
    "log": {
        "params": {
            "objective": "mae",
            "learning_rate": 0.025,
            "num_leaves": 31,
            "min_child_samples": 20,
            "reg_lambda": 2.0,
            "colsample_bytree": 0.85,
            "subsample": 0.85,
        },
        "target": "log_position",
        "min_year": None,
    },
    "y2000": {
        "params": {
            "objective": "mae",
            "learning_rate": 0.025,
            "num_leaves": 31,
            "min_child_samples": 20,
            "reg_lambda": 2.0,
            "colsample_bytree": 0.85,
            "subsample": 0.85,
        },
        "target": "position",
        "min_year": 2000,
    },
    "base": {
        "params": {
            "objective": "mae",
            "learning_rate": 0.025,
            "num_leaves": 31,
            "min_child_samples": 20,
            "reg_lambda": 2.0,
            "colsample_bytree": 0.85,
            "subsample": 0.85,
        },
        "target": "position",
        "min_year": None,
    },
}


"""
Latest verified local run output before Kaggle-format export update:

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

    df["qual_diff_teammate"] = df["best_qual_ms_vs_teammate"]
    df["grid_diff_teammate"] = df["grid_vs_teammate"]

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

    team_race = combined.groupby(["raceId", "constructorId"], sort=False)
    team_count = team_race["driverId"].transform("count")
    teammate_finish_mean = (team_race[TARGET].transform("sum") - combined[TARGET]) / (team_count - 1)
    teammate_finish_mean = teammate_finish_mean.where(team_count > 1, np.nan)
    combined["_finish_vs_teammate_current"] = combined[TARGET] - teammate_finish_mean
    combined["_position_change_current"] = combined[TARGET] - combined["grid"]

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
    combined["avg_finish_vs_teammate_last5"] = combined.groupby("driverId", sort=False)[
        "_finish_vs_teammate_current"
    ].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    combined["avg_position_change_last5"] = combined.groupby("driverId", sort=False)[
        "_position_change_current"
    ].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    combined["weighted_position_change_last3"] = combined.groupby("driverId", sort=False)[
        "_position_change_current"
    ].transform(lambda s: s.shift(1).rolling(3, min_periods=1).apply(_weighted_recent, raw=False))

    combined["constructor_avg_finish_last_5"] = constructor_group.transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    combined["constructor_avg_finish_last_3"] = constructor_group.transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    combined["constructor_avg_finish_prev_3"] = constructor_group.transform(
        lambda s: s.shift(4).rolling(3, min_periods=1).mean()
    )
    combined["constructor_momentum_last3"] = (
        combined["constructor_avg_finish_last_3"] - combined["constructor_avg_finish_prev_3"]
    )
    combined["constructor_position_change_last3"] = combined.groupby("constructorId", sort=False)[
        "_position_change_current"
    ].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    combined["constructor_finish_last_race"] = constructor_group.shift(1)

    combined["circuit_avg_position_change"] = combined.groupby("circuitId", sort=False)[
        "_position_change_current"
    ].transform(lambda s: s.shift(1).expanding(min_periods=3).mean())
    combined["circuit_abs_position_change"] = combined.groupby("circuitId", sort=False)[
        "_position_change_current"
    ].transform(lambda s: s.abs().shift(1).expanding(min_periods=3).mean())

    combined = (
        combined.sort_values("_orig_order")
        .drop(columns=["_orig_order", "_finish_vs_teammate_current", "_position_change_current"])
        .reset_index(drop=True)
    )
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
    combined["historical_overtaking_proxy"] = combined["circuit_abs_position_change"] / combined[
        "race_driver_count"
    ].replace(0, np.nan)
    combined["grid_importance_proxy"] = combined["track_turn_density"] / (
        combined["historical_overtaking_proxy"].fillna(combined["historical_overtaking_proxy"].median()) + 0.05
    )

    bad_grid = combined["grid_normalized"]
    bad_form = combined["rolling_avg_position"] / combined["race_driver_count"].replace(0, np.nan)
    weak_constructor = combined["constructor_avg_finish_last_3"] / combined["race_driver_count"].replace(0, np.nan)
    teammate_deficit = combined["avg_finish_vs_teammate_last5"].clip(lower=0) / combined[
        "race_driver_count"
    ].replace(0, np.nan)
    combined["dnf_risk_proxy"] = pd.concat(
        [bad_grid, bad_form, weak_constructor, teammate_deficit], axis=1
    ).mean(axis=1)

    drop_cols = {"id", TARGET, "_is_train"}
    feature_cols = [
        col
        for col in combined.columns
        if col not in drop_cols
        and col not in FEATURE_EXCLUDE_FROM_MODEL
        and pd.api.types.is_numeric_dtype(combined[col])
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


def make_config_model(config_name: str, n_estimators: int = 3000) -> LGBMRegressor:
    config = MODEL_CONFIGS[config_name]
    return LGBMRegressor(
        n_estimators=n_estimators,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
        **config["params"],
    )


def get_training_target(train: pd.DataFrame, target_kind: str) -> pd.Series:
    if target_kind == "position":
        return train[TARGET]
    if target_kind == "log_position":
        return np.log1p(train[TARGET])
    if target_kind == "rankpct":
        race_max = train.groupby("raceId")[TARGET].transform("max").replace(0, np.nan)
        return train[TARGET] / race_max
    raise ValueError(f"Unknown target kind: {target_kind}")


def scores_to_race_positions(frame: pd.DataFrame, score_col: str = "score") -> pd.Series:
    """Rank lower predicted scores as better positions within each race."""
    ranked = frame[["raceId", "driverId", score_col]].copy()
    ranked["_tie_break_grid"] = frame.get("grid", pd.Series(np.arange(len(frame)), index=frame.index))
    ranked["_row_order"] = np.arange(len(ranked))
    ranked = ranked.sort_values(["raceId", score_col, "_tie_break_grid", "driverId", "_row_order"])
    ranked["ranked_position"] = ranked.groupby("raceId").cumcount() + 1
    return ranked.sort_values("_row_order")["ranked_position"].astype(int).reset_index(drop=True)


def blend_model_ranks(frame: pd.DataFrame, prediction_map: dict[str, np.ndarray]) -> pd.Series:
    """Convert each model score to race ranks, then blend ranks as the final ordering score."""
    blended = np.zeros(len(frame), dtype=float)
    total_weight = 0.0
    for name, weight in ENSEMBLE_WEIGHTS.items():
        model_frame = frame[["raceId", "driverId", "grid"]].copy()
        model_frame["score"] = prediction_map[name]
        model_rank = scores_to_race_positions(model_frame).to_numpy(dtype=float)
        blended += weight * model_rank
        total_weight += weight
    return pd.Series(blended / total_weight, index=frame.index, name="ensemble_rank_score")


def validate_ranked_predictions(submission_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Raise ValueError if the detailed ranked predictions violate race-level constraints."""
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


def validate_kaggle_submission(submission_df: pd.DataFrame, sample_submission: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Validate the actual Kaggle upload file against sample_submission.csv."""
    expected_cols = list(sample_submission.columns)
    if list(submission_df.columns) != expected_cols:
        raise ValueError(f"Invalid Kaggle columns. Expected exactly {expected_cols}, got {list(submission_df.columns)}")
    if len(submission_df) != len(sample_submission):
        raise ValueError(f"Kaggle row count mismatch. submission={len(submission_df)}, sample={len(sample_submission)}")
    if submission_df.isna().any().any():
        raise ValueError("Kaggle submission contains null values")
    if not submission_df["id"].reset_index(drop=True).equals(test_df["id"].reset_index(drop=True)):
        raise ValueError("Kaggle submission id values must match test.csv exactly and in order")
    if submission_df["id"].duplicated().any():
        raise ValueError("Kaggle submission contains duplicate id values")
    if not pd.api.types.is_numeric_dtype(submission_df["finishing_position"]):
        raise ValueError("finishing_position must be numeric")
    if not submission_df["finishing_position"].between(1, 20).all():
        raise ValueError("finishing_position must be in the range 1-20")

    print("Kaggle submission is VALID")


def train_validate(
    train: pd.DataFrame,
    feature_cols: Iterable[str],
) -> tuple[dict[str, LGBMRegressor], dict[str, float], dict[str, int]]:
    """Time-based validation: train <= 2018, validate 2019-2022."""
    train_mask = train["year"] <= 2018
    valid_mask = train["year"].between(2019, 2022)
    features = list(feature_cols)

    y_train_position = train.loc[train_mask, TARGET]
    x_valid = train.loc[valid_mask, features]
    y_valid = train.loc[valid_mask, TARGET]

    models: dict[str, LGBMRegressor] = {}
    train_predictions: dict[str, np.ndarray] = {}
    valid_predictions: dict[str, np.ndarray] = {}
    best_iterations: dict[str, int] = {}

    for config_name, config in MODEL_CONFIGS.items():
        model_train_mask = train_mask.copy()
        if config["min_year"] is not None:
            model_train_mask &= train["year"] >= config["min_year"]

        target = get_training_target(train, config["target"])
        model = make_config_model(config_name)
        model.fit(
            train.loc[model_train_mask, features],
            target.loc[model_train_mask],
            eval_set=[(x_valid, target.loc[valid_mask])],
            callbacks=[early_stopping(stopping_rounds=150, verbose=False), log_evaluation(period=0)],
        )

        models[config_name] = model
        best_iterations[config_name] = int(model.best_iteration_ or model.n_estimators)
        train_predictions[config_name] = model.predict(
            train.loc[train_mask, features],
            num_iteration=model.best_iteration_,
        )
        valid_predictions[config_name] = model.predict(x_valid, num_iteration=model.best_iteration_)

    train_eval = train.loc[train_mask, ["raceId", "driverId", "grid"]].copy()
    valid_eval = train.loc[valid_mask, ["raceId", "driverId", "grid"]].copy()

    train_eval["score"] = blend_model_ranks(train_eval, train_predictions)
    valid_eval["score"] = blend_model_ranks(valid_eval, valid_predictions)
    train_ranked = scores_to_race_positions(train_eval)
    valid_ranked = scores_to_race_positions(valid_eval)

    primary_train_scores = train_predictions["base"]
    primary_valid_scores = valid_predictions["base"]

    metrics = {
        "train_primary_continuous_mae": mean_absolute_error(y_train_position, primary_train_scores),
        "valid_primary_continuous_mae": mean_absolute_error(y_valid, primary_valid_scores),
        "train_ensemble_ranked_mae": mean_absolute_error(y_train_position, train_ranked),
        "valid_ranked_mae": mean_absolute_error(y_valid, valid_ranked),
    }

    return models, metrics, best_iterations


def train_final_models(
    train: pd.DataFrame,
    feature_cols: Iterable[str],
    best_iterations: dict[str, int],
) -> dict[str, LGBMRegressor]:
    """Refit all ensemble members on the available labeled data."""
    features = list(feature_cols)
    final_models: dict[str, LGBMRegressor] = {}
    for config_name, config in MODEL_CONFIGS.items():
        train_mask = pd.Series(True, index=train.index)
        if config["min_year"] is not None:
            train_mask &= train["year"] >= config["min_year"]

        n_estimators = max(best_iterations.get(config_name, 300), 100)
        model = make_config_model(config_name, n_estimators=n_estimators)
        target = get_training_target(train, config["target"])
        model.fit(train.loc[train_mask, features], target.loc[train_mask])
        final_models[config_name] = model
    return final_models


def make_submission(
    models: dict[str, LGBMRegressor],
    test: pd.DataFrame,
    feature_cols: Iterable[str],
    output_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred_frame = test[["raceId", "driverId", "grid"]].copy()
    prediction_map = {
        name: model.predict(test[list(feature_cols)])
        for name, model in models.items()
    }
    pred_frame["score"] = blend_model_ranks(pred_frame, prediction_map)
    positions = scores_to_race_positions(pred_frame)

    detailed_submission = test[["raceId", "driverId"]].copy()
    detailed_submission["finishing_position"] = positions.astype(int)
    detailed_submission.to_csv("submission_detailed.csv", index=False)

    kaggle_submission = test[["id"]].copy()
    kaggle_submission["finishing_position"] = positions.astype(int)
    kaggle_submission.to_csv(output_path, index=False)
    kaggle_submission.to_csv("kaggle_submission.csv", index=False)
    return kaggle_submission, detailed_submission


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    train_raw, test_raw, sample_submission = load_data()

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

    _, metrics, best_iterations = train_validate(validation_train, feature_cols)
    print("Validation metrics")
    for key, value in metrics.items():
        print(f"  {key}: {value:.5f}")

    final_models = train_final_models(train, feature_cols, best_iterations)
    kaggle_submission, detailed_submission = make_submission(final_models, test, feature_cols, Path("submission.csv"))
    validate_ranked_predictions(detailed_submission, test_raw)
    validate_kaggle_submission(kaggle_submission, sample_submission, test_raw)
    print("Wrote submission.csv")
    print("Wrote kaggle_submission.csv")
    print("Wrote submission_detailed.csv")


if __name__ == "__main__":
    main()
