"""Training pipeline with Hopsworks Feature Store + Model Registry (TODO.md item 7).

Trains the same RandomForest pipeline as `src/training_pipeline.py`, but:
  * the training data comes from the Hopsworks feature view `heizoel24_weekly`
    (feature store instead of the S3 parquet),
  * the model is additionally registered in the Hopsworks Model Registry
    (MLflow logging unchanged, optional S3 export for the legacy inference app).

Bewertet wird über mehrere Jahre, freigegeben nach derselben Regel wie beim
Vorwärtsmodell (src/backtest.py), registriert wird ein Modell, das auf allen Zeilen mit
Label trainiert ist.

Läuft NICHT mehr jede Nacht (k8s/training-cronjob.yaml): Das Modell war seit Einführung
des Gates nie besser als "nächste Woche ist heutiger Preis". Zum Ausprobieren von Hand:

Run:
    python src/hw_training_pipeline.py
"""

import os
import sys
import tempfile
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from backtest import (
    log_to_mlflow,
    promotion_gate,
    report,
    run_backtest,
    summary,
    yearly_folds,
)
from hw_config import (
    FEATURES,
    FEATURE_VIEW_NAME,
    FEATURE_VIEW_VERSION,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI_DEFAULT,
    MODEL_FILE_NAME,
    MODEL_NAME,
    N_ESTIMATORS,
    RANDOM_STATE,
    TEST_SIZE,
    login,
    weekly_model_features,
)
from model_artifact import write_model_features
from model_contract import (
    DELTA_TARGET,
    LEVEL_TARGET,
    MIN_DRIVER_COVERAGE,
    TARGET_HORIZON_DAYS,
    ContractError,
    ModelContract,
)
from training_pipeline import (
    build_model,
    get_s3_options,
    save_contract_to_s3,
    save_model_to_s3,
    score_predictions,
)


def encode_features(X: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover - removed
    """Deprecated: integer-coding categoricals is no longer part of the contract.

    The persisted pipeline one-hot encodes `season` from the raw strings, so the
    vocabulary is keyed by category name. Integer coding here produced a
    position-keyed model that silently degraded whenever the serving side coded
    "Frühling" differently. Kept only so stale imports fail loudly at the call
    site rather than producing a wrong model.
    """
    raise ContractError(
        "encode_features() was removed: pass raw category strings to build_model()"
    )



def register_model(project, model, mse: float, features: list | None = None,
                   contract: ModelContract | None = None):
    """Register the model in the Hopsworks Model Registry.

    Hopsworks 5.x model registry: `Model.save(model_folder)` uploads a folder
    of model files as the model artifact. With `id=None` a new model is
    created, and with `version=None` the next version number is assigned
    automatically (1, 2, 3, ...).

    `features` is written as a sidecar file so the inference app knows exactly
    which feature-view columns this model expects (see src/model_artifact.py).
    The full `contract` (target, horizon, categorical vocabulary) travels next to
    the pickle so serving can validate a request before calling predict().
    """
    from hsml.model import Model

    with tempfile.TemporaryDirectory(prefix="hw_model_") as tmp:
        model_dir = Path(tmp) / MODEL_NAME
        model_dir.mkdir()
        joblib.dump(model, model_dir / MODEL_FILE_NAME)
        if features:
            write_model_features(model_dir, MODEL_NAME, features, contract)

        registry = project.get_model_registry()
        reg_model = Model(
            id=None,
            name=MODEL_NAME,
            description="RandomForest pipeline -> target_week_change (heizoel24, weekly)",
            framework="SKLEARN",
            metrics={"level_mse": float(mse)},
            # The default model registry id equals the project id; it must be
            # passed explicitly, otherwise Model.save() builds the REST path
            # with registry id None and the backend returns 404.
            model_registry_id=registry.model_registry_id,
        )
        return reg_model.save(str(model_dir))


def backtest_weekly_model(frame: pd.DataFrame, model_inputs: list[str], folds: list):
    """Bewertet das Wochenmodell über mehrere Testjahre, siehe src/backtest.py."""

    def fit_predict(train: pd.DataFrame, test: pd.DataFrame):
        model = build_model(train[model_inputs])
        model.fit(train[model_inputs], train[DELTA_TARGET])
        return model.predict(test[model_inputs])

    return run_backtest(
        frame, folds, fit_predict, level_target=LEVEL_TARGET, price_col="current_price"
    )


def main() -> int:
    # 1) Training data from the Hopsworks feature view
    project = login()
    fs = project.get_feature_store()
    fv = fs.get_feature_view(FEATURE_VIEW_NAME, version=FEATURE_VIEW_VERSION)
    X_split_train, X_split_test, y_split_train, y_split_test = fv.train_test_split(
        test_size=TEST_SIZE
    )

    # The feature group also holds the most recent dates whose 7-day-ahead
    # label is NULL (stored for serving, see hw_feature_pipeline.py); rows
    # without a label are useless for training and are dropped here.
    def _drop_unlabeled(X: pd.DataFrame, y) -> tuple:
        y = pd.DataFrame(y)
        keep = y.iloc[:, 0].notna().to_numpy()
        return X[keep], y[keep]

    n_total = len(y_split_train) + len(y_split_test)
    X_split_train, y_split_train = _drop_unlabeled(X_split_train, y_split_train)
    X_split_test, y_split_test = _drop_unlabeled(X_split_test, y_split_test)
    print(f"feature view rows: {n_total}, dropped {n_total - len(y_split_train) - len(y_split_test)} rows without a label")

    # 2) Model feature columns: the config says which drivers should be used,
    #    the feature view says what is actually available. Driver columns that
    #    the view does not have (yet) are reported and skipped instead of
    #    failing the training.
    wanted = weekly_model_features()
    missing = [col for col in wanted if col not in X_split_train.columns]
    if missing:
        print(f"WARNING: feature view '{FEATURE_VIEW_NAME}' v{FEATURE_VIEW_VERSION} lacks {missing}")
    model_features = [col for col in wanted if col in X_split_train.columns]
    driver_features = [col for col in model_features if col not in FEATURES]
    if "date" not in X_split_train.columns:
        raise ContractError(
            f"feature view '{FEATURE_VIEW_NAME}' does not expose 'date'; the split "
            f"and the point-in-time seasonal index both require it"
        )

    # 3) fv.train_test_split() shuffles, which leaks the future into training. Der Aufruf
    #    holt darum nur die Daten; aufgeteilt wird nach Jahren in src/backtest.py.
    frame = pd.concat([X_split_train, X_split_test], ignore_index=True)
    frame[LEVEL_TARGET] = pd.concat(
        [pd.DataFrame(y_split_train), pd.DataFrame(y_split_test)], ignore_index=True
    ).iloc[:, 0].to_numpy()

    # Core features must be complete; DRIVER columns may be NULL. A driver is
    # NULL on a day when its source did not publish (the market series exists on
    # trading days only) or before the series started, and the feature pipeline
    # already carried the last past value for up to DRIVER_CARRY_DAYS days.
    # Requiring every driver non-null - what this pipeline used to do - deleted
    # 81 % of the labelled rows (8 659 -> 1 615), left the forest 1 292 training
    # rows and was the main reason the weekly model lost to persistence. The
    # forward pipeline has treated drivers as optional all along.
    core_features = [col for col in model_features if col not in driver_features]
    frame = frame.dropna(subset=core_features + [LEVEL_TARGET]).sort_values("date").reset_index(
        drop=True
    )
    dates = pd.to_datetime(frame["date"])
    if dates.duplicated().any():
        raise ContractError(
            f"doppelte Tage im Feature View, z. B. {dates[dates.duplicated()].dt.date.unique()[:5]}"
        )
    folds = yearly_folds(dates, dates + pd.Timedelta(days=TARGET_HORIZON_DAYS))

    # A driver present on only a sliver of the history is not a driver, it is a
    # column of mostly-NULL values the forest will split on. What decides that is
    # coverage WHERE THE MODEL IS JUDGED, not over the whole history: the Rhine
    # series starts 2020-06 while the price history starts 2003, so a driver can
    # be NULL on 73 % of all rows and still be present on most evaluated days.
    # Dropping it for that would throw away the only physical signal the model
    # has; keeping a driver that is absent in the hold-out is the mistake this
    # guard exists for (Kaub: WSV publishes ~30 days).
    unusable = []
    # "Hold-out" sind hier alle Tage der Testjahre.
    holdout = frame.loc[np.logical_or.reduce([fold.test for fold in folds])]
    for col in driver_features:
        overall = float(frame[col].notna().mean()) if len(frame) else 0.0
        in_holdout = float(holdout[col].notna().mean()) if len(holdout) else 0.0
        if in_holdout < MIN_DRIVER_COVERAGE:
            unusable.append((col, overall, in_holdout))
    if unusable:
        print(
            "driver features dropped for missing coverage in the hold-out "
            f"(< {MIN_DRIVER_COVERAGE:.0%}): "
            + ", ".join(f"{col}=all {all_share:.1%}/hold-out {hold_share:.1%}"
                        for col, all_share, hold_share in unusable)
        )
        model_features = [col for col in model_features if col not in {c for c, _, _ in unusable}]
        driver_features = [col for col in model_features if col not in core_features]
    model_inputs = model_features + (["date"] if "date" not in model_features else [])

    frame[DELTA_TARGET] = frame[LEVEL_TARGET] - frame["current_price"]

    print(f"driver features used: {len(driver_features)} ({', '.join(driver_features)})")

    # 4) Bewertung über mehrere Jahre und Entscheid
    result = backtest_weekly_model(frame, model_inputs, folds)
    metrics = score_predictions(result.test, result.predicted_delta)
    gate_ok, reason = promotion_gate(result)

    # 5) MLflow; bei Freigabe Schlusstraining auf allen Zeilen mit Label
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or MLFLOW_TRACKING_URI_DEFAULT
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    model = None
    with mlflow.start_run():
        mlflow.log_params(
            {
                "model_type": "Pipeline(ExpandingSeasonalIndex + ColumnTransformer + RandomForestRegressor)",
                "target": DELTA_TARGET,
                "n_estimators": N_ESTIMATORS,
                "random_state": RANDOM_STATE,
                "data_source": f"hopsworks feature view {FEATURE_VIEW_NAME} v{FEATURE_VIEW_VERSION}",
                "n_features": len(model_features),
                "driver_features": ",".join(driver_features) or "none",
                "labeled_rows": len(frame),
                "last_date": str(dates.max().date()),
            }
        )
        for key in ("level_mse", "level_r2", "delta_mse", "delta_r2"):
            mlflow.log_metric(key, metrics[key])
        for name, value in metrics["baselines"].items():
            mlflow.log_metric(f"baseline_level_mse_{name}", value)

        # Contextual buckets: the evaluated rows split by how much the price
        # actually moved. In a week that did not move, nothing beats "no change";
        # the signal a model adds lives in the weeks that did. Reporting only the
        # average hides which of the two the model is failing on.
        for name, bucket in metrics["buckets"].items():
            mlflow.log_metric(f"level_mse_{name}", bucket["level_mse"])
            mlflow.log_metric(f"persistence_mse_{name}", bucket["persistence_mse"])
            mlflow.log_metric(f"skill_vs_persistence_{name}", bucket["skill"])
        log_to_mlflow(result, gate_ok)

        if gate_ok:
            # Autolog erst hier: So protokolliert MLflow genau das Modell, das auch
            # registriert wird, und nicht jedes Zwischenmodell der Bewertung.
            mlflow.autolog()
            model = build_model(frame[model_inputs])
            model.fit(frame[model_inputs], frame[DELTA_TARGET])

    mse = metrics["level_mse"]
    print(f"Level MSE: {mse:.2f} (R2 {metrics['level_r2']:.3f})")
    print(report(result))
    for name, bucket in metrics["buckets"].items():
        print(
            f"  {name:8s}: {bucket['rows']:5d} rows, MSE {bucket['level_mse']:7.2f} "
            f"vs persistence {bucket['persistence_mse']:7.2f} (skill {bucket['skill']:.3f})"
        )

    # Promotion gate: never register or export a model that is not better than
    # 'next week's price is today's price'.
    if not gate_ok:
        print(
            f"PROMOTION BLOCKED: {reason}; nichts registriert, kein S3-Export.",
            file=sys.stderr,
        )
        return 2
    print(f"Freigegeben: {reason}. Neu trainiert auf allen {len(frame)} Zeilen.")

    # 6) Register in the Hopsworks Model Registry (auto versioning)
    contract = ModelContract(
        features=model_inputs,
        target=DELTA_TARGET,
        level_target=LEVEL_TARGET,
        horizon_days=TARGET_HORIZON_DAYS,
        extra={
            "driver_features": driver_features,
            "n_estimators": N_ESTIMATORS,
            "trained_until": str(dates.max().date()),
            "backtest": summary(result),
        },
    )
    registered = register_model(project, model, mse, model_inputs, contract)
    print(f"Registered '{MODEL_NAME}' (version {registered.version}) in the Hopsworks Model Registry")

    # 7) Optional: export to S3 for the legacy inference app
    #    (skipped gracefully when no cluster access is available). The contract
    #    sidecar goes with the pickle: without it the app cannot tell this delta
    #    model from a pre-contract level model.
    try:
        s3_options = get_s3_options()
        save_model_to_s3(model, s3_options)
        save_contract_to_s3(contract, s3_options)
    except Exception as e:
        print(f"Note: S3 export skipped: {e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
