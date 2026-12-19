"""Train, tune, compare and package the heart-disease classifiers.

    python -m src.train            # full grid search
    python -m src.train --quick    # tiny grids, used by tests / smoke runs

Each candidate model gets one MLflow parent run (best params, CV + test
metrics, plots, the fitted pipeline) and one nested child run per grid point.
The model with the best cross-validated ROC-AUC is saved to models/ and
registered in the MLflow model registry.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from src import config, evaluate
from src.data import load_clean, split_xy
from src.features import build_pipeline

log = logging.getLogger(__name__)

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
SELECTION_METRIC = "roc_auc"


def candidate_models(quick: bool = False) -> dict[str, tuple]:
    """name -> (estimator, param_grid). Grid keys are prefixed with the pipeline step."""
    seed = config.RANDOM_STATE
    if quick:
        return {
            "logistic_regression": (LogisticRegression(max_iter=2000), {"model__alpha": [10.0, 1.0]}),
            "random_forest": (
                RandomForestClassifier(n_estimators=50, random_state=seed),
                {"model__max_depth": [3, None]},
            ),
        }
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=5000),
            {
                # alpha is the regularisation strength (alpha = 1 / C in older scikit-learn).
                "model__alpha": [100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "random_forest": (
            RandomForestClassifier(random_state=seed, n_jobs=1),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [3, 5, None],
                "model__min_samples_leaf": [1, 3, 5],
                "model__max_features": ["sqrt", 0.5],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=seed),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [2, 3],
                "model__subsample": [0.8, 1.0],
            },
        ),
    }


def _log_grid_children(search: GridSearchCV, model_name: str) -> None:
    """One nested MLflow run per hyper-parameter combination."""
    results = search.cv_results_
    for i, params in enumerate(results["params"]):
        with mlflow.start_run(run_name=f"{model_name}-grid-{i:02d}", nested=True):
            mlflow.set_tag("stage", "grid_search")
            mlflow.log_params({k.replace("model__", ""): v for k, v in params.items()})
            metrics = {}
            for metric in SCORING:
                metrics[f"cv_{metric}_mean"] = float(results[f"mean_test_{metric}"][i])
                metrics[f"cv_{metric}_std"] = float(results[f"std_test_{metric}"][i])
            mlflow.log_metrics(metrics)


def _importances(pipeline) -> tuple[list[str], list[float]] | None:
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        return names, list(model.feature_importances_)
    if hasattr(model, "coef_"):
        return names, list(model.coef_.ravel())
    return None


def train_one(name, estimator, grid, X_train, y_train, X_test, y_test, workdir: Path) -> dict:
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    search = GridSearchCV(
        build_pipeline(estimator),
        grid,
        scoring=SCORING,
        refit=SELECTION_METRIC,
        cv=cv,
        n_jobs=-1,
    )

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"stage": "model", "model_family": name})
        search.fit(X_train, y_train)
        _log_grid_children(search, name)

        best = search.best_estimator_
        best_index = search.best_index_
        cv_metrics = {
            f"cv_{m}": float(search.cv_results_[f"mean_test_{m}"][best_index]) for m in SCORING
        }
        cv_metrics.update(
            {f"cv_{m}_std": float(search.cv_results_[f"std_test_{m}"][best_index]) for m in SCORING}
        )

        y_pred = best.predict(X_test)
        y_proba = best.predict_proba(X_test)[:, 1]
        test_metrics = {f"test_{k}": v for k, v in evaluate.classification_metrics(y_test, y_pred, y_proba).items()}

        mlflow.log_params({k.replace("model__", ""): v for k, v in search.best_params_.items()})
        mlflow.log_params(
            {
                "cv_folds": config.CV_FOLDS,
                "test_size": config.TEST_SIZE,
                "random_state": config.RANDOM_STATE,
                "grid_size": len(search.cv_results_["params"]),
                "n_train": len(X_train),
                "n_test": len(X_test),
            }
        )
        mlflow.log_metrics({**cv_metrics, **test_metrics})

        title = f"{name} - test set"
        cm_path = evaluate.plot_confusion_matrix(y_test, y_pred, title, workdir / f"{name}_confusion_matrix.png")
        roc_path = evaluate.plot_roc_curve(y_test, y_proba, title, workdir / f"{name}_roc_curve.png")
        mlflow.log_artifact(str(cm_path), "plots")
        mlflow.log_artifact(str(roc_path), "plots")

        importance = _importances(best)
        if importance:
            imp_path = evaluate.plot_feature_importance(
                *importance, f"{name} - feature weights", workdir / f"{name}_feature_importance.png"
            )
            mlflow.log_artifact(str(imp_path), "plots")

        mlflow.log_text(
            classification_report(y_test, y_pred, target_names=evaluate.LABELS), "classification_report.txt"
        )
        cv_table = pd.DataFrame(search.cv_results_).filter(regex="^(params|mean_test_|std_test_|rank_test_roc_auc)")
        mlflow.log_text(cv_table.to_csv(index=False), "cv_results.csv")

        model_info = mlflow.sklearn.log_model(
            best,
            name="model",
            serialization_format="cloudpickle",
            signature=infer_signature(X_train, best.predict(X_train)),
            input_example=X_train.head(3),
        )
        log.info("%s: cv_roc_auc=%.4f test_roc_auc=%.4f", name, cv_metrics["cv_roc_auc"], test_metrics["test_roc_auc"])

    return {
        "name": name,
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
        "pipeline": best,
        "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        "cv": cv_metrics,
        "test": test_metrics,
        "y_proba": y_proba,
    }


def run(
    quick: bool = False,
    tracking_uri: str | None = None,
    model_dir: Path | str = config.MODEL_DIR,
    report_dir: Path | str = config.REPORT_DIR,
    register: bool = True,
) -> dict:
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "figures").mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri or config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    df = load_clean()
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, (estimator, grid) in candidate_models(quick).items():
            results.append(train_one(name, estimator, grid, X_train, y_train, X_test, y_test, Path(tmp)))

        # Selection uses cross-validated ROC-AUC only; the test set stays an
        # honest estimate because it never influences which model is chosen.
        best = max(results, key=lambda r: r["cv"][f"cv_{SELECTION_METRIC}"])

        comparison = pd.DataFrame(
            [{"model": r["name"], **r["cv"], **r["test"], "selected": r is best} for r in results]
        ).sort_values(f"cv_{SELECTION_METRIC}", ascending=False)
        comparison.to_csv(report_dir / "model_comparison.csv", index=False)
        evaluate.plot_roc_comparison(
            {r["name"]: (y_test, r["y_proba"]) for r in results}, report_dir / "figures" / "roc_comparison.png"
        )

        version = None
        with mlflow.start_run(run_id=best["run_id"]):
            mlflow.set_tag("selected", "true")
            mlflow.log_artifact(str(report_dir / "model_comparison.csv"), "comparison")
            mlflow.log_artifact(str(report_dir / "figures" / "roc_comparison.png"), "comparison")
        if register:
            registered = mlflow.register_model(best["model_uri"], config.REGISTERED_MODEL_NAME)
            version = str(registered.version)

    joblib.dump(best["pipeline"], model_dir / "model.joblib")
    metadata = {
        "model_name": best["name"],
        "model_version": version or "unregistered",
        "mlflow_run_id": best["run_id"],
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "features": config.FEATURES,
        "best_params": best["best_params"],
        "cv_metrics": best["cv"],
        "test_metrics": best["test"],
        "selection_metric": f"cv_{SELECTION_METRIC}",
        "training_ranges": {
            c: [float(X_train[c].min()), float(X_train[c].max())] for c in config.NUMERIC_FEATURES
        },
        "sample_input": json.loads(X_test.iloc[0].to_json()),
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    (report_dir / "metrics.json").write_text(
        json.dumps({r["name"]: {**r["cv"], **r["test"]} for r in results}, indent=2)
    )

    log.info("selected %s -> %s", best["name"], model_dir / "model.joblib")
    return {"best": best["name"], "comparison": comparison, "metadata": metadata}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train and package the heart-disease model")
    parser.add_argument("--quick", action="store_true", help="tiny grids for a fast smoke run")
    parser.add_argument("--no-register", action="store_true", help="skip the MLflow model registry")
    args = parser.parse_args()
    outcome = run(quick=args.quick, register=not args.no_register)
    print()
    print(outcome["comparison"].round(4).to_string(index=False))
    print(f"\nSelected model: {outcome['best']}")
