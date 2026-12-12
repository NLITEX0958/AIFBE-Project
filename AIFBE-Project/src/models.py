import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from src.preprocessing import build_preprocessor, CollinearityEliminator, LRAttributeSelector


class M5PRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        max_depth: int = 6,
        min_samples_leaf: int = 12,
        min_samples_split: int = 24,
        ridge_alpha: float = 1.0,
        ccp_alpha: float = 0.0,
        random_state: int = 42,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.ridge_alpha = ridge_alpha
        self.ccp_alpha = ccp_alpha
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        self.tree_ = DecisionTreeRegressor(
            max_depth=int(self.max_depth) if self.max_depth is not None else None,
            min_samples_leaf=max(2, int(self.min_samples_leaf)),
            min_samples_split=max(4, int(self.min_samples_split)),
            ccp_alpha=max(0.0, float(self.ccp_alpha)),
            random_state=self.random_state,
        )
        self.tree_.fit(X, y)

        self.global_model_ = Ridge(alpha=max(float(self.ridge_alpha), 1e-5))
        self.global_model_.fit(X, y)

        leaf_ids = self.tree_.apply(X)
        self.leaf_models_ = {}
        for leaf in np.unique(leaf_ids):
            mask = leaf_ids == leaf
            X_leaf, y_leaf = X[mask], y[mask]
            if len(y_leaf) >= 3 and np.std(y_leaf) > 1e-12:
                model = Ridge(alpha=max(float(self.ridge_alpha), 1e-5))
                model.fit(X_leaf, y_leaf)
                self.leaf_models_[leaf] = model
            else:
                self.leaf_models_[leaf] = float(np.mean(y_leaf))

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        leaf_ids = self.tree_.apply(X)
        preds = np.zeros(X.shape[0], dtype=float)

        for leaf in np.unique(leaf_ids):
            mask = leaf_ids == leaf
            model = self.leaf_models_.get(leaf, self.global_model_)
            if isinstance(model, float):
                preds[mask] = model
            else:
                preds[mask] = model.predict(X[mask])
        return preds


def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    denom = np.where(np.abs(y_true) < 1e-8, 1e-8, np.abs(y_true))
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

    return {"R2": r2, "MAE": mae, "RMSE": rmse, "MAPE": mape}


def build_model_pipeline(model_name: str, X_sample: pd.DataFrame, params: dict = None, random_state: int = 42) -> Pipeline:
    params = params or {}

    if model_name == "LR":
        ridge_val = float(params.get("ridge", 0.0))
        eliminate_collinear = bool(params.get("eliminate_collinear", False))
        attr_method = str(params.get("attribute_selection", "None"))
        fit_intercept = bool(params.get("fit_intercept", True))

        if ridge_val <= 1e-7:
            reg = LinearRegression(fit_intercept=fit_intercept)
        else:
            reg = Ridge(alpha=ridge_val, fit_intercept=fit_intercept)

        return Pipeline([
            ("prep", build_preprocessor(X_sample, scale_numeric=True)),
            ("collinear", CollinearityEliminator(enabled=eliminate_collinear, threshold=0.95)),
            ("attr_sel", LRAttributeSelector(method=attr_method, ridge_alpha=max(ridge_val, 1e-4))),
            ("model", reg),
        ])

    elif model_name == "M5P":
        reg = M5PRegressor(
            max_depth=int(params.get("max_depth", 6)),
            min_samples_leaf=int(params.get("min_samples_leaf", 12)),
            min_samples_split=int(params.get("min_samples_split", 24)),
            ridge_alpha=float(params.get("ridge_alpha", 1.0)),
            ccp_alpha=float(params.get("ccp_alpha", 0.0)),
            random_state=random_state,
        )
        return Pipeline([
            ("prep", build_preprocessor(X_sample, scale_numeric=True)),
            ("model", reg),
        ])

    elif model_name == "RF":
        max_depth = params.get("max_depth", None)
        if max_depth is not None and int(max_depth) <= 0:
            max_depth = None
        reg = RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 100)),
            max_depth=int(max_depth) if max_depth is not None else None,
            min_samples_split=int(params.get("min_samples_split", 2)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            max_features=params.get("max_features", 1.0),
            random_state=random_state,
            n_jobs=1,
        )
        return Pipeline([
            ("prep", build_preprocessor(X_sample, scale_numeric=False)),
            ("model", reg),
        ])

    else:
        raise ValueError(f"Unknown model: {model_name}")


def evaluate_cv_and_test(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: dict = None,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict:
    pipe = build_model_pipeline(model_name, X_train, params=params, random_state=random_state)
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    cv_preds = cross_val_predict(pipe, X_train, y_train, cv=kf, n_jobs=1)
    cv_metrics = compute_metrics(y_train, cv_preds)

    pipe.fit(X_train, y_train)
    test_preds = pipe.predict(X_test)
    test_metrics = compute_metrics(y_test, test_preds)

    return {
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "y_test_pred": test_preds.tolist(),
        "pipeline": pipe,
    }