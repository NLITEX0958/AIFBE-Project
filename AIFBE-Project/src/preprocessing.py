import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X_sample: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    num_cols = X_sample.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_sample.columns if c not in num_cols]

    transformers = []
    if num_cols:
        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))

    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


class CollinearityEliminator(BaseEstimator, TransformerMixin):
    def __init__(self, enabled: bool = False, threshold: float = 0.95):
        self.enabled = enabled
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n_features = X.shape[1]
        if not self.enabled or n_features <= 1:
            self.keep_indices_ = np.arange(n_features)
            return self

        stds = np.std(X, axis=0)
        valid = [i for i in range(n_features) if stds[i] >= 1e-12]
        if len(valid) <= 1:
            self.keep_indices_ = np.array(valid if valid else [0], dtype=int)
            return self

        corr_matrix = np.abs(np.corrcoef(X[:, valid], rowvar=False))
        keep_local = []
        for i in range(len(valid)):
            if not any(corr_matrix[i, j] >= self.threshold for j in keep_local):
                keep_local.append(i)

        self.keep_indices_ = np.array([valid[i] for i in keep_local], dtype=int)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, self.keep_indices_]


class LRAttributeSelector(BaseEstimator, TransformerMixin):
    def __init__(self, method: str = "None", ridge_alpha: float = 1e-4):
        self.method = method
        self.ridge_alpha = ridge_alpha

    @staticmethod
    def _fast_ridge(X_sub: np.ndarray, y: np.ndarray, alpha: float):
        x_mean = X_sub.mean(axis=0)
        y_mean = y.mean()
        Xc = X_sub - x_mean
        yc = y - y_mean
        k = X_sub.shape[1]
        A = Xc.T @ Xc + max(alpha, 1e-6) * np.eye(k)
        b = Xc.T @ yc
        try:
            coef = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(A, b, rcond=None)[0]
        preds = y_mean + Xc @ coef
        return coef, preds

    @classmethod
    def _aic(cls, X_sub: np.ndarray, y: np.ndarray, alpha: float) -> float:
        n, k = X_sub.shape
        _, preds = cls._fast_ridge(X_sub, y, alpha)
        rss = max(float(np.sum((y - preds) ** 2)), 1e-12)
        return n * np.log(rss / n) + 2 * (k + 1)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        _, n_features = X.shape

        if self.method == "None" or n_features <= 1:
            self.selected_indices_ = np.arange(n_features)
            return self

        if self.method == "M5":
            current = list(range(n_features))
            best_aic = self._aic(X[:, current], y, self.ridge_alpha)

            while len(current) > 1:
                coef, _ = self._fast_ridge(X[:, current], y, self.ridge_alpha)
                stds = np.std(X[:, current], axis=0)
                drop_pos = int(np.argmin(np.abs(coef) * stds))
                candidate = current[:drop_pos] + current[drop_pos + 1:]
                cand_aic = self._aic(X[:, candidate], y, self.ridge_alpha)
                if cand_aic < best_aic:
                    best_aic = cand_aic
                    current = candidate
                else:
                    break
            self.selected_indices_ = np.array(current, dtype=int)

        elif self.method == "Greedy":
            remaining = list(range(n_features))
            selected = []
            best_aic = np.inf

            while remaining:
                best_feat = None
                best_cand_aic = best_aic
                for f in remaining:
                    cand = selected + [f]
                    cand_aic = self._aic(X[:, cand], y, self.ridge_alpha)
                    if cand_aic < best_cand_aic:
                        best_cand_aic = cand_aic
                        best_feat = f
                if best_feat is not None:
                    selected.append(best_feat)
                    remaining.remove(best_feat)
                    best_aic = best_cand_aic
                else:
                    break
            self.selected_indices_ = np.array(selected if selected else [0], dtype=int)
        else:
            self.selected_indices_ = np.arange(n_features)

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, self.selected_indices_]