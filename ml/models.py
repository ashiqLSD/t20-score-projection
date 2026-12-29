"""Pure-Python machine learning regressors for T20 score projection.

Implements from scratch (zero third-party dependencies):
- StandardScaler (z-score normalization with safe zero-variance handling)
- RidgeRegression (L2-regularized linear regression solved via Gauss-Jordan elimination)
- RegressionTree (CART variance-reduction tree with quantile threshold search)
- RandomForestRegressor (bagged trees with random feature subsampling + feature importance)
- GradientBoostingRegressor (sequential residual boosting with learning-rate shrinkage)

All models support lossless JSON serialization and deserialization.
"""

from __future__ import annotations

import math
import random
from typing import Any


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve Ax = b using Gauss-Jordan elimination with partial pivoting."""
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-12:
            continue
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        scale = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= scale

        for r in range(n):
            if r != col:
                factor = aug[r][col]
                if factor != 0.0:
                    for j in range(col, n + 1):
                        aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


class StandardScaler:
    """Feature-wise mean/std scaler."""

    def __init__(self, means: list[float] | None = None, stds: list[float] | None = None):
        self.means = means or []
        self.stds = stds or []

    def fit(self, x: list[list[float]]) -> "StandardScaler":
        n_rows = len(x)
        n_cols = len(x[0])
        self.means = []
        self.stds = []
        for j in range(n_cols):
            m = sum(row[j] for row in x) / n_rows
            var = sum((row[j] - m) ** 2 for row in x) / n_rows
            self.means.append(m)
            self.stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
        return self

    def transform_row(self, row: list[float]) -> list[float]:
        return [(row[j] - self.means[j]) / self.stds[j] for j in range(len(row))]

    def transform(self, x: list[list[float]]) -> list[list[float]]:
        return [self.transform_row(row) for row in x]

    def to_dict(self) -> dict[str, Any]:
        return {"means": [round(v, 8) for v in self.means], "stds": [round(v, 8) for v in self.stds]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StandardScaler":
        return cls(means=list(data["means"]), stds=list(data["stds"]))


class RidgeRegression:
    """Closed-form L2-regularized linear regression on standardized features."""

    def __init__(self, alpha: float = 8.0):
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.intercept: float = 0.0
        self.weights: list[float] = []

    def fit(self, x: list[list[float]], y: list[float]) -> "RidgeRegression":
        self.scaler.fit(x)
        xs = self.scaler.transform(x)
        n_rows = len(xs)
        n_cols = len(xs[0])
        self.intercept = _mean(y)
        yc = [yi - self.intercept for yi in y]

        # Normal equations: (X^T X + alpha I) w = X^T y_centered
        xtx = [[0.0] * n_cols for _ in range(n_cols)]
        xty = [0.0] * n_cols

        for i in range(n_rows):
            row = xs[i]
            yi = yc[i]
            for j in range(n_cols):
                rj = row[j]
                xty[j] += rj * yi
                for k in range(j, n_cols):
                    xtx[j][k] += rj * row[k]

        for j in range(n_cols):
            xtx[j][j] += self.alpha
            for k in range(j):
                xtx[j][k] = xtx[k][j]

        self.weights = _solve_linear_system(xtx, xty)
        return self

    def predict_one(self, row: list[float]) -> float:
        rs = self.scaler.transform_row(row)
        return self.intercept + sum(w * v for w, v in zip(self.weights, rs))

    def predict(self, x: list[list[float]]) -> list[float]:
        return [self.predict_one(row) for row in x]

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "scaler": self.scaler.to_dict(),
            "intercept": round(self.intercept, 6),
            "weights": [round(w, 6) for w in self.weights],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RidgeRegression":
        model = cls(alpha=float(data["alpha"]))
        model.scaler = StandardScaler.from_dict(data["scaler"])
        model.intercept = float(data["intercept"])
        model.weights = [float(w) for w in data["weights"]]
        return model


class RegressionTree:
    """Fast CART regression tree using quantile threshold search."""

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_leaf: int = 10,
        max_features: int | None = None,
        rng: random.Random | None = None,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = rng or random.Random(42)
        self.tree: dict[str, Any] = {}
        self.feature_importances: dict[int, float] = {}

    def fit(self, x: list[list[float]], y: list[float], indices: list[int] | None = None) -> "RegressionTree":
        if indices is None:
            indices = list(range(len(x)))
        n_features = len(x[0])
        self.feature_importances = {}
        self.tree = self._build(x, y, indices, depth=0, n_features=n_features)
        return self

    def _build(
        self,
        x: list[list[float]],
        y: list[float],
        indices: list[int],
        depth: int,
        n_features: int,
    ) -> dict[str, Any]:
        n = len(indices)
        sum_y = sum(y[i] for i in indices)
        mean_y = sum_y / n

        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return {"v": round(mean_y, 5)}

        sum_sq = sum(y[i] * y[i] for i in indices)
        total_sse = sum_sq - (sum_y * sum_y) / n
        if total_sse <= 1e-6:
            return {"v": round(mean_y, 5)}

        if self.max_features is not None and self.max_features < n_features:
            cand_features = self.rng.sample(range(n_features), self.max_features)
        else:
            cand_features = list(range(n_features))

        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0

        # Evaluate up to 7 quantile thresholds per candidate feature for fast + accurate splits.
        for f_idx in cand_features:
            col_vals = [x[i][f_idx] for i in indices]
            sorted_vals = sorted(col_vals)
            if sorted_vals[0] == sorted_vals[-1]:
                continue

            thresholds: list[float] = []
            step = max(1, n // 8)
            prev_t = sorted_vals[0]
            for pos in range(step, n - step + 1, step):
                t = sorted_vals[pos]
                if t > prev_t:
                    thresholds.append(t)
                    prev_t = t

            for thresh in thresholds:
                left_n = 0
                left_sum = 0.0
                for idx_pos, v in enumerate(col_vals):
                    if v <= thresh:
                        left_n += 1
                        left_sum += y[indices[idx_pos]]
                right_n = n - left_n
                if left_n < self.min_samples_leaf or right_n < self.min_samples_leaf:
                    continue
                right_sum = sum_y - left_sum
                # Maximizing (left_sum^2/left_n + right_sum^2/right_n) minimizes SSE.
                score = (left_sum * left_sum) / left_n + (right_sum * right_sum) / right_n
                gain = score - (sum_y * sum_y) / n
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f_idx
                    best_thresh = thresh

        if best_feat == -1 or best_gain <= 1e-5:
            return {"v": round(mean_y, 5)}

        self.feature_importances[best_feat] = self.feature_importances.get(best_feat, 0.0) + best_gain
        left_idx = [i for i in indices if x[i][best_feat] <= best_thresh]
        right_idx = [i for i in indices if x[i][best_feat] > best_thresh]

        return {
            "f": best_feat,
            "t": round(best_thresh, 6),
            "l": self._build(x, y, left_idx, depth + 1, n_features),
            "r": self._build(x, y, right_idx, depth + 1, n_features),
        }

    @staticmethod
    def _eval_node(node: dict[str, Any], row: list[float]) -> float:
        while "f" in node:
            node = node["l"] if row[node["f"]] <= node["t"] else node["r"]
        return node["v"]

    def predict_one(self, row: list[float]) -> float:
        return self._eval_node(self.tree, row)

    def predict(self, x: list[list[float]]) -> list[float]:
        return [self._eval_node(self.tree, row) for row in x]

    def to_dict(self) -> dict[str, Any]:
        return self.tree

    @classmethod
    def from_dict(cls, tree_data: dict[str, Any]) -> "RegressionTree":
        t = cls()
        t.tree = tree_data
        return t


class RandomForestRegressor:
    """Bagged ensemble of CART regression trees with feature subsampling."""

    def __init__(
        self,
        n_estimators: int = 28,
        max_depth: int = 8,
        min_samples_leaf: int = 10,
        max_features_ratio: float = 0.65,
        sample_ratio: float = 0.72,
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features_ratio = max_features_ratio
        self.sample_ratio = sample_ratio
        self.seed = seed
        self.trees: list[RegressionTree] = []
        self.feature_importances: list[float] = []

    def fit(self, x: list[list[float]], y: list[float]) -> "RandomForestRegressor":
        rng = random.Random(self.seed)
        n = len(x)
        n_features = len(x[0])
        max_features = max(2, int(round(n_features * self.max_features_ratio)))
        sample_size = max(50, int(round(n * self.sample_ratio)))

        imp_totals = [0.0] * n_features
        self.trees = []
        for _ in range(self.n_estimators):
            idx = [rng.randrange(n) for _ in range(sample_size)]
            tree = RegressionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_features,
                rng=rng,
            )
            tree.fit(x, y, idx)
            self.trees.append(tree)
            for f_idx, gain in tree.feature_importances.items():
                imp_totals[f_idx] += gain

        total_imp = sum(imp_totals) or 1.0
        self.feature_importances = [v / total_imp for v in imp_totals]
        return self

    def predict_one(self, row: list[float]) -> float:
        return sum(t.predict_one(row) for t in self.trees) / len(self.trees)

    def predict_std_one(self, row: list[float]) -> float:
        preds = [t.predict_one(row) for t in self.trees]
        m = sum(preds) / len(preds)
        var = sum((p - m) ** 2 for p in preds) / len(preds)
        return math.sqrt(var)

    def predict(self, x: list[list[float]]) -> list[float]:
        return [self.predict_one(row) for row in x]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "feature_importances": [round(v, 6) for v in self.feature_importances],
            "trees": [t.to_dict() for t in self.trees],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RandomForestRegressor":
        model = cls(
            n_estimators=int(data["n_estimators"]),
            max_depth=int(data["max_depth"]),
            min_samples_leaf=int(data["min_samples_leaf"]),
        )
        model.feature_importances = [float(v) for v in data.get("feature_importances", [])]
        model.trees = [RegressionTree.from_dict(td) for td in data["trees"]]
        return model


class GradientBoostingRegressor:
    """Sequential residual boosting with regression trees."""

    def __init__(
        self,
        n_estimators: int = 42,
        learning_rate: float = 0.14,
        max_depth: int = 4,
        min_samples_leaf: int = 16,
        subsample: float = 0.80,
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.seed = seed
        self.init_value: float = 0.0
        self.trees: list[RegressionTree] = []
        self.feature_importances: list[float] = []
        self.training_curve: list[float] = []

    def fit(self, x: list[list[float]], y: list[float]) -> "GradientBoostingRegressor":
        rng = random.Random(self.seed)
        n = len(x)
        n_features = len(x[0])
        self.init_value = _mean(y)
        preds = [self.init_value] * n
        sub_n = max(60, int(round(n * self.subsample)))

        imp_totals = [0.0] * n_features
        self.trees = []
        self.training_curve = []

        for _ in range(self.n_estimators):
            residuals = [y[i] - preds[i] for i in range(n)]
            idx = rng.sample(range(n), sub_n) if sub_n < n else list(range(n))
            tree = RegressionTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max(4, int(round(n_features * 0.8))),
                rng=rng,
            )
            tree.fit(x, residuals, idx)
            self.trees.append(tree)
            for f_idx, gain in tree.feature_importances.items():
                imp_totals[f_idx] += gain

            for i in range(n):
                preds[i] += self.learning_rate * tree.predict_one(x[i])

            train_rmse = math.sqrt(sum((y[i] - preds[i]) ** 2 for i in range(n)) / n)
            self.training_curve.append(round(train_rmse, 3))

        total_imp = sum(imp_totals) or 1.0
        self.feature_importances = [v / total_imp for v in imp_totals]
        return self

    def predict_one(self, row: list[float]) -> float:
        val = self.init_value
        lr = self.learning_rate
        for tree in self.trees:
            val += lr * tree.predict_one(row)
        return val

    def predict(self, x: list[list[float]]) -> list[float]:
        return [self.predict_one(row) for row in x]

    def to_dict(self) -> dict[str, Any]:
        return {
            "init_value": round(self.init_value, 6),
            "learning_rate": self.learning_rate,
            "n_estimators": len(self.trees),
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "feature_importances": [round(v, 6) for v in self.feature_importances],
            "training_curve": self.training_curve,
            "trees": [t.to_dict() for t in self.trees],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GradientBoostingRegressor":
        model = cls(
            n_estimators=int(data["n_estimators"]),
            learning_rate=float(data["learning_rate"]),
            max_depth=int(data["max_depth"]),
            min_samples_leaf=int(data["min_samples_leaf"]),
        )
        model.init_value = float(data["init_value"])
        model.feature_importances = [float(v) for v in data.get("feature_importances", [])]
        model.training_curve = [float(v) for v in data.get("training_curve", [])]
        model.trees = [RegressionTree.from_dict(td) for td in data["trees"]]
        return model
