from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Tuple, Any, Dict
import joblib
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

@dataclass
class TreeConfig:
    max_depth: int = 8
    min_samples_leaf: int = 1
    criterion: str = "entropy"
    random_state: int = 42
    window_size: int = 8

class TreePredictor:
    def __init__(self, cfg: TreeConfig):
        self.cfg = cfg
        self._pipe: Pipeline | None = None
        self._labeler: LabelEncoder | None = None
        self.feature_cols = [f"s{i+1}" for i in range(cfg.window_size)]

    def _make_pipeline(self) -> Pipeline:
        pre = ColumnTransformer([("ohe", OneHotEncoder(handle_unknown="ignore"), self.feature_cols)],
                                remainder="drop")
        clf = DecisionTreeClassifier(
            criterion=self.cfg.criterion,
            max_depth=self.cfg.max_depth,
            min_samples_leaf=self.cfg.min_samples_leaf,
            random_state=self.cfg.random_state,
        )
        return Pipeline([("pre", pre), ("clf", clf)])

    def fit(self, X_windows: Sequence[Sequence[int]], y_next: Sequence[int]):
        X = pd.DataFrame(X_windows, columns=self.feature_cols).astype("category")
        self._labeler = LabelEncoder().fit(y_next)
        y_enc = self._labeler.transform(y_next)
        self._pipe = self._make_pipeline().fit(X, y_enc)
        return self

    def predict_symbol(self, window: Sequence[int]) -> int:
        X = pd.DataFrame([window], columns=self.feature_cols).astype("category")
        yhat_enc = self._pipe.predict(X)[0]
        return int(self._labeler.inverse_transform([yhat_enc])[0])

    def predict_symbols(self, windows: Sequence[Sequence[int]]) -> list[int]:
        X = pd.DataFrame(windows, columns=self.feature_cols).astype("category")
        yhat_enc = self._pipe.predict(X)
        return [int(x) for x in self._labeler.inverse_transform(yhat_enc)]

    def save(self, path: str):
        joblib.dump(
            {"cfg": self.cfg, "pipe": self._pipe, "labeler": self._labeler, "feature_cols": self.feature_cols},
            path
        )

    @classmethod
    def load(cls, path: str) -> "TreePredictor":
        obj = joblib.load(path)
        model = cls(obj["cfg"])
        model._pipe = obj["pipe"]
        model._labeler = obj["labeler"]
        model.feature_cols = obj["feature_cols"]
        return model

    def export_feature_names(self) -> list[str]:
        raw = self._pipe.named_steps["pre"].get_feature_names_out()
        pretty = []
        for n in raw:  # 'ohe__s3_17'
            tail = n.split("__")[-1]
            feat, cat = tail.split("_", 1)
            pretty.append(f"{feat} == {cat}")
        return pretty

    def sklearn_tree(self) -> DecisionTreeClassifier:
        return self._pipe.named_steps["clf"]
