"""A linear model stored as plain JSON, so the API can score it without scikit-learn.

training/train.py fits scikit-learn's LogisticRegression on the columns defined here
and saves the coefficients. Scoring uses the same `Column.raw`, so training and
serving build inputs the same way.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class Column:
    """One model input built from one feature.

    kind:
      number   the value as a float; a missing value becomes `fill` (error if no fill)
      missing  1 if the feature is missing, else 0
      flag     1 if the feature is true, else 0
      equals   1 if the feature equals `value`, else 0
      between  1 if low < feature <= high (a missing bound is open), else 0
    Inputs are standardized as (raw - mean) / scale before the coefficients apply.
    """
    name: str
    source: str
    kind: str
    value: Optional[str] = None
    fill: Optional[float] = None
    low: Optional[float] = None
    high: Optional[float] = None
    mean: float = 0.0
    scale: float = 1.0

    def raw(self, features: Mapping[str, Any]) -> float:
        v = features[self.source]
        if self.kind == "number":
            if v is not None:
                return float(v)
            if self.fill is None:
                raise ValueError(f"feature {self.source!r} is required but missing")
            return self.fill
        if self.kind == "missing":
            return 1.0 if v is None else 0.0
        if self.kind == "flag":
            return 1.0 if v else 0.0
        if self.kind == "equals":
            return 1.0 if v == self.value else 0.0
        if self.kind == "between":
            if v is None:
                raise ValueError(f"feature {self.source!r} is required but missing")
            return 1.0 if ((self.low is None or v > self.low)
                           and (self.high is None or v <= self.high)) else 0.0
        raise ValueError(f"unknown column kind {self.kind!r}")


@dataclass
class LinearModel:
    """Logistic regression. Binary models have one coefficient row, for classes[1]."""
    model: str
    version: str
    classes: list
    columns: list[Column]
    coef: list[list[float]]
    intercept: list[float]
    excluded_features: dict[str, str] = field(default_factory=dict)
    training: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

    @property
    def binary(self) -> bool:
        return len(self.coef) == 1

    def standardized(self, features: Mapping[str, Any]) -> list[float]:
        return [(c.raw(features) - c.mean) / c.scale for c in self.columns]

    def _scores(self, z: list[float]) -> list[float]:
        return [b + sum(w * x for w, x in zip(row, z)) for row, b in zip(self.coef, self.intercept)]

    def predict_proba(self, features: Mapping[str, Any]) -> dict:
        scores = self._scores(self.standardized(features))
        if self.binary:
            p = 1 / (1 + math.exp(-scores[0]))
            return {self.classes[0]: 1 - p, self.classes[1]: p}
        top = max(scores)
        exps = [math.exp(s - top) for s in scores]
        total = sum(exps)
        return {c: e / total for c, e in zip(self.classes, exps)}

    def contributions(self, features: Mapping[str, Any], cls=None) -> list[tuple[str, float]]:
        """How much each column pushes the score for `cls`, largest effect first.

        For a binary model `cls` is ignored: positive values push toward classes[1].
        For a multiclass model `cls` defaults to the most likely class.
        """
        z = self.standardized(features)
        if self.binary:
            row = self.coef[0]
        else:
            if cls is None:
                probs = self.predict_proba(features)
                cls = max(probs, key=probs.get)
            row = self.coef[self.classes.index(cls)]
        pushes = [(c.name, w * x) for c, w, x in zip(self.columns, row, z)]
        return sorted(pushes, key=lambda t: -abs(t[1]))

    def feature_contributions(self, features: Mapping[str, Any], cls=None) -> list[tuple[str, float]]:
        """contributions() added up per feature (its ranges, categories and missing
        flag together), largest effect first."""
        source = {c.name: c.source for c in self.columns}
        totals: dict[str, float] = {}
        for name, push in self.contributions(features, cls):
            totals[source[name]] = totals.get(source[name], 0.0) + push
        return sorted(totals.items(), key=lambda t: -abs(t[1]))

    def to_dict(self) -> dict:
        return {**asdict(self), "columns": [asdict(c) for c in self.columns]}

    @classmethod
    def from_dict(cls, data: dict) -> "LinearModel":
        return cls(**{**data, "columns": [Column(**c) for c in data["columns"]]})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "LinearModel":
        return cls.from_dict(json.loads(Path(path).read_text()))
