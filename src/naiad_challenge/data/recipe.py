"""Recettes explicites : fenêtre passée, transformations ordonnées, agrégation."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Qualified:
    code: str = "1"

    def __post_init__(self):
        if not isinstance(self.code, str) or not self.code:
            raise ValueError("Code de remarque source requis.")


@dataclass(frozen=True)
class Latest:
    n: int = 3

    def __post_init__(self):
        if not isinstance(self.n, int) or isinstance(self.n, bool) or self.n < 1:
            raise ValueError("Latest.n doit être un entier positif.")


@dataclass(frozen=True)
class Trim:
    low: float = 0.1
    high: float = 0.9
    min_count: int = 5

    def __post_init__(self):
        if (
            not 0 <= self.low < self.high <= 1
            or not isinstance(self.min_count, int)
            or isinstance(self.min_count, bool)
            or self.min_count < 1
        ):
            raise ValueError("Quantiles ou effectif minimum invalides.")


@dataclass(frozen=True)
class Winsor(Trim):
    pass


@dataclass(frozen=True)
class Recipe:
    days: int
    lag: int = 0
    aggregation: str = "mean"
    steps: tuple = ()
    recency_days: float = 90.0

    def __post_init__(self):
        if any(
            not isinstance(x, int) or isinstance(x, bool) or x < 0
            for x in [self.days, self.lag]
        ):
            raise ValueError("days et lag doivent être des entiers non négatifs.")
        if self.aggregation not in ["mean", "last", "median", "recency"]:
            raise ValueError("Agrégation inconnue.")
        if not math.isfinite(self.recency_days) or self.recency_days <= 0:
            raise ValueError("Constante de récence positive requise.")
        if not isinstance(self.steps, tuple) or any(
            not isinstance(s, (Qualified, Latest, Trim, Winsor)) for s in self.steps
        ):
            raise ValueError("steps doit être un tuple de transformations autorisées.")

    def encode(self, remarks):
        # Chaque ligne : opération, paramètre 1, paramètre 2, effectif minimum.
        rows = []
        for step in self.steps:
            if isinstance(step, Qualified):
                if step.code not in remarks:
                    raise ValueError(f"Remarque source inconnue : {step.code}")
                rows.append([1, remarks[step.code], 0, 0])
            elif isinstance(step, Latest):
                rows.append([2, step.n, 0, 0])
            elif isinstance(step, Winsor):
                rows.append([4, step.low, step.high, step.min_count])
            else:
                rows.append([3, step.low, step.high, step.min_count])
        import numpy as np

        return np.array(rows, dtype=np.float64).reshape(-1, 4)
