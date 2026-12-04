"""Permutation Feature Importance wrapper for HistGradientBoostingClassifier."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


class PermutationExplainerWrapper:
    """Wrapper around sklearn.inspection.permutation_importance."""

    def __init__(
        self,
        model,
        feature_names: Sequence[str],
        scoring: str = "roc_auc",
        n_repeats: int = 10,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        self.scoring = scoring
        self.n_repeats = n_repeats
        self.random_state = random_state
        self.n_jobs = n_jobs

    def explain_global(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        random_state: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (importances_mean, importances_std) of shape (n_features,)."""
        seed = self.random_state if random_state is None else random_state
        res = permutation_importance(
            self.model,
            X,
            y,
            scoring=self.scoring,
            n_repeats=self.n_repeats,
            random_state=seed,
            n_jobs=self.n_jobs,
        )
        return np.asarray(res.importances_mean, dtype=float), np.asarray(
            res.importances_std, dtype=float
        )

