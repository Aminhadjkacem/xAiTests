"""LIME (LimeTabularExplainer) wrapper for HELOC HistGradientBoostingClassifier.

Note on HELOC missing values:
LimeTabularExplainer's internal quartile discretizer and truncated-normal sampler
raise ValueError when NaNs are present in training_data or query instances.
To handle HELOC's masked special codes (-9, -8, -7 -> NaN) without data leakage,
missing entries are imputed strictly from the training split (median by default,
or sampled training values when testing background sensitivity), while the 8
`__special` binary indicator columns are declared as categorical_features.
"""

from __future__ import annotations

from typing import Sequence

import lime.lime_tabular
import numpy as np
import pandas as pd


class LimeExplainerWrapper:
    """Wrapper around lime.lime_tabular.LimeTabularExplainer."""

    def __init__(
        self,
        model,
        X_train: pd.DataFrame,
        random_state: int = 42,
        num_samples: int = 1000,
        discretize_continuous: bool = True,
        fill_values: pd.Series | None = None,
        sample_around_instance: bool = False,
    ) -> None:
        self.model = model
        self.feature_names = list(X_train.columns)
        self.n_features = len(self.feature_names)
        self.num_samples = num_samples
        self.random_state = random_state

        # Strictly training-derived fill values (median by default)
        self.fill_values = (
            X_train.median() if fill_values is None else fill_values
        )
        X_train_filled = X_train.fillna(self.fill_values)

        self.categorical_features = [
            i for i, col in enumerate(self.feature_names) if col.endswith("__special")
        ]

        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train_filled.values,
            feature_names=self.feature_names,
            class_names=["Good", "Bad"],
            categorical_features=self.categorical_features,
            mode="classification",
            discretize_continuous=discretize_continuous,
            sample_around_instance=sample_around_instance,
            random_state=random_state,
        )

    def _predict_fn(self, arr: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(arr, columns=self.feature_names)
        return self.model.predict_proba(df)

    def explain_instance_weights(self, row: pd.Series | np.ndarray, num_samples: int | None = None) -> np.ndarray:
        """Return signed LIME weights (n_features,) for class 1 ('Bad') for one row."""
        if isinstance(row, pd.Series):
            arr = row.fillna(self.fill_values).values.astype(float)
        else:
            s = pd.Series(row, index=self.feature_names).fillna(self.fill_values)
            arr = s.values.astype(float)

        n_samp = self.num_samples if num_samples is None else num_samples
        exp = self.explainer.explain_instance(
            data_row=arr,
            predict_fn=self._predict_fn,
            labels=(1,),
            num_features=self.n_features,
            num_samples=n_samp,
        )
        weights = np.zeros(self.n_features, dtype=float)
        for feat_idx, w in exp.as_map()[1]:
            weights[feat_idx] = float(w)
        return weights

    def explain_local(
        self,
        X: pd.DataFrame,
        num_samples: int | None = None,
    ) -> np.ndarray:
        """Return local LIME weights (n_samples, n_features) for class 1 ('Bad')."""
        X_filled = X.fillna(self.fill_values)
        arr_all = X_filled.values.astype(float)
        n_samp = self.num_samples if num_samples is None else num_samples
        out = np.zeros((len(arr_all), self.n_features), dtype=float)
        for i, row in enumerate(arr_all):
            exp = self.explainer.explain_instance(
                data_row=row,
                predict_fn=self._predict_fn,
                labels=(1,),
                num_features=self.n_features,
                num_samples=n_samp,
            )
            for feat_idx, w in exp.as_map()[1]:
                out[i, feat_idx] = float(w)
        return out

    def explain_global(
        self,
        X: pd.DataFrame,
        num_samples: int | None = None,
    ) -> np.ndarray:
        """Return global importance as mean absolute LIME weight across rows in X."""
        local_w = self.explain_local(X, num_samples=num_samples)
        return np.mean(np.abs(local_w), axis=0)

