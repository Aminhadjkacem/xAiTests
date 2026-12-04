"""SHAP (TreeExplainer) wrapper for HistGradientBoostingClassifier."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import shap


class ShapExplainerWrapper:
    """Wrapper around shap.TreeExplainer supporting observational and interventional modes."""

    def __init__(
        self,
        model,
        feature_names: Sequence[str],
        background_data: pd.DataFrame | np.ndarray | None = None,
    ) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        if background_data is None:
            self.explainer = shap.TreeExplainer(model)
        else:
            self.explainer = shap.TreeExplainer(
                model,
                data=background_data,
                feature_perturbation="interventional",
            )

    def explain_local(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return local SHAP attributions (n_samples, n_features) for positive class ('Bad')."""
        X_df = (
            X
            if isinstance(X, pd.DataFrame)
            else pd.DataFrame(X, columns=self.feature_names)
        )
        sv = self.explainer.shap_values(X_df)
        arr = np.asarray(sv, dtype=float)
        if arr.ndim == 3:
            # In case a multiclass shape (n, p, 2) is ever returned
            arr = arr[:, :, 1]
        return arr

    def explain_global(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return global importance as mean absolute SHAP value per feature."""
        local_sv = self.explain_local(X)
        return np.mean(np.abs(local_sv), axis=0)

