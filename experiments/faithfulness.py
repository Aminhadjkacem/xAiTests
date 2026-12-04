"""Experiment 2: Faithfulness Evaluation on HELOC.

Evaluates how faithfully SHAP, LIME, and Permutation Feature Importance reflect
the trained HistGradientBoostingClassifier via tabular feature replacement:
- Top-k masking for k in [0, 1, 2, 3, 5, 7, 10, 15, 20, 25, 31] (highlighting k=1,2,3,5,10)
- Two strictly training-derived background strategies:
  1. TrainMedian: feature-wise median of X_search
  2. TrainSampled: marginal values sampled with replacement from X_search (10 repetitions)
- Metrics: mean |Delta P|, predicted-class probability drop, Test ROC-AUC, AUDC_AUC (lower=better),
  and AUDC_|DeltaP| (higher=better), for both global rankings (full X_eval, N=6910) and
  local per-instance rankings (stratified N=300).
- Background ranking agreement: Kendall's tau between feature rankings derived under
  TrainMedian vs. TrainSampled backgrounds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import experiments  # noqa: F401,E402  (sets MPLCONFIGDIR)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from explainers.common import (
    FIGURES_DIR,
    RESULTS_DIR,
    kendall_tau,
    load_project,
    set_plot_style,
    spearman_rho,
    stratified_sample_indices,
    top_k_agreement,
    top_k_indices,
)
from explainers.lime_explainer import LimeExplainerWrapper
from explainers.permutation_explainer import PermutationExplainerWrapper
from explainers.shap_explainer import ShapExplainerWrapper

OUT_DIR = RESULTS_DIR / "faithfulness"
SEEDS = list(range(10))
K_CURVE = [0, 1, 2, 3, 5, 7, 10, 15, 20, 25, 31]
K_HIGHLIGHT = [1, 2, 3, 5, 10]


def _apply_global_mask(
    X: pd.DataFrame,
    cols_to_mask: list[str],
    strategy: str,
    X_train: pd.DataFrame,
    train_medians: pd.Series,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Replace selected columns across all rows using the chosen training background."""
    X_mod = X.copy()
    if not cols_to_mask:
        return X_mod
    if strategy == "TrainMedian":
        for c in cols_to_mask:
            X_mod[c] = float(train_medians[c])
    elif strategy == "TrainSampled":
        assert rng is not None
        n = len(X_mod)
        for c in cols_to_mask:
            pool = X_train[c].values
            idx = rng.integers(0, len(pool), size=n)
            X_mod[c] = pool[idx]
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return X_mod


def _apply_local_mask(
    X: pd.DataFrame,
    local_scores: np.ndarray,
    k: int,
    strategy: str,
    X_train: pd.DataFrame,
    train_medians: pd.Series,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Replace each row's own top-k features using the chosen training background."""
    if k == 0:
        return X.copy()
    arr = X.values.copy()
    n, p = arr.shape
    cols = list(X.columns)
    med_arr = train_medians.values.astype(float)
    train_arr = X_train.values

    for i in range(n):
        top_cols = top_k_indices(np.abs(local_scores[i]), k)
        if strategy == "TrainMedian":
            arr[i, top_cols] = med_arr[top_cols]
        else:
            assert rng is not None
            row_picks = rng.integers(0, len(train_arr), size=len(top_cols))
            for idx_pos, col_idx in enumerate(top_cols):
                arr[i, col_idx] = train_arr[row_picks[idx_pos], col_idx]
    return pd.DataFrame(arr, columns=cols, index=X.index)


def _compute_audc(ks: list[int], values: list[float], n_features: int) -> float:
    """Trapezoidal area under curve vs. normalized deletion fraction k / n_features."""
    x = np.asarray(ks, dtype=float) / float(n_features)
    y = np.asarray(values, dtype=float)
    return float(np.trapezoid(y, x))


def run_faithfulness() -> None:
    set_plot_style()
    Fico = load_project()
    X_train, y_train = Fico.X_search, Fico.y_search
    X_test, y_test = Fico.X_eval, Fico.y_eval
    bb = Fico.bb
    feature_names = list(X_train.columns)
    n_features = len(feature_names)

    train_medians = X_train.median()

    # Stratified sample for LIME & local faithfulness (300 instances)
    idx_local = stratified_sample_indices(y_test, 300, seed=42)
    X_local, y_local = X_test.iloc[idx_local], y_test.iloc[idx_local]

    print("[Faithfulness] Computing feature rankings (SHAP, LIME, PFI, Variance)...")
    shap_wrap = ShapExplainerWrapper(bb, feature_names)
    shap_local = shap_wrap.explain_local(X_local)
    shap_global_full = shap_wrap.explain_global(X_test)

    lime_wrap = LimeExplainerWrapper(bb, X_train, random_state=42, num_samples=1000)
    lime_local = lime_wrap.explain_local(X_local)
    lime_global = np.mean(np.abs(lime_local), axis=0)

    pfi_wrap = PermutationExplainerWrapper(
        bb, feature_names, scoring="roc_auc", n_repeats=10, random_state=42
    )
    pfi_global, _ = pfi_wrap.explain_global(X_test, y_test)

    var_global = X_train.fillna(train_medians).var(ddof=1).values.astype(float)

    global_rankings = {
        "SHAP": shap_global_full,
        "LIME": lime_global,
        "PFI": pfi_global,
        "TrainVariance": var_global,
    }

    # Baseline predictions on unperturbed full X_eval and X_local
    p_orig_full = bb.predict_proba(X_test)[:, 1]
    yhat_orig_full = (p_orig_full >= 0.5).astype(int)
    p_yhat_orig_full = np.where(yhat_orig_full == 1, p_orig_full, 1.0 - p_orig_full)

    p_orig_local = bb.predict_proba(X_local)[:, 1]
    yhat_orig_local = (p_orig_local >= 0.5).astype(int)
    p_yhat_orig_local = np.where(yhat_orig_local == 1, p_orig_local, 1.0 - p_orig_local)

    # ==========================================================================
    # PART A & B: GLOBAL FAITHFULNESS (full X_eval, N=6910)
    # ==========================================================================
    print("[Faithfulness] Evaluating global deletion curves (TrainMedian & TrainSampled x10)...")
    global_rows = []

    for method, scores in global_rankings.items():
        ranked_cols = [feature_names[i] for i in top_k_indices(scores, n_features)]

        # Strategy 1: TrainMedian (deterministic)
        for k in K_CURVE:
            X_m = _apply_global_mask(
                X_test, ranked_cols[:k], "TrainMedian", X_train, train_medians
            )
            p_m = bb.predict_proba(X_m)[:, 1]
            p_yhat_m = np.where(yhat_orig_full == 1, p_m, 1.0 - p_m)
            global_rows.append(
                {
                    "scope": "Global",
                    "strategy": "TrainMedian",
                    "method": method,
                    "seed": 0,
                    "k": k,
                    "mean_abs_delta_p": float(np.mean(np.abs(p_orig_full - p_m))),
                    "mean_pred_class_drop": float(np.mean(p_yhat_orig_full - p_yhat_m)),
                    "roc_auc": float(roc_auc_score(y_test, p_m)),
                }
            )

        # Strategy 2: TrainSampled (10 repetitions)
        for seed in SEEDS:
            rng = np.random.default_rng(3000 + seed)
            for k in K_CURVE:
                X_m = _apply_global_mask(
                    X_test, ranked_cols[:k], "TrainSampled", X_train, train_medians, rng=rng
                )
                p_m = bb.predict_proba(X_m)[:, 1]
                p_yhat_m = np.where(yhat_orig_full == 1, p_m, 1.0 - p_m)
                global_rows.append(
                    {
                        "scope": "Global",
                        "strategy": "TrainSampled",
                        "method": method,
                        "seed": seed,
                        "k": k,
                        "mean_abs_delta_p": float(np.mean(np.abs(p_orig_full - p_m))),
                        "mean_pred_class_drop": float(np.mean(p_yhat_orig_full - p_yhat_m)),
                        "roc_auc": float(roc_auc_score(y_test, p_m)),
                    }
                )

    # Random ranking baseline (10 repetitions for both strategies)
    for strategy in ["TrainMedian", "TrainSampled"]:
        for seed in SEEDS:
            rng = np.random.default_rng(4000 + seed)
            perm_order = rng.permutation(n_features)
            rand_cols = [feature_names[i] for i in perm_order]
            for k in K_CURVE:
                X_m = _apply_global_mask(
                    X_test, rand_cols[:k], strategy, X_train, train_medians, rng=rng
                )
                p_m = bb.predict_proba(X_m)[:, 1]
                p_yhat_m = np.where(yhat_orig_full == 1, p_m, 1.0 - p_m)
                global_rows.append(
                    {
                        "scope": "Global",
                        "strategy": strategy,
                        "method": "Random",
                        "seed": seed,
                        "k": k,
                        "mean_abs_delta_p": float(np.mean(np.abs(p_orig_full - p_m))),
                        "mean_pred_class_drop": float(np.mean(p_yhat_orig_full - p_yhat_m)),
                        "roc_auc": float(roc_auc_score(y_test, p_m)),
                    }
                )

    # ==========================================================================
    # LOCAL FAITHFULNESS (N=300 stratified test instances)
    # ==========================================================================
    print("[Faithfulness] Evaluating local per-instance deletion curves (N=300)...")
    local_rows = []
    local_methods = {"SHAP_local": shap_local, "LIME_local": lime_local}

    for method, loc_scores in local_methods.items():
        # Strategy 1: TrainMedian
        for k in K_CURVE:
            X_m = _apply_local_mask(
                X_local, loc_scores, k, "TrainMedian", X_train, train_medians
            )
            p_m = bb.predict_proba(X_m)[:, 1]
            p_yhat_m = np.where(yhat_orig_local == 1, p_m, 1.0 - p_m)
            local_rows.append(
                {
                    "scope": "Local",
                    "strategy": "TrainMedian",
                    "method": method,
                    "seed": 0,
                    "k": k,
                    "mean_abs_delta_p": float(np.mean(np.abs(p_orig_local - p_m))),
                    "mean_pred_class_drop": float(np.mean(p_yhat_orig_local - p_yhat_m)),
                    "roc_auc": float(roc_auc_score(y_local, p_m)),
                }
            )
        # Strategy 2: TrainSampled (10 seeds)
        for seed in SEEDS:
            rng = np.random.default_rng(5000 + seed)
            for k in K_CURVE:
                X_m = _apply_local_mask(
                    X_local, loc_scores, k, "TrainSampled", X_train, train_medians, rng=rng
                )
                p_m = bb.predict_proba(X_m)[:, 1]
                p_yhat_m = np.where(yhat_orig_local == 1, p_m, 1.0 - p_m)
                local_rows.append(
                    {
                        "scope": "Local",
                        "strategy": "TrainSampled",
                        "method": method,
                        "seed": seed,
                        "k": k,
                        "mean_abs_delta_p": float(np.mean(np.abs(p_orig_local - p_m))),
                        "mean_pred_class_drop": float(np.mean(p_yhat_orig_local - p_yhat_m)),
                        "roc_auc": float(roc_auc_score(y_local, p_m)),
                    }
                )

    # Local Random baseline (10 seeds)
    for strategy in ["TrainMedian", "TrainSampled"]:
        for seed in SEEDS:
            rng = np.random.default_rng(6000 + seed)
            rand_loc = rng.uniform(0, 1, size=(len(X_local), n_features))
            for k in K_CURVE:
                X_m = _apply_local_mask(
                    X_local, rand_loc, k, strategy, X_train, train_medians, rng=rng
                )
                p_m = bb.predict_proba(X_m)[:, 1]
                p_yhat_m = np.where(yhat_orig_local == 1, p_m, 1.0 - p_m)
                local_rows.append(
                    {
                        "scope": "Local",
                        "strategy": strategy,
                        "method": "Random_local",
                        "seed": seed,
                        "k": k,
                        "mean_abs_delta_p": float(np.mean(np.abs(p_orig_local - p_m))),
                        "mean_pred_class_drop": float(np.mean(p_yhat_orig_local - p_yhat_m)),
                        "roc_auc": float(roc_auc_score(y_local, p_m)),
                    }
                )

    all_df = pd.DataFrame(global_rows + local_rows)
    all_df.to_csv(OUT_DIR / "deletion_curves_raw.csv", index=False)

    # Summarize curves (mean & std across seeds at each k)
    curve_summary = (
        all_df.groupby(["scope", "strategy", "method", "k"], as_index=False)
        .agg(
            delta_p_mean=("mean_abs_delta_p", "mean"),
            delta_p_std=("mean_abs_delta_p", "std"),
            pred_drop_mean=("mean_pred_class_drop", "mean"),
            pred_drop_std=("mean_pred_class_drop", "std"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
        )
        .fillna(0.0)
    )
    curve_summary.to_csv(OUT_DIR / "deletion_curves_summary.csv", index=False)

    # Highlighted k values table (k = 1, 2, 3, 5, 10)
    highlight_df = curve_summary[curve_summary["k"].isin(K_HIGHLIGHT)].copy()
    highlight_df.to_csv(OUT_DIR / "faithfulness_topk_table.csv", index=False)

    # Compute AUDC per (scope, strategy, method, seed) then aggregate mean/std
    audc_rows = []
    for (scope, strategy, method, seed), grp in all_df.groupby(
        ["scope", "strategy", "method", "seed"]
    ):
        g = grp.sort_values("k")
        audc_auc = _compute_audc(g["k"].tolist(), g["roc_auc"].tolist(), n_features)
        audc_dp = _compute_audc(g["k"].tolist(), g["mean_abs_delta_p"].tolist(), n_features)
        audc_drop = _compute_audc(
            g["k"].tolist(), g["mean_pred_class_drop"].tolist(), n_features
        )
        audc_rows.append(
            {
                "scope": scope,
                "strategy": strategy,
                "method": method,
                "seed": seed,
                "audc_roc_auc": audc_auc,
                "audc_abs_delta_p": audc_dp,
                "audc_pred_drop": audc_drop,
            }
        )
    audc_raw = pd.DataFrame(audc_rows)
    audc_raw.to_csv(OUT_DIR / "audc_raw.csv", index=False)

    audc_summary = (
        audc_raw.groupby(["scope", "strategy", "method"], as_index=False)
        .agg(
            audc_roc_auc_mean=("audc_roc_auc", "mean"),
            audc_roc_auc_std=("audc_roc_auc", "std"),
            audc_abs_delta_p_mean=("audc_abs_delta_p", "mean"),
            audc_abs_delta_p_std=("audc_abs_delta_p", "std"),
            audc_pred_drop_mean=("audc_pred_drop", "mean"),
            audc_pred_drop_std=("audc_pred_drop", "std"),
        )
        .fillna(0.0)
    )
    audc_summary.to_csv(OUT_DIR / "audc_summary.csv", index=False)

    # ==========================================================================
    # PART D: RANKING AGREEMENT BETWEEN TWO BACKGROUND STRATEGIES
    # ==========================================================================
    print("[Faithfulness] Computing Kendall's tau between TrainMedian and TrainSampled rankings...")
    # 1. Interventional TreeSHAP with TrainMedian (1-row background) vs TrainSampled (100 rows x 10 seeds)
    bg_median_df = pd.DataFrame([train_medians.values], columns=feature_names)
    shap_bg_med = ShapExplainerWrapper(bb, feature_names, background_data=bg_median_df).explain_global(X_local)

    # 2. LIME with TrainMedian fill vs TrainSampled fill (random draw from training pool)
    lime_bg_med = lime_global

    # 3. Single-feature ablation importance (replace 1 feature at a time on X_test)
    ablation_med_dp = np.zeros(n_features, dtype=float)
    ablation_med_auc = np.zeros(n_features, dtype=float)
    orig_auc_full = float(roc_auc_score(y_test, p_orig_full))
    for j, col in enumerate(feature_names):
        Xm = _apply_global_mask(X_test, [col], "TrainMedian", X_train, train_medians)
        pm = bb.predict_proba(Xm)[:, 1]
        ablation_med_dp[j] = float(np.mean(np.abs(p_orig_full - pm)))
        ablation_med_auc[j] = orig_auc_full - float(roc_auc_score(y_test, pm))

    bg_agree_rows = []
    bg_shap_sample_scores = []
    bg_ablation_sample_dp = []
    for seed in SEEDS:
        rng = np.random.default_rng(7000 + seed)
        # Interventional SHAP with 100 training-sampled background rows
        bg_idx = rng.choice(len(X_train), size=100, replace=False)
        bg_samp_df = X_train.iloc[bg_idx]
        shap_bg_samp = ShapExplainerWrapper(
            bb, feature_names, background_data=bg_samp_df
        ).explain_global(X_local)
        bg_shap_sample_scores.append(shap_bg_samp)
        bg_agree_rows.append(
            {
                "ranking_type": "Interventional_SHAP",
                "seed": seed,
                "kendall_tau": kendall_tau(shap_bg_med, shap_bg_samp),
                "spearman_rho": spearman_rho(shap_bg_med, shap_bg_samp),
                "top3_agreement": top_k_agreement(shap_bg_med, shap_bg_samp, 3),
                "top5_agreement": top_k_agreement(shap_bg_med, shap_bg_samp, 5),
            }
        )

        # LIME with training-sampled fill values (for NaN imputation)
        sampled_fill = pd.Series(
            [X_train[c].dropna().sample(1, random_state=7000 + seed).iloc[0] for c in feature_names],
            index=feature_names,
        )
        lime_bg_samp = LimeExplainerWrapper(
            bb, X_train, random_state=42 + seed, num_samples=750, fill_values=sampled_fill
        ).explain_global(X_local)
        bg_agree_rows.append(
            {
                "ranking_type": "LIME_Imputation_BG",
                "seed": seed,
                "kendall_tau": kendall_tau(lime_bg_med, lime_bg_samp),
                "spearman_rho": spearman_rho(lime_bg_med, lime_bg_samp),
                "top3_agreement": top_k_agreement(lime_bg_med, lime_bg_samp, 3),
                "top5_agreement": top_k_agreement(lime_bg_med, lime_bg_samp, 5),
            }
        )

        # Single-feature ablation under TrainSampled
        abl_samp_dp = np.zeros(n_features, dtype=float)
        abl_samp_auc = np.zeros(n_features, dtype=float)
        for j, col in enumerate(feature_names):
            Xm = _apply_global_mask(
                X_test, [col], "TrainSampled", X_train, train_medians, rng=rng
            )
            pm = bb.predict_proba(Xm)[:, 1]
            abl_samp_dp[j] = float(np.mean(np.abs(p_orig_full - pm)))
            abl_samp_auc[j] = orig_auc_full - float(roc_auc_score(y_test, pm))
        bg_ablation_sample_dp.append(abl_samp_dp)
        bg_agree_rows.append(
            {
                "ranking_type": "SingleFeature_Ablation_DeltaP",
                "seed": seed,
                "kendall_tau": kendall_tau(ablation_med_dp, abl_samp_dp),
                "spearman_rho": spearman_rho(ablation_med_dp, abl_samp_dp),
                "top3_agreement": top_k_agreement(ablation_med_dp, abl_samp_dp, 3),
                "top5_agreement": top_k_agreement(ablation_med_dp, abl_samp_dp, 5),
            }
        )
        bg_agree_rows.append(
            {
                "ranking_type": "SingleFeature_Ablation_AUC",
                "seed": seed,
                "kendall_tau": kendall_tau(ablation_med_auc, abl_samp_auc),
                "spearman_rho": spearman_rho(ablation_med_auc, abl_samp_auc),
                "top3_agreement": top_k_agreement(ablation_med_auc, abl_samp_auc, 3),
                "top5_agreement": top_k_agreement(ablation_med_auc, abl_samp_auc, 5),
            }
        )

    bg_agree_raw = pd.DataFrame(bg_agree_rows)
    bg_agree_raw.to_csv(OUT_DIR / "background_ranking_agreement_raw.csv", index=False)

    bg_agree_summary = (
        bg_agree_raw.groupby("ranking_type", as_index=False)
        .agg(
            tau_mean=("kendall_tau", "mean"),
            tau_std=("kendall_tau", "std"),
            rho_mean=("spearman_rho", "mean"),
            rho_std=("spearman_rho", "std"),
            top3_mean=("top3_agreement", "mean"),
            top3_std=("top3_agreement", "std"),
            top5_mean=("top5_agreement", "mean"),
        )
        .fillna(0.0)
    )
    bg_agree_summary.to_csv(OUT_DIR / "background_ranking_agreement_summary.csv", index=False)

    # Save per-feature rankings under both backgrounds
    pd.DataFrame(
        {
            "feature": feature_names,
            "InterventionalSHAP_MedianBG": shap_bg_med,
            "InterventionalSHAP_SampledBG_Mean": np.mean(bg_shap_sample_scores, axis=0),
            "SingleAblation_DeltaP_MedianBG": ablation_med_dp,
            "SingleAblation_DeltaP_SampledBG_Mean": np.mean(bg_ablation_sample_dp, axis=0),
        }
    ).to_csv(OUT_DIR / "background_feature_importances.csv", index=False)

    # Plotting
    _plot_faithfulness(curve_summary, audc_summary, bg_agree_summary)

    with open(OUT_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "k_curve": K_CURVE,
                "k_highlight": K_HIGHLIGHT,
                "n_global_eval": int(len(X_test)),
                "n_local_eval": int(len(X_local)),
                "n_repetitions": len(SEEDS),
                "audc_interpretation": {
                    "audc_roc_auc": "Lower is better (faster predictive degradation)",
                    "audc_abs_delta_p": "Higher is better (larger probability shift earlier)",
                },
            },
            f,
            indent=2,
        )

    print("[Faithfulness] Done! Saved results to", OUT_DIR)


def _plot_faithfulness(
    curve_summary: pd.DataFrame,
    audc_summary: pd.DataFrame,
    bg_agree_summary: pd.DataFrame,
) -> None:
    colors = {
        "SHAP": "#1f77b4",
        "LIME": "#ff7f0e",
        "PFI": "#2ca02c",
        "TrainVariance": "#9467bd",
        "Random": "#7f7f7f",
        "SHAP_local": "#1f77b4",
        "LIME_local": "#ff7f0e",
        "Random_local": "#7f7f7f",
    }

    # Figure 3: Global Faithfulness Deletion Curves (2x2: TrainMedian vs TrainSampled; |DeltaP| & ROC-AUC)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.2), sharex=True)
    global_df = curve_summary[curve_summary["scope"] == "Global"]
    methods_g = ["SHAP", "LIME", "PFI", "TrainVariance", "Random"]

    for col_idx, strategy in enumerate(["TrainMedian", "TrainSampled"]):
        sub_s = global_df[global_df["strategy"] == strategy]
        ax_dp = axes[0, col_idx]
        ax_auc = axes[1, col_idx]

        for m in methods_g:
            sub_m = sub_s[sub_s["method"] == m].sort_values("k")
            ls = "--" if m in ("TrainVariance", "Random") else "-"
            ax_dp.plot(
                sub_m["k"],
                sub_m["delta_p_mean"],
                marker="o",
                markersize=4,
                linewidth=1.8,
                linestyle=ls,
                label=m,
                color=colors[m],
            )
            if sub_m["delta_p_std"].max() > 0:
                ax_dp.fill_between(
                    sub_m["k"],
                    sub_m["delta_p_mean"] - sub_m["delta_p_std"],
                    sub_m["delta_p_mean"] + sub_m["delta_p_std"],
                    alpha=0.15,
                    color=colors[m],
                )

            ax_auc.plot(
                sub_m["k"],
                sub_m["roc_auc_mean"],
                marker="s",
                markersize=4,
                linewidth=1.8,
                linestyle=ls,
                label=m,
                color=colors[m],
            )
            if sub_m["roc_auc_std"].max() > 0:
                ax_auc.fill_between(
                    sub_m["k"],
                    sub_m["roc_auc_mean"] - sub_m["roc_auc_std"],
                    sub_m["roc_auc_mean"] + sub_m["roc_auc_std"],
                    alpha=0.15,
                    color=colors[m],
                )

        ax_dp.set_title(f"Global Prob. Shift |$\\Delta P$| ({strategy})")
        ax_dp.set_ylabel("Mean $|P(x) - P(x_{masked})|$ (Higher = Better)")
        ax_dp.legend(loc="lower right", fontsize=8)

        ax_auc.set_title(f"Global ROC-AUC Decay ({strategy})")
        ax_auc.set_xlabel("Top-$k$ Features Replaced")
        ax_auc.set_ylabel("Test ROC-AUC (Lower = Better)")
        ax_auc.set_ylim(0.45, 0.83)
        ax_auc.axhline(0.5, color="gray", linestyle=":", linewidth=1)
        ax_auc.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "exp2_faithfulness_curves.png")
    plt.close(fig)

    # Figure 4: Background Strategy Comparison (AUDC bars + Local Faithfulness + Kendall Tau agreement)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    # Panel A: AUDC_AUC comparison across TrainMedian vs TrainSampled (Global)
    ax1 = axes[0]
    audc_g = audc_summary[audc_summary["scope"] == "Global"]
    methods_bar = ["SHAP", "LIME", "PFI", "TrainVariance", "Random"]
    x = np.arange(len(methods_bar))
    w = 0.36
    med_vals = audc_g[audc_g["strategy"] == "TrainMedian"].set_index("method").loc[methods_bar]
    smp_vals = audc_g[audc_g["strategy"] == "TrainSampled"].set_index("method").loc[methods_bar]
    ax1.bar(x - w / 2, med_vals["audc_roc_auc_mean"], yerr=med_vals["audc_roc_auc_std"], width=w, label="TrainMedian", color="#3b75af", capsize=3)
    ax1.bar(x + w / 2, smp_vals["audc_roc_auc_mean"], yerr=smp_vals["audc_roc_auc_std"], width=w, label="TrainSampled", color="#ef8636", capsize=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["SHAP", "LIME", "PFI", "Var", "Rand"], rotation=15)
    ax1.set_ylabel("$\\mathrm{AUDC}_{\\mathrm{AUC}}$ (Lower = Better)")
    ax1.set_title("A. Global AUDC (ROC-AUC) by Background")
    ax1.set_ylim(0.45, 0.82)
    ax1.legend(fontsize=8)

    # Panel B: Local Faithfulness (|DeltaP| at k=1..10, TrainSampled)
    ax2 = axes[1]
    loc_df = curve_summary[(curve_summary["scope"] == "Local") & (curve_summary["strategy"] == "TrainSampled")]
    for m, lbl in [("SHAP_local", "SHAP (Local)"), ("LIME_local", "LIME (Local)"), ("Random_local", "Random (Local)")]:
        sub_m = loc_df[loc_df["method"] == m].sort_values("k")
        ax2.plot(sub_m["k"], sub_m["delta_p_mean"], marker="o", markersize=4, linewidth=1.8, label=lbl, color=colors[m])
        ax2.fill_between(sub_m["k"], sub_m["delta_p_mean"] - sub_m["delta_p_std"], sub_m["delta_p_mean"] + sub_m["delta_p_std"], alpha=0.15, color=colors[m])
    ax2.set_title("B. Local Faithfulness (N=300, Sampled BG)")
    ax2.set_xlabel("Top-$k$ Instance Features Replaced")
    ax2.set_ylabel("Mean $|\\Delta P|$ (Higher = Better)")
    ax2.legend(fontsize=8)

    # Panel C: Kendall's tau between TrainMedian and TrainSampled feature rankings
    ax3 = axes[2]
    order_types = [
        "Interventional_SHAP",
        "LIME_Imputation_BG",
        "SingleFeature_Ablation_DeltaP",
        "SingleFeature_Ablation_AUC",
    ]
    short_labels = ["Interv.\nSHAP", "LIME\nFill BG", "Ablation\n|$\\Delta P$|", "Ablation\n$\\Delta$AUC"]
    bg_ord = bg_agree_summary.set_index("ranking_type").loc[order_types]
    ax3.bar(
        np.arange(len(order_types)),
        bg_ord["tau_mean"],
        yerr=bg_ord["tau_std"],
        capsize=4,
        color=["#1f77b4", "#ff7f0e", "#2ca02c", "#17becf"],
        edgecolor="black",
        linewidth=0.6,
    )
    ax3.set_xticks(np.arange(len(order_types)))
    ax3.set_xticklabels(short_labels, fontsize=8.5)
    ax3.set_ylabel("Kendall's $\\tau$ (Median vs. Sampled BG)")
    ax3.set_title("C. Background Strategy Ranking Agreement")
    ax3.set_ylim(0.0, 1.08)
    for i, (_, r) in enumerate(bg_ord.iterrows()):
        ax3.text(i, r["tau_mean"] + r["tau_std"] + 0.02, f"{r['tau_mean']:.2f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "exp2_background_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    run_faithfulness()

