"""Experiment 4B: Disagreement Investigation & Hypothesis Testing (LIME vs. PFI).

In Experiment 4 (agreement.py), LIME vs. PFI exhibited the lowest pairwise
agreement (Kendall's tau = 0.396 +/- 0.026). Inspection of bb._predictors
revealed that 10 of 31 features have EXACTLY ZERO splits in the trained
HistGradientBoostingClassifier (all 8 __special missingness flags plus
NumTrades60Ever2DerogPubRec and NumTrades90Ever2DerogPubRec), so both SHAP and
PFI assign them 0.0 importance, whereas LIME ranks several __special flags in
its global Top-10 (ranks 6, 7, 12).

Hypothesis:
LIME-PFI disagreement is driven primarily by finite-sample local Ridge surrogate
approximation artifacts: nonlinear tree residuals project onto unused and rare
binary features in LIME's regression design matrix, inflating their weights.
Increasing LIME's perturbation sample budget (num_samples) and removing
discretization residual error (or restricting comparison to the 21 active
features) will reduce spurious mass on zero-split features and significantly
increase LIME-PFI rank correlation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import experiments  # noqa: F401,E402
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from explainers.common import (
    FIGURES_DIR,
    RESULTS_DIR,
    kendall_tau,
    load_project,
    set_plot_style,
    stratified_sample_indices,
    top_k_agreement,
)
from explainers.lime_explainer import LimeExplainerWrapper
from explainers.permutation_explainer import PermutationExplainerWrapper

OUT_DIR = RESULTS_DIR / "agreement"
SEEDS = list(range(10))


def count_feature_splits(model, n_features: int) -> np.ndarray:
    """Count total internal split occurrences per feature across all boosting trees."""
    counts = np.zeros(n_features, dtype=int)
    for p_list in model._predictors:
        for pred in p_list:
            nodes = pred.nodes
            split_feats = nodes["feature_idx"][nodes["is_leaf"] == 0]
            for f_idx in split_feats:
                counts[int(f_idx)] += 1
    return counts


def run_disagreement_analysis() -> None:
    set_plot_style()
    Fico = load_project()
    X_train = Fico.X_search
    X_test, y_test = Fico.X_eval, Fico.y_eval
    bb = Fico.bb
    feature_names = list(X_train.columns)
    n_features = len(feature_names)

    split_counts = count_feature_splits(bb, n_features)
    active_mask = split_counts > 0
    unused_mask = ~active_mask

    split_df = pd.DataFrame(
        {
            "feature": feature_names,
            "split_count": split_counts,
            "is_active": active_mask,
        }
    ).sort_values("split_count", ascending=False)
    split_df.to_csv(OUT_DIR / "model_feature_splits.csv", index=False)

    idx_sub = stratified_sample_indices(y_test, 150, seed=42)
    X_sub, y_sub = X_test.iloc[idx_sub], y_test.iloc[idx_sub]

    # Reference PFI across 10 seeds on full X_eval (high precision target ranking)
    pfi_wrap = PermutationExplainerWrapper(
        bb, feature_names, scoring="roc_auc", n_repeats=10, random_state=42
    )
    pfi_ref, _ = pfi_wrap.explain_global(X_test, y_test)

    conditions = [
        ("Disc_N500", True, 500),
        ("Disc_N1000_Baseline", True, 1000),
        ("Disc_N3000", True, 3000),
        ("Disc_N8000", True, 8000),
        ("Cont_N1000", False, 1000),
        ("Cont_N8000", False, 8000),
    ]

    print("[Disagreement Analysis] Running controlled hypothesis-test conditions (6 conditions x 10 seeds)...")
    rows = []
    for cond_name, disc, n_samp in conditions:
        for seed in SEEDS:
            lw = LimeExplainerWrapper(
                bb,
                X_train,
                random_state=42 + seed,
                num_samples=n_samp,
                discretize_continuous=disc,
            )
            l_glob = lw.explain_global(X_sub)
            total_mass = float(np.sum(l_glob))
            unused_mass = float(np.sum(l_glob[unused_mask]))
            unused_frac = unused_mass / total_mass if total_mass > 0 else 0.0

            tau_all = kendall_tau(l_glob, pfi_ref)
            tau_active = kendall_tau(l_glob[active_mask], pfi_ref[active_mask])
            top3_all = top_k_agreement(l_glob, pfi_ref, 3)
            top5_all = top_k_agreement(l_glob, pfi_ref, 5)
            top5_active = top_k_agreement(l_glob[active_mask], pfi_ref[active_mask], 5)

            rows.append(
                {
                    "condition": cond_name,
                    "discretize_continuous": disc,
                    "num_samples": n_samp,
                    "seed": seed,
                    "unused_mass_fraction": unused_frac,
                    "mean_unused_weight": float(np.mean(l_glob[unused_mask])),
                    "mean_active_weight": float(np.mean(l_glob[active_mask])),
                    "tau_all_31": tau_all,
                    "tau_active_21": tau_active,
                    "top3_all": top3_all,
                    "top5_all": top5_all,
                    "top5_active": top5_active,
                }
            )
        print(f"  Completed condition: {cond_name}")

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(OUT_DIR / "disagreement_hypothesis_raw.csv", index=False)

    summary_df = (
        raw_df.groupby(["condition", "discretize_continuous", "num_samples"], as_index=False)
        .agg(
            unused_frac_mean=("unused_mass_fraction", "mean"),
            unused_frac_std=("unused_mass_fraction", "std"),
            tau_all_mean=("tau_all_31", "mean"),
            tau_all_std=("tau_all_31", "std"),
            tau_active_mean=("tau_active_21", "mean"),
            tau_active_std=("tau_active_21", "std"),
            top5_all_mean=("top5_all", "mean"),
            top5_active_mean=("top5_active", "mean"),
        )
        .sort_values(["discretize_continuous", "num_samples"], ascending=[False, True])
    )
    summary_df.to_csv(OUT_DIR / "disagreement_hypothesis_summary.csv", index=False)

    # Also test remaining active-feature disagreement via feature correlation with ExternalRiskEstimate
    feat_corr = X_train.fillna(X_train.median()).corr().abs()
    active_cols = [c for c, a in zip(feature_names, active_mask) if a]
    mean_abs_corr = (feat_corr.loc[active_cols, active_cols].sum(axis=1) - 1.0) / (len(active_cols) - 1)
    rank_df = pd.read_csv(OUT_DIR / "feature_rankings_comparison.csv")
    rank_active = rank_df[rank_df["feature"].isin(active_cols)].copy()
    rank_active["mean_abs_corr_with_active"] = rank_active["feature"].map(mean_abs_corr)
    corr_vs_diff = float(
        np.corrcoef(rank_active["mean_abs_corr_with_active"], rank_active["abs_rank_diff_LIME_PFI"])[0, 1]
    )

    with open(OUT_DIR / "disagreement_hypothesis_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_active_features": int(active_mask.sum()),
                "n_unused_zero_split_features": int(unused_mask.sum()),
                "unused_features": [c for c, u in zip(feature_names, unused_mask) if u],
                "corr_between_collinearity_and_lime_pfi_rank_diff_on_active": corr_vs_diff,
            },
            f,
            indent=2,
        )

    _plot_disagreement(summary_df)
    print("[Disagreement Analysis] Done! Saved results to", OUT_DIR)


def _plot_disagreement(summary_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    # Panel A: Spurious mass on 10 zero-split features vs num_samples
    ax1 = axes[0]
    disc_sub = summary_df[summary_df["discretize_continuous"]].sort_values("num_samples")
    cont_sub = summary_df[~summary_df["discretize_continuous"]].sort_values("num_samples")

    ax1.errorbar(
        disc_sub["num_samples"],
        disc_sub["unused_frac_mean"] * 100,
        yerr=disc_sub["unused_frac_std"] * 100,
        marker="o",
        linewidth=2,
        capsize=3,
        label="LIME (Discretized, Default)",
        color="#ff7f0e",
    )
    ax1.errorbar(
        cont_sub["num_samples"],
        cont_sub["unused_frac_mean"] * 100,
        yerr=cont_sub["unused_frac_std"] * 100,
        marker="s",
        linewidth=2,
        capsize=3,
        label="LIME (Continuous)",
        color="#1f77b4",
    )
    ax1.axhline(0.0, color="#2ca02c", linestyle="--", linewidth=1.5, label="SHAP & PFI Ground Truth (0%)")
    ax1.set_xscale("log")
    ax1.set_xlabel("LIME Perturbation Sample Budget ($N_{samples}$, log scale)")
    ax1.set_ylabel("% of Attribution Mass on 10 Zero-Split Features")
    ax1.set_title("A. Spurious Surrogate Leakage onto Unused Features")
    ax1.legend(fontsize=8)

    # Panel B: LIME vs PFI Kendall's tau (All 31 vs Active 21 features)
    ax2 = axes[1]
    ax2.errorbar(
        disc_sub["num_samples"],
        disc_sub["tau_all_mean"],
        yerr=disc_sub["tau_all_std"],
        marker="o",
        linewidth=2,
        capsize=3,
        label="Discretized — All 31 Features",
        color="#d62728",
    )
    ax2.errorbar(
        disc_sub["num_samples"],
        disc_sub["tau_active_mean"],
        yerr=disc_sub["tau_active_std"],
        marker="o",
        linestyle="--",
        linewidth=2,
        capsize=3,
        label="Discretized — 21 Active Features",
        color="#ff7f0e",
    )
    ax2.errorbar(
        cont_sub["num_samples"],
        cont_sub["tau_all_mean"],
        yerr=cont_sub["tau_all_std"],
        marker="s",
        linewidth=2,
        capsize=3,
        label="Continuous — All 31 Features",
        color="#1f77b4",
    )
    ax2.errorbar(
        cont_sub["num_samples"],
        cont_sub["tau_active_mean"],
        yerr=cont_sub["tau_active_std"],
        marker="s",
        linestyle="--",
        linewidth=2,
        capsize=3,
        label="Continuous — 21 Active Features",
        color="#17becf",
    )
    ax2.set_xscale("log")
    ax2.set_xlabel("LIME Perturbation Sample Budget ($N_{samples}$, log scale)")
    ax2.set_ylabel("Kendall's $\\tau$ (LIME vs. PFI)")
    ax2.set_title("B. LIME-PFI Agreement Recovery Under Controlled Interventions")
    ax2.set_ylim(0.25, 0.85)
    ax2.legend(loc="lower right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "exp4_disagreement_hypothesis.png")
    plt.close(fig)


if __name__ == "__main__":
    run_disagreement_analysis()

