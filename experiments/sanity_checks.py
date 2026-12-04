"""Experiment 1: Sanity Checks for XAI Explanations on HELOC.

Implements:
A. Progressive (cascading) model parameter randomization for HistGradientBoostingClassifier
   (randomizing learned split features, thresholds, missingness routing, and node values
   from the final boosting iteration backward across 25%, 50%, 75%, and 100% of trees,
   repeated over 10 random seeds).
B. Random-label retraining (shuffling y_search across 10 seeds and retraining with identical
   hyperparameters).
C. Model-independent baselines (Training Variance, Normalized IQR Dispersion, and Mean
   Standardized Distance from Training Mean).

Evaluates SHAP (TreeExplainer), LIME, and Permutation Feature Importance, saving all raw
CSV results and publication-quality comparison figures.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from explainers.common import (
    FIGURES_DIR,
    RESULTS_DIR,
    cosine_sim,
    kendall_tau,
    load_project,
    set_plot_style,
    spearman_rho,
    stratified_sample_indices,
    summarize_metrics,
    top_k_agreement,
)
from explainers.lime_explainer import LimeExplainerWrapper
from explainers.permutation_explainer import PermutationExplainerWrapper
from explainers.shap_explainer import ShapExplainerWrapper

OUT_DIR = RESULTS_DIR / "sanity_checks"
SEEDS = list(range(10))
FRACTIONS = [0.25, 0.50, 0.75, 1.00]


def randomize_hgbc_cascading(
    base_model: HistGradientBoostingClassifier,
    fraction: float,
    X_train: pd.DataFrame,
    seed: int,
) -> HistGradientBoostingClassifier:
    """Copy base_model and progressively randomize the last `fraction` of boosting trees.

    For each selected tree:
    - Internal nodes: randomly reassign feature_idx across all features, sample
      num_threshold uniformly within the training-set [min, max] of the new feature
      (0.5 for binary __special flags), and randomize missing_go_to_left in {0, 1}.
    - All nodes: replace learned node/leaf values with N(0, sigma_t^2) where sigma_t
      matches the original tree's leaf-value standard deviation.
    """
    model_rand = copy.deepcopy(base_model)
    rng = np.random.default_rng(seed)

    n_trees = len(model_rand._predictors)
    n_rand = int(np.round(fraction * n_trees))
    start_idx = max(0, n_trees - n_rand)

    n_features = X_train.shape[1]
    col_names = list(X_train.columns)
    train_min = X_train.min().fillna(0.0).values
    train_max = X_train.max().fillna(1.0).values
    is_binary = np.array([c.endswith("__special") for c in col_names], dtype=bool)

    for t_idx in range(start_idx, n_trees):
        for predictor in model_rand._predictors[t_idx]:
            nodes = predictor.nodes
            leaf_mask = nodes["is_leaf"] == 1
            split_mask = ~leaf_mask

            orig_leaf_vals = nodes["value"][leaf_mask]
            sigma = max(float(np.std(orig_leaf_vals)), 1e-3)
            nodes["value"] = rng.normal(0.0, sigma, size=len(nodes))

            if np.any(split_mask):
                n_splits = int(np.sum(split_mask))
                new_feats = rng.integers(0, n_features, size=n_splits)
                nodes["feature_idx"][split_mask] = new_feats

                new_thresh = np.empty(n_splits, dtype=float)
                for k, f_idx in enumerate(new_feats):
                    if is_binary[f_idx]:
                        new_thresh[k] = 0.5
                    else:
                        lo, hi = float(train_min[f_idx]), float(train_max[f_idx])
                        new_thresh[k] = lo if hi <= lo else rng.uniform(lo, hi)
                nodes["num_threshold"][split_mask] = new_thresh
                nodes["missing_go_to_left"][split_mask] = rng.integers(
                    0, 2, size=n_splits
                )

    return model_rand


def compute_model_independent_baselines(
    X_train: pd.DataFrame, X_eval_sub: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Compute justified model-independent feature rankings from training statistics."""
    # 1. Raw training variance (filled with train median for missing codes)
    X_tr_imp = X_train.fillna(X_train.median())
    var_scores = X_tr_imp.var(ddof=1).values.astype(float)

    # 2. Scale-normalized IQR dispersion: IQR / (max - min)
    q75 = X_tr_imp.quantile(0.75).values
    q25 = X_tr_imp.quantile(0.25).values
    span = np.maximum(
        X_tr_imp.max().values - X_tr_imp.min().values, 1e-12
    )
    norm_iqr_scores = (q75 - q25) / span

    # 3. Mean standardized distance from training mean across test samples
    mu = X_tr_imp.mean().values
    sd = np.maximum(X_tr_imp.std(ddof=1).values, 1e-12)
    X_ev_imp = X_eval_sub.fillna(X_train.median()).values
    z_dist_local = np.abs(X_ev_imp - mu) / sd
    z_dist_global = np.mean(z_dist_local, axis=0)

    return {
        "TrainVariance": var_scores,
        "NormalizedIQR": norm_iqr_scores,
        "MeanZDistance": z_dist_global,
    }


def run_sanity_checks() -> None:
    set_plot_style()
    Fico = load_project()
    X_train, y_train = Fico.X_search, Fico.y_search
    X_test, y_test = Fico.X_eval, Fico.y_eval
    bb = Fico.bb
    feature_names = list(X_train.columns)

    # Stratified evaluation subsets for tractable 10-seed evaluation
    idx_lime = stratified_sample_indices(y_test, 100, seed=42)
    idx_pfi = stratified_sample_indices(y_test, 1500, seed=42)
    X_lime, y_lime = X_test.iloc[idx_lime], y_test.iloc[idx_lime]
    X_pfi, y_pfi = X_test.iloc[idx_pfi], y_test.iloc[idx_pfi]

    print("[Sanity Checks] Computing reference explanations on original model...")
    orig_auc = float(roc_auc_score(y_test, bb.predict_proba(X_test)[:, 1]))

    orig_shap_wrap = ShapExplainerWrapper(bb, feature_names)
    orig_shap_local = orig_shap_wrap.explain_local(X_lime)
    orig_shap_global = np.mean(np.abs(orig_shap_local), axis=0)

    orig_lime_wrap = LimeExplainerWrapper(bb, X_train, random_state=42, num_samples=750)
    orig_lime_local = orig_lime_wrap.explain_local(X_lime)
    orig_lime_global = np.mean(np.abs(orig_lime_local), axis=0)

    orig_pfi_wrap = PermutationExplainerWrapper(
        bb, feature_names, scoring="roc_auc", n_repeats=5, random_state=42
    )
    orig_pfi_global, _ = orig_pfi_wrap.explain_global(X_pfi, y_pfi)

    # Save reference rankings
    ref_df = pd.DataFrame(
        {
            "feature": feature_names,
            "SHAP_global": orig_shap_global,
            "LIME_global": orig_lime_global,
            "PFI_global": orig_pfi_global,
        }
    )
    ref_df.to_csv(OUT_DIR / "reference_importances.csv", index=False)

    # ==========================================================================
    # PART A: PROGRESSIVE MODEL PARAMETER RANDOMIZATION
    # ==========================================================================
    print("[Sanity Checks] Running Part A: Progressive Model Randomization (4 stages x 10 seeds)...")
    prog_rows = []
    # Record Stage 0 baseline row
    for method in ["SHAP", "LIME", "PFI"]:
        prog_rows.append(
            {
                "stage_pct": 0,
                "seed": 42,
                "method": method,
                "test_auc": orig_auc,
                "kendall_tau_global": 1.0,
                "spearman_rho_global": 1.0,
                "top3_agreement": 1.0,
                "top5_agreement": 1.0,
                "local_cosine_sim": 1.0 if method in ("SHAP", "LIME") else np.nan,
                "local_kendall_tau": 1.0 if method in ("SHAP", "LIME") else np.nan,
            }
        )

    for frac in FRACTIONS:
        pct = int(round(frac * 100))
        for seed in SEEDS:
            m_rand = randomize_hgbc_cascading(bb, frac, X_train, seed=1000 + seed)
            auc_rand = float(roc_auc_score(y_test, m_rand.predict_proba(X_test)[:, 1]))

            # SHAP
            sw = ShapExplainerWrapper(m_rand, feature_names)
            s_loc = sw.explain_local(X_lime)
            s_glob = np.mean(np.abs(s_loc), axis=0)
            s_cos = float(np.mean([cosine_sim(orig_shap_local[i], s_loc[i]) for i in range(len(X_lime))]))
            s_loc_tau = float(np.mean([kendall_tau(np.abs(orig_shap_local[i]), np.abs(s_loc[i])) for i in range(len(X_lime))]))
            prog_rows.append(
                {
                    "stage_pct": pct,
                    "seed": seed,
                    "method": "SHAP",
                    "test_auc": auc_rand,
                    "kendall_tau_global": kendall_tau(orig_shap_global, s_glob),
                    "spearman_rho_global": spearman_rho(orig_shap_global, s_glob),
                    "top3_agreement": top_k_agreement(orig_shap_global, s_glob, 3),
                    "top5_agreement": top_k_agreement(orig_shap_global, s_glob, 5),
                    "local_cosine_sim": s_cos,
                    "local_kendall_tau": s_loc_tau,
                }
            )

            # LIME
            lw = LimeExplainerWrapper(m_rand, X_train, random_state=42 + seed, num_samples=750)
            l_loc = lw.explain_local(X_lime)
            l_glob = np.mean(np.abs(l_loc), axis=0)
            l_cos = float(np.mean([cosine_sim(orig_lime_local[i], l_loc[i]) for i in range(len(X_lime))]))
            l_loc_tau = float(np.mean([kendall_tau(np.abs(orig_lime_local[i]), np.abs(l_loc[i])) for i in range(len(X_lime))]))
            prog_rows.append(
                {
                    "stage_pct": pct,
                    "seed": seed,
                    "method": "LIME",
                    "test_auc": auc_rand,
                    "kendall_tau_global": kendall_tau(orig_lime_global, l_glob),
                    "spearman_rho_global": spearman_rho(orig_lime_global, l_glob),
                    "top3_agreement": top_k_agreement(orig_lime_global, l_glob, 3),
                    "top5_agreement": top_k_agreement(orig_lime_global, l_glob, 5),
                    "local_cosine_sim": l_cos,
                    "local_kendall_tau": l_loc_tau,
                }
            )

            # PFI
            pw = PermutationExplainerWrapper(
                m_rand, feature_names, scoring="roc_auc", n_repeats=5, random_state=42 + seed
            )
            p_glob, _ = pw.explain_global(X_pfi, y_pfi)
            prog_rows.append(
                {
                    "stage_pct": pct,
                    "seed": seed,
                    "method": "PFI",
                    "test_auc": auc_rand,
                    "kendall_tau_global": kendall_tau(orig_pfi_global, p_glob),
                    "spearman_rho_global": spearman_rho(orig_pfi_global, p_glob),
                    "top3_agreement": top_k_agreement(orig_pfi_global, p_glob, 3),
                    "top5_agreement": top_k_agreement(orig_pfi_global, p_glob, 5),
                    "local_cosine_sim": np.nan,
                    "local_kendall_tau": np.nan,
                }
            )
        print(f"  Completed stage {pct}% randomization.")

    prog_df = pd.DataFrame(prog_rows)
    prog_df.to_csv(OUT_DIR / "progressive_randomization_raw.csv", index=False)

    prog_summary = (
        prog_df.groupby(["stage_pct", "method"], as_index=False)
        .agg(
            test_auc_mean=("test_auc", "mean"),
            test_auc_std=("test_auc", "std"),
            tau_mean=("kendall_tau_global", "mean"),
            tau_std=("kendall_tau_global", "std"),
            rho_mean=("spearman_rho_global", "mean"),
            rho_std=("spearman_rho_global", "std"),
            top3_mean=("top3_agreement", "mean"),
            top3_std=("top3_agreement", "std"),
            top5_mean=("top5_agreement", "mean"),
            top5_std=("top5_agreement", "std"),
            local_cos_mean=("local_cosine_sim", "mean"),
            local_cos_std=("local_cosine_sim", "std"),
        )
        .fillna(0.0)
    )
    prog_summary.to_csv(OUT_DIR / "progressive_randomization_summary.csv", index=False)

    # ==========================================================================
    # PART B: RANDOM-LABEL RETRAINING
    # ==========================================================================
    print("[Sanity Checks] Running Part B: Random-Label Retraining (10 seeds)...")
    rl_rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(2000 + seed)
        y_shuffled = pd.Series(rng.permutation(y_train.values), index=y_train.index)
        m_rl = HistGradientBoostingClassifier(
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=42,
            **Fico.BEST_PARAMS,
        )
        m_rl.fit(X_train, y_shuffled)
        train_auc_shuf = float(roc_auc_score(y_shuffled, m_rl.predict_proba(X_train)[:, 1]))
        test_auc_rl = float(roc_auc_score(y_test, m_rl.predict_proba(X_test)[:, 1]))

        # SHAP
        sw = ShapExplainerWrapper(m_rl, feature_names)
        s_loc = sw.explain_local(X_lime)
        s_glob = np.mean(np.abs(s_loc), axis=0)
        rl_rows.append(
            {
                "seed": seed,
                "n_iter": int(m_rl.n_iter_),
                "train_auc_shuffled": train_auc_shuf,
                "test_auc": test_auc_rl,
                "method": "SHAP",
                "kendall_tau_global": kendall_tau(orig_shap_global, s_glob),
                "spearman_rho_global": spearman_rho(orig_shap_global, s_glob),
                "top1_agreement": top_k_agreement(orig_shap_global, s_glob, 1),
                "top3_agreement": top_k_agreement(orig_shap_global, s_glob, 3),
                "local_cosine_sim": float(
                    np.mean([cosine_sim(orig_shap_local[i], s_loc[i]) for i in range(len(X_lime))])
                ),
            }
        )

        # LIME
        lw = LimeExplainerWrapper(m_rl, X_train, random_state=42 + seed, num_samples=750)
        l_loc = lw.explain_local(X_lime)
        l_glob = np.mean(np.abs(l_loc), axis=0)
        rl_rows.append(
            {
                "seed": seed,
                "n_iter": int(m_rl.n_iter_),
                "train_auc_shuffled": train_auc_shuf,
                "test_auc": test_auc_rl,
                "method": "LIME",
                "kendall_tau_global": kendall_tau(orig_lime_global, l_glob),
                "spearman_rho_global": spearman_rho(orig_lime_global, l_glob),
                "top1_agreement": top_k_agreement(orig_lime_global, l_glob, 1),
                "top3_agreement": top_k_agreement(orig_lime_global, l_glob, 3),
                "local_cosine_sim": float(
                    np.mean([cosine_sim(orig_lime_local[i], l_loc[i]) for i in range(len(X_lime))])
                ),
            }
        )

        # PFI
        pw = PermutationExplainerWrapper(
            m_rl, feature_names, scoring="roc_auc", n_repeats=5, random_state=42 + seed
        )
        p_glob, _ = pw.explain_global(X_pfi, y_pfi)
        rl_rows.append(
            {
                "seed": seed,
                "n_iter": int(m_rl.n_iter_),
                "train_auc_shuffled": train_auc_shuf,
                "test_auc": test_auc_rl,
                "method": "PFI",
                "kendall_tau_global": kendall_tau(orig_pfi_global, p_glob),
                "spearman_rho_global": spearman_rho(orig_pfi_global, p_glob),
                "top1_agreement": top_k_agreement(orig_pfi_global, p_glob, 1),
                "top3_agreement": top_k_agreement(orig_pfi_global, p_glob, 3),
                "local_cosine_sim": np.nan,
            }
        )

    rl_df = pd.DataFrame(rl_rows)
    rl_df.to_csv(OUT_DIR / "random_label_retraining_raw.csv", index=False)

    rl_summary = (
        rl_df.groupby("method", as_index=False)
        .agg(
            n_iter_mean=("n_iter", "mean"),
            n_iter_std=("n_iter", "std"),
            test_auc_mean=("test_auc", "mean"),
            test_auc_std=("test_auc", "std"),
            tau_mean=("kendall_tau_global", "mean"),
            tau_std=("kendall_tau_global", "std"),
            rho_mean=("spearman_rho_global", "mean"),
            rho_std=("spearman_rho_global", "std"),
            top1_mean=("top1_agreement", "mean"),
            top3_mean=("top3_agreement", "mean"),
            top3_std=("top3_agreement", "std"),
            local_cos_mean=("local_cosine_sim", "mean"),
            local_cos_std=("local_cosine_sim", "std"),
        )
        .fillna(0.0)
    )
    rl_summary.to_csv(OUT_DIR / "random_label_retraining_summary.csv", index=False)

    # ==========================================================================
    # PART C: MODEL-INDEPENDENT BASELINES
    # ==========================================================================
    print("[Sanity Checks] Running Part C: Model-Independent Baselines...")
    baselines = compute_model_independent_baselines(X_train, X_lime)
    base_df = pd.DataFrame({"feature": feature_names, **baselines})
    base_df.to_csv(OUT_DIR / "model_independent_scores.csv", index=False)

    orig_methods = {
        "SHAP": orig_shap_global,
        "LIME": orig_lime_global,
        "PFI": orig_pfi_global,
    }
    comp_rows = []
    for b_name, b_scores in baselines.items():
        for m_name, m_scores in orig_methods.items():
            comp_rows.append(
                {
                    "baseline": b_name,
                    "method": m_name,
                    "kendall_tau": kendall_tau(b_scores, m_scores),
                    "spearman_rho": spearman_rho(b_scores, m_scores),
                    "top1_agreement": top_k_agreement(b_scores, m_scores, 1),
                    "top3_agreement": top_k_agreement(b_scores, m_scores, 3),
                    "top5_agreement": top_k_agreement(b_scores, m_scores, 5),
                }
            )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "model_independent_comparison.csv", index=False)

    # ==========================================================================
    # PLOTTING
    # ==========================================================================
    _plot_sanity_checks(prog_summary, rl_summary, comp_df)

    # Save metadata summary
    meta = {
        "n_trees_total": int(len(bb._predictors)),
        "orig_test_auc": orig_auc,
        "n_lime_samples_eval": int(len(X_lime)),
        "n_pfi_samples_eval": int(len(X_pfi)),
        "n_repetitions": len(SEEDS),
        "fractions": FRACTIONS,
    }
    with open(OUT_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("[Sanity Checks] Done! Saved results to", OUT_DIR)


def _plot_sanity_checks(
    prog_summary: pd.DataFrame,
    rl_summary: pd.DataFrame,
    comp_df: pd.DataFrame,
) -> None:
    colors = {"SHAP": "#1f77b4", "LIME": "#ff7f0e", "PFI": "#2ca02c"}

    # Figure 1: Progressive Randomization Sensitivity + AUC decay
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1, ax2 = axes

    for method in ["SHAP", "LIME", "PFI"]:
        sub = prog_summary[prog_summary["method"] == method].sort_values("stage_pct")
        ax1.errorbar(
            sub["stage_pct"],
            sub["tau_mean"],
            yerr=sub["tau_std"],
            marker="o",
            linewidth=2,
            capsize=3,
            label=method,
            color=colors[method],
        )
        ax2.errorbar(
            sub["stage_pct"],
            sub["top3_mean"],
            yerr=sub["top3_std"],
            marker="s",
            linewidth=2,
            capsize=3,
            label=method,
            color=colors[method],
        )

    # Overlay test ROC-AUC on secondary y-axis of ax1
    sub_auc = prog_summary[prog_summary["method"] == "SHAP"].sort_values("stage_pct")
    ax1_r = ax1.twinx()
    ax1_r.plot(
        sub_auc["stage_pct"],
        sub_auc["test_auc_mean"],
        linestyle="--",
        color="#555555",
        marker="^",
        linewidth=1.5,
        label="Test ROC-AUC",
    )
    ax1_r.set_ylabel("Test ROC-AUC", color="#555555")
    ax1_r.set_ylim(0.45, 0.85)
    ax1_r.spines["top"].set_visible(False)

    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=1)
    ax1.set_title("A. Cascading Tree Randomization: Rank Correlation")
    ax1.set_xlabel("% of Boosting Trees Randomized (Top-Down)")
    ax1.set_ylabel("Kendall's $\\tau$ vs. Original Model")
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_ylim(-0.25, 1.08)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8)

    ax2.set_title("B. Cascading Randomization: Top-3 Feature Overlap")
    ax2.set_xlabel("% of Boosting Trees Randomized (Top-Down)")
    ax2.set_ylabel("Top-3 Overlap vs. Original Model")
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_ylim(-0.05, 1.08)
    ax2.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "exp1_progressive_randomization.png")
    plt.close(fig)

    # Figure 2: Random-Label Retraining vs Model-Independent Baselines
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1, ax2 = axes

    methods = ["SHAP", "LIME", "PFI"]
    rl_ordered = rl_summary.set_index("method").loc[methods]
    x = np.arange(len(methods))
    bars = ax1.bar(
        x,
        rl_ordered["tau_mean"],
        yerr=rl_ordered["tau_std"],
        capsize=4,
        color=[colors[m] for m in methods],
        alpha=0.85,
        edgecolor="black",
        linewidth=0.7,
    )
    ax1.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods)
    ax1.set_ylabel("Kendall's $\\tau$ vs. Original Model")
    ax1.set_title("A. Random-Label Retraining Sanity Check (10 Seeds)")
    ax1.set_ylim(-0.3, 0.78)
    for bar, (_, row) in zip(bars, rl_ordered.iterrows()):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            max(row["tau_mean"], 0) + row["tau_std"] + 0.025,
            f"AUC={row['test_auc_mean']:.2f}\n$\\tau$={row['tau_mean']:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Panel B: Model-Independent Baselines vs Model-Dependent Explainers
    baselines = ["TrainVariance", "NormalizedIQR", "MeanZDistance"]
    b_labels = ["Train Variance", "Normalized IQR", "Mean Z-Distance"]
    width = 0.25
    for idx_m, method in enumerate(methods):
        sub = comp_df[comp_df["method"] == method].set_index("baseline").loc[baselines]
        ax2.bar(
            np.arange(len(baselines)) + (idx_m - 1) * width,
            sub["kendall_tau"],
            width=width,
            label=method,
            color=colors[method],
            alpha=0.85,
            edgecolor="black",
            linewidth=0.6,
        )
    ax2.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_xticks(np.arange(len(baselines)))
    ax2.set_xticklabels(b_labels)
    ax2.set_ylabel("Kendall's $\\tau$ with Model-Dependent Ranking")
    ax2.set_title("B. Agreement with Model-Independent Baselines")
    ax2.set_ylim(-0.3, 0.65)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "exp1_random_label_and_baselines.png")
    plt.close(fig)


if __name__ == "__main__":
    run_sanity_checks()

