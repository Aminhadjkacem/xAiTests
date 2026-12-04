"""Experiment 4: Explanation Method Agreement Analysis on HELOC.

Compares SHAP (TreeExplainer), LIME, and Permutation Feature Importance (PFI)
using:
1. Top-1 agreement
2. Top-3 agreement
3. Rank correlation (Kendall's tau and Spearman's rho)

Computes pairwise global agreement tables across 10 stochastic repetitions on the
same stratified evaluation set (N=300), cross-checked against full X_eval (N=6910)
for SHAP vs. PFI, plus per-instance local agreement (SHAP vs. LIME across N=300).
Identifies the lowest-agreement pair and extracts top divergent features to guide
disagreement_analysis.py.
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
    compute_rank_array,
    kendall_tau,
    load_project,
    set_plot_style,
    spearman_rho,
    stratified_sample_indices,
    top_k_agreement,
)
from explainers.lime_explainer import LimeExplainerWrapper
from explainers.permutation_explainer import PermutationExplainerWrapper
from explainers.shap_explainer import ShapExplainerWrapper

OUT_DIR = RESULTS_DIR / "agreement"
SEEDS = list(range(10))


def run_agreement() -> None:
    set_plot_style()
    Fico = load_project()
    X_train = Fico.X_search
    X_test, y_test = Fico.X_eval, Fico.y_eval
    bb = Fico.bb
    feature_names = list(X_train.columns)

    idx_sub = stratified_sample_indices(y_test, 300, seed=42)
    X_sub, y_sub = X_test.iloc[idx_sub], y_test.iloc[idx_sub]

    print("[Agreement] Computing SHAP, LIME (10 seeds), and PFI (10 seeds) on N=300...")
    shap_wrap = ShapExplainerWrapper(bb, feature_names)
    shap_local = shap_wrap.explain_local(X_sub)
    shap_global_sub = np.mean(np.abs(shap_local), axis=0)
    shap_global_full = shap_wrap.explain_global(X_test)

    lime_runs_local = []
    lime_runs_global = []
    pfi_runs_global = []

    for seed in SEEDS:
        lw = LimeExplainerWrapper(bb, X_train, random_state=42 + seed, num_samples=1000)
        l_loc = lw.explain_local(X_sub)
        lime_runs_local.append(l_loc)
        lime_runs_global.append(np.mean(np.abs(l_loc), axis=0))

        pw = PermutationExplainerWrapper(
            bb, feature_names, scoring="roc_auc", n_repeats=10, random_state=42 + seed
        )
        p_glob, _ = pw.explain_global(X_sub, y_sub)
        pfi_runs_global.append(p_glob)

    # Full X_eval PFI reference (10 repeats, seed 42)
    pfi_full_glob, _ = PermutationExplainerWrapper(
        bb, feature_names, scoring="roc_auc", n_repeats=10, random_state=42
    ).explain_global(X_test, y_test)

    # Pairwise Global Agreement across 10 seeds (matched N=300)
    pair_rows = []
    for seed in SEEDS:
        vecs = {
            "SHAP": shap_global_sub,
            "LIME": lime_runs_global[seed],
            "PFI": pfi_runs_global[seed],
        }
        for m1, m2 in [("SHAP", "LIME"), ("SHAP", "PFI"), ("LIME", "PFI")]:
            pair_rows.append(
                {
                    "seed": seed,
                    "method_a": m1,
                    "method_b": m2,
                    "pair": f"{m1} vs. {m2}",
                    "top1_agreement": top_k_agreement(vecs[m1], vecs[m2], 1),
                    "top3_agreement": top_k_agreement(vecs[m1], vecs[m2], 3),
                    "top5_agreement": top_k_agreement(vecs[m1], vecs[m2], 5),
                    "kendall_tau": kendall_tau(vecs[m1], vecs[m2]),
                    "spearman_rho": spearman_rho(vecs[m1], vecs[m2]),
                }
            )

    pair_raw = pd.DataFrame(pair_rows)
    pair_raw.to_csv(OUT_DIR / "pairwise_agreement_raw.csv", index=False)

    pair_summary = (
        pair_raw.groupby(["method_a", "method_b", "pair"], as_index=False)
        .agg(
            top1_mean=("top1_agreement", "mean"),
            top1_std=("top1_agreement", "std"),
            top3_mean=("top3_agreement", "mean"),
            top3_std=("top3_agreement", "std"),
            top5_mean=("top5_agreement", "mean"),
            top5_std=("top5_agreement", "std"),
            tau_mean=("kendall_tau", "mean"),
            tau_std=("kendall_tau", "std"),
            rho_mean=("spearman_rho", "mean"),
            rho_std=("spearman_rho", "std"),
        )
        .fillna(0.0)
    )
    pair_summary.to_csv(OUT_DIR / "pairwise_agreement_summary.csv", index=False)

    # Local SHAP vs LIME per-instance agreement (averaged across 300 instances per seed)
    local_rows = []
    for seed in SEEDS:
        l_loc = lime_runs_local[seed]
        t1 = [top_k_agreement(np.abs(shap_local[i]), np.abs(l_loc[i]), 1) for i in range(len(X_sub))]
        t3 = [top_k_agreement(np.abs(shap_local[i]), np.abs(l_loc[i]), 3) for i in range(len(X_sub))]
        taus = [kendall_tau(np.abs(shap_local[i]), np.abs(l_loc[i])) for i in range(len(X_sub))]
        local_rows.append(
            {
                "seed": seed,
                "top1_mean": float(np.mean(t1)),
                "top3_mean": float(np.mean(t3)),
                "kendall_tau_mean": float(np.mean(taus)),
            }
        )
    local_raw = pd.DataFrame(local_rows)
    local_raw.to_csv(OUT_DIR / "local_shap_lime_agreement_raw.csv", index=False)

    # Full-dataset cross-check (SHAP vs PFI on N=6910; LIME avg over 10 seeds on N=300)
    lime_mean_glob = np.mean(lime_runs_global, axis=0)
    pfi_mean_sub = np.mean(pfi_runs_global, axis=0)

    # Feature-level ranking table
    feat_df = pd.DataFrame(
        {
            "feature": feature_names,
            "SHAP_score_N300": shap_global_sub,
            "LIME_score_N300": lime_mean_glob,
            "PFI_score_N300": pfi_mean_sub,
            "SHAP_score_full": shap_global_full,
            "PFI_score_full": pfi_full_glob,
            "SHAP_rank": compute_rank_array(shap_global_sub),
            "LIME_rank": compute_rank_array(lime_mean_glob),
            "PFI_rank": compute_rank_array(pfi_mean_sub),
            "PFI_rank_full": compute_rank_array(pfi_full_glob),
        }
    )
    feat_df["abs_rank_diff_SHAP_LIME"] = np.abs(feat_df["SHAP_rank"] - feat_df["LIME_rank"])
    feat_df["abs_rank_diff_SHAP_PFI"] = np.abs(feat_df["SHAP_rank"] - feat_df["PFI_rank"])
    feat_df["abs_rank_diff_LIME_PFI"] = np.abs(feat_df["LIME_rank"] - feat_df["PFI_rank"])
    feat_df.to_csv(OUT_DIR / "feature_rankings_comparison.csv", index=False)

    # Identify lowest-agreement pair
    lowest_row = pair_summary.sort_values("tau_mean").iloc[0]
    meta = {
        "lowest_agreement_pair": str(lowest_row["pair"]),
        "lowest_tau_mean": float(lowest_row["tau_mean"]),
        "lowest_tau_std": float(lowest_row["tau_std"]),
        "full_eval_shap_vs_pfi_tau": kendall_tau(shap_global_full, pfi_full_glob),
        "full_eval_shap_vs_pfi_top3": top_k_agreement(shap_global_full, pfi_full_glob, 3),
        "local_shap_vs_lime_tau_mean": float(local_raw["kendall_tau_mean"].mean()),
        "local_shap_vs_lime_tau_std": float(local_raw["kendall_tau_mean"].std(ddof=1)),
        "local_shap_vs_lime_top1_mean": float(local_raw["top1_mean"].mean()),
        "local_shap_vs_lime_top3_mean": float(local_raw["top3_mean"].mean()),
    }
    with open(OUT_DIR / "agreement_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    _plot_agreement(pair_summary, feat_df)
    print("[Agreement] Done! Lowest agreement pair:", meta["lowest_agreement_pair"], f"(tau={meta['lowest_tau_mean']:.3f})")


def _plot_agreement(pair_summary: pd.DataFrame, feat_df: pd.DataFrame) -> None:
    methods = ["SHAP", "LIME", "PFI"]

    def _build_matrix(col: str) -> np.ndarray:
        mat = np.ones((3, 3), dtype=float)
        idx = {m: i for i, m in enumerate(methods)}
        for _, r in pair_summary.iterrows():
            i, j = idx[r["method_a"]], idx[r["method_b"]]
            mat[i, j] = r[col]
            mat[j, i] = r[col]
        return mat

    # Figure 6: Pairwise Agreement Heatmaps (Top-1, Top-3, Kendall Tau)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    specs = [
        ("top1_mean", "top1_std", "Top-1 Agreement"),
        ("top3_mean", "top3_std", "Top-3 Agreement"),
        ("tau_mean", "tau_std", "Kendall's $\\tau$"),
    ]
    for ax, (m_col, s_col, title) in zip(axes, specs):
        mat = _build_matrix(m_col)
        smat = np.zeros((3, 3), dtype=float)
        idx = {m: i for i, m in enumerate(methods)}
        for _, r in pair_summary.iterrows():
            i, j = idx[r["method_a"]], idx[r["method_b"]]
            smat[i, j] = r[s_col]
            smat[j, i] = r[s_col]

        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="YlGnBu")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(methods)
        ax.set_yticklabels(methods)
        ax.set_title(title)
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                txt = "1.00" if i == j else f"{mat[i, j]:.2f}\n$\\pm${smat[i, j]:.2f}"
                color = "white" if mat[i, j] > 0.65 else "black"
                ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.5)

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Score")
    fig.suptitle("Pairwise Explanation Agreement Across 10 Seeds (N=300)", fontsize=11.5, fontweight="bold", y=1.03)
    fig.savefig(FIGURES_DIR / "exp4_agreement_heatmaps.png")
    plt.close(fig)

    # Figure 7: Feature Ranking Comparison across Top-12 Features (by mean rank)
    feat_df = feat_df.copy()
    feat_df["mean_rank"] = feat_df[["SHAP_rank", "LIME_rank", "PFI_rank"]].mean(axis=1)
    top_feats = feat_df.sort_values("mean_rank").head(12).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    y = np.arange(len(top_feats))
    h = 0.26
    ax.barh(y + h, top_feats["SHAP_rank"], height=h, label="SHAP Rank", color="#1f77b4")
    ax.barh(y, top_feats["LIME_rank"], height=h, label="LIME Rank", color="#ff7f0e")
    ax.barh(y - h, top_feats["PFI_rank"], height=h, label="PFI Rank", color="#2ca02c")
    ax.set_yticks(y)
    ax.set_yticklabels(top_feats["feature"], fontsize=8.5)
    ax.set_xlabel("Feature Importance Rank (1 = Most Important)")
    ax.set_title("Feature Ranking Comparison Across Top HELOC Features")
    ax.set_xlim(0, 32)
    ax.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "exp4_feature_ranking_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    run_agreement()

