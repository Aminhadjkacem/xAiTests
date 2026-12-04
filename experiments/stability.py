"""Experiment 3: Stability Evaluation under Small Input Perturbations on HELOC.

Evaluates explanation stability for SHAP, LIME (both stochastic and fixed-seed),
and Permutation Feature Importance across 10 repetitions of small continuous
perturbations (sigma_noise = 0.05 * train_std on non-missing continuous features).

Enforces class-prediction consistency between original and perturbed samples via
rejection sampling, while also recording unfiltered prediction consistency and
mean |Delta P| to show explicitly that prediction stability does NOT guarantee
explanation stability. Extracts concrete case studies where predictions are
nearly invariant (|Delta P| < 0.01) yet feature rankings change substantially.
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
    spearman_rho,
    stratified_sample_indices,
    top_k_agreement,
    top_k_indices,
)
from explainers.lime_explainer import LimeExplainerWrapper
from explainers.permutation_explainer import PermutationExplainerWrapper
from explainers.shap_explainer import ShapExplainerWrapper

OUT_DIR = RESULTS_DIR / "stability"
SEEDS = list(range(10))
NOISE_ALPHA = 0.05


def generate_class_consistent_perturbations(
    X: pd.DataFrame,
    model,
    train_std: pd.Series,
    train_min: pd.Series,
    train_max: pd.Series,
    alpha: float,
    seed: int,
    max_attempts: int = 50,
) -> tuple[pd.DataFrame, float, float]:
    """Perturb non-missing continuous features while preserving predicted class.

    Returns:
        X_pert: perturbed DataFrame with 100% class agreement with X
        unfiltered_consistency: fraction keeping same class on the very first draw
        mean_abs_delta_p: mean |P(x) - P(x_pert)| after enforcing class consistency
    """
    rng = np.random.default_rng(seed)
    cols = list(X.columns)
    cont_mask = np.array([not c.endswith("__special") for c in cols], dtype=bool)
    stds = train_std.values.astype(float) * alpha
    mins = train_min.values.astype(float)
    maxs = train_max.values.astype(float)

    orig_arr = X.values.astype(float)
    n, p = orig_arr.shape
    p_orig = model.predict_proba(X)[:, 1]
    y_orig = (p_orig >= 0.5).astype(int)

    def _draw(base_arr: np.ndarray, scale: float = 1.0) -> np.ndarray:
        noise = rng.normal(0.0, stds * scale, size=base_arr.shape)
        noise[:, ~cont_mask] = 0.0
        nan_mask = np.isnan(base_arr)
        cand = base_arr + noise
        # Clip continuous non-NaN entries to training bounds
        cand = np.clip(cand, mins, maxs)
        cand[nan_mask] = np.nan
        return cand

    # First draw -> measure unfiltered prediction consistency
    pert_arr = _draw(orig_arr, scale=1.0)
    p_first = model.predict_proba(pd.DataFrame(pert_arr, columns=cols))[:, 1]
    y_first = (p_first >= 0.5).astype(int)
    matched = y_first == y_orig
    unfiltered_consistency = float(np.mean(matched))

    # Rejection sampling for mismatched boundary instances
    attempt = 1
    while not np.all(matched) and attempt < max_attempts:
        bad_idx = np.where(~matched)[0]
        scale = 1.0 if attempt < 25 else 0.35
        cand_sub = _draw(orig_arr[bad_idx], scale=scale)
        p_sub = model.predict_proba(pd.DataFrame(cand_sub, columns=cols))[:, 1]
        y_sub = (p_sub >= 0.5).astype(int)
        ok_sub = y_sub == y_orig[bad_idx]
        pert_arr[bad_idx[ok_sub]] = cand_sub[ok_sub]
        matched[bad_idx[ok_sub]] = True
        attempt += 1

    # Fallback if any extreme boundary point still flipped: keep original row (0 noise)
    if not np.all(matched):
        still_bad = np.where(~matched)[0]
        pert_arr[still_bad] = orig_arr[still_bad]

    X_pert = pd.DataFrame(pert_arr, columns=cols, index=X.index)
    p_pert = model.predict_proba(X_pert)[:, 1]
    mean_abs_dp = float(np.mean(np.abs(p_orig - p_pert)))
    return X_pert, unfiltered_consistency, mean_abs_dp


def run_stability() -> None:
    set_plot_style()
    Fico = load_project()
    X_train = Fico.X_search
    X_test, y_test = Fico.X_eval, Fico.y_eval
    bb = Fico.bb
    feature_names = list(X_train.columns)

    train_std = X_train.std(ddof=1).fillna(1.0)
    train_min = X_train.min().fillna(0.0)
    train_max = X_train.max().fillna(1.0)

    idx_local = stratified_sample_indices(y_test, 200, seed=42)
    idx_pfi = stratified_sample_indices(y_test, 1000, seed=42)
    X_loc = X_test.iloc[idx_local]
    X_pfi, y_pfi = X_test.iloc[idx_pfi], y_test.iloc[idx_pfi]

    print("[Stability] Computing unperturbed reference explanations...")
    shap_wrap = ShapExplainerWrapper(bb, feature_names)
    shap_orig_loc = shap_wrap.explain_local(X_loc)
    shap_orig_glob = np.mean(np.abs(shap_orig_loc), axis=0)

    lime_fixed = LimeExplainerWrapper(bb, X_train, random_state=42, num_samples=1000)
    lime_orig_loc = lime_fixed.explain_local(X_loc)
    lime_orig_glob = np.mean(np.abs(lime_orig_loc), axis=0)

    pfi_wrap = PermutationExplainerWrapper(
        bb, feature_names, scoring="roc_auc", n_repeats=10, random_state=42
    )
    pfi_orig_glob, _ = pfi_wrap.explain_global(X_pfi, y_pfi)

    p_loc_orig = bb.predict_proba(X_loc)[:, 1]

    rep_rows = []
    case_candidates = []

    print("[Stability] Running 10 perturbation repetitions...")
    for seed in SEEDS:
        X_loc_pert, unfilt_loc, dp_loc = generate_class_consistent_perturbations(
            X_loc, bb, train_std, train_min, train_max, NOISE_ALPHA, seed=8000 + seed
        )
        X_pfi_pert, unfilt_pfi, dp_pfi = generate_class_consistent_perturbations(
            X_pfi, bb, train_std, train_min, train_max, NOISE_ALPHA, seed=9000 + seed
        )
        p_loc_pert = bb.predict_proba(X_loc_pert)[:, 1]

        # 1. SHAP
        shap_pert_loc = shap_wrap.explain_local(X_loc_pert)
        shap_pert_glob = np.mean(np.abs(shap_pert_loc), axis=0)

        s_top1 = [top_k_agreement(np.abs(shap_orig_loc[i]), np.abs(shap_pert_loc[i]), 1) for i in range(len(X_loc))]
        s_top3 = [top_k_agreement(np.abs(shap_orig_loc[i]), np.abs(shap_pert_loc[i]), 3) for i in range(len(X_loc))]
        s_tau = [kendall_tau(np.abs(shap_orig_loc[i]), np.abs(shap_pert_loc[i])) for i in range(len(X_loc))]

        rep_rows.append(
            {
                "seed": seed,
                "scope": "Local",
                "method": "SHAP",
                "unfiltered_pred_consistency": unfilt_loc,
                "filtered_pred_consistency": 1.0,
                "mean_abs_delta_p": dp_loc,
                "top1_agreement": float(np.mean(s_top1)),
                "top3_agreement": float(np.mean(s_top3)),
                "kendall_tau": float(np.mean(s_tau)),
                "spearman_rho": float(
                    np.mean([spearman_rho(np.abs(shap_orig_loc[i]), np.abs(shap_pert_loc[i])) for i in range(len(X_loc))])
                ),
            }
        )
        rep_rows.append(
            {
                "seed": seed,
                "scope": "Global",
                "method": "SHAP",
                "unfiltered_pred_consistency": unfilt_loc,
                "filtered_pred_consistency": 1.0,
                "mean_abs_delta_p": dp_loc,
                "top1_agreement": top_k_agreement(shap_orig_glob, shap_pert_glob, 1),
                "top3_agreement": top_k_agreement(shap_orig_glob, shap_pert_glob, 3),
                "kendall_tau": kendall_tau(shap_orig_glob, shap_pert_glob),
                "spearman_rho": spearman_rho(shap_orig_glob, shap_pert_glob),
            }
        )

        # 2a. LIME (Fixed seed: isolates input perturbation sensitivity)
        lime_pert_fixed_wrap = LimeExplainerWrapper(bb, X_train, random_state=42, num_samples=1000)
        lime_pert_fixed_loc = lime_pert_fixed_wrap.explain_local(X_loc_pert)
        lime_pert_fixed_glob = np.mean(np.abs(lime_pert_fixed_loc), axis=0)

        lf_top1 = [top_k_agreement(np.abs(lime_orig_loc[i]), np.abs(lime_pert_fixed_loc[i]), 1) for i in range(len(X_loc))]
        lf_top3 = [top_k_agreement(np.abs(lime_orig_loc[i]), np.abs(lime_pert_fixed_loc[i]), 3) for i in range(len(X_loc))]
        lf_tau = [kendall_tau(np.abs(lime_orig_loc[i]), np.abs(lime_pert_fixed_loc[i])) for i in range(len(X_loc))]

        rep_rows.append(
            {
                "seed": seed,
                "scope": "Local",
                "method": "LIME_fixed_seed",
                "unfiltered_pred_consistency": unfilt_loc,
                "filtered_pred_consistency": 1.0,
                "mean_abs_delta_p": dp_loc,
                "top1_agreement": float(np.mean(lf_top1)),
                "top3_agreement": float(np.mean(lf_top3)),
                "kendall_tau": float(np.mean(lf_tau)),
                "spearman_rho": float(
                    np.mean([spearman_rho(np.abs(lime_orig_loc[i]), np.abs(lime_pert_fixed_loc[i])) for i in range(len(X_loc))])
                ),
            }
        )
        rep_rows.append(
            {
                "seed": seed,
                "scope": "Global",
                "method": "LIME_fixed_seed",
                "unfiltered_pred_consistency": unfilt_loc,
                "filtered_pred_consistency": 1.0,
                "mean_abs_delta_p": dp_loc,
                "top1_agreement": top_k_agreement(lime_orig_glob, lime_pert_fixed_glob, 1),
                "top3_agreement": top_k_agreement(lime_orig_glob, lime_pert_fixed_glob, 3),
                "kendall_tau": kendall_tau(lime_orig_glob, lime_pert_fixed_glob),
                "spearman_rho": spearman_rho(lime_orig_glob, lime_pert_fixed_glob),
            }
        )

        # 2b. LIME (Stochastic seed: end-to-end stability including Monte Carlo sampling)
        lime_stoch_wrap = LimeExplainerWrapper(bb, X_train, random_state=100 + seed, num_samples=1000)
        lime_pert_stoch_loc = lime_stoch_wrap.explain_local(X_loc_pert)
        lime_pert_stoch_glob = np.mean(np.abs(lime_pert_stoch_loc), axis=0)

        ls_top1 = [top_k_agreement(np.abs(lime_orig_loc[i]), np.abs(lime_pert_stoch_loc[i]), 1) for i in range(len(X_loc))]
        ls_top3 = [top_k_agreement(np.abs(lime_orig_loc[i]), np.abs(lime_pert_stoch_loc[i]), 3) for i in range(len(X_loc))]
        ls_tau = [kendall_tau(np.abs(lime_orig_loc[i]), np.abs(lime_pert_stoch_loc[i])) for i in range(len(X_loc))]

        rep_rows.append(
            {
                "seed": seed,
                "scope": "Local",
                "method": "LIME",
                "unfiltered_pred_consistency": unfilt_loc,
                "filtered_pred_consistency": 1.0,
                "mean_abs_delta_p": dp_loc,
                "top1_agreement": float(np.mean(ls_top1)),
                "top3_agreement": float(np.mean(ls_top3)),
                "kendall_tau": float(np.mean(ls_tau)),
                "spearman_rho": float(
                    np.mean([spearman_rho(np.abs(lime_orig_loc[i]), np.abs(lime_pert_stoch_loc[i])) for i in range(len(X_loc))])
                ),
            }
        )
        rep_rows.append(
            {
                "seed": seed,
                "scope": "Global",
                "method": "LIME",
                "unfiltered_pred_consistency": unfilt_loc,
                "filtered_pred_consistency": 1.0,
                "mean_abs_delta_p": dp_loc,
                "top1_agreement": top_k_agreement(lime_orig_glob, lime_pert_stoch_glob, 1),
                "top3_agreement": top_k_agreement(lime_orig_glob, lime_pert_stoch_glob, 3),
                "kendall_tau": kendall_tau(lime_orig_glob, lime_pert_stoch_glob),
                "spearman_rho": spearman_rho(lime_orig_glob, lime_pert_stoch_glob),
            }
        )

        # 3. Permutation Importance (Global on N=1000 class-consistent set)
        pfi_pert_wrap = PermutationExplainerWrapper(
            bb, feature_names, scoring="roc_auc", n_repeats=10, random_state=42 + seed
        )
        pfi_pert_glob, _ = pfi_pert_wrap.explain_global(X_pfi_pert, y_pfi)
        rep_rows.append(
            {
                "seed": seed,
                "scope": "Global",
                "method": "PFI",
                "unfiltered_pred_consistency": unfilt_pfi,
                "filtered_pred_consistency": 1.0,
                "mean_abs_delta_p": dp_pfi,
                "top1_agreement": top_k_agreement(pfi_orig_glob, pfi_pert_glob, 1),
                "top3_agreement": top_k_agreement(pfi_orig_glob, pfi_pert_glob, 3),
                "kendall_tau": kendall_tau(pfi_orig_glob, pfi_pert_glob),
                "spearman_rho": spearman_rho(pfi_orig_glob, pfi_pert_glob),
            }
        )

        # Collect prediction-stable yet explanation-unstable case studies on seed 0
        if seed == 0:
            for i in range(len(X_loc)):
                dp_i = abs(float(p_loc_orig[i] - p_loc_pert[i]))
                if dp_i < 0.015:
                    s_t1 = s_top1[i]
                    s_t3 = s_top3[i]
                    l_t1 = ls_top1[i]
                    l_t3 = ls_top3[i]
                    if s_t1 == 0.0 or l_t1 == 0.0 or s_tau[i] < 0.7 or ls_tau[i] < 0.4:
                        orig_s_top3 = [feature_names[j] for j in top_k_indices(np.abs(shap_orig_loc[i]), 3)]
                        pert_s_top3 = [feature_names[j] for j in top_k_indices(np.abs(shap_pert_loc[i]), 3)]
                        orig_l_top3 = [feature_names[j] for j in top_k_indices(np.abs(lime_orig_loc[i]), 3)]
                        pert_l_top3 = [feature_names[j] for j in top_k_indices(np.abs(lime_pert_stoch_loc[i]), 3)]
                        case_candidates.append(
                            {
                                "eval_index": int(idx_local[i]),
                                "p_orig": float(p_loc_orig[i]),
                                "p_pert": float(p_loc_pert[i]),
                                "abs_delta_p": dp_i,
                                "shap_tau": s_tau[i],
                                "shap_top1_match": s_t1,
                                "shap_top3_orig": " | ".join(orig_s_top3),
                                "shap_top3_pert": " | ".join(pert_s_top3),
                                "lime_tau": ls_tau[i],
                                "lime_top1_match": l_t1,
                                "lime_top3_orig": " | ".join(orig_l_top3),
                                "lime_top3_pert": " | ".join(pert_l_top3),
                            }
                        )
        print(f"  Completed repetition {seed + 1}/10")

    raw_df = pd.DataFrame(rep_rows)
    raw_df.to_csv(OUT_DIR / "stability_raw.csv", index=False)

    summary_df = (
        raw_df.groupby(["scope", "method"], as_index=False)
        .agg(
            unfiltered_pred_consistency_mean=("unfiltered_pred_consistency", "mean"),
            unfiltered_pred_consistency_std=("unfiltered_pred_consistency", "std"),
            mean_abs_delta_p_mean=("mean_abs_delta_p", "mean"),
            mean_abs_delta_p_std=("mean_abs_delta_p", "std"),
            top1_mean=("top1_agreement", "mean"),
            top1_std=("top1_agreement", "std"),
            top3_mean=("top3_agreement", "mean"),
            top3_std=("top3_agreement", "std"),
            tau_mean=("kendall_tau", "mean"),
            tau_std=("kendall_tau", "std"),
            rho_mean=("spearman_rho", "mean"),
            rho_std=("spearman_rho", "std"),
        )
        .fillna(0.0)
    )
    summary_df.to_csv(OUT_DIR / "stability_summary.csv", index=False)

    cases_df = pd.DataFrame(case_candidates).sort_values("shap_tau").head(15)
    cases_df.to_csv(OUT_DIR / "unstable_case_studies.csv", index=False)

    _plot_stability(raw_df, summary_df)

    with open(OUT_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "noise_alpha_std_fraction": NOISE_ALPHA,
                "n_local_samples": int(len(X_loc)),
                "n_pfi_samples": int(len(X_pfi)),
                "n_repetitions": len(SEEDS),
            },
            f,
            indent=2,
        )

    print("[Stability] Done! Saved results to", OUT_DIR)


def _plot_stability(raw_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    colors = {
        "SHAP": "#1f77b4",
        "LIME": "#ff7f0e",
        "LIME_fixed_seed": "#f5b041",
        "PFI": "#2ca02c",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel A: Local Stability distributions (boxplot across 10 repetitions)
    ax1 = axes[0]
    loc_methods = ["SHAP", "LIME_fixed_seed", "LIME"]
    loc_labels = ["SHAP\n(Local)", "LIME\n(Fixed Seed)", "LIME\n(Stochastic)"]
    data_loc = [
        raw_df[(raw_df["scope"] == "Local") & (raw_df["method"] == m)]["kendall_tau"].values
        for m in loc_methods
    ]
    bp = ax1.boxplot(data_loc, tick_labels=loc_labels, patch_artist=True, widths=0.5)
    for patch, m in zip(bp["boxes"], loc_methods):
        patch.set_facecolor(colors[m])
        patch.set_alpha(0.75)
    ax1.set_ylabel("Kendall's $\\tau$ (Original vs. Perturbed)")
    ax1.set_title("A. Local Explanation Stability (10 Perturbation Reps)")
    ax1.set_ylim(0.0, 1.05)

    # Panel B: Global & Local Comparison Bar Chart (Top-1, Top-3, Kendall Tau)
    ax2 = axes[1]
    groups = [
        ("Local", "SHAP", "SHAP (Loc)"),
        ("Local", "LIME", "LIME (Loc)"),
        ("Global", "SHAP", "SHAP (Glob)"),
        ("Global", "LIME", "LIME (Glob)"),
        ("Global", "PFI", "PFI (Glob)"),
    ]
    x = np.arange(len(groups))
    w = 0.26
    t1_m, t1_s, t3_m, t3_s, tau_m, tau_s = [], [], [], [], [], []
    for sc, m, _ in groups:
        r = summary_df[(summary_df["scope"] == sc) & (summary_df["method"] == m)].iloc[0]
        t1_m.append(r["top1_mean"])
        t1_s.append(r["top1_std"])
        t3_m.append(r["top3_mean"])
        t3_s.append(r["top3_std"])
        tau_m.append(r["tau_mean"])
        tau_s.append(r["tau_std"])

    ax2.bar(x - w, t1_m, yerr=t1_s, width=w, label="Top-1 Agree.", color="#4c72b0", capsize=2.5)
    ax2.bar(x, t3_m, yerr=t3_s, width=w, label="Top-3 Agree.", color="#55a868", capsize=2.5)
    ax2.bar(x + w, tau_m, yerr=tau_s, width=w, label="Kendall's $\\tau$", color="#c44e52", capsize=2.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[2] for g in groups], rotation=15, fontsize=8.5)
    ax2.set_ylabel("Stability Score (Mean $\\pm$ SD)")
    ax2.set_title("B. Stability Metrics Across Methods & Scopes")
    ax2.set_ylim(0.0, 1.12)
    ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "exp3_stability_distributions.png")
    plt.close(fig)


if __name__ == "__main__":
    run_stability()

