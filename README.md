# Week 12 XAI Evaluation — HELOC Dataset

Scientific audit of post-hoc Explainable AI (XAI) methods (**SHAP TreeExplainer**, **LIME**, and **Permutation Feature Importance**) applied to a `HistGradientBoostingClassifier` trained on the FICO Home Equity Line of Credit (`heloc.csv`) dataset.

The audit strictly preserves the existing preprocessing, missing-value encoding (`-9, -8, -7 -> NaN` plus 8 `__special` binary flags), stratified 30/70 train/test split (`random_state=42`), and tuned black-box model in `Fico.py`.

---

## Project Structure

```text
ODEV7/
├── Fico.py                         # Unchanged baseline pipeline & fitted HistGradientBoostingClassifier
├── heloc.csv                       # Original HELOC dataset (9,871 rows x 24 columns)
├── requirements.txt                # Python dependencies
├── run_all.py                      # End-to-end runner for all experiments + PDF report
├── README.md
│
├── explainers/
│   ├── __init__.py
│   ├── common.py                   # Data loader, ranking metrics (Kendall tau, Top-k), plotting style
│   ├── shap_explainer.py           # TreeSHAP wrapper (tree_path_dependent & interventional)
│   ├── lime_explainer.py           # LimeTabularExplainer wrapper (train-median NaN fill + categorical __special)
│   └── permutation_explainer.py    # Permutation Feature Importance wrapper (ROC-AUC scoring)
│
├── experiments/
│   ├── __init__.py
│   ├── sanity_checks.py            # Exp 1: Cascading tree randomization, random-label retraining, baselines
│   ├── faithfulness.py             # Exp 2: Top-k feature masking, 2 backgrounds, AUDC, background Tau
│   ├── stability.py                # Exp 3: Class-consistent input perturbations (10 reps) & unstable cases
│   ├── agreement.py                # Exp 4: Pairwise Top-1, Top-3, Kendall tau & feature rank comparison
│   ├── disagreement_analysis.py    # Exp 4B: Controlled hypothesis test on LIME-PFI disagreement
│   └── generate_report.py          # Builds report/final_report.pdf (5 pages) from actual CSVs & figures
│
├── results/
│   ├── sanity_checks/              # Raw & summary CSVs + config.json
│   ├── faithfulness/               # Deletion curves, AUDC, top-k tables, background agreement CSVs
│   ├── stability/                  # Perturbation repetition CSVs & prediction-stable/rank-unstable cases
│   └── agreement/                  # Pairwise agreement, feature split counts, hypothesis test CSVs
│
├── figures/                        # Publication-quality 300-DPI PNG figures
└── report/
    └── final_report.pdf            # Concise 5-page academic evaluation report
```

---

## Installation

1. Ensure Python 3.10+ is active.
2. Install required dependencies from the project root:

```bash
cd /home/amin/xAi/ODEV7
pip install -r requirements.txt
```

---

## Step-by-Step Execution

Always run commands from the project root (`/home/amin/xAi/ODEV7`) so `Fico.py` resolves `heloc.csv` directly.

### Step 0: Verify the Baseline Model
```bash
python3 Fico.py
```
Expected output: `Train ROC AUC: 0.8579`, `Test ROC AUC: 0.7946`.

### Step 1: Experiment 1 — Sanity Checks
Runs 4 cascading tree randomization stages (25%–100%, 10 seeds), 10 random-label retrainings, and 3 model-independent baselines (`TrainVariance`, `NormalizedIQR`, `MeanZDistance`):
```bash
python3 experiments/sanity_checks.py
```
Outputs: `results/sanity_checks/*.csv`, `figures/exp1_progressive_randomization.png`, `figures/exp1_random_label_and_baselines.png`.

### Step 2: Experiment 2 — Faithfulness Evaluation
Runs tabular top-$k$ replacement ($k \in \{0,1,2,3,5,7,10,15,20,25,31\}$) under two training-only background strategies (`TrainMedian` and `TrainSampled` $\times 10$ seeds), computes $\text{AUDC}_{\text{AUC}}$ and $\text{AUDC}_{|\Delta P|}$, and measures background ranking agreement:
```bash
python3 experiments/faithfulness.py
```
Outputs: `results/faithfulness/*.csv`, `figures/exp2_faithfulness_curves.png`, `figures/exp2_background_comparison.png`.

### Step 3: Experiment 3 — Stability Evaluation
Generates small Gaussian perturbations ($\alpha = 0.05\,\sigma_{\text{train}}$) across 10 repetitions with rejection sampling to guarantee 100% class-prediction consistency, evaluating SHAP, stochastic LIME, fixed-seed LIME, and PFI:
```bash
python3 experiments/stability.py
```
Outputs: `results/stability/*.csv`, `figures/exp3_stability_distributions.png`.

### Step 4: Experiment 4 — Pairwise Agreement & Disagreement Investigation
Computes pairwise Top-1, Top-3, and Kendall's $\tau$ across 10 seeds, identifies the lowest-agreement pair (`LIME vs. PFI`), and runs a 6-condition controlled hypothesis test:
```bash
python3 experiments/agreement.py
python3 experiments/disagreement_analysis.py
```
Outputs: `results/agreement/*.csv`, `figures/exp4_agreement_heatmaps.png`, `figures/exp4_feature_ranking_comparison.png`, `figures/exp4_disagreement_hypothesis.png`.

### Step 5: Generate the 5-Page Academic PDF Report
Compiles all saved CSV metrics and figures into the 5-page report:
```bash
python3 experiments/generate_report.py
```
Output: `report/final_report.pdf` (verified $\le 5$ pages).

### Optional: Run Everything End-to-End
```bash
python3 run_all.py
```

