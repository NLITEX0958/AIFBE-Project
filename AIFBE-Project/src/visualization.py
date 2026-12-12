import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid", context="notebook")


def plot_actual_vs_predicted_and_residuals(
    y_true, y_pred, target_name: str, model_label: str, metrics: dict, save_dir: Path
):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.scatter(y_true, y_pred, alpha=0.65, edgecolors="k", linewidth=0.4)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=2, label="Ideal (y = x)")
    ax.set_title(f"{target_name} - {model_label}\nActual vs. Predicted")
    ax.set_xlabel(f"Actual {target_name}")
    ax.set_ylabel(f"Predicted {target_name}")
    ax.legend(loc="upper left")
    txt = f"R² = {metrics['R2']:.4f}\nRMSE = {metrics['RMSE']:.2f}\nMAE = {metrics['MAE']:.2f}\nMAPE = {metrics['MAPE']:.2f}%"
    ax.text(
        0.95, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    ax2 = axes[1]
    ax2.scatter(y_pred, residuals, alpha=0.65, color="darkorange", edgecolors="k", linewidth=0.4)
    ax2.axhline(0.0, color="red", linestyle="--", lw=2)
    ax2.set_title(f"{target_name} - {model_label}\nResidual Plot")
    ax2.set_xlabel(f"Predicted {target_name}")
    ax2.set_ylabel("Residuals (Actual - Predicted)")

    plt.tight_layout()
    fname = f"{target_name}_{model_label.replace(' ', '_')}_actual_residual.png"
    plt.savefig(save_dir / fname, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_convergence_curves(
    histories: dict, title: str, ylabel: str, save_path: Path
):
    fig = plt.figure(figsize=(10, 5.5))
    for algo, hist in histories.items():
        if hist:
            plt.plot(range(1, len(hist) + 1), hist, lw=2, label=algo)
    plt.title(title, fontsize=13)
    plt.xlabel("Iteration / Trial")
    plt.ylabel(ylabel)
    plt.legend(loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_before_after_optimization(comp_df: pd.DataFrame, target_name: str, save_dir: Path):
    sub = comp_df[comp_df["Target"] == target_name]
    melted = sub.melt(
        id_vars=["Model"],
        value_vars=["Baseline_Test_R2", "Optimized_Test_R2"],
        var_name="Stage",
        value_name="R2",
    )
    melted["Stage"] = melted["Stage"].replace({
        "Baseline_Test_R2": "Baseline",
        "Optimized_Test_R2": "Optimized (Best HPO)",
    })

    fig = plt.figure(figsize=(8, 5))
    ax = sns.barplot(data=melted, x="Model", y="R2", hue="Stage", palette="viridis")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", padding=3, fontsize=9)
    plt.title(f"{target_name}: Baseline vs. Optimized Model Performance (Test R²)")
    plt.ylim(0, min(1.08, melted["R2"].max() + 0.1))
    plt.tight_layout()
    plt.savefig(save_dir / f"{target_name}_before_after_hpo.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_selection_matrix(fs_results: dict, all_features: list, target_name: str, save_dir: Path):
    algos = list(fs_results["algorithms"].keys())
    matrix = pd.DataFrame(0, index=algos, columns=all_features)
    for algo in algos:
        for feat in fs_results["algorithms"][algo]["selected_features"]:
            matrix.loc[algo, feat] = 1

    fig = plt.figure(figsize=(max(10, len(all_features) * 0.8), 4.5))
    sns.heatmap(matrix, annot=True, cmap="YlGn", cbar=False, linewidths=0.8, linecolor="gray")
    plt.title(f"{target_name}: Selected Feature Subsets Across Metaheuristics (1 = Selected)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(save_dir / f"{target_name}_fs_subset_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)