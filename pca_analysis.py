"""
Anderson Cancer Center - Principal Component Analysis (PCA)
============================================================
Milestone 2 Assignment
Data Analyst Task: Identify essential variables for donor funding model
using PCA on the breast cancer dataset from sklearn.

Modules covered: 1 through 5
"""

# ─────────────────────────────────────────────
# 1. Imports
# ─────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
)


# ─────────────────────────────────────────────
# 2. Load Dataset
# ─────────────────────────────────────────────
def load_data():
    """Load the breast cancer dataset and return a DataFrame."""
    cancer = load_breast_cancer()
    df = pd.DataFrame(data=cancer.data, columns=cancer.feature_names)
    df["target"] = cancer.target          # 0 = malignant, 1 = benign
    df["diagnosis"] = df["target"].map({0: "Malignant", 1: "Benign"})
    return df, cancer


# ─────────────────────────────────────────────
# 3. Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────────
def exploratory_analysis(df, cancer):
    """Print key statistics about the dataset."""
    print("=" * 60)
    print("  ANDERSON CANCER CENTER — PCA ANALYSIS")
    print("=" * 60)
    print(f"\nDataset shape        : {df.shape}")
    print(f"Features             : {len(cancer.feature_names)}")
    print(f"Target classes       : {list(cancer.target_names)}")
    print(f"\nClass distribution:")
    print(df["diagnosis"].value_counts().to_string())
    print(f"\nFirst 5 rows (selected columns):")
    print(df[list(cancer.feature_names[:5]) + ["diagnosis"]].head().to_string())
    print(f"\nMissing values       : {df.isnull().sum().sum()}")
    print()


# ─────────────────────────────────────────────
# 4. Feature Scaling
# ─────────────────────────────────────────────
def scale_features(df, cancer):
    """Standardise features to zero mean and unit variance."""
    X = df[cancer.feature_names].values
    y = df["target"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Feature scaling complete (StandardScaler).")
    print(f"  Mean  ≈ {X_scaled.mean():.4f}  (expected ≈ 0)")
    print(f"  Std   ≈ {X_scaled.std():.4f}  (expected ≈ 1)\n")
    return X_scaled, y, scaler


# ─────────────────────────────────────────────
# 5. PCA — Reduce to 2 Components
# ─────────────────────────────────────────────
def apply_pca(X_scaled, n_components=2):
    """
    Apply PCA and reduce dataset to n_components principal components.

    Parameters
    ----------
    X_scaled    : np.ndarray — Standardised feature matrix
    n_components: int        — Number of PCA components (default = 2)

    Returns
    -------
    pca         : fitted PCA object
    X_pca       : transformed data (n_samples × n_components)
    """
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)

    print("─" * 60)
    print(f"  PCA RESULTS ({n_components} components)")
    print("─" * 60)
    for i, (ev, cum) in enumerate(zip(explained, cumulative), start=1):
        print(f"  PC{i}: {ev * 100:.2f}% variance  "
              f"(cumulative: {cum * 100:.2f}%)")
    print(f"\n  Total variance retained: {cumulative[-1] * 100:.2f}%\n")

    return pca, X_pca


# ─────────────────────────────────────────────
# 6. Visualisation
# ─────────────────────────────────────────────
def plot_pca_scatter(X_pca, y, cancer, save=True):
    """2-D scatter plot of the two principal components."""
    colours = {0: "#E63946", 1: "#2A9D8F"}   # red = malignant, teal = benign
    labels  = {0: "Malignant", 1: "Benign"}

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")

    for cls in [0, 1]:
        mask = y == cls
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=colours[cls], label=labels[cls],
            alpha=0.75, edgecolors="white", linewidths=0.3, s=55,
        )

    ax.set_xlabel("Principal Component 1", color="white", fontsize=12)
    ax.set_ylabel("Principal Component 2", color="white", fontsize=12)
    ax.set_title("PCA — Breast Cancer Dataset (2 Components)",
                 color="white", fontsize=14, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(facecolor="#1C2333", edgecolor="#444", labelcolor="white")
    ax.grid(True, linestyle="--", alpha=0.2, color="white")

    plt.tight_layout()
    if save:
        plt.savefig("pca_scatter.png", dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print("  Saved: pca_scatter.png")
    plt.show()


def plot_explained_variance(pca, save=True):
    """Bar chart of explained variance ratio per component."""
    n = len(pca.explained_variance_ratio_)
    labels = [f"PC{i}" for i in range(1, n + 1)]

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")

    bars = ax.bar(labels, pca.explained_variance_ratio_ * 100,
                  color=["#E63946", "#2A9D8F"][:n], edgecolor="white",
                  linewidth=0.5)

    for bar, val in zip(bars, pca.explained_variance_ratio_ * 100):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom",
                color="white", fontsize=11)

    ax.set_xlabel("Principal Component", color="white", fontsize=12)
    ax.set_ylabel("Explained Variance (%)", color="white", fontsize=12)
    ax.set_title("Explained Variance by PCA Component",
                 color="white", fontsize=14, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.set_ylim(0, max(pca.explained_variance_ratio_ * 100) + 10)

    plt.tight_layout()
    if save:
        plt.savefig("explained_variance.png", dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print("  Saved: explained_variance.png")
    plt.show()


def plot_loading_heatmap(pca, cancer, save=True):
    """Heat-map of feature loadings for each principal component."""
    loadings = pd.DataFrame(
        pca.components_.T,
        index=cancer.feature_names,
        columns=[f"PC{i}" for i in range(1, pca.n_components_ + 1)],
    )

    fig, ax = plt.subplots(figsize=(6, 12))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")

    im = ax.imshow(loadings.values, cmap="RdYlGn", aspect="auto",
                   vmin=-1, vmax=1)

    ax.set_xticks(range(pca.n_components_))
    ax.set_xticklabels(loadings.columns, color="white", fontsize=11)
    ax.set_yticks(range(len(cancer.feature_names)))
    ax.set_yticklabels(cancer.feature_names, color="white", fontsize=8)

    for r in range(loadings.shape[0]):
        for c in range(loadings.shape[1]):
            ax.text(c, r, f"{loadings.iloc[r, c]:.2f}",
                    ha="center", va="center", color="black", fontsize=7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    ax.set_title("PCA Feature Loadings", color="white",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        plt.savefig("pca_loadings.png", dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print("  Saved: pca_loadings.png")
    plt.show()


# ─────────────────────────────────────────────
# 7. BONUS — Logistic Regression on PCA Data
# ─────────────────────────────────────────────
def logistic_regression_bonus(X_pca, y):
    """
    BONUS: Train a Logistic Regression classifier on the 2-component
    PCA representation and evaluate its performance.
    """
    print("\n" + "=" * 60)
    print("  BONUS — LOGISTIC REGRESSION ON PCA COMPONENTS")
    print("=" * 60)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_pca, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  Training samples : {len(X_train)}")
    print(f"  Test samples     : {len(X_test)}\n")

    # Fit model
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"  Accuracy         : {acc * 100:.2f}%\n")
    print("  Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Malignant", "Benign"]))

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["Malignant", "Benign"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")

    ax.set_title("Logistic Regression — Confusion Matrix",
                 color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")

    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("  Saved: confusion_matrix.png")
    plt.show()

    # Decision boundary
    _plot_decision_boundary(model, X_pca, y)

    return model, acc


def _plot_decision_boundary(model, X_pca, y):
    """Plot logistic regression decision boundary over PCA scatter."""
    h = 0.05
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                          np.arange(y_min, y_max, h))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")

    ax.contourf(xx, yy, Z, alpha=0.25,
                colors=["#E63946", "#2A9D8F"])
    ax.contour(xx, yy, Z, colors="white", linewidths=0.8, alpha=0.5)

    colours = {0: "#E63946", 1: "#2A9D8F"}
    for cls, label in {0: "Malignant", 1: "Benign"}.items():
        mask = y == cls
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=colours[cls], label=label, edgecolors="white",
                   linewidths=0.4, s=50, alpha=0.85)

    ax.set_xlabel("PC1", color="white", fontsize=12)
    ax.set_ylabel("PC2", color="white", fontsize=12)
    ax.set_title("Logistic Regression Decision Boundary (PCA Space)",
                 color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(facecolor="#1C2333", edgecolor="#444", labelcolor="white")

    plt.tight_layout()
    plt.savefig("decision_boundary.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("  Saved: decision_boundary.png")
    plt.show()


# ─────────────────────────────────────────────
# 8. Main Pipeline
# ─────────────────────────────────────────────
def main():
    # Step 1 — Load data
    df, cancer = load_data()

    # Step 2 — EDA
    exploratory_analysis(df, cancer)

    # Step 3 — Scale
    X_scaled, y, scaler = scale_features(df, cancer)

    # Step 4 — PCA (2 components)
    pca, X_pca = apply_pca(X_scaled, n_components=2)

    # Step 5 — Visualise PCA
    print("Generating visualisations …\n")
    plot_pca_scatter(X_pca, y, cancer)
    plot_explained_variance(pca)
    plot_loading_heatmap(pca, cancer)

    # Step 6 — Export PCA data
    pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    pca_df["target"] = y
    pca_df.to_csv("pca_components.csv", index=False)
    print("  Saved: pca_components.csv")

    # Step 7 — BONUS: Logistic Regression
    model, accuracy = logistic_regression_bonus(X_pca, y)

    print("\n" + "=" * 60)
    print("  ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"  PCA retained    : {pca.explained_variance_ratio_.sum() * 100:.2f}% variance")
    print(f"  LR accuracy     : {accuracy * 100:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
