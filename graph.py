import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    average_precision_score
)


class ModelVisualizer:
    def __init__(self):
        self.graphs_dir = (
            Path(__file__).resolve().parent
            / "graphs"
            / "evaluation"
        )
        self.graphs_dir.mkdir(parents=True, exist_ok=True)
    def save_plot(self, name):
        plt.tight_layout()

        plt.savefig(self.graphs_dir / f"{name}.png", dpi=300)
        plt.show()
        plt.close()

    def plot_roc(self, y_true, probabilities):
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        auc = roc_auc_score(y_true, probabilities)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr,tpr, linewidth=2, label=f"ROC-AUC = {auc:.4f}")
        plt.plot( [0, 1], [0, 1], linestyle="--", color="gray", label="Random classifier")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.grid(alpha=0.3)

        self.save_plot("roc_curve")

    def plot_pr(self, y_true, probabilities):
        precision, recall, _ = precision_recall_curve(
            y_true, probabilities
        )

        ap = average_precision_score(
            y_true, probabilities
        )

        plt.figure(figsize=(8, 6))

        plt.plot(recall, precision, linewidth=2, label=f"AP = {ap:.4f}")
        plt.axhline(y=np.mean(y_true),linestyle="--",color="gray",label="Baseline")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend()
        plt.grid(alpha=0.3)
        self.save_plot("precision_recall_curve")

    def plot_confusion_matrix(self, y_true, probabilities, threshold=0.5):
        y_true = np.asarray(y_true).ravel()
        probabilities = np.asarray(probabilities).ravel()
        y_pred = (probabilities >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(7, 6))
        display = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["Non-toxic", "Toxic"])
        display.plot(ax=ax,cmap="Blues",values_format="d")
        plt.title("Confusion Matrix")
        self.save_plot("confusion_matrix")

    def plot_history(self, history):
        df = pd.DataFrame(history)
        best_epoch = df.loc[df["val_loss"].idxmin(),"epoch"]
        for metric in ["loss", "accuracy", "f1"]:
            plt.figure(figsize=(8, 6))
            plt.plot(df["epoch"], df[f"train_{metric}"], marker="o", label="Train")
            plt.plot(df["epoch"], df[f"val_{metric}"], marker="o", label="Validation")
            plt.axvline(x=best_epoch, linestyle="--", color="gray", label=f"Best epoch: {best_epoch}")
            plt.xlabel("Epoch")
            plt.ylabel(metric.upper())
            plt.title(f"Training and Validation {metric.upper()}")
            plt.legend()
            plt.grid(alpha=0.3)
            self.save_plot(f"history_{metric}")

    def plot_probabilities(self, y_true, probabilities):
        y_true = np.asarray(y_true).ravel()
        probabilities = np.asarray(probabilities).ravel()
        plt.figure(figsize=(9, 6))
        bins = np.linspace(0, 1, 31)
        plt.hist(probabilities[y_true == 0],bins=bins,alpha=0.6,label="Non-toxic")
        plt.hist(probabilities[y_true == 1],bins=bins,alpha=0.6,label="Toxic")
        plt.axvline(x=0.5,linestyle="--",color="black",label="Decision threshold")
        plt.xlabel("Probability of toxicity")
        plt.ylabel("Number of comments")
        plt.title("Probability Distribution")
        plt.legend()
        plt.grid(alpha=0.3)
        self.save_plot("probability_distribution")

    def plot_head_importance(self, ablation_df):
        df = ablation_df[
            ablation_df["configuration"] != "All heads"].copy()
        plt.figure(figsize=(10, 6))
        plt.bar(df["configuration"], df["delta_f1"])
        plt.axhline(y=0, color="black",linewidth=1)
        plt.xlabel("Disabled attention head")
        plt.ylabel("F1 decrease")
        plt.title("Attention Head Importance")
        plt.xticks(rotation=45)
        plt.grid(axis="y", alpha=0.3)
        self.save_plot("head_importance")

    def plot_all(self, y_true, probabilities, history):
        self.plot_roc(y_true, probabilities)
        self.plot_pr(y_true, probabilities)
        self.plot_confusion_matrix(y_true, probabilities)
        self.plot_history(history)
        self.plot_probabilities(y_true, probabilities)
