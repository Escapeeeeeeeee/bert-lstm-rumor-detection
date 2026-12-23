"""Render the experiment summary without starting a graphical session."""

from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve


def plot_report(directory, samples, history, targets, scores, metrics):
    figure = Figure(figsize=(11, 10), layout="constrained")
    (lengths, labels), (loss, accuracy), (matrix, roc) = figure.subplots(3, 2)

    lengths.hist([len(text) for text, _ in samples], bins=40, color="#176c82")
    lengths.set(title="Cleaned text length", xlabel="Characters", ylabel="Samples")
    positive = sum(label for _, label in samples)
    labels.bar(
        ["Non-rumor", "Rumor"], [len(samples) - positive, positive], color=["#176c82", "#bd542d"]
    )
    labels.set(title="Class distribution", ylabel="Samples")

    epochs = [row["epoch"] for row in history]
    for axis, key in [(loss, "loss"), (accuracy, "accuracy")]:
        for part, color in [("train", "#176c82"), ("validation", "#bd542d")]:
            axis.plot(epochs, [row[part][key] for row in history], "o-", color=color, label=part)
        axis.set(title=key.capitalize(), xlabel="Epoch")
        axis.legend()

    ConfusionMatrixDisplay.from_predictions(
        targets,
        [int(score > 0.5) for score in scores],
        labels=[0, 1],
        display_labels=["Non-rumor", "Rumor"],
        cmap="Blues",
        colorbar=False,
        ax=matrix,
    )
    matrix.set_title("Test set")
    fpr, tpr, _ = roc_curve(targets, scores)
    roc.plot([0, 1], [0, 1], "--", color="gray")
    roc.plot(fpr, tpr, color="#176c82")
    roc.set(
        title=f"Test ROC · AUC {metrics['roc_auc']:.3f}",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    figure.savefig(directory / "report.png", dpi=140)
