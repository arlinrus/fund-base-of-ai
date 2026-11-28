from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class Visualizer:
    
    def __init__(self, train_images, train_labels, latent_size=32, seed=42):
        self.run_dir = (Path(__file__).resolve().parent / "results" /
                        datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Фиксированные примеры: по одной цифре каждого класса.
        rng = np.random.default_rng(seed)
        indices = []
        for digit in range(10):
            candidates = np.flatnonzero(train_labels == digit)
            if len(candidates):
                indices.append(rng.choice(candidates))
        self.x_monitor = train_images[indices]
        self.y_monitor = train_labels[indices]

        # Один и тот же шум для сравнения результатов разных эпох.
        self.z_fixed = rng.standard_normal((36, latent_size))

    def _save(self, fig, filename):
        fig.tight_layout()
        fig.savefig(self.run_dir / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def reconstructions(self, x, x_hat, labels, title):
        n = min(10, len(x))
        fig, axes = plt.subplots(2, n, figsize=(1.5*n, 3.8), squeeze=False)
        for i in range(n):
            axes[0, i].imshow(x[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            axes[0, i].set_title(f"Digit {labels[i]}")
            axes[1, i].imshow(x_hat[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            mse = np.mean((x[i] - x_hat[i])**2)
            axes[1, i].set_title(f"MSE: {mse:.4f}", fontsize=8)
            for ax in axes[:, i]:
                ax.axis("off")
        for i, label in enumerate(("Original", "Reconstructed")):
            axes[i, 0].text(-0.12, 0.5, label, transform=axes[i, 0].transAxes,
                            rotation=90, va="center", ha="right")
        fig.suptitle(title)
        self._save(fig, "reconstructions.png")

    def generated(self, samples, epoch):
        fig, axes = plt.subplots(6, 6, figsize=(7, 7))
        for ax, sample in zip(axes.ravel(), samples):
            ax.imshow(sample.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        fig.suptitle(f"Generated digits from N(0, I) — epoch {epoch}")
        self._save(fig, "generated.png")

    def loss_curves(self, history):
        epochs = np.arange(1, len(history["reconstruction"]) + 1)
        if not len(epochs):
            return
        # Разные шкалы для MSE, KL и BCE.
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        axes[0].plot(epochs, history["reconstruction"], label="MSE")
        axes[0].set_title("Reconstruction MSE")
        axes[1].plot(epochs, history["kl"], label="KL")
        axes[1].set_title("KL divergence (unweighted)")
        axes[2].plot(epochs, history["discriminator"], label="Discriminator")
        axes[2].plot(epochs, history["adversarial"], label="Adversarial")
        axes[2].set_title("Adversarial training (BCE)")
        axes[2].legend()
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.grid(alpha=0.25)
        self._save(fig, "losses.png")

    def snapshot(self, encoder, generator, discriminator, epoch,
                 history, alpha, beta, gamma):
        # Аргументы оставлены для совместимости с существующим train.py.
        # Вызов только между эпохами: forward перезаписывает кэши моделей.
        state = np.random.get_state()
        try:
            _, mu, _ = encoder.forward(self.x_monitor)
            x_hat = generator.forward(mu)
            self.reconstructions(self.x_monitor, x_hat, self.y_monitor,
                                 f"Train reconstruction — epoch {epoch}")
            self.generated(generator.forward(self.z_fixed), epoch)
            self.loss_curves(history)
        finally:
            np.random.set_state(state)

    def test_results(self, x, x_hat, labels):
        indices = [np.flatnonzero(labels == digit)[0] for digit in range(10)
                   if np.any(labels == digit)]
        mse = np.mean((x - x_hat)**2)
        self.reconstructions(x[indices], x_hat[indices], labels[indices],
                             f"Final test reconstruction — mean Test MSE: {mse:.5f}")
