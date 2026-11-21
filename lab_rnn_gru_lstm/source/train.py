import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models import GRU, LSTM, RNN
from data import prepare          

CONFIG = {
    "hidden_dim": 64,       # размер памяти H
    "epochs": 40,           # максимум эпох
    "batch_size": 64,
    "lr": 1e-3,             # шаг Adam
    "max_norm": 5.0,        # порог gradient clipping
    "patience": 3,          # ранняя остановка: сколько эпох ждать улучшения на val
    "seed": 42,
}
RESULTS_DIR = Path("results")

class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grads[k] # направление и инерция движения
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * grads[k] ** 2 # регулировка шага
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)      # сглаженное направление обновления
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)  # нормировка по накопленному масштабу градиентов
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# global gradient clipping by l2 norm
def clip_gradients(grads, max_norm):
    total = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
    if total > max_norm:
        for k in grads:
            grads[k] *= max_norm / total
    return total

def regression_metrics(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    return {"MSE": float(mse), "RMSE": float(rmse), "R2": float(r2)}


def loss_on(model, X, y):
    return float(np.mean((model.predict(X) - y) ** 2))

def train_model(model, data, epochs, batch_size, lr, max_norm, patience, seed):
    x_train, y_train, _ = data["train"]
    x_val, y_val, _ = data["val"]
    rng = np.random.default_rng(seed)
    opt = Adam(model.params, lr=lr)

    history = {"train": [], "val": []}
    best_val, best_params, bad_epochs = np.inf, None, 0

    for epoch in range(1, epochs + 1):
        idx = rng.permutation(len(x_train))      # перемешиваем готовые окна внутри train
        batch_losses = []
        for i in range(0, len(idx), batch_size):
            b = idx[i:i + batch_size]
            y_hat = model.forward(x_train[b])
            batch_losses.append(np.mean((y_hat - y_train[b]) ** 2))
            model.backward(2 * (y_hat - y_train[b]) / len(b))     # производная MSE
            clip_gradients(model.grads, max_norm)
            opt.step(model.params, model.grads)

        train_loss = float(np.mean(batch_losses))
        val_loss = loss_on(model, x_val, y_val)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        print(f"  [{model.name}] epoch {epoch:3d}  train={train_loss:.4f}  val={val_loss:.4f}")

        # ранняя остановка: лучшие веса по val
        if val_loss < best_val:
            best_val, bad_epochs = val_loss, 0
            best_params = {k: v.copy() for k, v in model.params.items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  [{model.name}] ранняя остановка на эпохе {epoch}")
                break

    model.params.update(best_params)              # возвращаем лучшие веса
    return history


def predict_kwh(model, X, scaler):
    mu, sd = scaler
    return model.predict(X) * sd + mu             # обратно из нормированных единиц в кВт·ч

def plot_history(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, h in histories.items():
        axes[0].plot(range(1, len(h["train"]) + 1), h["train"], label=name)
        axes[1].plot(range(1, len(h["val"]) + 1), h["val"], label=name)
    for ax, title in zip(axes, ["Train", "Validation"]):
        ax.set_title(f"Кривые обучения ({title}), MSE на нормированной цели")
        ax.set_xlabel("эпоха")
        ax.set_ylabel("MSE")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_predictions(dates, y_true, preds, path, n_points=96 * 3):
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(dates[:n_points], y_true[:n_points], color="black", lw=2, label="факт")
    for name, p in preds.items():
        ax.plot(dates[:n_points], p[:n_points], lw=1.2, label=name)
    ax.set_title("Прогноз Usage_kWh на тестовой выборке (первые 3 дня)")
    ax.set_xlabel("время")
    ax.set_ylabel("Usage_kWh")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_metrics(table, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric in zip(axes, ["MSE", "RMSE", "R2"]):
        ax.bar(table.index, table[metric], color=["C0", "C1", "C2", "C7"][:len(table)])
        ax.set_title(f"{metric} на тесте" + (" (↑ лучше)" if metric == "R2" else " (↓ лучше)"))
        ax.grid(axis="y", alpha=0.3)
        for x, v in enumerate(table[metric]):
            ax.text(x, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    data = prepare()
    if data is None:
        raise SystemExit("prepare() не смог подготовить данные")
    x_train = data["train"][0]
    x_test, _, y_test = data["test"]
    input_dim = x_train.shape[2]
    print(f"окна: train={len(x_train)}, val={len(data['val'][0])}, test={len(x_test)}; "
          f"T={x_train.shape[1]}, D={input_dim}")

    histories, preds, rows = {}, {}, []
    for cls in [RNN, GRU, LSTM]:
        model = cls(input_dim, CONFIG["hidden_dim"], seed=CONFIG["seed"])
        print(f"\n--- {model.name}: {model.n_params()} параметров ---")
        t0 = time.time()
        histories[model.name] = train_model(
            model, data, CONFIG["epochs"], CONFIG["batch_size"], CONFIG["lr"],
            CONFIG["max_norm"], CONFIG["patience"], CONFIG["seed"])
        train_time = time.time() - t0

        preds[model.name] = predict_kwh(model, x_test, data["scaler"])
        m = regression_metrics(y_test, preds[model.name])
        rows.append({"model": model.name, **m, "params": model.n_params(),
                     "epochs": len(histories[model.name]["train"]), "time_s": round(train_time, 1)})

    # naive = regression_metrics(y_test[1:], y_test[:-1])
    # rows.append({"model": "naive (y[t] = y[t-1])", **naive, "params": 0, "epochs": 0, "time_s": 0})

    table = pd.DataFrame(rows).set_index("model")
    table.to_csv(RESULTS_DIR / "metrics.csv")
    try:                                          # to_markdown требует пакет tabulate
        (RESULTS_DIR / "metrics.md").write_text(table.round(4).to_markdown() + "\n")
    except ImportError:
        pass
    print("\n" + table.round(4).to_string())

    plot_history(histories, RESULTS_DIR / "learning_curves.png")
    plot_predictions(data["dates_test"], y_test, preds, RESULTS_DIR / "predictions.png")
    plot_metrics(table, RESULTS_DIR / "metrics.png")


if __name__ == "__main__":
    main()
