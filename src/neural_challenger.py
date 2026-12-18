import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

from src.features import build_features
from src.cancellation_classification import build_preprocessor

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


class NeuralETA(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


def tensor(x):
    return torch.tensor(
        np.asarray(x), dtype=torch.float32
    )


def main():
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    train = pd.read_csv(
        "data/processed/orders_train.csv"
    )
    test = pd.read_csv(
        "data/processed/orders_test.csv"
    )

    target = "delivery_time_min"

    train = train.dropna(subset=[target])
    test = test.dropna(subset=[target])

    assert not set(train.order_id).intersection(
        test.order_id
    )

    fit, val = train_test_split(
        train,
        test_size=0.20,
        random_state=SEED
    )

    preprocessor = Pipeline([
        ("features", FunctionTransformer(
            build_features, validate=False
        )),
        ("preprocessing", build_preprocessor())
    ])

    X_fit = tensor(
        preprocessor.fit_transform(fit)
    )
    X_val = tensor(
        preprocessor.transform(val)
    )
    X_test = tensor(
        preprocessor.transform(test)
    )

    y_fit = tensor(fit[target])
    y_val = tensor(val[target])
    y_test = tensor(test[target])

    target_mean = y_fit.mean()
    target_std = y_fit.std().clamp_min(1e-8)

    y_fit_scaled = (
        y_fit - target_mean
    ) / target_std

    y_val_scaled = (
        y_val - target_mean
    ) / target_std

    input_dim = X_fit.shape[1]

    model = NeuralETA(input_dim)

    # Manual parameter count, including BatchNorm.
    manual_count = (
        input_dim * 64 + 64
        + 2 * 64
        + 64 * 32 + 32
        + 2 * 32
        + 32 + 1
    )

    automatic_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert manual_count == automatic_count

    print("Input dimension:", input_dim)
    print("Manual parameters:", manual_count)
    print("Automatic parameters:", automatic_count)
    print("Parameter count verification: PASS")

    print("Training records:", len(fit))
    print("Validation records:", len(val))
    print("Test records:", len(test))

    loader = DataLoader(
        TensorDataset(X_fit, y_fit_scaled),
        batch_size=128,
        shuffle=True,
        drop_last=(len(fit) % 128 == 1),
        generator=torch.Generator().manual_seed(SEED)
    )

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience = 15
    stale_epochs = 0
    history = []

    for epoch in range(1, 151):

        model.train()
        total_loss = 0.0
        seen = 0

        for xb, yb in loader:

            # Step 1: Clear gradients.
            optimizer.zero_grad()

            # Step 2: Forward pass.
            predictions = model(xb)

            # Step 3: Calculate loss.
            loss = criterion(predictions, yb)

            # Step 4: Backpropagation.
            loss.backward()

            # Step 5: Update parameters.
            optimizer.step()

            total_loss += loss.item() * len(xb)
            seen += len(xb)

        model.eval()

        with torch.no_grad():
            val_predictions = model(X_val)

            val_loss = criterion(
                val_predictions,
                y_val_scaled
            ).item()

            val_mae = torch.mean(
                torch.abs(
                    val_predictions * target_std
                    + target_mean - y_val
                )
            ).item()

        scheduler.step(val_loss)

        lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": total_loss / seen,
            "validation_loss": val_loss,
            "validation_mae": val_mae,
            "learning_rate": lr
        })

        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = copy.deepcopy(
                model.state_dict()
            )
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:3d} | "
                f"Validation MAE {val_mae:.4f} | "
                f"LR {lr:.6f}"
            )

        if stale_epochs >= patience:
            print("Early stopping at epoch", epoch)
            break

    assert best_state is not None

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        predictions = (
            model(X_test) * target_std
            + target_mean
        ).numpy()

    mae = mean_absolute_error(
        y_test.numpy(), predictions
    )

    rmse = np.sqrt(mean_squared_error(
        y_test.numpy(), predictions
    ))

    r2 = r2_score(
        y_test.numpy(), predictions
    )

    model_path = Path("models/neural_eta.pt")

    torch.save({
        "state_dict": model.state_dict(),
        "input_dim": input_dim,
        "target_mean": target_mean.item(),
        "target_std": target_std.item()
    }, model_path)

    preprocessing_path = Path(
        "models/neural_eta_preprocessor.joblib"
    )

    joblib.dump(
        preprocessor,
        preprocessing_path
    )

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    reloaded = NeuralETA(
        checkpoint["input_dim"]
    )

    reloaded.load_state_dict(
        checkpoint["state_dict"]
    )

    reloaded.eval()

    restored_preprocessor = joblib.load(
        preprocessing_path
    )

    restored_X = tensor(
        restored_preprocessor.transform(test)
    )

    with torch.no_grad():
        restored_predictions = (
            reloaded(restored_X)
            * checkpoint["target_std"]
            + checkpoint["target_mean"]
        ).numpy()

    np.testing.assert_allclose(
        predictions,
        restored_predictions,
        rtol=1e-6,
        atol=1e-6
    )

    assert model_path.stat().st_size < 25_000_000
    assert preprocessing_path.stat().st_size < 25_000_000

    pd.DataFrame(history).to_csv(
        "reports/neural_eta_training_history.csv",
        index=False
    )

    summary = {
        "model": "PyTorch MLP 64-32",
        "seed": SEED,
        "input_dimension": input_dim,
        "manual_parameters": manual_count,
        "automatic_parameters": automatic_count,
        "training_records": len(fit),
        "validation_records": len(val),
        "test_records": len(test),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "early_stopping_triggered": stale_epochs >= patience,
        "best_validation_loss": best_loss,
        "test_mae": float(mae),
        "test_rmse": float(rmse),
        "test_r2": float(r2),
        "model_size_bytes": model_path.stat().st_size,
        "preprocessor_size_bytes": preprocessing_path.stat().st_size,
        "serialization_verified": True
    }

    Path(
        "reports/neural_eta_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n--- FINAL NEURAL NETWORK RESULTS ---")
    print(json.dumps(summary, indent=2))
    print("\nSerialization verification: PASS")
    print("NEURAL NETWORK TRAINING COMPLETED")


if __name__ == "__main__":
    main()
