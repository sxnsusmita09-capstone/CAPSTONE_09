# Part B Stage 3: Neural Network Challenger

## 1. Objective

Develop a PyTorch multilayer perceptron for ETA regression
and compare its performance with classical regression.

## 2. Dataset and Preprocessing

- Original training records: 9600
- Neural training records: 7680
- Validation records: 1920
- Held-out test records: 2400
- Validation fraction: 20%
- Random seed: 42
- Transformed input features: 23

The original Part A test split was preserved.
Preprocessing and target scaling were fitted only on
the neural training subset.

The reusable build_features() function is included
inside the neural preprocessing pipeline.

## 3. Neural Network Architecture

Input (23) -> Linear (64) -> BatchNorm -> ReLU
-> Linear (32) -> BatchNorm -> ReLU -> Linear (1)

## 4. Manual Parameter Calculation

| Layer | Calculation | Parameters |
|---|---|---:|
| Linear 1 | 23 x 64 + 64 | 1536 |
| BatchNorm 1 | 2 x 64 | 128 |
| Linear 2 | 64 x 32 + 32 | 2080 |
| BatchNorm 2 | 2 x 32 | 64 |
| Output | 32 x 1 + 1 | 33 |
| Total | | 3841 |

Automatic PyTorch parameter count: 3841.

Manual and automatic parameter counts matched.

## 5. Training Configuration

- Framework: PyTorch 2.16.0 CPU
- Optimizer: Adam
- Loss function: Mean Squared Error
- Initial learning rate: 0.001
- Batch size: 128
- Maximum epochs: 150
- Early stopping patience: 15
- Scheduler: ReduceLROnPlateau
- Scheduler factor: 0.5
- Scheduler patience: 5

## 6. Five-Step Training Loop

1. Clear accumulated gradients.
2. Perform forward propagation.
3. Calculate prediction loss.
4. Perform backpropagation.
5. Update trainable parameters.

Validation was performed in evaluation mode
without gradient computation.

## 7. Early Stopping and Learning Rate

- Total completed epochs: 29
- Best epoch: 14
- Early stopping triggered: Yes
- Best validation loss: 0.10668537

The best model weights were restored before
evaluation on the held-out test dataset.

Epoch-wise training loss, validation loss,
validation MAE and learning rate are recorded in
neural_eta_training_history.csv.

## 8. Test Performance

| Metric | Result |
|---|---:|
| MAE | 3.721417 |
| RMSE | 5.063839 |
| R-squared | 0.890004 |

## 9. Comparison with Classical Models

| Model | Test MAE (minutes) |
|---|---:|
| Mean baseline | 11.779822 |
| Lasso regression | 3.582514 |
| Neural MLP | 3.721417 |

The neural model reduced MAE by approximately
68.41% relative to the mean baseline.

Lasso reduced MAE by approximately 69.59%.

The neural model has approximately 3.88% higher
MAE than Lasso.

Both models used the original held-out test split.
However, Lasso used the full training partition,
whereas the MLP reserved 20% for validation.
This limits conclusions about architecture alone.

## 10. Serialization and Model Size

Model: models/neural_eta.pt
Size: 22133 bytes

Preprocessor: models/neural_eta_preprocessor.joblib
Size: 5574 bytes

Combined size: 27707 bytes.

Both artifacts are below the 25 MB size limit.

Reloaded predictions matched the original predictions
using numpy.testing.assert_allclose.

Serialization verification: PASS.

## 11. Deployment Recommendation

Retain Lasso as the preferred ETA deployment model
because of its lower test MAE, smaller artifact
and simpler architecture.

The neural network is a successful challenger,
but its additional complexity did not improve
test MAE in this experiment.

## 12. Limitations

- The dataset is synthetic.
- Only one neural architecture was evaluated.
- Neural training used fewer fitting records than Lasso.
- Hyperparameters were selected as implementation choices.
- Production latency has not yet been benchmarked.
- Generalization to real-world orders is unverified.

## 13. Reproducibility

Run from the repository root:

    python -m src.neural_challenger

Supporting numerical results:

- neural_eta_summary.json
- neural_eta_training_history.csv
