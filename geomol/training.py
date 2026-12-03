"""Graph-weighted training and validation utilities. Maintainer: Shahab Baloochi."""
import math
import random

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, optimizer=None, collect=False, loss_scale=1.):
    training = optimizer is not None
    model.train(training)
    abs_sum = sq_sum = 0.
    count = 0
    predictions = []
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = batch.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(batch)
            if prediction.shape != batch.y.shape or prediction.ndim != 2 or prediction.shape[1] != 1:
                raise ValueError("Prediction/target shape mismatch")
            error = prediction - batch.y
            loss = error.square().mean() / (loss_scale ** 2)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite MSE")
            if training:
                loss.backward()
                optimizer.step()
            error = error.detach().double()
            sq_sum += error.square().sum().item()
            abs_sum += error.abs().sum().item()
            count += batch.num_graphs
            if collect:
                predictions.extend(zip(batch.molecule_id.detach().cpu().tolist(),
                                       prediction.detach().cpu().flatten().tolist(),
                                       batch.y.detach().cpu().flatten().tolist()))
    if not count:
        raise ValueError("Empty epoch")
    metrics = {"mae": abs_sum / count, "mse": sq_sum / count,
               "rmse": math.sqrt(sq_sum / count), "n": count}
    return metrics, predictions


def epoch_learning_rate(initial, epoch, epochs, schedule="fixed"):
    if not 1 <= epoch <= epochs or initial <= 0 or not math.isfinite(initial):
        raise ValueError("Invalid learning-rate arguments")
    if schedule == "fixed":
        return initial
    if schedule != "cosine":
        raise ValueError("Unknown schedule")
    progress = (epoch - 1) / max(epochs - 1, 1)
    return initial * (.05 + .95 * .5 * (1 + math.cos(math.pi * progress)))


def fit_neural(model, train, val, device, epochs, lr, weight_decay, checkpoint, loss_scale=1.,
               schedule="fixed"):
    if not math.isfinite(loss_scale) or loss_scale <= 0:
        raise ValueError("Invalid training loss scale")
    if epochs < 1:
        raise ValueError("At least one epoch is required")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history, best, best_epoch = [], float("inf"), None
    for epoch in range(1, epochs + 1):
        current_lr = epoch_learning_rate(lr, epoch, epochs, schedule)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        train_metrics, _ = run_epoch(model, train, device, optimizer, loss_scale=loss_scale)
        val_metrics, _ = run_epoch(model, val, device)
        history.append({"epoch": epoch, "lr": current_lr, "train": train_metrics, "val": val_metrics})
        if val_metrics["mae"] < best:
            best, best_epoch = val_metrics["mae"], epoch
            torch.save(model.state_dict(), checkpoint)
        print(f"epoch={epoch} train_mae={train_metrics['mae']:.6g} val_mae={val_metrics['mae']:.6g}",
              flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return history, best_epoch
