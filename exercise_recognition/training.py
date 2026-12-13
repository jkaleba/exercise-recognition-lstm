import csv
import random
from dataclasses import dataclass
from statistics import median

import numpy as np
import torch
from torch import nn

from .data import CLASSES, FEATURES, LENGTHS, group, load_recordings, read_json, sha256, verify_manifest, write_json
from .metrics import classification
from .models import ARCHITECTURES, ExerciseModel, predict


@dataclass
class Windows:
    rows: list
    inputs: torch.Tensor
    labels: torch.Tensor

    def select(self, groups):
        groups = set(groups)
        indices = [index for index, row in enumerate(self.rows) if row["group"] in groups]
        return Windows([self.rows[index] for index in indices], self.inputs[indices], self.labels[indices])


def load_windows(data, length, names):
    recordings = load_recordings(data, names)
    with (data / f"windows_{length}.csv").open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["recording"] in recordings]
    inputs = np.empty((len(rows), length, FEATURES), dtype=np.float32)
    for index, row in enumerate(rows):
        recording = recordings[row["recording"]]
        start = np.searchsorted(recording.frames, int(row["start_frame"]))
        inputs[index] = recording.features[start:start + length]
    labels = [int(row["label"]) - 1 for row in rows]
    return Windows(rows, torch.from_numpy(inputs), torch.tensor(labels, dtype=torch.long))


def seed_model(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def loss_function(labels, weighted, device):
    if not weighted:
        return nn.CrossEntropyLoss()
    count = torch.bincount(labels, minlength=len(CLASSES))
    if (count == 0).any():
        raise ValueError("Training must contain all classes for class weighting")
    return nn.CrossEntropyLoss(weight=count.float().rsqrt().to(device))


def overfit_check(windows, seed, device, path):
    generator = seed_model(seed)
    examples = []
    for label in range(len(CLASSES)):
        indices = (windows.labels == label).nonzero().flatten()
        examples.append(indices[torch.randperm(len(indices), generator=generator)[:4]])
    sample = torch.cat(examples)
    x, y = windows.inputs[sample].to(device), windows.labels[sample].to(device)
    model = ExerciseModel("deep_lstm").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    for step in range(1, 401):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            accuracy = float((predict(model, x, device) == y.cpu().numpy() + 1).mean())
            if accuracy >= 0.98:
                break
    write_json(path, {"steps": step, "windows": len(sample), "accuracy": accuracy,
                      "loss_with_dropout": float(loss.item())})
    print(f"Small-batch check: accuracy {accuracy:.4f} after {step} updates", flush=True)
    if accuracy < 0.98:
        raise RuntimeError("The target model did not fit the small training batch")


def save_checkpoint(path, model, config, history):
    temporary = path.with_suffix(".tmp")
    torch.save({"weights": model.state_dict(), "config": config, "history": history}, temporary)
    temporary.replace(path)


def fit(path, architecture, training, validation, configuration, device, epochs):
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        print(f"Reusing {path.stem}", flush=True)
        return saved["config"], saved["history"]
    generator = seed_model(configuration["seed"])
    model = ExerciseModel(architecture).to(device)
    loss_fn = loss_function(training.labels, configuration["weighted"], device)
    optimizer = torch.optim.Adam(model.parameters(), lr=configuration["learning_rate"])
    history, best_state, best_score, best_epoch = [], None, -1.0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch in torch.randperm(len(training.labels), generator=generator).split(configuration["batch_size"]):
            x, y = training.inputs[batch].to(device), training.labels[batch].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch)
        row = {"epoch": epoch, "train_loss": loss_sum / len(training.labels)}
        if validation is not None:
            predictions = predict(model, validation.inputs, device, configuration["batch_size"])
            scores = classification(validation.labels.numpy() + 1, predictions)
            score = scores["macro_f1"]
            row.update(validation_macro_f1=score, validation_accuracy=scores["accuracy"])
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history.append(row)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"{path.stem}: {row}", flush=True)
        if validation is not None and epoch - best_epoch >= configuration["patience"]:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    result = {**configuration, "architecture": architecture, "epochs": best_epoch or epochs,
              "parameters": sum(parameter.numel() for parameter in model.parameters())}
    if validation is not None:
        predictions = predict(model, validation.inputs, device, configuration["batch_size"])
        result["validation_metrics"] = classification(validation.labels.numpy() + 1, predictions)
    save_checkpoint(path, model, result, history)
    print(f"Saved {path.stem} at epoch {result['epochs']}", flush=True)
    return result, history


def load_model(path, manifest, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    for field in ("archive_sha256", "classes", "landmarks", "preprocessing", "stride"):
        if config[field] != manifest[field]:
            raise ValueError(f"Checkpoint has incompatible {field}: {path}")
    model = ExerciseModel(config["architecture"]).to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), config


def train(data, output, epochs, patience, threads, device):
    torch.set_num_threads(threads)
    manifest_path = data / "manifest.json"
    manifest = read_json(manifest_path)
    verify_manifest(manifest)
    output.mkdir(parents=True, exist_ok=True)
    config = {field: manifest[field] for field in
              ("archive_sha256", "classes", "landmarks", "preprocessing", "stride", "seed")}
    config.update(max_epochs=epochs, patience=patience, learning_rate=0.001, batch_size=64,
                  manifest_sha256=sha256(manifest_path), threads=threads, device=str(device))
    config_path = output / "config.json"
    if config_path.exists() and config != read_json(config_path):
        raise ValueError("Training configuration differs from the existing run. Choose another --run-dir.")
    write_json(config_path, config)
    dev_names = [name for name in manifest["recordings"] if group(name) in manifest["development"]]
    initial = manifest["initial"]

    def trial(tag, architecture, train_windows, val_windows, length, weighted, split, epoch_limit):
        settings = {**config, "window_length": length, "weighted": weighted,
                    "train_groups": split["train"], "validation_groups": split["validation"]}
        result, _ = fit(output / f"{tag}.pt", architecture, train_windows, val_windows,
                        settings, device, epoch_limit)
        return result

    windows = {length: load_windows(data, length, dev_names) for length in LENGTHS}
    check_path = output / "overfit.json"
    if not check_path.exists() or read_json(check_path)["accuracy"] < 0.98:
        overfit_check(windows[32].select(initial["train"]), config["seed"], device, check_path)
    sizes = {length: trial(f"length_{length}", "deep_lstm", windows[length].select(initial["train"]),
                           windows[length].select(initial["validation"]), length, False, initial, epochs)
             for length in LENGTHS}
    length = max(LENGTHS, key=lambda size: (sizes[size]["validation_metrics"]["macro_f1"], size))
    development = windows[length]
    del windows
    weighted_result = trial(f"weighted_{length}", "deep_lstm", development.select(initial["train"]),
                            development.select(initial["validation"]), length, True, initial, epochs)
    weighted = weighted_result["validation_metrics"]["macro_f1"] > sizes[length]["validation_metrics"]["macro_f1"]
    selection = {"window_length": length, "weighted": weighted, "length_trials": sizes,
                 "weight_trials": {"unweighted": sizes[length], "weighted": weighted_result}}
    write_json(output / "selection.json", selection)
    print(f"Selected {length} frames, weighted={weighted}", flush=True)

    folds = {name: [] for name in ARCHITECTURES}
    for number, split in enumerate(manifest["folds"], 1):
        train_set = development.select(split["train"])
        validation = development.select(split["validation"])
        for name in ARCHITECTURES:
            result = trial(f"fold{number}_{name}", name, train_set, validation, length, weighted, split, epochs)
            folds[name].append(result)
    values = {name: np.array([result["validation_metrics"]["macro_f1"] for result in folds[name]])
              for name in ARCHITECTURES}

    def summary(scores):
        return {"folds": scores.tolist(), "mean": float(scores.mean()), "sd": float(scores.std(ddof=1))}

    cv = {name: {**summary(scores), "parameters": folds[name][0]["parameters"],
                 "best_epochs": [result["epochs"] for result in folds[name]],
                 "refit_epochs": int(median(result["epochs"] for result in folds[name]))}
          for name, scores in values.items()}
    paired = {f"deep_lstm_minus_{other}": summary(values["deep_lstm"] - values[other])
              for other in ("mean_mlp", "pose_lstm")}
    write_json(output / "cross_validation.json", {"models": cv, "paired_macro_f1_differences": paired,
                                                 "splits": manifest["folds"]})
    split = {"train": manifest["development"], "validation": []}
    for name in ARCHITECTURES:
        trial(name, name, development, None, length, weighted, split, cv[name]["refit_epochs"])
