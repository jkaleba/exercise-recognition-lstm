import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import (CLASSES, DEMO, JOINTS, LANDMARKS, WINDOW_FIELDS, align, group, load_recordings,
                   read_json, runs, sha256, verify_manifest, write_csv, write_json)
from .metrics import classification
from .models import ARCHITECTURES, predict
from .training import load_model, load_windows
from .video import EDGES, render_demo


TIMELINE_FIELDS = ("recording", "frame", "label", "prediction", "context")


def continuous_predictions(recording, model, config, device):
    """Run on a fixed frame grid, with complete consecutive pose windows."""
    frames, length, stride = recording.frames, config["window_length"], config["stride"]
    phase = (frames[0] + length - 1) % stride
    decisions = np.arange(frames[0] + (phase - frames[0]) % stride, frames[-1] + 1, stride)
    starts = []
    for start, stop in runs(frames, recording.usable):
        earliest = start + length - 1
        if earliest < stop:
            first = earliest + (phase - frames[earliest]) % stride
            starts.extend(range(first - length + 1, stop - length + 1, stride))
    starts = np.asarray(starts, dtype=np.int64)
    windows = recording.features[starts[:, None] + np.arange(length)]
    labels = predict(model, windows, device, config["batch_size"])
    return decisions, align(decisions, frames[starts + length - 1], labels)


def join_timeline(recording, decisions, predictions, length, stride):
    # Annotations enter here, after the model has finished. The denominator
    # includes scheduled decisions during pose gaps and outside the pose range.
    label_frames = recording.label_frames
    all_frames = np.arange(min(recording.frames[0], label_frames[0]),
                           max(recording.frames[-1], label_frames[-1]) + 1)
    ticks = all_frames[(all_frames - recording.frames[0] - length + 1) % stride == 0]
    labels = align(ticks, label_frames, recording.annotations)
    predicted = align(ticks, decisions, predictions)
    annotation = dict(zip(label_frames, recording.annotations))
    rows = []
    for frame, label, prediction in zip(ticks, labels, predicted):
        if label == -1:
            context = "background"
        elif label == 0:
            context = "unlabeled"
        else:
            context = "interior"
            for prior in range(frame - 1, frame - length, -1):
                previous = annotation.get(prior)
                if previous != label:
                    context = "unknown_history" if previous is None else "crosses_start"
                    break
        rows.append((recording.name, int(frame), int(label), int(prediction), context))
    return rows


def continuous_scores(rows):
    sections = {"all_exercise": [row for row in rows if row[2] > 0]}
    sections.update({context: [row for row in rows if row[4] == context]
                     for context in ("interior", "crosses_start", "unknown_history", "background", "unlabeled")})
    summaries = {}
    for context, subset in sections.items():
        available = [row for row in subset if row[3] > 0]
        result = {"decision_frames": len(subset), "available_predictions": len(available),
                  "coverage": len(available) / len(subset) if subset else None}
        if context in ("background", "unlabeled"):
            result["prediction_counts"] = {str(label): sum(row[3] == label for row in available) for label in CLASSES}
        else:
            result.update(classification([row[2] for row in available], [row[3] for row in available]))
        summaries[context] = result
    return summaries


def plot_timeline(path, rows):
    recordings = sorted({row[0] for row in rows})
    fig, axes = plt.subplots(len(recordings), 1, figsize=(13, 2.8 * len(recordings)),
                             sharey=True, squeeze=False, layout="constrained")
    for (ax,), name in zip(axes, recordings):
        values = np.asarray([row[1:4] for row in rows if row[0] == name])
        frames, labels, predictions = values.T
        background = labels == -1
        missing = predictions == 0
        ax.scatter(frames, labels, label="Etykieta CSV", s=5, color="#26417a")
        ax.scatter(frames[~missing & ~background], predictions[~missing & ~background],
                   label="Predykcja", s=4, color="#179173", alpha=0.65)
        ax.scatter(frames[~missing & background], predictions[~missing & background],
                   label="Predykcja w przerwie", s=7, color="#dd663d")
        ax.scatter(frames[missing], predictions[missing], label="Brak predykcji", s=7, color="#636877")
        ax.set(title=name, xlabel="Numer klatki", ylabel="Klasa", yticks=[-1, 0, 4, 8, 12, 16])
    axes[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.33), ncol=4, frameon=False)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_confusion(path, scores, name):
    fig, ax = plt.subplots(figsize=(7.1, 6), layout="constrained")
    matrix = np.asarray(scores["confusion_matrix"])
    plot = ax.imshow(matrix, cmap="Blues")
    ax.set(title=name, xlabel="Predykcja", ylabel="Etykieta CSV", xticks=np.arange(16),
           yticks=np.arange(16), xticklabels=CLASSES, yticklabels=CLASSES)
    fig.colorbar(plot, ax=ax, label="Okna")
    for (y, x), count in np.ndenumerate(matrix):
        if count:
            ax.text(x, y, str(count), ha="center", va="center", fontsize=7,
                    color="white" if count > matrix.max() * 0.53 else "#14213d")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_pairs(scores):
    matrix = np.array(scores["confusion_matrix"])
    np.fill_diagonal(matrix, 0)
    return [{"actual": int(i + 1), "predicted": int(j + 1), "windows": int(matrix[i, j])}
            for i, j in zip(*np.unravel_index(np.argsort(-matrix, axis=None, kind="stable")[:5],
                                            matrix.shape)) if matrix[i, j]]


def pose_arrays(windows):
    xy = windows[..., :2 * JOINTS].reshape(*windows.shape[:-1], 2, JOINTS).swapaxes(-2, -1)
    return xy, windows[..., 2 * JOINTS:].astype(bool)


def inspect_confusion(directory, windows, predictions, pairs, reference):
    if not pairs:
        return None
    actual, guessed = pairs[0]["actual"], pairs[0]["predicted"]
    truth = windows.labels.numpy() + 1
    i = int(np.flatnonzero((truth == actual) & (predictions == guessed))[0])
    target_xy, target_mask = pose_arrays(windows.inputs[i].numpy())
    comparisons = [("Błędnie sklasyfikowane okno", windows.rows[i], target_xy, target_mask, None)]
    for label in (actual, guessed):
        indices = np.flatnonzero(reference.labels.numpy() + 1 == label)
        xy, mask = pose_arrays(reference.inputs[indices].numpy())
        common = mask & target_mask
        numerator = (((xy - target_xy) ** 2).sum(axis=-1) * common).sum(axis=(1, 2))
        denominator = common.sum(axis=(1, 2))
        # Compare references with enough common landmarks to make the distance meaningful.
        eligible = denominator >= 0.65 * target_mask.sum()
        distance = np.sqrt(np.divide(numerator, denominator, where=eligible,
                                     out=np.full(len(indices), np.inf)))
        closest = int(distance.argmin())
        if np.isfinite(distance[closest]):
            comparisons.append((f"Podobne okno rozwojowe, klasa {label}", reference.rows[indices[closest]],
                                xy[closest], mask[closest], float(distance[closest])))

    fig, axes = plt.subplots(len(comparisons), 5, squeeze=False, figsize=(12.5, 2.7 * len(comparisons)),
                             sharex=True, sharey=True, layout="constrained")
    positions = np.linspace(0, len(target_xy) - 1, 5, dtype=int)
    bounds = np.concatenate([xy[mask] for _, _, xy, mask, _ in comparisons])
    for row_axes, (title, row, xy, mask, _) in zip(axes, comparisons):
        for ax, pos in zip(row_axes, positions):
            for a, b in EDGES:
                if mask[pos, a] and mask[pos, b]:
                    ax.plot(*xy[pos, [a, b]].T, color="#26417a", lw=1.5)
            for joint in (9, 10, 15, 16):
                trail = np.where(mask[:pos + 1, joint, None], xy[:pos + 1, joint], np.nan)
                ax.plot(*trail.T, lw=0.8, alpha=0.55)
            ax.scatter(*xy[pos, mask[pos]].T, s=6, color="#14213d")
            ax.set_title(f"Klatka {int(row['start_frame']) + pos} ", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xlim(bounds[:, 0].min() - 0.1, bounds[:, 0].max() + 0.1)
            ax.set_ylim(bounds[:, 1].max() + 0.1, bounds[:, 1].min() - 0.1)
            ax.set_xticks([])
            ax.set_yticks([])
        row_axes[0].set_ylabel(title)
    fig.savefig(directory / "confused_motion.png", dpi=150)
    plt.close(fig)

    joint_motion = []
    for j in (9, 10, 15, 16):
        visible_steps = target_mask[:-1, j] & target_mask[1:, j]
        movement = np.linalg.norm(np.diff(target_xy[:, j], axis=0), axis=1)
        joint_motion.append({"joint": LANDMARKS[j], "visible_steps": int(visible_steps.sum()),
                             "mean_step": float(movement[visible_steps].mean()) if visible_steps.any() else None})

    def wrist_rise(xy, mask):
        return [float(xy[0, joint, 1] - xy[-1, joint, 1]) if mask[0, joint] and mask[-1, joint] else None
                for joint in (9, 10)]

    return {**pairs[0], "example": windows.rows[i], "joint_motion": joint_motion,
            "wrist_rise": wrist_rise(target_xy, target_mask),
            "references": [{"example": row, "rms_pose_distance": distance, "wrist_rise": wrist_rise(xy, mask)}
                           for _, row, xy, mask, distance in comparisons[1:]]}


def verified_model(data, run, architecture, manifest, device):
    model, config = load_model(run / f"{architecture}.pt", manifest, device)
    if (config["manifest_sha256"] != sha256(data / "manifest.json")
            or config["train_groups"] != manifest["development"] or config["validation_groups"]
            or config["architecture"] != architecture):
        raise ValueError(f"{architecture} checkpoint is incompatible with the evaluation manifest")
    return model, config


def evaluate(data, run, output, threads, device):
    torch.set_num_threads(threads)
    manifest = read_json(data / "manifest.json")
    verify_manifest(manifest)
    selection = read_json(run / "selection.json")
    length = selection["window_length"]
    audit = read_json(data / "audit.json")
    stats = audit["filtered_window_statistics"][str(length)]
    output.mkdir(parents=True, exist_ok=True)
    test_names = [name for name in manifest["recordings"] if group(name) in manifest["test"]]
    dev_names = [name for name in manifest["recordings"] if group(name) in manifest["development"]]
    windows = load_windows(data, length, test_names)
    truth = windows.labels.numpy() + 1
    recordings = load_recordings(data, test_names)
    with (data / f"windows_{length}.csv").open(newline="", encoding="utf-8") as file:
        training_labels = [int(row["label"]) for row in csv.DictReader(file) if row["group"] in manifest["development"]]
    majority = int(np.bincount(training_labels).argmax())
    labeled_predictions = {"majority": np.full(len(truth), majority)}
    continuous_results = {}
    for architecture in ARCHITECTURES:
        model, config = verified_model(data, run, architecture, manifest, device)
        if config["window_length"] != length or config["weighted"] != selection["weighted"]:
            raise ValueError(f"Checkpoint disagrees with experiment selection: {architecture}")
        labeled_predictions[architecture] = predict(model, windows.inputs, device, config["batch_size"])
        timeline = []
        for recording in recordings.values():
            decisions, predictions = continuous_predictions(recording, model, config, device)
            timeline.extend(join_timeline(recording, decisions, predictions, length, config["stride"]))
        write_csv(output / f"continuous_{architecture}.csv", TIMELINE_FIELDS, timeline)
        plot_timeline(output / f"timeline_{architecture}.png", timeline)
        continuous_results[architecture] = continuous_scores(timeline)
    test_results = {}
    for name, predictions in labeled_predictions.items():
        score = classification(truth, predictions)
        plot_confusion(output / f"confusion_{name}.png", score, name)
        per_recording = {}
        for recording in test_names:
            mask = np.array([row["recording"] == recording for row in windows.rows])
            per_recording[recording] = classification(truth[mask], predictions[mask])
        test_results[name] = {**score, "per_recording": per_recording, "confusion_pairs": confusion_pairs(score)}
    write_csv(output / "test_predictions.csv", (*WINDOW_FIELDS, *labeled_predictions),
              [tuple(row[field] for field in WINDOW_FIELDS) + tuple(values[i] for values in labeled_predictions.values())
               for i, row in enumerate(windows.rows)])
    names = test_results["deep_lstm"]["confusion_pairs"]
    example = (inspect_confusion(output, windows, labeled_predictions["deep_lstm"], names,
                                 load_windows(data, length, dev_names)) if names else None)
    results = {"test": test_results, "continuous": continuous_results, "test_groups": manifest["test"],
               "window_length": length, "stride": manifest["stride"], "weighted": selection["weighted"],
               "majority_class": majority, "coverage": stats["partitions"], "error_example": example}
    write_json(output / "metrics.json", results)
    from .report import write_report

    write_report(output, results, audit, selection, read_json(run / "cross_validation.json"),
                 read_json(run / "overfit.json"), read_json(run / "config.json"))
    print(f"Test metrics and report written to {output}", flush=True)


def demo(archive, data, run, output, threads, device):
    torch.set_num_threads(threads)
    manifest = read_json(data / "manifest.json")
    recording = load_recordings(data, [DEMO])[DEMO]
    model, config = verified_model(data, run, "deep_lstm", manifest, device)
    decisions, predicted = continuous_predictions(recording, model, config, device)
    output.mkdir(parents=True, exist_ok=True)
    render_demo(archive, output / f"{DEMO}.mp4", manifest, recording, decisions, predicted, config["window_length"])
    timeline = join_timeline(recording, decisions, predicted, config["window_length"], config["stride"])
    write_csv(output / f"{DEMO}.csv", TIMELINE_FIELDS, timeline)
    print(f"Demo written to {output}", flush=True)
