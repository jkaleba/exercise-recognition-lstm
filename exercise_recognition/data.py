import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd


CLASSES = tuple(range(1, 17))
DEMO = "007_wf30trd1"
LANDMARKS = (
    "NOSE", "LEFT_EYE", "RIGHT_EYE", "LEFT_EAR", "RIGHT_EAR",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE",
    "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE",
)
JOINTS = len(LANDMARKS)
FEATURES = JOINTS * 3
HIPS = [LANDMARKS.index(name) for name in ("LEFT_HIP", "RIGHT_HIP")]
SHOULDERS = [LANDMARKS.index(name) for name in ("LEFT_SHOULDER", "RIGHT_SHOULDER")]
PREPROCESS = {"zero_pair_is_missing": True, "min_torso_scale": 0.001, "carry_frames": 3}
STRIDE = 8
LENGTHS = (16, 32)
WINDOW_FIELDS = ("recording", "group", "start_frame", "end_frame", "label")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def members(archive, directory, suffix):
    found = {}
    for member in archive.namelist():
        path = PurePosixPath(member)
        if path.parent.name == directory and path.suffix == suffix:
            if path.stem in found:
                raise ValueError(f"Duplicate {directory} member for {path.stem}")
            found[path.stem] = member
    return found


def group(recording):
    return recording.split("_", 1)[0]


def read_pose(file):
    table = pd.read_csv(file, dtype={"frame_number": "int64"})
    frames = np.sort(table["frame_number"].unique())
    landmark = pd.Categorical(table["landmark"], categories=LANDMARKS).codes
    if (landmark < 0).any():
        raise ValueError(f"Unknown landmarks: {table.loc[landmark < 0, 'landmark'].unique()}")
    rows = np.searchsorted(frames, table["frame_number"])
    duplicate = table.duplicated(["frame_number", "landmark"], keep=False).to_numpy()
    xy = table[["x", "y"]].to_numpy(dtype=np.float32)
    points = np.full((len(frames), JOINTS, 2), np.nan, dtype=np.float32)
    points[rows[~duplicate], landmark[~duplicate]] = xy[~duplicate]
    present = np.zeros(points.shape[:2], dtype=bool)
    present[rows, landmark] = True
    zero = (xy == 0).all(axis=1)
    return frames, points, {
        "pose_rows": len(table),
        "duplicate_rows": int(duplicate.sum()),
        "duplicate_keys": int(table.loc[duplicate, ["frame_number", "landmark"]].drop_duplicates().shape[0]),
        "missing_keys": int((~present).sum()),
        "frames_with_missing_keys": int((~present.all(axis=1)).sum()),
        "nonfinite_xy_rows": int((~np.isfinite(xy).all(axis=1)).sum()),
        "nonfinite_z_rows": int((~np.isfinite(table["z"])).sum()),
        "zero_xy_rows": int(zero.sum()),
        "zero_xy_fraction": float(zero.mean()) if len(zero) else 0.0,
    }


def read_labels(file):
    table = pd.read_csv(file, header=None, dtype="int64").to_numpy()
    if table.shape[1] != 3 or not (table[:, 1] == -1).all():
        raise ValueError("Expected three integer annotation fields with -1 in the second field")
    frames, labels = table[np.argsort(table[:, 0])][:, [0, 2]].T
    if len(np.unique(frames)) != len(frames) or not np.isin(labels, (-1, *CLASSES)).all():
        raise ValueError("Duplicate label frame or label outside -1 and 1–16")
    return frames, labels


def align(frames, source_frames, values, missing=0):
    """Look up frame numbers. Zero identifies frames without an annotation."""
    result = np.full(len(frames), missing, dtype=values.dtype)
    _, dest, source = np.intersect1d(frames, source_frames, return_indices=True)
    result[dest] = values[source]
    return result


def visibility(points, zero_pair_is_missing):
    observed = np.isfinite(points).all(axis=2)
    if zero_pair_is_missing:
        observed &= (points != 0).any(axis=2)
    return observed


def normalize(frames, points, zero_pair_is_missing, min_torso_scale, carry_frames):
    observed = visibility(points, zero_pair_is_missing)
    hips = points[:, HIPS].mean(axis=1)
    shoulders = points[:, SHOULDERS].mean(axis=1)
    scale = np.linalg.norm(hips - shoulders, axis=1)
    anchor = observed[:, HIPS + SHOULDERS].all(axis=1) & np.isfinite(scale) & (scale >= min_torso_scale)
    indices = np.arange(len(frames))
    last_anchor = np.maximum.accumulate(np.where(anchor, indices, -1))
    # A missing frame number breaks both the window and the transform carry.
    run_start = np.maximum.accumulate(np.where(np.diff(frames, prepend=-2) != 1, indices, 0))
    usable = (last_anchor >= run_start) & (indices - last_anchor <= carry_frames)
    raw = points[usable] - hips[last_anchor[usable], None, :]
    normalized = raw / scale[last_anchor[usable], None, None]
    mask = observed[usable]
    features = np.zeros((len(frames), FEATURES), np.float32)
    features[usable] = np.concatenate((np.where(mask[:, :, None], normalized, 0)
                                      .transpose(0, 2, 1).reshape(-1, JOINTS * 2), mask), axis=1)
    return features, usable, anchor


def runs(frames, eligible, labels=None):
    indices = np.flatnonzero(eligible)
    if not len(indices):
        return
    cut = np.diff(frames[indices]) != 1
    if labels is not None:
        cut |= np.diff(labels[indices]) != 0
    for segment in np.split(indices, np.flatnonzero(cut) + 1):
        yield int(segment[0]), int(segment[-1] + 1)


def labeled_starts(frames, usable, labels, length, stride):
    exercise = (labels >= 1) & (labels <= len(CLASSES))
    return np.array([start for a, b in runs(frames, usable & exercise, labels)
                     for start in range(a, b - length + 1, stride)], dtype=np.int64)


def class_counts(labels):
    return np.bincount(labels[(labels >= 1) & (labels <= len(CLASSES))],
                       minlength=len(CLASSES) + 1)[1:]


def window_counts(labels, starts, length):
    covered = np.zeros(len(labels), dtype=np.int32)
    np.add.at(covered, starts, 1)
    ends = np.bincount(starts + length, minlength=len(labels) + 1)[:-1]
    return np.array([class_counts(labels), class_counts(labels[starts]),
                     class_counts(labels[(covered - ends).cumsum() > 0])])


def coverage(counts):
    def row(frames, windows, covered):
        return {"exercise_frames": int(frames), "windows": int(windows),
                "covered_frames": int(covered), "coverage": float(covered / frames) if frames else None}

    return {"total": row(*counts.sum(axis=1)),
            "classes": {str(label): row(*counts[:, index]) for index, label in enumerate(CLASSES)}}


def segment_stats(frames, eligible, labels):
    lengths = {str(label): [] for label in CLASSES}
    for start, end in runs(frames, eligible & (labels > 0), labels):
        lengths[str(labels[start])].append(end - start)
    return {
        label: {"segments": len(values), "min": min(values), "median": float(np.median(values)),
                "max": max(values), "shorter_than_16": sum(n < 16 for n in values),
                "shorter_than_32": sum(n < 32 for n in values)}
        for label, values in lengths.items() if values
    }


def range_info(frames):
    return [int(frames.min()), int(frames.max())] if len(frames) else None


@dataclass
class Recording:
    name: str
    frames: np.ndarray
    features: np.ndarray
    usable: np.ndarray
    label_frames: np.ndarray
    annotations: np.ndarray

    @property
    def labels(self):
        return align(self.frames, self.label_frames, self.annotations)


def load_recordings(directory, names):
    recordings = {}
    for name in names:
        with np.load(directory / "recordings" / f"{name}.npz") as arrays:
            recordings[name] = Recording(name, **arrays)
    return recordings


def make_manifest(group_counts, seed):
    groups = sorted(group_counts)
    demo = group(DEMO)
    if demo not in groups or len(groups) != 20:
        raise ValueError("Expected 20 recording prefixes including the demonstration group")
    rng = np.random.default_rng(seed)

    def supports_all(partition):
        return (sum(group_counts[name] for name in partition) > 0).all()

    for _ in range(1000):
        shuffled = rng.permutation([name for name in groups if name != demo]).tolist()
        test = sorted(shuffled[:3])
        development = sorted([demo, *shuffled[3:]])
        validation = sorted(shuffled[3:6])
        train = sorted(set(development) - set(validation))
        partitions = np.array_split(rng.permutation(development), 5)
        folds = [{"train": sorted(set(development) - set(part)), "validation": sorted(part)}
                 for part in partitions]
        initial = {"train": train, "validation": validation}
        if all(supports_all(part) for part in [test, *initial.values(),
                                              *(part for fold in folds for part in fold.values())]):
            return {"grouping": "recording_prefix", "seed": seed,
                    "test": test, "development": development, "initial": initial, "folds": folds}
    raise ValueError("Could not find partitions with all classes at both window lengths")


def verify_manifest(manifest):
    development = set(manifest["development"])
    test = set(manifest["test"])
    groups = {group(name) for name in manifest["recordings"]}
    if test & development or test | development != groups or len(test) != 3 or len(development) != 17:
        raise ValueError("Test and development groups must be disjoint and cover all recordings (3/17)")
    initial = manifest["initial"]
    if group(DEMO) not in initial["train"] or len(initial["validation"]) != 3:
        raise ValueError("The audit video must be in the initial 14/3 training partition")
    for split in [initial, *manifest["folds"]]:
        train, validation = set(split["train"]), set(split["validation"])
        if train & validation or train | validation != development:
            raise ValueError("Training and validation groups must partition development")
    visits = sorted(name for fold in manifest["folds"] for name in fold["validation"])
    if len(manifest["folds"]) != 5 or visits != sorted(development):
        raise ValueError("Expected each development group in validation exactly once")


def prepare(archive_path, directory, seed):
    from .video import audit_video

    cache = directory / "recordings"
    cache.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").unlink(missing_ok=True)
    per_recording, raw_stats, filtered_stats, indexes = {}, {}, {}, {length: [] for length in LENGTHS}
    group_counts = {}
    with ZipFile(archive_path) as archive:
        poses = members(archive, "yolo_pose_csv", ".csv")
        labels = members(archive, "label", ".csv")
        if not poses or poses.keys() != labels.keys():
            raise ValueError(f"Missing pairs. Poses only: {poses.keys() - labels.keys()}; labels only: {labels.keys() - poses.keys()}")
        for name in sorted(poses):
            with archive.open(poses[name]) as file:
                frames, points, quality = read_pose(file)
            with archive.open(labels[name]) as file:
                label_frames, annotations = read_labels(file)
            features, usable, anchor = normalize(frames, points, **PREPROCESS)
            joined = align(frames, label_frames, annotations)
            matched = int((joined != 0).sum())
            per_recording[name] = {
                **quality, "pose_frame_range": range_info(frames), "label_frame_range": range_info(label_frames),
                "pose_frames": len(frames), "label_frames": len(label_frames), "matched": matched,
                "labels_without_pose": len(label_frames) - matched, "poses_without_label": len(frames) - matched,
                "joined_background": int((joined == -1).sum()),
                "joined_classes": dict(zip(map(str, CLASSES), map(int, class_counts(joined)))),
                "native_transform_frames": int(anchor.sum()), "carried_transform_frames": int((usable & ~anchor).sum()),
                "unusable_pose_frames": int((~usable).sum()),
                "segments_before_filtering": segment_stats(frames, np.ones_like(usable), joined),
                "segments_after_filtering": segment_stats(frames, usable, joined),
                "single_background_between_same_class": int(np.sum(
                    (joined[1:-1] == -1) & (joined[:-2] == joined[2:]) & (joined[:-2] > 0)
                    & (np.diff(frames)[:-1] == 1) & (np.diff(frames)[1:] == 1))),
            }
            np.savez_compressed(cache / f"{name}.npz", frames=frames, features=features, usable=usable,
                                label_frames=label_frames, annotations=annotations)
            raw_stats[name] = {}
            filtered_stats[name] = {}
            prefix = group(name)
            if prefix not in group_counts:
                group_counts[prefix] = np.zeros((len(LENGTHS), len(CLASSES)), dtype=np.int64)
            for length in (*LENGTHS, 64):
                raw_starts = labeled_starts(frames, np.ones_like(usable), joined, length, STRIDE)
                raw_stats[name][length] = window_counts(joined, raw_starts, length)
                if length not in LENGTHS:
                    continue
                starts = labeled_starts(frames, usable, joined, length, STRIDE)
                counts = window_counts(joined, starts, length)
                group_counts[prefix][LENGTHS.index(length)] += counts[1]
                filtered_stats[name][length] = counts
                for start in starts:
                    stop = start + length
                    if (not (np.diff(frames[start:stop]) == 1).all()
                            or not usable[start:stop].all() or not (joined[start:stop] == joined[start]).all()):
                        raise ValueError(f"Invalid window in {name} at frame {frames[start]}")
                    indexes[length].append((name, prefix, frames[start], frames[stop - 1], joined[start]))
            if name == DEMO:
                video_audit = audit_video(archive, directory, frames, points, label_frames, annotations, PREPROCESS)
            print(f"Prepared {name}", flush=True)

    manifest = make_manifest(group_counts, seed)
    manifest.update({"archive_sha256": sha256(archive_path), "recordings": sorted(poses),
                     "landmarks": list(LANDMARKS), "classes": list(CLASSES),
                     "stride": STRIDE, "preprocessing": PREPROCESS})
    verify_manifest(manifest)
    partitions = {**manifest["initial"], "test": manifest["test"], "development": manifest["development"]}
    for number, fold in enumerate(manifest["folds"], 1):
        partitions.update({f"fold_{number}_{part}": groups for part, groups in fold.items()})

    audit = {
        "label_convention": "-1 = outside scored exercises; 0 = no annotation after joining",
        "duplicate_policy": "All rows for an ambiguous landmark key are treated as missing",
        "video": video_audit,
        "raw_window_statistics": {
            length: {
                **coverage(sum(item[length] for item in raw_stats.values())),
                "recordings_per_class": dict(zip(map(str, CLASSES), map(int, sum(
                    item[length][1] > 0 for item in raw_stats.values())))),
            } for length in (*LENGTHS, 64)
        },
        "recordings": per_recording,
        "filtered_window_statistics": {
            length: {
                "partitions": {
                    part: coverage(sum(counts[length] for name, counts in filtered_stats.items()
                                       if group(name) in groups))
                    for part, groups in partitions.items()
                },
                "recordings": {name: coverage(counts[length]) for name, counts in filtered_stats.items()},
            } for length in LENGTHS
        },
    }
    for length, rows in indexes.items():
        write_csv(directory / f"windows_{length}.csv", WINDOW_FIELDS, rows)
    write_json(directory / "audit.json", audit)
    write_json(directory / "manifest.json", manifest)
    print(f"Audit, grouped manifest and labeled indexes written to {directory}", flush=True)
