import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

from .data import DEMO, align, members, read_pose, sha256, visibility


EDGES = ((0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8),
         (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
# Calibration against the pre-rendered YOLO markers in the supplied crop.
DEMO_POSE_CANVAS = (800, 600)


@contextmanager
def capture_video(archive):
    member = members(archive, "yolo", ".avi")[DEMO]
    with TemporaryDirectory() as temp:
        filename = Path(temp) / "demo.avi"
        with archive.open(member) as source, filename.open("wb") as target:
            shutil.copyfileobj(source, target)
        capture = cv2.VideoCapture(str(filename))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot decode {member}")
            yield capture
        finally:
            capture.release()


def draw_pose(image, points, mask, canvas):
    pixels = np.zeros(points.shape, dtype=np.int32)
    pixels[mask] = np.rint(points[mask] * canvas).astype(np.int32)
    for left, right in EDGES:
        if mask[left] and mask[right]:
            cv2.line(image, tuple(pixels[left]), tuple(pixels[right]), (80, 235, 90), 2, cv2.LINE_AA)
    for point in pixels[mask]:
        cv2.circle(image, tuple(point), 3, (20, 200, 255), -1, cv2.LINE_AA)


def caption(image, lines):
    height = 13 + len(lines) * 24
    cv2.rectangle(image, (0, 0), (image.shape[1], height), (24, 24, 24), -1)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 24 + index * 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.53, (255, 255, 255), 1, cv2.LINE_AA)


def label_text(label):
    return str(label) if label else "brak etykiety"


def audit_video(archive, directory, frames, points, label_frames, annotations, config):
    mask = visibility(points, config["zero_pair_is_missing"])
    labeled = np.flatnonzero((annotations > 0) & (np.diff(annotations, prepend=-1) != 0))
    transitions = []
    seen = set()
    for pos in labeled:
        label = int(annotations[pos])
        if label not in seen and pos > 0:
            transitions.append((int(label_frames[pos]), int(annotations[pos - 1]), label))
            seen.add(label)
    chosen = [transitions[index] for index in (0, 3, 7, 11) if index < len(transitions)]
    zero = np.flatnonzero((points == 0).all(axis=2).any(axis=1))
    samples = sorted({int(frames[0]), int(frames[-1]), *(int(frames[i]) for i in zero[:1]),
                      *(frame + offset for frame, _, _ in chosen for offset in (-1, 0))})
    thumbnails = []
    with capture_video(archive) as capture:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        size = [int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
        if frames[0] != 1 or frames[-1] != count or label_frames[0] != 1 or label_frames[-1] != count:
            raise ValueError("Unexpected frame range for one-based synchronization of demo AVI")
        for frame, label in zip(samples, align(np.array(samples), label_frames, annotations)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
            ok, image = capture.read()
            if not ok or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame:
                raise ValueError(f"Cannot verify video position for CSV frame {frame}")
            index = np.searchsorted(frames, frame)
            if index < len(frames) and frames[index] == frame:
                draw_pose(image, points[index], mask[index], DEMO_POSE_CANVAS)
            caption(image, [f"Klatka {frame}   CSV: {label_text(label)}"])
            thumbnails.append(cv2.resize(image, (244, 299), interpolation=cv2.INTER_AREA))
    while len(thumbnails) % 4:
        thumbnails.append(np.zeros_like(thumbnails[0]))
    sheet = np.vstack([np.hstack(thumbnails[i:i + 4]) for i in range(0, len(thumbnails), 4)])
    if not cv2.imwrite(str(directory / "video_audit.jpg"), sheet):
        raise OSError("Could not save video audit contact sheet")
    return {"recording": DEMO, "avi_frames": count, "fps": fps, "csv_first_frame": 1,
            "video_index_offset": 1, "avi_size": size, "pose_canvas": list(DEMO_POSE_CANVAS),
            "overlay_samples": samples, "sampled_transitions": chosen,
            "first_zero_pair_frame": int(frames[zero[0]]) if len(zero) else None,
            "zero_pair_treatment": "Missing landmark; a zero pair places the joint at the image origin",
            "contact_sheet": "video_audit.jpg"}


def render_demo(archive_path, destination, manifest, recording, decisions, predictions, length):
    if sha256(archive_path) != manifest["archive_sha256"]:
        raise ValueError("The demo archive differs from the prepared dataset")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".tmp.mp4")
    with ZipFile(archive_path) as archive, capture_video(archive) as capture:
        with archive.open(members(archive, "yolo_pose_csv", ".csv")[DEMO]) as file:
            frames, points, _ = read_pose(file)
        mask = visibility(points, manifest["preprocessing"]["zero_pair_is_missing"])
        fps = capture.get(cv2.CAP_PROP_FPS)
        size = tuple(int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        video_frames = np.arange(1, count + 1)
        labels = align(video_frames, recording.label_frames, recording.annotations)
        usable = align(video_frames, recording.frames, recording.usable, missing=False)
        decision_set = set(decisions)
        predicted = dict(zip(decisions, predictions))
        point_index = {frame: index for index, frame in enumerate(frames)}
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise OSError("Could not open demo MP4 writer")
        try:
            streak, current, previous_decision = 0, 0, 0
            for frame, label, valid in zip(video_frames, labels, usable):
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"AVI ended before frame {frame} of {count}")
                if frame in point_index:
                    index = point_index[frame]
                    draw_pose(image, points[index], mask[index], DEMO_POSE_CANVAS)
                streak = streak + 1 if valid else 0
                if not valid:
                    current, previous_decision = 0, 0
                if frame in decision_set:
                    current = predicted[frame]
                    previous_decision = frame if current else 0
                status = (f"Predykcja: {current} (okno do klatki {previous_decision})" if current
                          else f"Zbieranie okna: {streak}/{length}" if streak < length
                          else "Oczekiwanie na klatke decyzyjna")
                caption(image, [f"Klatka {frame}   CSV: {label_text(label)}", status])
                writer.write(image)
        finally:
            writer.release()
    temporary.replace(destination)
