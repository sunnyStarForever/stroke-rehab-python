#!/usr/bin/env python3
"""Build a reproducible image benchmark set from selected recorded RGB videos.

Only rgb.mp4 files below the 20260723, 20260726, and 20260727 date folders are
considered.  The generated JPEG files are intended for image-to-inference
benchmarks; MP4 decoding is deliberately outside that benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2


DEFAULT_SOURCE_ROOT = Path(r"D:\竞赛\recordings\sessions\output")
TARGET_DATES = ("20260723", "20260726", "20260727")
MANIFEST_NAME = "dataset_manifest.json"
SUMMARY_NAME = "summary.json"


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    relative_path: str
    frame_count: int
    fps: float


def _skip(path: Path | str, reason: str) -> dict[str, str]:
    return {"path": str(path), "reason": reason}


def discover_videos(source_root: Path) -> tuple[list[VideoInfo], list[dict[str, str]]]:
    """Discover readable rgb.mp4 files only below the fixed date whitelist."""
    source_root = source_root.resolve()
    videos: list[VideoInfo] = []
    skipped: list[dict[str, str]] = []
    for date in TARGET_DATES:
        date_dir = source_root / date
        if not date_dir.is_dir():
            skipped.append(_skip(date, "指定日期目录不存在"))
            continue
        for video_path in sorted(date_dir.rglob("rgb.mp4"), key=lambda item: item.as_posix()):
            capture = cv2.VideoCapture(str(video_path))
            try:
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                if not capture.isOpened():
                    skipped.append(_skip(video_path.relative_to(source_root), "无法打开视频"))
                elif frame_count <= 0:
                    skipped.append(_skip(video_path.relative_to(source_root), "视频没有可读帧"))
                else:
                    videos.append(VideoInfo(
                        path=video_path,
                        relative_path=video_path.relative_to(source_root).as_posix(),
                        frame_count=frame_count,
                        fps=fps if fps > 0 else 0.0,
                    ))
            finally:
                capture.release()
    return sorted(videos, key=lambda item: item.relative_path), skipped


def allocate_quotas(videos: list[VideoInfo], target_count: int) -> list[int]:
    """Allocate unique-frame quotas with minimum coverage and largest remainders."""
    if target_count < 1:
        raise ValueError("目标图片数必须大于 0")
    if not videos:
        return []
    if target_count < len(videos):
        chosen = {
            min(len(videos) - 1, math.floor((index + 0.5) * len(videos) / target_count))
            for index in range(target_count)
        }
        return [1 if index in chosen else 0 for index in range(len(videos))]

    quotas = [1] * len(videos)
    remaining = min(target_count - len(videos), sum(video.frame_count - 1 for video in videos))
    capacities = [video.frame_count - 1 for video in videos]
    while remaining > 0:
        active = [index for index, capacity in enumerate(capacities) if capacity > 0]
        if not active:
            break
        weight_sum = sum(videos[index].frame_count for index in active)
        raw = {index: remaining * videos[index].frame_count / weight_sum for index in active}
        added = 0
        for index in active:
            amount = min(capacities[index], int(math.floor(raw[index])))
            quotas[index] += amount
            capacities[index] -= amount
            remaining -= amount
            added += amount
        if remaining == 0:
            break
        ranked = sorted(
            (index for index in active if capacities[index] > 0),
            key=lambda index: (-(raw[index] - math.floor(raw[index])), videos[index].relative_path),
        )
        for index in ranked:
            if remaining == 0:
                break
            quotas[index] += 1
            capacities[index] -= 1
            remaining -= 1
            added += 1
        if added == 0:
            break
    return quotas


def sample_frame_indices(video: VideoInfo, quota: int, seed: int) -> list[int]:
    """Return one deterministic random frame from each non-overlapping stratum."""
    if quota <= 0:
        return []
    if quota > video.frame_count:
        raise ValueError("抽样数量不能超过视频帧数")
    digest = hashlib.sha256(f"{seed}:{video.relative_path}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    indices: list[int] = []
    for ordinal in range(quota):
        start = math.floor(ordinal * video.frame_count / quota)
        stop = math.floor((ordinal + 1) * video.frame_count / quota)
        indices.append(rng.randrange(start, max(start + 1, stop)))
    return indices


def _read_with_recovery(capture: cv2.VideoCapture, requested_frame: int, frame_count: int):
    offsets: list[int] = [0]
    for distance in range(1, 11):
        offsets.extend((-distance, distance))
    for offset in offsets:
        candidate = requested_frame + offset
        if candidate < 0 or candidate >= frame_count:
            continue
        capture.set(cv2.CAP_PROP_POS_FRAMES, candidate)
        ok, image = capture.read()
        if ok and image is not None:
            actual_frame = max(0, int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) - 1)
            return image, actual_frame
    return None, None


def _validate_output(source_root: Path, output_dir: Path, overwrite: bool) -> None:
    source_root = source_root.resolve()
    output_dir = output_dir.resolve()
    if output_dir == source_root or source_root in output_dir.parents or output_dir in source_root.parents:
        raise ValueError("输出目录不能是录制根目录、其父目录或其子目录")
    manifest = output_dir / MANIFEST_NAME
    if manifest.exists() and not overwrite:
        raise FileExistsError(f"输出目录已有 {MANIFEST_NAME}；请换目录或使用 --overwrite")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError("输出目录非空；请换目录或使用 --overwrite")


def _prepare_output(output_dir: Path, overwrite: bool) -> Path:
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=False)
    return images_dir


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jpeg(image_path: Path, image) -> bool:
    """Write JPEG through pathlib so Windows Unicode output paths work reliably."""
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        return False
    try:
        image_path.write_bytes(encoded.tobytes())
    except OSError:
        return False
    return True


def build_dataset(source_root: Path, output_dir: Path, target_count: int = 1000,
                  seed: int = 20260810, overwrite: bool = False) -> int:
    source_root = source_root.resolve()
    output_dir = output_dir.resolve()
    _validate_output(source_root, output_dir, overwrite)
    videos, skipped = discover_videos(source_root)
    quotas = allocate_quotas(videos, target_count)
    images_dir = _prepare_output(output_dir, overwrite)
    entries: list[dict] = []
    failures: list[dict] = []
    requested_count = sum(quotas)
    width = max(6, len(str(max(1, requested_count))))

    for video, quota in zip(videos, quotas):
        if quota == 0:
            continue
        capture = cv2.VideoCapture(str(video.path))
        try:
            if not capture.isOpened():
                failures.append(_skip(video.relative_path, "抽帧时无法重新打开视频"))
                continue
            for requested_frame in sample_frame_indices(video, quota, seed):
                image, actual_frame = _read_with_recovery(capture, requested_frame, video.frame_count)
                if image is None or actual_frame is None:
                    failures.append({
                        "source_video": video.relative_path,
                        "requested_frame": requested_frame,
                        "reason": "无法读取抽样帧及其邻近帧",
                    })
                    continue
                image_name = f"frame_{len(entries) + 1:0{width}d}.jpg"
                image_path = images_dir / image_name
                if not write_jpeg(image_path, image):
                    failures.append({
                        "source_video": video.relative_path,
                        "requested_frame": requested_frame,
                        "reason": "JPEG 写入失败",
                    })
                    continue
                timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                if timestamp_ms < 0 or (timestamp_ms == 0 and actual_frame > 0 and video.fps > 0):
                    timestamp_ms = actual_frame * 1000.0 / video.fps if video.fps > 0 else None
                entries.append({
                    "output_path": f"images/{image_name}",
                    "source_video": video.relative_path,
                    "requested_frame": requested_frame,
                    "actual_frame": actual_frame,
                    "timestamp_ms": None if timestamp_ms is None else round(float(timestamp_ms), 3),
                    "width": int(image.shape[1]),
                    "height": int(image.shape[0]),
                })
        finally:
            capture.release()

    manifest = {
        "format_version": 1,
        "source_root": str(source_root),
        "selected_dates": list(TARGET_DATES),
        "target_count": target_count,
        "seed": seed,
        "videos": [
            {"path": video.relative_path, "frame_count": video.frame_count, "fps": video.fps,
             "allocated_count": quota}
            for video, quota in zip(videos, quotas)
        ],
        "images": entries,
    }
    summary = {
        "source_root": str(source_root),
        "selected_dates": list(TARGET_DATES),
        "requested_count": target_count,
        "allocated_count": requested_count,
        "generated_count": len(entries),
        "discovered_video_count": len(videos) + sum(1 for item in skipped if str(item["path"]).endswith("rgb.mp4")),
        "readable_video_count": len(videos),
        "skipped": skipped,
        "failed_samples": failures,
        "output_dir": str(output_dir),
    }
    _write_json(output_dir / MANIFEST_NAME, manifest)
    _write_json(output_dir / SUMMARY_NAME, summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if len(entries) == target_count and not failures else 2


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从指定日期的 rgb.mp4 构建固定推理测试帧集")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT,
                        help="包含 20260723、20260726、20260727 的共同根目录")
    parser.add_argument("--output", type=Path, required=True, help="缓存输出目录")
    parser.add_argument("--target-count", type=int, default=1000, help="目标 JPEG 数量（默认：1000）")
    parser.add_argument("--seed", type=int, default=20260810, help="可复现抽样种子")
    parser.add_argument("--overwrite", action="store_true", help="删除并重建已有输出目录")
    args = parser.parse_args(argv)
    if args.target_count < 1:
        parser.error("--target-count 必须大于 0")
    return args


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return build_dataset(args.source_root, args.output, args.target_count, args.seed, args.overwrite)
    except (FileExistsError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
