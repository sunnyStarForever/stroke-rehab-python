import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS_DIR))
from build_mp4_benchmark_dataset import (  # noqa: E402
    TARGET_DATES,
    VideoInfo,
    allocate_quotas,
    build_dataset,
)


def write_video(path: Path, frame_count: int, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24))
    if not writer.isOpened():
        raise RuntimeError("无法创建测试 MP4")
    try:
        for index in range(frame_count):
            image = np.full((24, 32, 3), (value + index) % 255, dtype=np.uint8)
            writer.write(image)
    finally:
        writer.release()


class Mp4BenchmarkDatasetTests(unittest.TestCase):
    def create_sources(self, root: Path, frames: int = 12) -> None:
        for index, date in enumerate(TARGET_DATES):
            write_video(root / date / f"session_{index:03d}" / "rgb.mp4", frames, 20 + index * 30)
        write_video(root / "20990101" / "session_999" / "rgb.mp4", frames, 200)

    def test_allocations_cover_each_video_and_respect_capacity(self):
        videos = [
            VideoInfo(Path("one.mp4"), "one.mp4", 3, 10.0),
            VideoInfo(Path("two.mp4"), "two.mp4", 7, 10.0),
            VideoInfo(Path("three.mp4"), "three.mp4", 20, 10.0),
        ]
        quotas = allocate_quotas(videos, 12)
        self.assertEqual(sum(quotas), 12)
        self.assertTrue(all(quota >= 1 for quota in quotas))
        self.assertTrue(all(quota <= video.frame_count for quota, video in zip(quotas, videos)))

    def test_only_selected_dates_are_extracted_and_manifest_is_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "recordings"
            self.create_sources(root)
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            self.assertEqual(build_dataset(root, first, target_count=9, seed=42), 0)
            self.assertEqual(build_dataset(root, second, target_count=9, seed=42), 0)
            manifest_one = json.loads((first / "dataset_manifest.json").read_text(encoding="utf-8"))
            manifest_two = json.loads((second / "dataset_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest_one["images"]), 9)
            self.assertEqual(
                [(item["source_video"], item["requested_frame"]) for item in manifest_one["images"]],
                [(item["source_video"], item["requested_frame"]) for item in manifest_two["images"]],
            )
            self.assertTrue(all(item["source_video"].split("/")[0] in TARGET_DATES
                                for item in manifest_one["images"]))
            self.assertTrue(all(path.suffix == ".jpg" for path in (first / "images").iterdir()))

    def test_frame_shortage_returns_nonzero_without_duplicate_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "recordings"
            write_video(root / TARGET_DATES[0] / "session_001" / "rgb.mp4", 3, 10)
            output = Path(directory) / "output"
            self.assertEqual(build_dataset(root, output, target_count=10), 2)
            manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
            frames = [item["actual_frame"] for item in manifest["images"]]
            self.assertEqual(len(frames), 3)
            self.assertEqual(len(frames), len(set(frames)))

    def test_existing_cache_requires_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "recordings"
            self.create_sources(root)
            output = Path(directory) / "output"
            self.assertEqual(build_dataset(root, output, target_count=3), 0)
            with self.assertRaises(FileExistsError):
                build_dataset(root, output, target_count=3)
            self.assertEqual(build_dataset(root, output, target_count=3, overwrite=True), 0)

    def test_unicode_output_directory_is_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "recordings"
            self.create_sources(root)
            output = Path(directory) / "竞赛测试帧集"
            self.assertEqual(build_dataset(root, output, target_count=3), 0)
            self.assertEqual(len(list((output / "images").glob("*.jpg"))), 3)


if __name__ == "__main__":
    unittest.main()
