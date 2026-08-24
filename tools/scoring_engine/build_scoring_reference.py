"""Build fixed M1-M10 score anchors with the real-time metric implementation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from realtime_joint_action_scorer import compute_cycle_raw_metrics
from rom_quality_report import compute_rom_angles
from simulate_realtime_from_csv import read_wide_skeleton_csv_as_frames


METRICS = {
    "amplitude": "amplitude_metric_rom_deg",
    "smoothness": "smoothness_metric",
    "trunk": "trunk_stability_metric",
    "symmetry": "symmetry_metric_deg",
    "rhythm": "rhythm_metric_duration_dev",
}


def _resolve_csv(data_root: Path, value: str) -> Path:
    relative = Path(str(value).replace("\\", "/"))
    candidates = [data_root / relative, data_root.parent / relative]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(value)


def build_reference(data_root: Path) -> dict:
    meta_path = data_root / "outputs" / "templates" / "action_templates_meta.csv"
    metadata = pd.read_csv(meta_path, encoding="utf-8-sig")
    cache = {}
    values = defaultdict(lambda: defaultdict(list))
    durations = defaultdict(list)

    for row in metadata.itertuples(index=False):
        action_id = str(row.action_id).upper()
        csv_path = _resolve_csv(data_root, row.csv_path)
        if csv_path not in cache:
            frames = read_wide_skeleton_csv_as_frames(csv_path)
            cache[csv_path] = (frames, compute_rom_angles(frames))
        frames, angles = cache[csv_path]
        start, end = int(row.start), int(row.end)
        timestamps = np.rint(np.arange(len(frames)) * (1e9 / 30.0)).astype(np.int64)
        raw = compute_cycle_raw_metrics(
            angles_df=angles,
            segment={"start": start, "end": end},
            action_id=action_id,
            previous_durations=durations[action_id],
            timestamps_ns=timestamps,
            sequence=frames,
        )
        if raw is None:
            continue
        durations[action_id].append(raw["duration_frames"])
        for output_name, raw_name in METRICS.items():
            value = float(raw[raw_name])
            if np.isfinite(value):
                values[action_id][output_name].append(value)

    actions = {}
    for action_id in [f"M{i}" for i in range(1, 11)]:
        action_values = values[action_id]
        anchors = {"sample_count": len(action_values["amplitude"])}
        for metric_name in METRICS:
            metric_values = np.asarray(action_values[metric_name], dtype=float)
            anchors[metric_name] = [
                round(float(item), 5)
                for item in np.percentile(metric_values, [10, 50, 90])
            ]
        actions[action_id] = anchors

    return {
        "version": 2,
        "metric_algorithm": "phase_resampled_log_normalized_jerk_and_neutral_trunk_p90",
        "reference_fps": 30.0,
        "source": "action_templates_meta.csv and global_positions_csv",
        "weights": {
            "amplitude_score": 0.25,
            "smoothness_score": 0.20,
            "trunk_score": 0.20,
            "symmetry_score": 0.20,
            "rhythm_score": 0.15,
        },
        "actions": actions,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = build_reference(args.data_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "output": str(args.output.resolve()),
        "samples": {k: v["sample_count"] for k, v in payload["actions"].items()},
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
