"""Reliable session-level HTML report generation for recorded skeleton CSV files."""

from __future__ import annotations

import csv
import html
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


REPORT_SCHEMA_VERSION = 4


def _read_session_meta(session_dir: Path) -> Dict:
    # Recording metadata describes the capture pipeline while UI metadata adds
    # the patient/course context.  Merge both instead of discarding the former
    # as soon as session_ui_meta.json exists.
    merged: Dict = {}
    for name in ("meta.json", "session_meta.json", "session_ui_meta.json"):
        path = session_dir / name
        if path.exists():
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    merged.update(value)
            except (OSError, json.JSONDecodeError):
                continue
    return merged


def _read_course_summary(session_dir: Path) -> Dict:
    path = session_dir / "course_summary.json"
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = max(0.0, min(1.0, fraction)) * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _candidate_action_dirs(action: Dict, session: Path) -> List[Path]:
    candidates: List[Path] = []
    action_dir = action.get("action_dir") if isinstance(action, dict) else ""
    if action_dir:
        value = Path(str(action_dir))
        if not value.is_absolute():
            value = session / value
        candidates.append(value)
    action_id = str(action.get("action_id") or "") if isinstance(action, dict) else ""
    if action_id:
        candidates.extend((session / "actions").glob(f"*_{action_id}_*"))
    unique: List[Path] = []
    seen = set()
    for candidate in candidates:
        key = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _find_action_emg_summary(action: Dict, session: Path) -> Optional[Dict]:
    for directory in _candidate_action_dirs(action, session):
        summary_path = directory / "emg_summary.json"
        if not summary_path.exists():
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(summary, dict):
            summary["_action_dir"] = str(directory)
            return summary
    return None


def _read_json_dict(path: Path) -> Dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read_feature_rows(path: Path) -> List[Tuple[int, float, str, float, float]]:
    rows: List[Tuple[int, float, str, float, float]] = []
    if not path.is_file():
        return rows
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for item in csv.DictReader(handle):
                timestamp = int(_safe_float(item.get("timestamp_ns")))
                rms = _safe_float(item.get("rms"), float("nan"))
                fatigue = _safe_float(item.get("fatigue_index"), 0.0)
                cv = _safe_float(item.get("cv"), 0.0)
                if timestamp > 0 and math.isfinite(rms):
                    rows.append((timestamp, max(0.0, rms), str(item.get("state") or "REST").upper(), fatigue, cv))
    except (OSError, csv.Error, ValueError):
        return []
    rows.sort(key=lambda row: row[0])
    return rows


def _read_raw_stats(path: Path) -> Dict[str, float]:
    count = 0
    first_timestamp = 0
    last_timestamp = 0
    mean = 0.0
    minimum = float("inf")
    maximum = float("-inf")
    if not path.is_file():
        return {"raw_rows": 0, "raw_duration_seconds": 0.0, "sample_rate_hz": 0.0,
                "raw_mean": 0.0, "raw_peak_to_peak": 0.0}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for item in csv.DictReader(handle):
                timestamp = int(_safe_float(item.get("timestamp_ns")))
                value = _safe_float(item.get("ch0"), float("nan"))
                if timestamp <= 0 or not math.isfinite(value):
                    continue
                count += 1
                first_timestamp = timestamp if not first_timestamp else first_timestamp
                last_timestamp = timestamp
                mean += (value - mean) / count
                minimum = min(minimum, value)
                maximum = max(maximum, value)
    except (OSError, csv.Error, ValueError):
        pass
    duration = max(0.0, (last_timestamp - first_timestamp) / 1_000_000_000) if count > 1 else 0.0
    return {
        "raw_rows": count,
        "raw_duration_seconds": duration,
        "sample_rate_hz": count / duration if duration > 0 else 0.0,
        "raw_mean": mean if count else 0.0,
        "raw_peak_to_peak": maximum - minimum if count else 0.0,
    }


def _downsample(values: Sequence[float], limit: int = 56) -> List[float]:
    if len(values) <= limit:
        return list(values)
    return [
        float(values[min(len(values) - 1, round(index * (len(values) - 1) / (limit - 1)))])
        for index in range(limit)
    ]


def _analyze_emg_device(directory: Path, descriptor: Dict) -> Dict:
    summary = _read_json_dict(directory / "emg_summary.json")
    features = _read_feature_rows(directory / "emg_features.csv")
    raw = _read_raw_stats(directory / "emg_raw.csv")
    rms_values = [row[1] for row in features]
    states = [row[2] for row in features]
    feature_count = len(features)
    active_count = sum(state != "REST" for state in states)
    fatigue_count = states.count("FATIGUE")
    tremor_count = states.count("TREMOR")
    average = sum(rms_values) / feature_count if feature_count else _safe_float(summary.get("avg_rms"))
    variance = (
        sum((value - average) ** 2 for value in rms_values) / feature_count
        if feature_count else 0.0
    )
    third = max(1, feature_count // 3)
    early = sum(rms_values[:third]) / third if rms_values else 0.0
    late_values = rms_values[-third:] if rms_values else []
    late = sum(late_values) / len(late_values) if late_values else 0.0
    trend = (late - early) / early * 100.0 if early > 1e-9 else 0.0
    feature_duration = (
        (features[-1][0] - features[0][0]) / 1_000_000_000
        if len(features) > 1 else 0.0
    )
    duration = max(raw["raw_duration_seconds"], feature_duration)
    placement = str(
        descriptor.get("placement") or summary.get("placement")
        or descriptor.get("device_id") or "肌电部位"
    )
    device_id = str(descriptor.get("device_id") or summary.get("device_id") or placement)
    return {
        "device_id": device_id,
        "placement": placement,
        "ble_address": str(descriptor.get("ble_address") or ""),
        "directory": str(directory),
        "feature_rows": feature_count or int(_safe_float(summary.get("feature_rows"))),
        "raw_rows": int(raw["raw_rows"] or _safe_float(summary.get("raw_rows"))),
        "duration_seconds": duration,
        "sample_rate_hz": raw["sample_rate_hz"],
        "avg_rms": average,
        "median_rms": _percentile(rms_values, 0.5) if rms_values else average,
        "p95_rms": _percentile(rms_values, 0.95) if rms_values else _safe_float(summary.get("max_rms")),
        "max_rms": max(rms_values) if rms_values else _safe_float(summary.get("max_rms")),
        "active_ratio": active_count / feature_count if feature_count else _safe_float(summary.get("active_ratio")),
        "fatigue_ratio": fatigue_count / feature_count if feature_count else _safe_float(summary.get("fatigue_ratio")),
        "tremor_ratio": tremor_count / feature_count if feature_count else _safe_float(summary.get("tremor_ratio")),
        "stability_cv_percent": math.sqrt(variance) / average * 100.0 if average > 1e-9 else 0.0,
        "trend_percent": trend,
        "raw_mean": raw["raw_mean"],
        "raw_peak_to_peak": raw["raw_peak_to_peak"],
        "activation_load": average * duration,
        "waveform": _downsample(rms_values),
        "_feature_points": features,
    }


def _pairwise_emg_metrics(left: Dict, right: Dict) -> Dict:
    left_rows = left.get("_feature_points", [])
    right_rows = right.get("_feature_points", [])
    aligned: List[Tuple[Tuple, Tuple]] = []
    right_index = 0
    for left_row in left_rows:
        while (
            right_index + 1 < len(right_rows)
            and abs(right_rows[right_index + 1][0] - left_row[0])
                <= abs(right_rows[right_index][0] - left_row[0])
        ):
            right_index += 1
        if right_rows and abs(right_rows[right_index][0] - left_row[0]) <= 250_000_000:
            aligned.append((left_row, right_rows[right_index]))
    left_values = [pair[0][1] for pair in aligned]
    right_values = [pair[1][1] for pair in aligned]
    correlation = 0.0
    if len(aligned) >= 3:
        left_mean = sum(left_values) / len(left_values)
        right_mean = sum(right_values) / len(right_values)
        numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left_values, right_values))
        denominator = math.sqrt(
            sum((a - left_mean) ** 2 for a in left_values)
            * sum((b - right_mean) ** 2 for b in right_values)
        )
        correlation = numerator / denominator if denominator > 1e-12 else 0.0
    either_active = sum(
        pair[0][2] != "REST" or pair[1][2] != "REST" for pair in aligned)
    both_active = sum(
        pair[0][2] != "REST" and pair[1][2] != "REST" for pair in aligned)
    total_mean = left["avg_rms"] + right["avg_rms"]
    left_onset = next((row[0] for row in left_rows if row[2] != "REST"), None)
    right_onset = next((row[0] for row in right_rows if row[2] != "REST"), None)
    return {
        "left": left["placement"], "right": right["placement"],
        "aligned_points": len(aligned),
        "correlation": correlation,
        "coactivation_ratio": both_active / either_active if either_active else 0.0,
        "asymmetry_percent": (
            abs(left["avg_rms"] - right["avg_rms"]) / total_mean * 100.0
            if total_mean > 1e-9 else 0.0
        ),
        "onset_lag_seconds": (
            (right_onset - left_onset) / 1_000_000_000
            if left_onset is not None and right_onset is not None else None
        ),
    }


def _action_emg_analysis(action: Dict, session: Path) -> Optional[Dict]:
    action_dir = next((path for path in _candidate_action_dirs(action, session)
                       if (path / "emg_summary.json").exists()
                       or (path / "emg_devices.json").exists()
                       or (path / "emg_features.csv").exists()), None)
    if action_dir is None:
        return None
    manifest = _read_json_dict(action_dir / "emg_devices.json")
    descriptors = manifest.get("devices", []) if isinstance(manifest.get("devices"), list) else []
    devices = []
    if descriptors:
        for descriptor in descriptors:
            if not isinstance(descriptor, dict):
                continue
            directory = Path(str(descriptor.get("directory") or ""))
            if not directory.is_absolute():
                directory = action_dir / directory
            devices.append(_analyze_emg_device(directory, descriptor))
    else:
        summary = _read_json_dict(action_dir / "emg_summary.json")
        devices.append(_analyze_emg_device(action_dir, {
            "device_id": summary.get("device_id", "emg-1"),
            "placement": summary.get("placement", "部位1"),
        }))
    pairs = [
        _pairwise_emg_metrics(devices[left], devices[right])
        for left in range(len(devices)) for right in range(left + 1, len(devices))
    ]
    return {
        "action_id": str(action.get("action_id") or ""),
        "action_name": str(action.get("name_cn") or action.get("action_id") or "动作"),
        "action_dir": str(action_dir), "devices": devices, "pairs": pairs,
    }


def _session_emg_analysis(actions: List[Dict], session: Path) -> Dict:
    action_analyses = [
        value for value in (_action_emg_analysis(action, session) for action in actions if isinstance(action, dict))
        if value is not None
    ]
    if not action_analyses:
        return {"available": False, "actions": [], "devices": [], "pairs": []}
    grouped: Dict[str, List[Dict]] = {}
    for action in action_analyses:
        for device in action["devices"]:
            grouped.setdefault(device["device_id"], []).append(device)
    devices = []
    weighted_keys = (
        "avg_rms", "median_rms", "p95_rms", "max_rms", "active_ratio",
        "fatigue_ratio", "tremor_ratio", "stability_cv_percent", "trend_percent",
        "sample_rate_hz", "raw_mean", "raw_peak_to_peak",
    )
    for device_id, values in grouped.items():
        weights = [max(1, int(value.get("feature_rows", 0))) for value in values]
        total_weight = sum(weights)
        aggregate = {
            "device_id": device_id,
            "placement": values[0]["placement"],
            "actions": len(values),
            "feature_rows": sum(int(value["feature_rows"]) for value in values),
            "raw_rows": sum(int(value["raw_rows"]) for value in values),
            "duration_seconds": sum(value["duration_seconds"] for value in values),
            "activation_load": sum(value["activation_load"] for value in values),
            "waveform": _downsample([point for value in values for point in value["waveform"]]),
        }
        for key in weighted_keys:
            aggregate[key] = sum(value[key] * weight for value, weight in zip(values, weights)) / total_weight
        devices.append(aggregate)
    pair_values = [pair for action in action_analyses for pair in action["pairs"] if pair["aligned_points"]]
    return {
        "available": True, "actions": action_analyses, "devices": devices,
        "pairs": pair_values, "device_count": len(devices),
        "avg_active_ratio": (
            sum(device["active_ratio"] for device in devices) / len(devices) if devices else 0.0),
        "avg_fatigue_ratio": (
            sum(device["fatigue_ratio"] for device in devices) / len(devices) if devices else 0.0),
        "avg_correlation": (
            sum(pair["correlation"] for pair in pair_values) / len(pair_values) if pair_values else 0.0),
        "avg_coactivation_ratio": (
            sum(pair["coactivation_ratio"] for pair in pair_values) / len(pair_values) if pair_values else 0.0),
        "avg_asymmetry_percent": (
            sum(pair["asymmetry_percent"] for pair in pair_values) / len(pair_values) if pair_values else 0.0),
    }


def _session_emg_summary(actions: List[Dict], session: Path) -> Dict:
    summaries = []
    for action in actions:
        if not isinstance(action, dict):
            continue
        summary = _find_action_emg_summary(action, session)
        if summary:
            summary["_action_name"] = str(action.get("name_cn") or action.get("action_id") or "动作")
            summary["_action_id"] = str(action.get("action_id") or "")
            summaries.append(summary)
    if not summaries:
        return {"available": False, "summaries": []}
    rows = max(1, len(summaries))
    return {
        "available": True,
        "summaries": summaries,
        "avg_rms": sum(_safe_float(item.get("avg_rms")) for item in summaries) / rows,
        "max_rms": max(_safe_float(item.get("max_rms")) for item in summaries),
        "active_ratio": sum(_safe_float(item.get("active_ratio")) for item in summaries) / rows,
        "fatigue_ratio": sum(_safe_float(item.get("fatigue_ratio")) for item in summaries) / rows,
        "tremor_ratio": sum(_safe_float(item.get("tremor_ratio")) for item in summaries) / rows,
        "feature_rows": sum(int(_safe_float(item.get("feature_rows"))) for item in summaries),
    }


def _sparkline_svg(values: Sequence[float], color: str = "#2563EB") -> str:
    if not values:
        return '<span class="muted">无特征曲线</span>'
    width, height, padding = 260, 64, 5
    minimum, maximum = min(values), max(values)
    span = maximum - minimum or 1.0
    points = []
    for index, value in enumerate(values):
        x = padding + index * (width - padding * 2) / max(1, len(values) - 1)
        y = height - padding - (value - minimum) / span * (height - padding * 2)
        points.append(f"{x:.1f},{y:.1f}")
    return (
        f'<svg class="spark" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="RMS 包络趋势">'
        f'<path d="M5 {height - 5} H{width - 5}" stroke="#E4EAF2" fill="none"/>'
        f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" '
        'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )


def _activity_bar(device: Dict) -> str:
    fatigue = max(0.0, min(100.0, device["fatigue_ratio"] * 100.0))
    tremor = max(0.0, min(100.0 - fatigue, device["tremor_ratio"] * 100.0))
    active = max(0.0, min(100.0, device["active_ratio"] * 100.0))
    smooth = max(0.0, active - fatigue - tremor)
    rest = max(0.0, 100.0 - active)
    return (
        '<div class="statebar" title="静息 / 平稳激活 / 不稳定 / 疲劳倾向">'
        f'<i class="rest" style="width:{rest:.2f}%"></i>'
        f'<i class="smooth" style="width:{smooth:.2f}%"></i>'
        f'<i class="tremor" style="width:{tremor:.2f}%"></i>'
        f'<i class="fatigue" style="width:{fatigue:.2f}%"></i></div>'
    )


def _build_emg_section(analysis: Dict) -> str:
    if not analysis.get("available"):
        return (
            '<div class="card"><h2>肌电分析</h2>'
            '<p class="muted">本次训练没有找到肌电记录文件，因此报告仅展示骨架和动作评分数据。</p></div>'
        )
    devices = analysis.get("devices", [])
    colors = ("#2563EB", "#10B981", "#F97316", "#8B5CF6", "#EC4899")
    device_rows = []
    for index, device in enumerate(devices):
        trend = device["trend_percent"]
        trend_text = f"{trend:+.1f}%"
        stability = device["stability_cv_percent"]
        stability_text = "稳定" if stability < 35 else "中等波动" if stability < 70 else "波动较大"
        device_rows.append(
            f'<tr><td><b>{html.escape(device["placement"])}</b><br>'
            f'<span class="muted">{html.escape(device["device_id"])}</span></td>'
            f'<td>{_sparkline_svg(device["waveform"], colors[index % len(colors)])}</td>'
            f'<td>{device["avg_rms"]:.1f}<br><span class="muted">P95 {device["p95_rms"]:.1f}</span></td>'
            f'<td>{device["active_ratio"] * 100.0:.1f}%<br>{_activity_bar(device)}</td>'
            f'<td>{stability:.1f}%<br><span class="muted">{stability_text}</span></td>'
            f'<td>{trend_text}</td><td>{device["sample_rate_hz"]:.1f} Hz</td></tr>'
        )

    device_ids = [device["device_id"] for device in devices]
    maximum_by_device = {}
    for device_id in device_ids:
        maximum_by_device[device_id] = max(
            (item["avg_rms"] for action in analysis["actions"] for item in action["devices"]
             if item["device_id"] == device_id), default=0.0)
    heatmap_rows = []
    for action in analysis["actions"]:
        indexed = {item["device_id"]: item for item in action["devices"]}
        cells = []
        for device_id in device_ids:
            item = indexed.get(device_id)
            if item is None:
                cells.append('<td class="heat empty">—</td>')
                continue
            maximum = maximum_by_device[device_id]
            intensity = item["avg_rms"] / maximum if maximum > 1e-9 else 0.0
            alpha = 0.08 + intensity * 0.40
            cells.append(
                f'<td class="heat" style="background:rgba(37,99,235,{alpha:.2f})">'
                f'<b>{item["avg_rms"]:.1f}</b><br><span>{item["active_ratio"] * 100.0:.0f}% 激活</span></td>'
            )
        heatmap_rows.append(
            f'<tr><td><b>{html.escape(action["action_name"])}</b><br>'
            f'<span class="muted">{html.escape(action["action_id"])}</span></td>{"".join(cells)}</tr>'
        )
    heatmap_header = "".join(
        f'<th>{html.escape(device["placement"])}</th>' for device in devices)

    pair_section = ""
    if analysis.get("pairs"):
        pair_rows = []
        for action in analysis["actions"]:
            for pair in action["pairs"]:
                if not pair["aligned_points"]:
                    continue
                lag = pair["onset_lag_seconds"]
                lag_text = "—" if lag is None else f"{lag:+.2f} 秒"
                pair_rows.append(
                    f'<tr><td>{html.escape(action["action_name"])}</td>'
                    f'<td>{html.escape(pair["left"])} ↔ {html.escape(pair["right"])}</td>'
                    f'<td>{pair["coactivation_ratio"] * 100.0:.1f}%</td>'
                    f'<td>{pair["correlation"]:+.2f}</td>'
                    f'<td>{pair["asymmetry_percent"]:.1f}%</td>'
                    f'<td>{lag_text}</td></tr>')
        pair_section = f"""
<div class="card"><div class="section-head"><div><h2>双通道协同分析</h2>
<p class="muted">按时间戳对齐两个设备的 RMS 特征帧，观察同步激活和强度分配。</p></div><span class="badge">{len(analysis['pairs'])} 组有效配对</span></div>
<div class="grid three">
 <div class="metric"><div class="label">协同激活率</div><div class="value good">{analysis['avg_coactivation_ratio'] * 100.0:.1f}%</div><div class="microbar"><i style="width:{min(100.0, analysis['avg_coactivation_ratio'] * 100.0):.1f}%"></i></div></div>
 <div class="metric"><div class="label">RMS 包络相关</div><div class="value">{analysis['avg_correlation']:+.2f}</div><div class="muted small">越接近 +1，变化越同步</div></div>
 <div class="metric"><div class="label">强度不对称指数</div><div class="value">{analysis['avg_asymmetry_percent']:.1f}%</div><div class="muted small">0% 表示平均强度接近</div></div>
</div>
<table><tr><th>动作</th><th>部位配对</th><th>协同激活</th><th>相关系数</th><th>不对称</th><th>首次激活时差（右−左）</th></tr>{''.join(pair_rows)}</table>
<p class="caution">强度不对称会受到电极位置、皮肤阻抗和设备增益影响；只有在两侧采用一致放置与标定时，才适合进行跨部位定量比较。</p></div>"""

    return f"""
<div class="card"><div class="section-head"><div><h2>多部位肌电概览</h2>
<p class="muted">直接读取每台设备的原始记录和特征文件，指标不再由双通道总值代替。</p></div><span class="badge">{analysis['device_count']} 个采集部位</span></div>
<div class="grid">
 <div class="metric"><div class="label">采集设备</div><div class="value">{analysis['device_count']}</div></div>
 <div class="metric"><div class="label">平均主动激活</div><div class="value good">{analysis['avg_active_ratio'] * 100.0:.1f}%</div></div>
 <div class="metric"><div class="label">平均疲劳倾向</div><div class="value">{analysis['avg_fatigue_ratio'] * 100.0:.1f}%</div></div>
 <div class="metric"><div class="label">有效特征点</div><div class="value">{sum(item['feature_rows'] for item in devices)}</div></div>
</div>
<div class="legend"><span><i class="rest"></i>静息</span><span><i class="smooth"></i>平稳激活</span><span><i class="tremor"></i>不稳定</span><span><i class="fatigue"></i>疲劳倾向</span></div>
<table><tr><th>部位</th><th>RMS 包络趋势</th><th>平均 / P95</th><th>主动激活</th><th>变异系数</th><th>前后段变化</th><th>有效采样率</th></tr>{''.join(device_rows)}</table>
<p class="muted small">“前后段变化”比较每个动作前 1/3 与后 1/3 的平均 RMS；正值代表后段增强，负值代表后段减弱。变异系数用于描述发力稳定程度。</p></div>
{pair_section}
<div class="card"><h2>动作 × 部位肌电热力图</h2>
<p class="muted">每列按该部位在本次训练中的最大动作均值归一化着色，数字仍为实际 RMS，便于观察同一部位在不同动作间的参与变化。</p>
<table><tr><th>动作</th>{heatmap_header}</tr>{''.join(heatmap_rows)}</table></div>
<div class="card"><div class="note"><b>专业解读边界：</b>本节用于训练过程观察，不构成临床诊断。跨设备比较前应保持相同电极、增益、皮肤准备和放置方法；疲劳与不稳定标签应结合动作阶段、波形质量和治疗师观察复核。</div></div>
"""


def analyze_skeleton_csv(csv_path: str) -> Dict[str, float]:
    """Compute lightweight, model-independent recording quality statistics."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"骨骼数据不存在：{path}")

    frames = 0
    legacy_duration = 0.0
    valid_sum = 0
    valid_total = 0
    confidence_sum = 0.0
    confidence_total = 0
    timestamps: List[int] = []
    reuse_frames = 0
    mode_frames = 0

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        valid_columns = [name for name in (reader.fieldnames or []) if name.endswith("_valid")]
        score_columns = [name for name in (reader.fieldnames or []) if name.endswith("_score")]
        wide_x_columns = [
            name for name in (reader.fieldnames or [])
            if name.endswith("_x") and name[:2].isdigit()
        ]
        for row in reader:
            frames += 1
            try:
                legacy_duration += max(0.0, float(row.get("dt_seconds", 0) or 0))
            except ValueError:
                pass
            bbox_mode = str(row.get("bbox_mode", "") or "").strip().lower()
            if bbox_mode:
                mode_frames += 1
                if bbox_mode == "pose_reuse" or bbox_mode.startswith("track"):
                    reuse_frames += 1
            try:
                timestamp = int(row.get("timestamp_ns", 0) or 0)
                if timestamp > 0:
                    timestamps.append(timestamp)
            except ValueError:
                pass
            for column in valid_columns:
                valid_total += 1
                valid_sum += 1 if str(row.get(column, "0")).lower() in ("1", "true") else 0
            for column in score_columns:
                try:
                    confidence_sum += float(row.get(column, 0) or 0)
                    confidence_total += 1
                except ValueError:
                    pass
            if not valid_columns:
                for x_column in wide_x_columns:
                    prefix = x_column[:-2]
                    valid_total += 1
                    if all(str(row.get(f"{prefix}_{axis}", "")).strip() for axis in "xyz"):
                        valid_sum += 1

    # Older recordings wrote a fixed 0.033 into every dt_seconds field, which
    # made every report look like 30 FPS.  The timestamps reflect the actual
    # skeleton output cadence, including frames that reuse the tracked ROI or
    # cached 2D pose.  Long gaps (for example a paused session) are excluded
    # from the rate denominator but retained in the overall duration.
    positive_deltas = [
        (right - left) / 1_000_000_000
        for left, right in zip(timestamps, timestamps[1:])
        if right > left
    ]
    timestamp_duration = (
        max(0.0, (timestamps[-1] - timestamps[0]) / 1_000_000_000)
        if len(timestamps) > 1 else 0.0
    )
    if positive_deltas:
        ordered_deltas = sorted(positive_deltas)
        median_delta = ordered_deltas[len(ordered_deltas) // 2]
        active_gap_limit = max(1.0, median_delta * 5.0)
        active_deltas = [delta for delta in positive_deltas if delta <= active_gap_limit]
        active_duration = sum(active_deltas)
        estimated_fps = (
            len(active_deltas) / active_duration if active_duration > 0 else 0.0
        )
    else:
        estimated_fps = frames / legacy_duration if legacy_duration > 0 else 0.0
    duration = timestamp_duration if timestamp_duration > 0 else legacy_duration
    return {
        "frames": frames,
        "duration_seconds": duration,
        "valid_ratio": valid_sum / valid_total if valid_total else 0.0,
        "mean_confidence": confidence_sum / confidence_total if confidence_total else 0.0,
        "estimated_fps": estimated_fps,
        "roi_reuse_ratio": reuse_frames / mode_frames if mode_frames else 0.0,
    }


def generate_session_report(session_dir: str, csv_path: str) -> str:
    """Generate an always-available HTML summary and return its absolute path."""
    session = Path(session_dir).resolve()
    session.mkdir(parents=True, exist_ok=True)
    analysis_path = Path(csv_path)
    detailed = analysis_path.with_name("skeleton_3d_detailed.csv")
    if analysis_path.name == "skeleton_3d.csv" and detailed.is_file():
        analysis_path = detailed
    try:
        stats = analyze_skeleton_csv(str(analysis_path))
    except FileNotFoundError:
        stats = {
            "frames": 0,
            "duration_seconds": 0.0,
            "valid_ratio": 0.0,
            "mean_confidence": 0.0,
            "estimated_fps": 0.0,
            "roi_reuse_ratio": 0.0,
        }
    meta = _read_session_meta(session)
    course_summary = _read_course_summary(session)

    patient = html.escape(meta.get("patient_name") or "未命名训练对象")
    course = html.escape(
        meta.get("course_name") or course_summary.get("course_name") or "康复训练")
    engine_mode = "模拟模式" if meta.get("engine_mode") == "stub" else "真实引擎"
    pose_interval = max(1, int(_safe_float(meta.get("pose_interval"), 1)))
    if "enable_pose_reuse" not in meta and "enable_adaptive_roi" not in meta:
        reuse_config = "历史记录未保存该配置"
    else:
        reuse_config = (
            f"姿态复用{'开启' if meta.get('enable_pose_reuse') else '关闭'}"
            f"（间隔 {pose_interval}） / 自适应 ROI "
            f"{'开启' if meta.get('enable_adaptive_roi') else '关闭'}"
        )
    minutes, seconds = divmod(int(meta.get("elapsed_seconds") or stats["duration_seconds"]), 60)
    validity = stats["valid_ratio"] * 100
    confidence = stats["mean_confidence"] * 100
    quality_text = "良好" if validity >= 90 else "一般" if validity >= 70 else "需要检查"
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    actions = course_summary.get("actions", [])
    actions = actions if isinstance(actions, list) else []
    emg_analysis = _session_emg_analysis(actions, session)
    completed_actions = sum(
        1 for action in actions
        if isinstance(action, dict) and int(action.get("actual_reps", 0) or 0) > 0
    )
    scored_actions = [
        float(action.get("average_score", 0) or 0)
        for action in actions if isinstance(action, dict)
        and float(action.get("average_score", 0) or 0) > 0
    ]
    course_average = sum(scored_actions) / len(scored_actions) if scored_actions else 0.0
    action_rows = []
    for action in actions:
        if not isinstance(action, dict):
            continue
        name = html.escape(str(action.get("name_cn") or action.get("action_id") or "动作"))
        action_id = html.escape(str(action.get("action_id") or ""))
        actual = int(action.get("actual_reps", 0) or 0)
        target = int(action.get("target_reps", 0) or 0)
        average = float(action.get("average_score", 0) or 0)
        raw_report_path = str(action.get("report_path") or "").strip()
        report_link = "—"
        if raw_report_path:
            report_path = Path(raw_report_path)
            if not report_path.is_absolute():
                report_path = session / report_path
            report_link = (
                f'<a href="{html.escape(report_path.resolve().as_uri())}">查看动作报告</a>')
        action_rows.append(
            f"<tr><td>{name}<br><span class=\"muted\">{action_id}</span></td>"
            f"<td>{actual} / {target or '—'}</td>"
            f"<td>{average:.1f}</td><td>{report_link}</td></tr>"
        )
    action_section = ""
    if action_rows:
        action_section = (
            '<div class="card"><h2>课程动作完成情况</h2><table>'
            '<tr><th>动作</th><th>完成次数</th><th>平均评分</th><th>详细报告</th></tr>'
            + "".join(action_rows) + "</table></div>"
        )

    emg_section = _build_emg_section(emg_analysis)

    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="stroke-report-version" content="{REPORT_SCHEMA_VERSION}"><style>
body{{font-family:'Segoe UI','Microsoft YaHei',sans-serif;background:#F4F7FB;color:#344054;margin:0;padding:34px;}}
.wrap{{max-width:980px;margin:auto;}} .eyebrow{{color:#2563EB;font-weight:700;font-size:12px;letter-spacing:1px;}}
h1{{color:#172033;margin:8px 0 4px;font-size:30px;}} .muted{{color:#667085;}}
.card{{background:#fff;border:1px solid #E4EAF2;border-radius:16px;padding:24px;margin-top:18px;}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:18px;}}
.grid.three{{grid-template-columns:repeat(3,1fr);}}
.metric{{background:#F8FAFD;border-radius:12px;padding:18px;}} .label{{color:#667085;font-size:12px;}}
.value{{color:#172033;font-size:24px;font-weight:700;margin-top:6px;}} .good{{color:#059669;}}
.bar{{height:9px;background:#E9EEF5;border-radius:6px;overflow:hidden;margin-top:10px;}}
.fill{{height:100%;background:#2563EB;border-radius:6px;}} table{{width:100%;border-collapse:collapse;}}
th,td{{padding:10px;text-align:left;border-bottom:1px solid #EEF2F6;}} th{{color:#475467;}} td:first-child{{color:#667085;}}
a{{color:#2563EB;text-decoration:none;font-weight:600;}}
img{{max-width:100%;height:auto;}}
.note{{background:#EAF2FF;color:#1D4ED8;border-radius:10px;padding:14px 16px;line-height:1.7;}}
.section-head{{display:flex;align-items:flex-start;justify-content:space-between;gap:18px;}}
.section-head h2{{margin-top:0;}} .badge{{background:#EAF2FF;color:#1D4ED8;border-radius:999px;padding:6px 12px;font-size:12px;font-weight:700;white-space:nowrap;}}
.spark{{display:block;width:220px;max-width:100%;height:56px;}}
.statebar{{display:flex;width:150px;max-width:100%;height:8px;border-radius:999px;overflow:hidden;background:#E5E7EB;margin-top:7px;}}
.statebar i{{display:block;height:100%;}} .rest{{background:#D0D5DD;}} .smooth{{background:#2563EB;}} .tremor{{background:#F59E0B;}} .fatigue{{background:#E11D48;}}
.legend{{display:flex;gap:16px;flex-wrap:wrap;margin:14px 0;color:#667085;font-size:12px;}}
.legend i{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;}}
.microbar{{height:7px;background:#E4EAF2;border-radius:99px;overflow:hidden;margin-top:10px;}} .microbar i{{display:block;height:100%;background:#10B981;}}
.small{{font-size:12px;}} .heat{{text-align:center;min-width:105px;}} .heat span{{font-size:11px;color:#475467;}} .heat.empty{{background:#F8FAFC;color:#98A2B3;}}
.caution{{background:#FFF7ED;border-left:4px solid #F97316;color:#9A3412;padding:12px 14px;line-height:1.65;margin-top:16px;}}
@media(max-width:760px){{.grid,.grid.three{{grid-template-columns:repeat(2,1fr);}} .section-head{{display:block;}} table{{font-size:12px;}}}}
</style></head><body><div class="wrap">
<div class="eyebrow">训练总结</div><h1>{course}</h1>
<div class="muted">{patient} · {html.escape(generated_at)}</div>
<div class="grid">
 <div class="metric"><div class="label">训练时长</div><div class="value">{minutes:02d}:{seconds:02d}</div></div>
 <div class="metric"><div class="label">骨骼帧数</div><div class="value">{stats['frames']}</div></div>
 <div class="metric"><div class="label">有效关节比例</div><div class="value good">{validity:.1f}%</div></div>
 <div class="metric"><div class="label">数据质量</div><div class="value">{quality_text}</div></div>
</div>
<div class="card"><h2>采集质量</h2><p class="muted">该部分描述骨骼数据完整度，不代表临床诊断或最终康复评分。</p>
<div>有效关节比例 <b>{validity:.1f}%</b><div class="bar"><div class="fill" style="width:{min(100, validity):.1f}%"></div></div></div>
<div style="margin-top:18px">平均关节置信度 <b>{confidence:.1f}%</b><div class="bar"><div class="fill" style="width:{min(100, confidence):.1f}%"></div></div></div></div>
<div class="card"><h2>会话信息</h2><table>
<tr><td>训练对象</td><td>{patient}</td></tr><tr><td>训练课程</td><td>{course}</td></tr>
<tr><td>运行模式</td><td>{engine_mode}</td></tr><tr><td>有效骨骼输出帧率</td><td>{stats['estimated_fps']:.1f} 帧/秒</td></tr>
<tr><td>ROI / 姿态复用配置</td><td>{reuse_config}</td></tr>
<tr><td>ROI / 姿态复用输出占比</td><td>{stats['roi_reuse_ratio'] * 100.0:.1f}%</td></tr>
<tr><td>是否完整结束</td><td>{'是' if meta.get('finished') else '否'}</td></tr></table>
<p class="muted small">帧率按骨骼输出时间戳计算并排除训练暂停造成的长间隔；ROI/姿态复用帧属于有效输出并计入统计，因此该值不等同于 YOLO 检测调用频率。</p></div>
{action_section}
{emg_section}
<div class="card"><h2>课程汇总</h2><table>
<tr><td>已产生数据的动作</td><td>{completed_actions} / {len(actions)}</td></tr>
<tr><td>已评分动作平均分</td><td>{course_average:.1f}</td></tr></table></div>
<div class="card"><div class="note">建议结合实时五维动作评分和治疗师观察共同评估训练效果。若有效关节比例偏低，请检查站位、遮挡和相机距离后重新训练。</div></div>
</div></body></html>"""

    output = session / "session_report.html"
    temporary = output.with_suffix(".html.tmp")
    temporary.write_text(document, encoding="utf-8")
    temporary.replace(output)
    return str(output)
