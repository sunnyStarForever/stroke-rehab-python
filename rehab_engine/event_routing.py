"""Compatibility routing for the legacy ``(level, message)`` log callback."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, Optional


_CODE = re.compile(r"\bcode=([A-Za-z0-9_.:-]+)")

# WARN is also used for recoverable fallbacks and performance hints.  Showing
# every one of those messages as a floating notification makes the training UI
# noisy, while the complete event stream is already retained in the log dialog.
# Only warnings that can mean lost data, interrupted hardware or unavailable
# storage are promoted to a user notification.
_SEVERE_WARNING_CODES = {
    "DEVICE_DISCONNECTED",
    "CAMERA_DISCONNECTED",
    "EMG_DISCONNECTED",
    "RECORDING_OPEN_FAILED",
    "RECORDING_WRITE_FAILED",
    "STORAGE_FULL",
    "DATA_LOSS",
}
_SEVERE_WARNING_TERMS = (
    "data loss", "disk full", "no space left", "write failed",
    "recording failed", "device disconnected", "camera disconnected",
    "emg device disconnected", "数据丢失", "存储空间不足", "磁盘已满",
    "写入失败", "录制失败", "设备断开", "相机断开", "肌电断开",
)

# INFO contains a large amount of implementation detail, so only milestones
# that confirm a user-requested operation are shown as success notifications.
# Everything else remains available in the log dialog.
_SUCCESS_INFO_TERMS = (
    "native rgb/depth drivers started",
    "pipeline: started",
    "emg-only debug started",
    "emg real bluez pipeline started",
    "emg real serial pipeline started",
    "emg ble streaming started",
    "emg ble ch579 streaming started",
    "recording started:",
    "recording stopped:",
    "台肌电设备已连接",
)


def event_category(level: str, message: str) -> str:
    text = message.strip()
    if level.upper() == "PERF" or text.startswith("[PERF]"):
        return "performance"
    lowered = text.lower()
    if "record" in lowered or "录制" in text:
        return "recording"
    if "camera" in lowered or "device" in lowered or "采集" in text or "设备" in text:
        return "device"
    return "application"


def event_code(level: str, message: str) -> str:
    match = _CODE.search(message)
    if match:
        return match.group(1)
    normalized = re.sub(r"\d+(?:\.\d+)?", "#", message.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return f"{event_category(level, message)}:{normalized[:96]}"


def is_success_event(level: str, message: str) -> bool:
    """Return whether an INFO record is a useful user-facing milestone."""
    if level.upper() != "INFO" or event_category(level, message) == "performance":
        return False
    lowered = message.strip().lower()
    connection_count = re.search(r"(\d+)\s*/\s*(\d+)\s*台肌电设备已连接", lowered)
    if connection_count and connection_count.group(1) != connection_count.group(2):
        return False
    return any(term in lowered for term in _SUCCESS_INFO_TERMS)


@dataclass
class UserNotificationGate:
    cooldown_seconds: float = 30.0
    _last_shown: Dict[str, float] = field(default_factory=dict)

    def should_notify(
        self, level: str, message: str, now: Optional[float] = None
    ) -> bool:
        if event_category(level, message) == "performance":
            return False
        normalized_level = level.upper()
        if normalized_level == "INFO":
            if not is_success_event(level, message):
                return False
        elif normalized_level not in ("WARN", "ERROR"):
            return False
        if normalized_level == "WARN":
            match = _CODE.search(message)
            explicit_code = match.group(1).upper() if match else ""
            lowered = message.lower()
            if (
                explicit_code not in _SEVERE_WARNING_CODES
                and not any(term in lowered for term in _SEVERE_WARNING_TERMS)
            ):
                return False
        timestamp = time.monotonic() if now is None else float(now)
        code = event_code(level, message)
        previous = self._last_shown.get(code)
        if previous is not None and timestamp - previous < self.cooldown_seconds:
            return False
        self._last_shown[code] = timestamp
        return True

    def recover(self, level: str, message: str) -> None:
        self._last_shown.pop(event_code(level, message), None)
