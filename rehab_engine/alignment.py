"""RGB-D software registration owned by the Python pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import yaml
except ImportError:
    yaml = None


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 0
    height: int = 0

    @property
    def valid(self) -> bool:
        return self.fx > 0 and self.fy > 0


@dataclass(frozen=True)
class RegistrationCalibration:
    depth: CameraIntrinsics
    rgb: CameraIntrinsics
    rotation: np.ndarray
    translation_m: np.ndarray
    source_path: str = ""

    @property
    def valid(self) -> bool:
        return (
            self.depth.valid
            and self.rgb.valid
            and self.rotation.shape == (3, 3)
            and self.translation_m.shape == (3,)
            and np.isfinite(self.rotation).all()
            and np.isfinite(self.translation_m).all()
        )


def _intrinsics(values: dict) -> CameraIntrinsics:
    return CameraIntrinsics(
        float(values.get("fx", 0)),
        float(values.get("fy", 0)),
        float(values.get("cx", 0)),
        float(values.get("cy", 0)),
        int(values.get("width", 0)),
        int(values.get("height", 0)),
    )


def calibration_from_dict(data: dict, source_path: str = "") -> RegistrationCalibration:
    extrinsics = data.get("depth_to_rgb_extrinsics", {})
    rotation_values = extrinsics.get("R", extrinsics.get("r", []))
    translation_values = extrinsics.get("T", extrinsics.get("t", []))
    rotation = np.asarray(rotation_values, dtype=np.float64)
    translation = np.asarray(translation_values, dtype=np.float64)
    if rotation.size == 9:
        rotation = rotation.reshape(3, 3)
    if translation.size == 3:
        translation = translation.reshape(3)
    unit = str(extrinsics.get("translation_unit", "auto")).lower()
    if translation.size == 3:
        if unit in ("mm", "millimeter", "millimeters"):
            translation = translation * 0.001
        elif unit == "auto" and float(np.max(np.abs(translation))) > 1.0:
            # Camera baselines are normally centimetres; values such as 26.47
            # in the shipped calibration are millimetres, not metres.
            translation = translation * 0.001
    return RegistrationCalibration(
        _intrinsics(data.get("depth_intrinsics", {})),
        _intrinsics(data.get("rgb_intrinsics", {})),
        rotation,
        translation,
        source_path,
    )


def load_calibration(path: str) -> Optional[RegistrationCalibration]:
    calibration_path = Path(path)
    if yaml is None or not calibration_path.is_file():
        return None
    try:
        text = calibration_path.read_text(encoding="utf-8")
        if text.startswith("%YAML:1.0"):
            text = "\n".join(text.splitlines()[1:])
        data = yaml.safe_load(text) or {}
        calibration = calibration_from_dict(data, str(calibration_path.resolve()))
        return calibration if calibration.valid else None
    except (OSError, ValueError, TypeError):
        return None


class SoftwareRegistrationAligner:
    """Project valid depth pixels into the RGB camera with a nearest z-buffer."""

    def __init__(self, calibration: Optional[RegistrationCalibration]):
        self.calibration = calibration
        self._ray_shape: Tuple[int, int] = (0, 0)
        self._ray_x = np.empty(0, dtype=np.float32)
        self._ray_y = np.empty(0, dtype=np.float32)
        self._realtime_maps = {}
        if self.valid:
            self._rotation = np.asarray(calibration.rotation, dtype=np.float32)
            self._translation = np.asarray(calibration.translation_m, dtype=np.float32)
        else:
            self._rotation = np.eye(3, dtype=np.float32)
            self._translation = np.zeros(3, dtype=np.float32)

    @property
    def valid(self) -> bool:
        return bool(self.calibration and self.calibration.valid)

    def align(
        self,
        depth_image: np.ndarray,
        rgb_size: Tuple[int, int],
        depth_unit_to_meter: float = 0.001,
    ) -> np.ndarray:
        rgb_width, rgb_height = map(int, rgb_size)
        if depth_image is None or depth_image.size == 0 or rgb_width <= 0 or rgb_height <= 0:
            return np.empty((0, 0), dtype=np.uint16)
        depth = np.asarray(depth_image, dtype=np.uint16)
        if not self.valid:
            return cv2.resize(depth, (rgb_width, rgb_height), interpolation=cv2.INTER_NEAREST)
        calibration = self.calibration
        self._ensure_depth_rays(depth.shape)
        flat_indices = np.flatnonzero(depth)
        if flat_indices.size == 0:
            return np.zeros((rgb_height, rgb_width), dtype=np.uint16)
        raw_depth = depth.reshape(-1)[flat_indices]
        z = raw_depth.astype(np.float32) * np.float32(
            depth_unit_to_meter if depth_unit_to_meter > 0 else 0.001
        )
        x = self._ray_x[flat_indices] * z
        y = self._ray_y[flat_indices] * z
        rotation = self._rotation
        translation = self._translation
        rgb_x = (
            rotation[0, 0] * x + rotation[0, 1] * y
            + rotation[0, 2] * z + translation[0]
        )
        rgb_y = (
            rotation[1, 0] * x + rotation[1, 1] * y
            + rotation[1, 2] * z + translation[1]
        )
        rgb_z = (
            rotation[2, 0] * x + rotation[2, 1] * y
            + rotation[2, 2] * z + translation[2]
        )
        positive = rgb_z > 0
        if not np.any(positive):
            return cv2.resize(depth, (rgb_width, rgb_height), interpolation=cv2.INTER_NEAREST)
        rgb_x = rgb_x[positive]
        rgb_y = rgb_y[positive]
        rgb_z = rgb_z[positive]
        raw_depth = raw_depth[positive]
        u = np.rint(
            rgb_x * np.float32(calibration.rgb.fx) / rgb_z
            + np.float32(calibration.rgb.cx)
        ).astype(np.int32)
        v = np.rint(
            rgb_y * np.float32(calibration.rgb.fy) / rgb_z
            + np.float32(calibration.rgb.cy)
        ).astype(np.int32)
        inside = (u >= 0) & (u < rgb_width) & (v >= 0) & (v < rgb_height)
        if not np.any(inside):
            return cv2.resize(depth, (rgb_width, rgb_height), interpolation=cv2.INTER_NEAREST)
        u, v = u[inside], v[inside]
        z_rgb = rgb_z[inside]
        raw_depth = raw_depth[inside]
        flat_index = v * rgb_width + u
        # A direct z-buffer avoids sorting every valid 640x480 depth pixel.
        # ``minimum.at`` is implemented in NumPy's native loop and preserves
        # the same nearest-point behaviour as the previous argsort/unique path.
        nearest_z = np.full(rgb_width * rgb_height, np.inf, dtype=np.float32)
        np.minimum.at(nearest_z, flat_index, z_rgb)
        selected = z_rgb <= nearest_z[flat_index] + np.float32(1.0e-6)
        aligned = np.zeros(rgb_width * rgb_height, dtype=np.uint16)
        aligned[flat_index[selected]] = raw_depth[selected]
        return aligned.reshape(rgb_height, rgb_width)

    def align_realtime(
        self,
        depth_image: np.ndarray,
        rgb_size: Tuple[int, int],
        depth_unit_to_meter: float = 0.001,
    ) -> np.ndarray:
        """Fast calibrated inverse remap for the real-time skeleton path.

        Translation makes registration mildly depth-dependent.  A foreground
        depth estimate selects a 250 mm calibration bin; the corresponding
        inverse map is cached and OpenCV applies it in one native remap call.
        The exact per-pixel z-buffer implementation remains available through
        :meth:`align` for offline/debug use.
        """
        rgb_width, rgb_height = map(int, rgb_size)
        if depth_image is None or depth_image.size == 0:
            return np.empty((0, 0), dtype=np.uint16)
        depth = np.asarray(depth_image, dtype=np.uint16)
        if not self.valid:
            return cv2.resize(depth, (rgb_width, rgb_height), interpolation=cv2.INTER_NEAREST)

        height, width = depth.shape
        central = depth[
            height // 5:height * 4 // 5:8,
            width // 5:width * 4 // 5:8,
        ]
        valid = central[central > 0]
        if valid.size:
            reference_raw = float(np.percentile(valid, 35.0))
        else:
            reference_raw = 2000.0
        unit = depth_unit_to_meter if depth_unit_to_meter > 0 else 0.001
        reference_mm = reference_raw * unit * 1000.0
        depth_bin_mm = int(np.clip(round(reference_mm / 250.0) * 250, 500, 5000))
        key = (height, width, rgb_height, rgb_width, depth_bin_mm)
        maps = self._realtime_maps.get(key)
        if maps is None:
            maps = self._build_inverse_map(
                (height, width), (rgb_height, rgb_width), depth_bin_mm / 1000.0)
            if len(self._realtime_maps) >= 12:
                self._realtime_maps.pop(next(iter(self._realtime_maps)))
            self._realtime_maps[key] = maps
        return cv2.remap(
            depth,
            maps[0],
            maps[1],
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    def _build_inverse_map(
        self,
        depth_shape: Tuple[int, int],
        rgb_shape: Tuple[int, int],
        reference_depth_m: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        calibration = self.calibration
        rgb_height, rgb_width = rgb_shape
        ys, xs = np.indices((rgb_height, rgb_width), dtype=np.float32)
        z = np.float32(reference_depth_m)
        rgb_x = (xs - np.float32(calibration.rgb.cx)) * z / np.float32(calibration.rgb.fx)
        rgb_y = (ys - np.float32(calibration.rgb.cy)) * z / np.float32(calibration.rgb.fy)
        shifted_x = rgb_x - self._translation[0]
        shifted_y = rgb_y - self._translation[1]
        shifted_z = np.full_like(rgb_x, z - self._translation[2])
        inverse = self._rotation.T
        depth_x = (
            inverse[0, 0] * shifted_x + inverse[0, 1] * shifted_y
            + inverse[0, 2] * shifted_z
        )
        depth_y = (
            inverse[1, 0] * shifted_x + inverse[1, 1] * shifted_y
            + inverse[1, 2] * shifted_z
        )
        depth_z = (
            inverse[2, 0] * shifted_x + inverse[2, 1] * shifted_y
            + inverse[2, 2] * shifted_z
        )
        safe_z = np.where(np.abs(depth_z) > 1.0e-6, depth_z, np.float32(1.0))
        map_x = (
            depth_x * np.float32(calibration.depth.fx) / safe_z
            + np.float32(calibration.depth.cx)
        ).astype(np.float32)
        map_y = (
            depth_y * np.float32(calibration.depth.fy) / safe_z
            + np.float32(calibration.depth.cy)
        ).astype(np.float32)
        invalid = depth_z <= 0
        map_x[invalid] = -1.0
        map_y[invalid] = -1.0
        return map_x, map_y

    def _ensure_depth_rays(self, shape: Tuple[int, int]) -> None:
        height, width = map(int, shape)
        if self._ray_shape == (height, width):
            return
        calibration = self.calibration
        ys, xs = np.indices((height, width), dtype=np.float32)
        self._ray_x = (
            (xs.reshape(-1) - np.float32(calibration.depth.cx))
            / np.float32(calibration.depth.fx)
        )
        self._ray_y = (
            (ys.reshape(-1) - np.float32(calibration.depth.cy))
            / np.float32(calibration.depth.fy)
        )
        self._ray_shape = (height, width)


__all__ = [
    "CameraIntrinsics",
    "RegistrationCalibration",
    "SoftwareRegistrationAligner",
    "calibration_from_dict",
    "load_calibration",
]
