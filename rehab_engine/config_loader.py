"""
Load PipelineConfig from YAML/JSON files and environment variables.
Replaces the config-loading logic scattered across core/common/Config.h
and the SensorPipeline constructor.
"""

import json
import os
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Optional

try:
    import yaml as _yaml
except ImportError:
    _yaml = None

from ._stub import (
    DebugConfig,
    DepthSamplerConfig,
    DeviceConfig,
    EmgConfig, EmgDeviceConfig,
    PipelineConfig,
    PoseConfig,
    SkeletonFilterConfig,
    SyncConfig,
    VoiceConfig,
    logger,
)


def _find_project_root() -> Path:
    """Locate the stroke-rehab project root."""
    # Try environment variable first
    root = os.environ.get("STROKE_REHAB_ROOT")
    if root:
        return Path(root)
    # Walk up from this file (rehab_engine/config_loader.py → python_version/ → stroke-rehab/)
    p = Path(__file__).resolve().parent  # rehab_engine/
    for _ in range(5):
        # Check if this directory contains python_version/ AND configs/
        if (p / "python_version").is_dir() and (p / "configs").is_dir():
            return p
        # Also check if configs/ exists directly (for alternate layouts)
        if (p / "configs").is_dir():
            return p
        if (p / "configs" / "device.yaml").exists():
            return p
        p = p.parent
    return Path.cwd()


def _deep_update(base: dict, overlay: dict) -> dict:
    """Recursively merge overlay into base."""
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _load_yaml(path: Path) -> dict:
    """Load a YAML file, falling back to basic parsing if yaml not installed."""
    text = path.read_text(encoding="utf-8")
    if _yaml is not None:
        try:
            return _yaml.safe_load(text) or {}
        except Exception:
            pass
    # Fallback: very basic YAML-ish parser for simple key:value files
    result: dict = {}
    stack = [(-1, result)]
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("%"):
            continue
        if ":" not in stripped:
            continue
        indent = len(line) - len(line.lstrip())
        key, _, raw_value = stripped.partition(":")
        key = key.strip()
        raw_value = raw_value.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if raw_value == "":
            # nested dict
            sub = {}
            parent[key] = sub
            stack.append((indent, sub))
        else:
            value = raw_value.strip('"').strip("'")
            # typed conversion
            if value.lower() in ("true", "yes"):
                val = True
            elif value.lower() in ("false", "no"):
                val = False
            elif value.lower() in ("null", "none", "~"):
                val = None
            elif value.replace(".", "", 1).replace("-", "", 1).isdigit():
                val = float(value) if "." in value else int(value)
            else:
                val = value
            parent[key] = val
    return result


def load_pipeline_config(
    project_root: Optional[Path] = None,
    device_yaml: str = "configs/device.yaml",
    emg_yaml: str = "configs/emg.yaml",
) -> PipelineConfig:
    """
    Load pipeline configuration from config files and environment.

    Priority: env vars > YAML files > defaults in PipelineConfig.
    """
    root = project_root or _find_project_root()
    config = PipelineConfig()

    # --- Load device.yaml ---
    device_path = root / device_yaml
    if device_path.exists():
        ydata = _load_yaml(device_path)

        # Map YAML keys to DeviceConfig fields
        if "depth_capture" in ydata:
            dc = ydata["depth_capture"]
            config.device.openni_device_uri = dc.get("device_uri", config.device.openni_device_uri)
            config.device.enable_hardware_d2c = dc.get(
                "enable_hardware_d2c", config.device.enable_hardware_d2c)
            config.device.enable_openni_color_stream_for_debug = dc.get(
                "enable_openni_color_stream_for_debug",
                config.device.enable_openni_color_stream_for_debug,
            )
            config.device.enable_openni_depth_color_sync = dc.get("enable_depth_color_sync", False)
            config.device.depth_width = dc.get("width", config.device.depth_width)
            config.device.depth_height = dc.get("height", config.device.depth_height)
            config.device.depth_fps = dc.get("fps", config.device.depth_fps)

        if "depth_sampler" in ydata:
            ds = ydata["depth_sampler"]
            for k, v in ds.items():
                if hasattr(config.depth_sampler, k):
                    setattr(config.depth_sampler, k, v)

        if "pose" in ydata:
            pose = ydata["pose"]
            for k, v in pose.items():
                if hasattr(config.pose, k):
                    setattr(config.pose, k, v)

        if "skeleton_filter" in ydata:
            sf = ydata["skeleton_filter"]
            for k, v in sf.items():
                if hasattr(config.skeleton_filter, k):
                    setattr(config.skeleton_filter, k, v)

        if "debug" in ydata:
            dbg = ydata["debug"]
            for k, v in dbg.items():
                if hasattr(config.debug, k):
                    setattr(config.debug, k, v)

        if "voice" in ydata:
            voice = ydata["voice"]
            for k, v in voice.items():
                if hasattr(config.voice, k):
                    setattr(config.voice, k, v)

        if "performance" in ydata:
            perf = ydata["performance"]
            for key, value in perf.items():
                if hasattr(config.device, key):
                    setattr(config.device, key, value)

        if "recording" in ydata:
            recording = ydata["recording"]
            for key, value in recording.items():
                if hasattr(config, key):
                    setattr(config, key, value)

    # --- Load emg.yaml ---
    emg_path = root / emg_yaml
    if emg_path.exists():
        edata = _load_yaml(emg_path)
        for k, v in edata.items():
            if hasattr(config.emg, k):
                setattr(config.emg, k, v)

    # --- Load local user preferences written by the settings page ---
    user_path = _user_config_path()
    user_data = {}
    if user_path.exists():
        try:
            user_data = json.loads(user_path.read_text(encoding="utf-8"))
            _apply_config_dict(config, user_data)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warn(f"Unable to load user config {user_path}: {exc}")

    # The pre-filter release persisted 15/800 as defaults. Once Linux-side
    # conditioning is introduced those values no longer represent the same
    # signal domain, so migrate only that exact legacy-default combination.
    # Explicitly configured non-default thresholds remain untouched.
    user_emg = user_data.get("emg", {}) if isinstance(user_data, dict) else {}
    if (
        isinstance(user_emg, dict)
        and "signal_filter_enabled" not in user_emg
        and float(getattr(config.emg, "noise_threshold", 15.0)) == 15.0
        and float(getattr(config.emg, "active_threshold", 800.0)) == 800.0
    ):
        config.emg.noise_threshold = 12.0
        config.emg.active_threshold = 600.0

    # --- Environment variable overrides ---
    _env_override(config)

    profile = str(getattr(config.emg, "ble_device_profile", "esp32_emg")).strip().lower()
    profile = {
        "esp32": "esp32_emg",
        "legacy": "esp32_emg",
        "ch579": "ch579_ads1292",
        "ch579_emg": "ch579_ads1292",
    }.get(profile, profile or "esp32_emg")
    if profile not in ("esp32_emg", "ch579_ads1292"):
        raise ValueError(f"unsupported EMG BLE device profile: {profile!r}")
    config.emg.ble_device_profile = profile
    config.emg.sample_rate_hz = max(1, min(5000, int(config.emg.sample_rate_hz)))
    config.emg.ch579_emg_shift_bits = max(
        0, min(23, int(getattr(config.emg, "ch579_emg_shift_bits", 8)))
    )
    config.emg.signal_filter_enabled = bool(
        getattr(config.emg, "signal_filter_enabled", True)
    )
    config.emg.waveform_show_filtered = bool(
        getattr(config.emg, "waveform_show_filtered", True)
    )
    config.emg.filter_highpass_hz = max(
        0.0, min(100.0, float(getattr(config.emg, "filter_highpass_hz", 10.0)))
    )
    config.emg.filter_notch_hz = max(
        0.0, min(100.0, float(getattr(config.emg, "filter_notch_hz", 50.0)))
    )
    config.emg.filter_notch_q = max(
        0.1, min(100.0, float(getattr(config.emg, "filter_notch_q", 30.0)))
    )
    config.emg.noise_threshold = max(
        0.0, min(32767.0, float(getattr(config.emg, "noise_threshold", 12.0)))
    )
    config.emg.active_threshold = max(
        config.emg.noise_threshold,
        min(32767.0, float(getattr(config.emg, "active_threshold", 600.0))),
    )
    config.emg.plot_window_seconds = max(
        1, min(120, int(getattr(config.emg, "plot_window_seconds", 20)))
    )
    config.emg.plot_max_points = max(
        200, min(4000, int(getattr(config.emg, "plot_max_points", 1200)))
    )
    config.emg.ui_snapshot_hz = max(
        1.0, min(10.0, float(getattr(config.emg, "ui_snapshot_hz", 4.0)))
    )
    config.emg.worker_cpu = int(getattr(config.emg, "worker_cpu", 0))
    if config.emg.worker_cpu != 0:
        raise ValueError("EMG BlueZ worker must use CPU0 on this board")
    config.emg.ble_multi_connect_delay_ms = max(
        0,
        min(
            3000,
            int(getattr(config.emg, "ble_multi_connect_delay_ms", 800)),
        ),
    )
    config.emg.ble_target_scan_seconds = max(
        1,
        min(
            20,
            int(getattr(config.emg, "ble_target_scan_seconds", 8)),
        ),
    )
    config.emg.ble_gatt_settle_ms = max(
        0,
        min(
            5000,
            int(getattr(config.emg, "ble_gatt_settle_ms", 1000)),
        ),
    )
    config.emg.device_count = max(
        1, min(4, int(getattr(config.emg, "device_count", 1)))
    )
    legacy_ble_address = str(getattr(config.emg, "ble_address", "")).strip()
    raw_devices = list(getattr(config.emg, "devices", []) or [])
    devices = []
    for index, raw in enumerate(raw_devices[:4]):
        if isinstance(raw, EmgDeviceConfig):
            device = raw
        elif isinstance(raw, dict):
            device = EmgDeviceConfig(
                device_id=str(raw.get("device_id", f"emg_{index + 1}")),
                placement=str(raw.get("placement", f"部位 {index + 1}")),
                ble_address=str(raw.get("ble_address", "")),
                enabled=bool(raw.get("enabled", True)),
            )
        else:
            continue
        device.device_id = device.device_id.strip() or f"emg_{index + 1}"
        device.placement = device.placement.strip() or f"部位 {index + 1}"
        device.ble_address = device.ble_address.strip()
        devices.append(device)
    if not devices:
        devices.append(
            EmgDeviceConfig(
                device_id="emg_1",
                placement="部位 1",
                ble_address=legacy_ble_address,
            )
        )
    elif not devices[0].ble_address and legacy_ble_address:
        devices[0].ble_address = legacy_ble_address
    while len(devices) < config.emg.device_count:
        index = len(devices)
        devices.append(EmgDeviceConfig(
            device_id=f"emg_{index + 1}", placement=f"部位 {index + 1}"
        ))
    config.emg.devices = devices[:config.emg.device_count]
    # Keep older code and deployment scripts working with the first slot.
    config.emg.ble_address = config.emg.devices[0].ble_address
    if profile == "ch579_ads1292" and str(config.emg.capture_backend).lower() == "bluez":
        config.emg.channel_count = 1

    # The production NCNN artifact has a fixed graph shape and was benchmarked
    # only with two threads on the two FTC664 cores.  Old settings files may
    # contain detector_input_size=320, so these are deployment invariants rather
    # than user preferences.
    if str(getattr(config.pose, "detector_backend", "ncnn")).lower() == "ncnn":
        config.pose.detector_input_size = 256
        config.pose.detector_ncnn_threads = 2
        config.pose.inference_cpu_affinity = (2, 3)
        config.pose.strict_inference_affinity = True

    pose_backend = str(getattr(config.pose, "pose_backend", "ncnn")).strip().lower()
    if pose_backend not in ("ncnn", "ort"):
        raise ValueError(
            f"unsupported pose_backend={pose_backend!r}; expected ncnn or ort"
        )
    config.pose.pose_backend = pose_backend
    if pose_backend == "ncnn":
        if int(getattr(config.pose, "pose_ncnn_threads", 2)) != 2:
            raise ValueError("RTMPose NCNN requires pose_ncnn_threads=2")
        config.pose.pose_ncnn_threads = 2
        config.pose.inference_cpu_affinity = (2, 3)
        config.pose.strict_inference_affinity = True

    # Older settings files persisted max_pair_queue=2.  That value overrides
    # device.yaml and is too small for a six-frame depth-reuse cadence.  Keep a
    # small burst margin even though 2D inference now runs on its own worker.
    config.pose.pose_interval = max(1, int(config.pose.pose_interval))
    config.pose.max_pair_queue = max(
        config.pose.pose_interval + 2,
        int(config.pose.max_pair_queue),
    )

    return config


def _user_config_path() -> Path:
    override = os.environ.get("STROKE_USER_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parent.parent / "config.user.json"


def _apply_config_dict(target, values: dict) -> None:
    """Recursively apply known JSON keys to the config dataclasses."""
    for key, value in values.items():
        if not hasattr(target, key):
            continue
        current = getattr(target, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply_config_dict(current, value)
        else:
            setattr(target, key, value)


def save_pipeline_config(config: PipelineConfig, path: Optional[Path] = None) -> Path:
    """Persist user-editable preferences without modifying shipped YAML files."""
    output = path or _user_config_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(output)
    return output


def _env_override(config: PipelineConfig) -> None:
    """Apply STROKE_* environment variable overrides."""
    if os.environ.get("STROKE_EMG_ENABLED"):
        config.emg.enabled = os.environ["STROKE_EMG_ENABLED"] in ("1", "true", "True")
    if os.environ.get("STROKE_EMG_CAPTURE_BACKEND"):
        config.emg.capture_backend = os.environ["STROKE_EMG_CAPTURE_BACKEND"]
    if os.environ.get("STROKE_EMG_SERIAL_DEVICE"):
        config.emg.serial_device = os.environ["STROKE_EMG_SERIAL_DEVICE"]
    if os.environ.get("STROKE_EMG_BLE_ADDRESS"):
        config.emg.ble_address = os.environ["STROKE_EMG_BLE_ADDRESS"]
        devices = list(getattr(config.emg, "devices", []) or [])
        if devices:
            if isinstance(devices[0], dict):
                devices[0]["ble_address"] = config.emg.ble_address
            else:
                devices[0].ble_address = config.emg.ble_address
    if os.environ.get("STROKE_EMG_BLE_PROFILE"):
        config.emg.ble_device_profile = os.environ["STROKE_EMG_BLE_PROFILE"]
    if os.environ.get("STROKE_EMG_BLE_IMU"):
        config.emg.ble_imu_enabled = os.environ["STROKE_EMG_BLE_IMU"] in (
            "1", "true", "True"
        )
    if os.environ.get("STROKE_EMG_LOCAL_FALLBACK"):
        config.emg.local_feature_fallback = os.environ[
            "STROKE_EMG_LOCAL_FALLBACK"
        ] in ("1", "true", "True")
    if os.environ.get("STROKE_EMG_PLOT_WINDOW_SECONDS"):
        config.emg.plot_window_seconds = max(
            1,
            min(
                120,
                int(os.environ["STROKE_EMG_PLOT_WINDOW_SECONDS"]),
            ),
        )
    if os.environ.get("STROKE_EMG_STRICT_REAL"):
        config.emg.strict_real_mode = os.environ["STROKE_EMG_STRICT_REAL"] in (
            "1", "true", "True"
        )
    if os.environ.get("STROKE_EMG_RPMSG_CTRL"):
        config.emg.rpmsg_ctrl_device = os.environ["STROKE_EMG_RPMSG_CTRL"]
    if os.environ.get("STROKE_EMG_RPMSG_DATA"):
        config.emg.rpmsg_data_device = os.environ["STROKE_EMG_RPMSG_DATA"]
    if os.environ.get("STROKE_EMG_ENDPOINT"):
        config.emg.rpmsg_endpoint_name = os.environ["STROKE_EMG_ENDPOINT"]

    # Camera
    if os.environ.get("STROKE_RGB_DEVICE"):
        config.device.rgb_device_path = os.environ["STROKE_RGB_DEVICE"]
    if os.environ.get("STROKE_MIRROR_RGB"):
        config.device.mirror_rgb_at_capture = os.environ["STROKE_MIRROR_RGB"] != "0"

    # Calibration
    if os.environ.get("STROKE_CALIBRATION_FILE"):
        config.calibration_file = os.environ["STROKE_CALIBRATION_FILE"]
    if os.environ.get("STROKE_INFERENCE_BACKEND"):
        config.pose.inference_backend = os.environ["STROKE_INFERENCE_BACKEND"]
    if os.environ.get("STROKE_DETECTOR_BACKEND"):
        config.pose.detector_backend = os.environ["STROKE_DETECTOR_BACKEND"]
    if os.environ.get("STROKE_NCNN_PARAM"):
        config.pose.detector_ncnn_param_path = os.environ["STROKE_NCNN_PARAM"]
    if os.environ.get("STROKE_NCNN_BIN"):
        config.pose.detector_ncnn_bin_path = os.environ["STROKE_NCNN_BIN"]
    if os.environ.get("STROKE_NCNN_LIBRARY"):
        config.pose.detector_ncnn_library_path = os.environ["STROKE_NCNN_LIBRARY"]
    if os.environ.get("STROKE_POSE_BACKEND"):
        config.pose.pose_backend = os.environ["STROKE_POSE_BACKEND"]
    if os.environ.get("STROKE_POSE_NCNN_PARAM"):
        config.pose.pose_ncnn_param_path = os.environ["STROKE_POSE_NCNN_PARAM"]
    if os.environ.get("STROKE_POSE_NCNN_BIN"):
        config.pose.pose_ncnn_bin_path = os.environ["STROKE_POSE_NCNN_BIN"]
    if os.environ.get("STROKE_POSE_NCNN_LIBRARY"):
        config.pose.pose_ncnn_library_path = os.environ["STROKE_POSE_NCNN_LIBRARY"]
    if os.environ.get("STROKE_INFERENCE_CPUS"):
        config.pose.inference_cpu_affinity = tuple(
            int(value.strip()) for value in os.environ["STROKE_INFERENCE_CPUS"].split(",")
        )
    if os.environ.get("STROKE_ONNX_PROVIDER"):
        config.pose.onnx_execution_provider = os.environ["STROKE_ONNX_PROVIDER"]
    if os.environ.get("STROKE_VOICE_ENABLED"):
        config.voice.enabled = os.environ["STROKE_VOICE_ENABLED"].lower() in (
            "1", "true", "yes", "on")
