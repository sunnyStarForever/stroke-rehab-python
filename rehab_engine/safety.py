"""Training safety supervision, Linux telemetry and watchdog decisions.

This module is pure Python so the same rules can be exercised on a desktop,
on the Phytium board, and by the non-destructive competition demo.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


class HealthState(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNSAFE = "UNSAFE"
    RECOVERING = "RECOVERING"


@dataclass(frozen=True)
class SafetyConfig:
    capture_warn_seconds: float = 0.5
    capture_unsafe_seconds: float = 1.5
    worker_unsafe_seconds: float = 1.5
    pose_warn_seconds: float = 0.5
    pose_unsafe_seconds: float = 1.5
    pose_reuse_unsafe_count: int = 10
    minimum_valid_joints: int = 5
    score_unsafe_seconds: float = 3.0
    consecutive_unsafe_samples: int = 2
    recovery_samples: int = 3
    temperature_warning_c: float = 75.0
    temperature_critical_c: float = 85.0
    minimum_cpu_frequency_khz: float = 800_000.0
    mandatory_temperature: bool = False


@dataclass
class HealthSnapshot:
    monotonic_s: float = field(default_factory=time.monotonic)
    rgb_age_s: float = 0.0
    depth_age_s: float = 0.0
    worker_age_s: float = 0.0
    pose_age_s: float = 0.0
    pose_source: str = "inferred"
    pose_reuse_count: int = 0
    valid_joint_count: int = 22
    scorer_running: bool = True
    score_response_age_s: float = 0.0
    recorder_ok: bool = True
    temperature_c: Optional[float] = None
    cpu_frequency_khz: Optional[float] = None
    platform_source: str = "unavailable"
    temperature_available: bool = False
    frequency_available: bool = False
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RiskDefinition:
    requirement_id: str
    risk_id: str
    control_id: str
    test_id: str
    function: str
    failure_mode: str
    cause: str
    effect: str
    severity: int
    occurrence: int
    detection: int
    prevention: str
    detection_control: str
    safety_action: str

    @property
    def rpn(self) -> int:
        return self.severity * self.occurrence * self.detection


RISK_CATALOG: Tuple[RiskDefinition, ...] = (
    RiskDefinition("REQ-SAFE-01", "RISK-01", "CTRL-01", "FI-01", "RGB/深度采集", "同步帧停滞", "设备或链路阻塞", "使用旧图像继续训练", 9, 4, 3, "监测帧单调时间", "帧新鲜度超时", "安全暂停并隔离结果"),
    RiskDefinition("REQ-SAFE-01", "RISK-02", "CTRL-02", "FI-02", "采集工作线程", "工作线程停滞", "线程异常或死锁", "处理链路停止更新", 9, 3, 3, "工作线程心跳", "工作线程超时", "安全暂停并记录主原因"),
    RiskDefinition("REQ-SAFE-02", "RISK-03", "CTRL-03", "FI-03", "骨骼识别", "姿态无效或连续复用", "推理失败或热降频", "错误骨骼进入评分", 10, 4, 3, "标记推理来源和有效关节", "姿态年龄/复用计数", "阻断评分并安全暂停"),
    RiskDefinition("REQ-SAFE-03", "RISK-04", "CTRL-04", "FI-04", "实时评分", "评分进程无响应", "子进程退出或通信阻塞", "迟到结果污染报告", 9, 3, 3, "请求和训练 epoch", "响应超时/进程存活", "拒绝迟到结果并安全暂停"),
    RiskDefinition("REQ-SAFE-04", "RISK-05", "CTRL-05", "FI-05", "训练记录", "写入失败或空间不足", "磁盘故障", "证据或训练记录不完整", 8, 3, 3, "写入状态监测", "记录器错误", "安全暂停并保留已写数据"),
    RiskDefinition("REQ-PLAT-01", "RISK-06", "CTRL-06", "FI-06", "平台热管理", "温度达到临界值", "持续高负载", "姿态推理超时或系统不稳定", 9, 4, 2, "SCMI/sysfs 温度监控", "警告/临界阈值", "降非关键负载后安全暂停"),
    RiskDefinition("REQ-PLAT-01", "RISK-07", "CTRL-07", "FI-07", "CPU 性能", "持续低频且姿态过期", "热降频", "推理实时性丧失", 8, 4, 3, "SCMI/sysfs 频率监控", "低频与姿态联合判定", "安全暂停，不改变正式采样间隔"),
    RiskDefinition("REQ-WDT-01", "RISK-08", "CTRL-08", "FI-08", "Linux 应用监督", "应用心跳丢失", "进程卡死或系统异常", "应用无法执行安全处置", 10, 2, 2, "独立 Linux 心跳服务", "心跳超时", "停止喂狗（演示为 dry-run）"),
)

RISK_BY_ID = {item.risk_id: item for item in RISK_CATALOG}


@dataclass
class RiskEvent:
    run_id: str
    event_id: str
    requirement_id: str
    risk_id: str
    control_id: str
    test_id: str
    timestamp_utc: str
    monotonic_s: float
    source: str
    metric: Dict[str, Any]
    threshold: Dict[str, Any]
    previous_state: str
    new_state: str
    action: str
    data_source: str
    message: str


class JsonlEventLogger:
    """Flush every event so a process crash still leaves readable evidence."""

    def __init__(self, root: Path | str, run_id: Optional[str] = None):
        self.run_id = run_id or time.strftime("run-%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.run_dir = Path(root).expanduser().resolve() / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.path = self.run_dir / "safety-events.jsonl"
        self.manifest_path = self.run_dir / "run-manifest.json"
        self._lock = threading.Lock()
        self.manifest_path.write_text(json.dumps({
            "run_id": self.run_id,
            "created_utc": _utc_now(),
            "event_log": self.path.name,
            "schema_version": 1,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    def write(self, event: RiskEvent | Dict[str, Any]) -> None:
        payload = asdict(event) if hasattr(event, "__dataclass_fields__") else dict(event)
        line = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(line + "\n")
                stream.flush()
                try:
                    os.fsync(stream.fileno())
                except OSError:
                    pass

    def read_all(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]


@dataclass
class HealthDecision:
    state: HealthState
    reasons: Tuple[str, ...]
    primary_risk_id: str = ""
    shed_noncritical_load: bool = False
    event: Optional[RiskEvent] = None


class HealthManager:
    def __init__(self, config: Optional[SafetyConfig] = None, logger: Optional[JsonlEventLogger] = None):
        self.config = config or SafetyConfig()
        self.logger = logger
        self.state = HealthState.HEALTHY
        self._unsafe_counts: Dict[str, int] = {}
        self._healthy_count = 0
        self._active_reasons: List[str] = []
        self._event_sequence = 0

    def evaluate(self, snapshot: HealthSnapshot, test_id: str = "") -> HealthDecision:
        warnings: List[str] = []
        unsafe: List[str] = []
        c = self.config
        max_capture_age = max(snapshot.rgb_age_s, snapshot.depth_age_s)
        if max_capture_age >= c.capture_unsafe_seconds:
            unsafe.append("RISK-01")
        elif max_capture_age >= c.capture_warn_seconds:
            warnings.append("RISK-01")
        if snapshot.worker_age_s >= c.worker_unsafe_seconds:
            unsafe.append("RISK-02")
        pose_bad = (snapshot.pose_source == "invalid" or snapshot.valid_joint_count < c.minimum_valid_joints
                    or snapshot.pose_age_s >= c.pose_unsafe_seconds
                    or snapshot.pose_reuse_count >= c.pose_reuse_unsafe_count)
        if pose_bad:
            unsafe.append("RISK-03")
        elif snapshot.pose_age_s >= c.pose_warn_seconds or snapshot.pose_source == "reused":
            warnings.append("RISK-03")
        if not snapshot.scorer_running or snapshot.score_response_age_s >= c.score_unsafe_seconds:
            unsafe.append("RISK-04")
        if not snapshot.recorder_ok:
            unsafe.append("RISK-05")
        if snapshot.temperature_available and snapshot.temperature_c is not None:
            if snapshot.temperature_c >= c.temperature_critical_c:
                unsafe.append("RISK-06")
            elif snapshot.temperature_c >= c.temperature_warning_c:
                warnings.append("RISK-06")
        elif c.mandatory_temperature:
            unsafe.append("RISK-06")
        low_frequency = (snapshot.frequency_available and snapshot.cpu_frequency_khz is not None
                         and snapshot.cpu_frequency_khz < c.minimum_cpu_frequency_khz)
        if low_frequency and snapshot.pose_age_s >= c.pose_warn_seconds:
            unsafe.append("RISK-07")
        elif low_frequency:
            warnings.append("RISK-07")

        for risk in set(self._unsafe_counts) | set(unsafe):
            self._unsafe_counts[risk] = self._unsafe_counts.get(risk, 0) + 1 if risk in unsafe else 0
        confirmed = sorted(risk for risk in unsafe if self._unsafe_counts.get(risk, 0) >= c.consecutive_unsafe_samples)
        previous = self.state
        event = None
        if confirmed:
            self._healthy_count = 0
            self.state = HealthState.UNSAFE
            for risk in confirmed:
                if risk not in self._active_reasons:
                    self._active_reasons.append(risk)
            if previous != HealthState.UNSAFE:
                event = self._make_event(snapshot, previous, self.state, self._active_reasons[0], test_id)
        elif unsafe or warnings:
            self._healthy_count = 0
            if self.state != HealthState.UNSAFE:
                self.state = HealthState.DEGRADED
        elif self.state == HealthState.UNSAFE:
            self._healthy_count += 1
            self.state = HealthState.RECOVERING
        elif self.state == HealthState.RECOVERING:
            self._healthy_count += 1
            if self._healthy_count >= c.recovery_samples:
                self.state = HealthState.HEALTHY
                self._active_reasons.clear()
        else:
            self._healthy_count += 1
            self.state = HealthState.HEALTHY
        return HealthDecision(
            state=self.state,
            reasons=tuple(self._active_reasons if self.state in (HealthState.UNSAFE, HealthState.RECOVERING) else confirmed or warnings),
            primary_risk_id=(self._active_reasons[0] if self._active_reasons else (confirmed[0] if confirmed else "")),
            shed_noncritical_load="RISK-06" in warnings or "RISK-07" in warnings,
            event=event,
        )

    def recovery_ready(self) -> bool:
        return self.state in (HealthState.RECOVERING, HealthState.HEALTHY) and self._healthy_count >= self.config.recovery_samples

    def _make_event(self, snapshot: HealthSnapshot, previous: HealthState, new: HealthState,
                    risk_id: str, test_id: str) -> RiskEvent:
        self._event_sequence += 1
        risk = RISK_BY_ID[risk_id]
        event = RiskEvent(
            run_id=self.logger.run_id if self.logger else "runtime",
            event_id=f"EVT-{self._event_sequence:04d}",
            requirement_id=risk.requirement_id,
            risk_id=risk.risk_id,
            control_id=risk.control_id,
            test_id=test_id or risk.test_id,
            timestamp_utc=_utc_now(), monotonic_s=snapshot.monotonic_s,
            source="health-manager", metric=asdict(snapshot),
            threshold=asdict(self.config), previous_state=previous.value,
            new_state=new.value, action=risk.safety_action,
            data_source=snapshot.platform_source, message=risk.failure_mode,
        )
        if self.logger:
            self.logger.write(event)
        return event


class TrainingSafetyGate:
    """Separates valid scoring epochs across safety pauses."""

    def __init__(self):
        self.epoch = 1
        self.accepting_scores = True
        self.safe_paused = False
        self.primary_reason = ""
        self.additional_reasons: List[str] = []

    def pause(self, reasons: Iterable[str]) -> bool:
        reasons = list(reasons)
        if not reasons:
            return False
        if self.safe_paused:
            for reason in reasons:
                if reason != self.primary_reason and reason not in self.additional_reasons:
                    self.additional_reasons.append(reason)
            return False
        self.safe_paused = True
        self.accepting_scores = False
        self.primary_reason = reasons[0]
        self.additional_reasons = list(dict.fromkeys(reasons[1:]))
        return True

    def can_accept(self, response_epoch: int) -> bool:
        return self.accepting_scores and not self.safe_paused and response_epoch == self.epoch

    def resume(self, recovery_ready: bool, user_confirmed: bool) -> bool:
        if not self.safe_paused or not recovery_ready or not user_confirmed:
            return False
        self.epoch += 1
        self.accepting_scores = True
        self.safe_paused = False
        self.primary_reason = ""
        self.additional_reasons.clear()
        return True


@dataclass(frozen=True)
class TelemetryValue:
    value: Optional[float]
    unit: str
    available: bool
    source: str
    path: str = ""
    error: str = ""
    monotonic_s: float = field(default_factory=time.monotonic)


class SysfsPlatformMonitor:
    def __init__(self, sys_root: Path | str = "/sys"):
        self.sys_root = Path(sys_root)

    def sample(self) -> Dict[str, TelemetryValue]:
        temperatures = []
        errors = []
        for path in sorted((self.sys_root / "class" / "thermal").glob("thermal_zone*/temp")):
            value, error = _read_number(path, scale=0.001)
            if value is not None:
                temperatures.append((value, path))
            elif error:
                errors.append(error)
        frequencies = []
        for path in sorted((self.sys_root / "devices" / "system" / "cpu").glob("cpu*/cpufreq/scaling_cur_freq")):
            value, error = _read_number(path)
            if value is not None:
                frequencies.append((value, path))
            elif error:
                errors.append(error)
        temp = max(temperatures, default=(None, Path("")), key=lambda item: item[0] or -1)
        freq = min(frequencies, default=(None, Path("")), key=lambda item: item[0] or float("inf"))
        return {
            "temperature": TelemetryValue(temp[0], "°C", temp[0] is not None, "sysfs", str(temp[1]), "; ".join(errors)),
            "cpu_frequency": TelemetryValue(freq[0], "kHz", freq[0] is not None, "sysfs", str(freq[1]), "; ".join(errors)),
        }


class SimulatedPlatformMonitor:
    def __init__(self, temperature_c: Optional[float] = 55.0, cpu_frequency_khz: Optional[float] = 1_800_000.0):
        self.temperature_c = temperature_c
        self.cpu_frequency_khz = cpu_frequency_khz

    def sample(self) -> Dict[str, TelemetryValue]:
        return {
            "temperature": TelemetryValue(self.temperature_c, "°C", self.temperature_c is not None, "simulated"),
            "cpu_frequency": TelemetryValue(self.cpu_frequency_khz, "kHz", self.cpu_frequency_khz is not None, "simulated"),
        }


@dataclass
class ApplicationHeartbeat:
    sequence: int
    monotonic_s: float
    training_state: str
    health_state: str
    channel_ages_s: Dict[str, float]
    source: str = "python-app"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> "ApplicationHeartbeat":
        return cls(**json.loads(payload))


class HeartbeatSender:
    def __init__(self, socket_path: str = "/tmp/stroke-rehab-safety.sock"):
        self.socket_path = socket_path
        self.sequence = 0

    def send(self, training_state: str, health_state: str, channel_ages_s: Dict[str, float]) -> ApplicationHeartbeat:
        self.sequence += 1
        heartbeat = ApplicationHeartbeat(self.sequence, time.monotonic(), training_state, health_state, channel_ages_s)
        client = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            client.sendto(heartbeat.to_json().encode("utf-8"), self.socket_path)
        finally:
            client.close()
        return heartbeat


class WdtDecision(str, Enum):
    FEED = "WDT_FEED"
    FEED_UNSAFE_APP_ALIVE = "WDT_FEED_UNSAFE_APP_ALIVE"
    STOPPED = "WDT_FEED_STOPPED"


class WatchdogPolicy:
    def __init__(self, timeout_seconds: float = 5.0):
        self.timeout_seconds = timeout_seconds
        self.last_heartbeat: Optional[ApplicationHeartbeat] = None

    def receive(self, heartbeat: ApplicationHeartbeat) -> WdtDecision:
        if self.last_heartbeat and heartbeat.sequence <= self.last_heartbeat.sequence:
            raise ValueError("heartbeat sequence must increase")
        self.last_heartbeat = heartbeat
        if heartbeat.health_state == HealthState.UNSAFE.value:
            return WdtDecision.FEED_UNSAFE_APP_ALIVE
        return WdtDecision.FEED

    def tick(self, now_monotonic: Optional[float] = None) -> WdtDecision:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        if self.last_heartbeat is None or now - self.last_heartbeat.monotonic_s > self.timeout_seconds:
            return WdtDecision.STOPPED
        if self.last_heartbeat.health_state == HealthState.UNSAFE.value:
            return WdtDecision.FEED_UNSAFE_APP_ALIVE
        return WdtDecision.FEED


def snapshot_with_telemetry(snapshot: HealthSnapshot, telemetry: Dict[str, TelemetryValue]) -> HealthSnapshot:
    temp = telemetry["temperature"]
    freq = telemetry["cpu_frequency"]
    snapshot.temperature_c = temp.value
    snapshot.cpu_frequency_khz = freq.value
    snapshot.temperature_available = temp.available
    snapshot.frequency_available = freq.available
    snapshot.platform_source = temp.source if temp.source == freq.source else f"{temp.source}+{freq.source}"
    return snapshot


def _read_number(path: Path, scale: float = 1.0) -> Tuple[Optional[float], str]:
    try:
        text = path.read_text(encoding="ascii").strip()
        return float(text) * scale, ""
    except (OSError, ValueError) as exc:
        return None, f"{path}: {exc}"


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
