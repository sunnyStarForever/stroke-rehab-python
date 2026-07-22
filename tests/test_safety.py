import json
from pathlib import Path

from rehab_engine.safety import (
    ApplicationHeartbeat, HealthManager, HealthSnapshot, HealthState,
    JsonlEventLogger, SafetyConfig, SimulatedPlatformMonitor, SysfsPlatformMonitor,
    TrainingSafetyGate, WatchdogPolicy, WdtDecision, snapshot_with_telemetry,
)


def test_health_debounce_safe_pause_and_recovery(tmp_path):
    logger = JsonlEventLogger(tmp_path, "test-run")
    manager = HealthManager(SafetyConfig(consecutive_unsafe_samples=2, recovery_samples=2), logger)
    bad = HealthSnapshot(rgb_age_s=2.0, depth_age_s=2.0)
    assert manager.evaluate(bad).state == HealthState.DEGRADED
    decision = manager.evaluate(bad)
    assert decision.state == HealthState.UNSAFE
    assert decision.primary_risk_id == "RISK-01"
    assert len(logger.read_all()) == 1
    assert manager.evaluate(bad).event is None
    assert manager.evaluate(HealthSnapshot()).state == HealthState.RECOVERING
    assert manager.evaluate(HealthSnapshot()).state == HealthState.HEALTHY


def test_training_gate_rejects_late_score_and_requires_confirmation():
    gate = TrainingSafetyGate()
    old_epoch = gate.epoch
    assert gate.pause(["RISK-03"])
    assert not gate.pause(["RISK-04"])
    assert gate.primary_reason == "RISK-03" and gate.additional_reasons == ["RISK-04"]
    assert not gate.can_accept(old_epoch)
    assert not gate.resume(True, False)
    assert gate.resume(True, True)
    assert gate.epoch == old_epoch + 1
    assert not gate.can_accept(old_epoch)
    assert gate.can_accept(gate.epoch)


def test_platform_monitor_unavailable_is_not_zero(tmp_path):
    telemetry = SysfsPlatformMonitor(tmp_path).sample()
    assert not telemetry["temperature"].available
    assert telemetry["temperature"].value is None
    assert not telemetry["cpu_frequency"].available
    assert telemetry["cpu_frequency"].value is None


def test_simulated_temperature_and_low_frequency_rules():
    manager = HealthManager(SafetyConfig(consecutive_unsafe_samples=1))
    snapshot = snapshot_with_telemetry(HealthSnapshot(pose_age_s=0.8), SimulatedPlatformMonitor(90.0, 500_000.0).sample())
    decision = manager.evaluate(snapshot)
    assert decision.state == HealthState.UNSAFE
    assert decision.primary_risk_id in ("RISK-06", "RISK-07")
    assert snapshot.platform_source == "simulated"


def test_wdt_business_unsafe_still_feeds_but_timeout_stops():
    policy = WatchdogPolicy(timeout_seconds=3.0)
    heartbeat = ApplicationHeartbeat(1, 10.0, "SAFE_PAUSED", "UNSAFE", {"pose": 2.0})
    assert policy.receive(heartbeat) == WdtDecision.FEED_UNSAFE_APP_ALIVE
    assert policy.tick(12.0) == WdtDecision.FEED_UNSAFE_APP_ALIVE
    assert policy.tick(14.0) == WdtDecision.STOPPED


def test_jsonl_survives_reopen(tmp_path):
    logger = JsonlEventLogger(tmp_path, "durable")
    logger.write({"run_id": "durable", "event_id": "1"})
    assert json.loads(logger.path.read_text(encoding="utf-8").strip())["event_id"] == "1"
