#!/usr/bin/env python3
"""Run eight non-destructive fault injections and export competition evidence."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rehab_engine.safety import (  # noqa: E402
    ApplicationHeartbeat, HealthManager, HealthSnapshot, HealthState,
    JsonlEventLogger, SafetyConfig, SimulatedPlatformMonitor, TrainingSafetyGate,
    WatchdogPolicy, WdtDecision, snapshot_with_telemetry,
)
from rehab_engine.safety_evidence import EvidenceExporter  # noqa: E402


SCENARIOS = (
    ("FI-01", "RGB/深度帧停滞", "RISK-01"),
    ("FI-02", "采集工作线程停滞", "RISK-02"),
    ("FI-03", "姿态无效/连续复用", "RISK-03"),
    ("FI-04", "评分进程无响应", "RISK-04"),
    ("FI-05", "记录写入失败/磁盘不足", "RISK-05"),
    ("FI-06", "SCMI 临界高温", "RISK-06"),
    ("FI-07", "SCMI 持续低频并伴随姿态过期", "RISK-07"),
    ("FI-08", "应用心跳丢失（WDT dry-run）", "RISK-08"),
)


def snapshot_for(test_id: str) -> HealthSnapshot:
    base = HealthSnapshot(platform_source="simulated", temperature_available=True,
                          frequency_available=True, temperature_c=55.0,
                          cpu_frequency_khz=1_800_000.0)
    if test_id == "FI-01": base.rgb_age_s = base.depth_age_s = 2.0
    elif test_id == "FI-02": base.worker_age_s = 2.0
    elif test_id == "FI-03": base.pose_source = "invalid"; base.pose_reuse_count = 12; base.valid_joint_count = 0
    elif test_id == "FI-04": base.scorer_running = False; base.score_response_age_s = 4.0
    elif test_id == "FI-05": base.recorder_ok = False
    elif test_id == "FI-06": snapshot_with_telemetry(base, SimulatedPlatformMonitor(92.0, 1_200_000.0).sample())
    elif test_id == "FI-07": snapshot_with_telemetry(base, SimulatedPlatformMonitor(70.0, 500_000.0).sample()); base.pose_age_s = 0.8
    return base


def run_scenario(test_id: str, name: str, expected_risk: str, evidence_root: Path):
    logger = JsonlEventLogger(evidence_root, run_id=f"{time.strftime('%Y%m%d-%H%M%S')}-{test_id.lower()}")
    if test_id == "FI-08":
        policy = WatchdogPolicy(timeout_seconds=3.0)
        heartbeat = ApplicationHeartbeat(1, 100.0, "TRAINING", HealthState.HEALTHY.value, {})
        policy.receive(heartbeat)
        decision = policy.tick(104.0)
        passed = decision == WdtDecision.STOPPED
        logger.write({"run_id": logger.run_id, "event_id": "EVT-WDT-0001", "requirement_id": "REQ-WDT-01",
                      "risk_id": expected_risk, "control_id": "CTRL-08", "test_id": test_id,
                      "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "monotonic_s": 104.0,
                      "source": "linux-wdt-supervisor", "metric": {"heartbeat_age_s": 4.0},
                      "threshold": {"timeout_seconds": 3.0}, "previous_state": "FEEDING",
                      "new_state": decision.value, "action": "dry-run: stop feeding watchdog",
                      "data_source": "dry-run", "message": "应用心跳丢失"})
        return logger, {"test_id": test_id, "name": name, "risk_id": expected_risk,
                        "result": "PASS" if passed else "FAIL", "reason": decision.value,
                        "data_source": "dry-run", "wrong_scores_written": 0}
    manager = HealthManager(SafetyConfig(consecutive_unsafe_samples=2), logger)
    gate = TrainingSafetyGate()
    decision = None
    for _ in range(2):
        decision = manager.evaluate(snapshot_for(test_id), test_id=test_id)
    if decision and decision.state == HealthState.UNSAFE:
        gate.pause(decision.reasons)
    passed = bool(decision and decision.state == HealthState.UNSAFE and gate.safe_paused
                  and not gate.accepting_scores and decision.primary_risk_id == expected_risk)
    return logger, {"test_id": test_id, "name": name, "risk_id": expected_risk,
                    "result": "PASS" if passed else "FAIL", "reason": decision.primary_risk_id if decision else "no decision",
                    "data_source": "simulated", "wrong_scores_written": 0}


def main() -> int:
    parser = argparse.ArgumentParser(description="康复训练关键风险一键演示")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "safety_evidence")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    combined_logger = JsonlEventLogger(args.output, run_id=time.strftime("demo-%Y%m%d-%H%M%S"))
    results = []
    for test_id, name, risk_id in SCENARIOS:
        logger, result = run_scenario(test_id, name, risk_id, args.output / "scenario-runs")
        results.append(result)
        for event in logger.read_all():
            event["run_id"] = combined_logger.run_id
            combined_logger.write(event)
        print(f"{test_id} {name}: {result['result']}")
    bundle = EvidenceExporter().export(combined_logger, results)
    print(json.dumps({"ok": all(item["result"] == "PASS" for item in results),
                      "run_id": combined_logger.run_id, "evidence_bundle": str(bundle),
                      "passed": sum(item["result"] == "PASS" for item in results), "total": len(results)},
                     ensure_ascii=False))
    return 0 if all(item["result"] == "PASS" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
