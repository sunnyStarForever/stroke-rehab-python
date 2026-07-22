#!/usr/bin/env python3
"""Independent Linux application-heartbeat supervisor; dry-run by default."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rehab_engine.safety import ApplicationHeartbeat, WatchdogPolicy, WdtDecision  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", default="/tmp/stroke-rehab-safety.sock")
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--watchdog-device", default="/dev/watchdog")
    parser.add_argument("--enable-real-watchdog", action="store_true",
                        help="Dangerous: explicitly enables the real watchdog device")
    parser.add_argument("--once", action="store_true", help="Evaluate one receive/timeout cycle")
    args = parser.parse_args()
    dry_run = not args.enable_real_watchdog
    if not dry_run and os.environ.get("STROKE_REHAB_CONFIRM_REAL_WDT") != "I_UNDERSTAND_RESET_RISK":
        parser.error("real watchdog also requires STROKE_REHAB_CONFIRM_REAL_WDT=I_UNDERSTAND_RESET_RISK")
    sock_path = Path(args.socket)
    if sock_path.exists():
        sock_path.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    server.bind(str(sock_path)); server.settimeout(0.5)
    policy = WatchdogPolicy(args.timeout)
    watchdog = None
    if not dry_run:
        watchdog = open(args.watchdog_device, "wb", buffering=0)
    try:
        while True:
            try:
                payload = server.recv(65536).decode("utf-8")
                decision = policy.receive(ApplicationHeartbeat.from_json(payload))
            except socket.timeout:
                decision = policy.tick()
            except (UnicodeError, ValueError, json.JSONDecodeError) as exc:
                print(json.dumps({"event": "INVALID_HEARTBEAT", "error": str(exc)}), flush=True)
                continue
            print(json.dumps({"event": decision.value, "dry_run": dry_run,
                              "monotonic_s": time.monotonic()}), flush=True)
            if watchdog is not None and decision != WdtDecision.STOPPED:
                watchdog.write(b"\0")
            if args.once:
                return 0
    finally:
        if watchdog is not None:
            watchdog.close()
        server.close()
        try: sock_path.unlink()
        except FileNotFoundError: pass


if __name__ == "__main__":
    raise SystemExit(main())
