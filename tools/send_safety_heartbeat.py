#!/usr/bin/env python3
"""Send one structured heartbeat to the dry-run Linux supervisor."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rehab_engine.safety import HeartbeatSender


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", default="/tmp/stroke-rehab-safety.sock")
    parser.add_argument("--training-state", default="SAFE_PAUSED")
    parser.add_argument("--health-state", default="UNSAFE")
    args = parser.parse_args()
    heartbeat = HeartbeatSender(args.socket).send(
        args.training_state, args.health_state, {"pose": 2.0})
    print(heartbeat.to_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
