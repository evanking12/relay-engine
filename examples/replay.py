"""Reproducible policy exercise. The solvers are scripted and never run code."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from relay_engine import Engine, Hardware, Outcome, Stage


def run(policy):
    owner = "m"
    activity = Counter()
    with TemporaryDirectory() as scratch:
        workspace = Path(scratch)
        queue = Engine(
            workspace / "ledger.db",
            policy=policy,
            router=Stage() if policy != "first" else None,
        )

        def hardware():
            return Hardware(owner, free_mib=1024, switch_s=0.5)

        def execute(model, attempt):
            nonlocal owner
            activity["attempts"] += 1
            activity["transfers"] += model != owner
            owner = model
            # Only a trusted host chooses paths. This toy test has no real files to edit.
            before = target.read_bytes() if target.exists() else None
            payload = b"green" if model == "m" or index % 3 else b"red"
            target.write_bytes(payload)
            if target.read_bytes() == b"green":
                return Outcome(True, False, sha256(payload).hexdigest())
            if before is None:
                target.unlink()
            else:
                target.write_bytes(before)
            restored = (target.read_bytes() if target.exists() else None) == before
            return Outcome(False, restored)

        try:
            for index in range(9):
                key, text = str(index), f"Write status file {index}"
                target = workspace / f"status-{index}"
                queue.submit(key, text)
                outcome = queue.run(key, text, hardware=hardware, execute=execute)
                if queue.paused or outcome is None:
                    raise RuntimeError("Unexpected pause in the synthetic exercise")
                activity["verified"] += int(outcome.passed)
            return {"policy": policy, "tasks": len(queue.status()), **activity}
        finally:
            queue.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Include Switchyard policies"
    )
    args = parser.parse_args()
    for name in ("first", "stage", "local") if args.all else ("first",):
        print(json.dumps(run(name)))
